/*
 * Copyright © 2015-2018 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include "ir3_context.h"
#include "ir3_compiler.h"
#include "ir3_image.h"
#include "ir3_nir.h"
#include "ir3_shader.h"
#include "nir.h"
#include "nir_intrinsics_indices.h"
#include "nir_builder.h"
#include "util/hash_table.h"
#include "util/u_math.h"

static bool
should_lower_undef(nir_undef_instr *undef)
{
   return undef->def.bit_size == 1;
}


/* Rebuild the pure ALU chain behind d where everything in it dominates
 * the end of tgt; NULL when something in it (a load, a phi) cannot move.
 */
static nir_def *
grok_remat(nir_builder *b, nir_def *d, nir_block *tgt, struct hash_table *memo,
           unsigned depth)
{
   nir_instr *in = nir_def_instr(d);
   if (nir_block_dominates(in->block, tgt))
      return d;
   struct hash_entry *he = _mesa_hash_table_search(memo, d);
   if (he)
      return he->data;
   if (depth > 32)
      return NULL;
   nir_instr *c = NULL;
   if (in->type == nir_instr_type_load_const || in->type == nir_instr_type_undef) {
      c = nir_instr_clone(b->shader, in);
   } else if (in->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(in);
      nir_def *srcs[NIR_ALU_MAX_INPUTS];
      unsigned n = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < n; i++) {
         srcs[i] = grok_remat(b, alu->src[i].src.ssa, tgt, memo, depth + 1);
         if (!srcs[i])
            return NULL;
      }
      c = nir_instr_clone(b->shader, in);
      nir_alu_instr *calu = nir_instr_as_alu(c);
      for (unsigned i = 0; i < n; i++)
         calu->src[i].src = nir_src_for_ssa(srcs[i]);
   } else {
      return NULL;
   }
   nir_builder_instr_insert(b, c);
   nir_def *r = nir_instr_def(c);
   _mesa_hash_table_insert(memo, d, r);
   return r;
}

/* Implicit-LOD samples whose descriptor varies across the wave get explicit
 * gradients, taken where the quad is still whole.
 *
 * Turnip reports quadDivergentImplicitLod=false: when the fibers of a quad
 * use different descriptors (every material boundary of a terrain whose
 * material IDs come from a texture, as in NVN games translated without
 * NonUniform decorations) the implicit LOD is undefined, and on A830 it
 * shows as 1-pixel dark or tinted seams.  The derivatives must also not be
 * taken inside the divergent branches these samples usually sit in (the
 * quad neighbours there are disabled), so the coordinate is rebuilt and
 * differentiated just before the top-level control flow holding the
 * sample, where every fiber of the quad, helpers included, still runs.
 * A bias scales the gradients by 2^bias.
 */
static bool
grok_lower_divergent_implicit_lod(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   static int off = -1;
   if (off < 0) { const char *e = getenv("IR3_X_NO_DIVLOD"); off = e && atoi(e) > 0; }
   if (off)
      return false;

   nir_divergence_analysis(s);
   bool any = false;
   static int divlod_dedup = -1;
   if (divlod_dedup < 0) { const char *e = getenv("IR3_X_DIVLOD_DEDUP"); divlod_dedup = e ? atoi(e) : 2; }
   nir_foreach_function_impl (impl, s) {
      bool progress = false;
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_builder b = nir_builder_create(impl);
      struct { nir_block *blk; nir_block *tex_blk; nir_def *kd[3]; unsigned kc[3]; unsigned nc; nir_def *dx; nir_def *dy; } grads[256];
      unsigned n_grads = 0;
      struct { nir_block *blk; nir_def *kd; unsigned kc; nir_def *dx; nir_def *dy; } sgrads[512];
      unsigned n_sgrads = 0;
      nir_foreach_block_safe (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op != nir_texop_tex && tex->op != nir_texop_txb)
               continue;
            if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ||
                nir_tex_instr_src_index(tex, nir_tex_src_lod) >= 0 ||
                nir_tex_instr_src_index(tex, nir_tex_src_ddx) >= 0 ||
                nir_tex_instr_src_index(tex, nir_tex_src_projector) >= 0 ||
                nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0)
               continue;
            int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
            if (ci < 0)
               continue;
            bool div = false;
            static const nir_tex_src_type hs[] = {
               nir_tex_src_texture_handle, nir_tex_src_sampler_handle,
               nir_tex_src_texture_offset, nir_tex_src_sampler_offset,
            };
            for (unsigned i = 0; i < ARRAY_SIZE(hs); i++) {
               int k = nir_tex_instr_src_index(tex, hs[i]);
               if (k >= 0 && nir_src_is_divergent(&tex->src[k].src))
                  div = true;
            }
            if (!div)
               continue;

            nir_def *coord = tex->src[ci].src.ssa;
            unsigned nc = tex->coord_components - (tex->is_array ? 1 : 0);
            if (nc < 1 || nc > 3)
               continue;

            /* the top-level CF node holding the sample */
            nir_cf_node *top = &block->cf_node;
            bool in_loop = false;
            while (top->parent && top->parent->type != nir_cf_node_function) {
               top = top->parent;
               if (top->type == nir_cf_node_loop)
                  in_loop = true;
            }
            nir_def *dx = NULL, *dy = NULL;
            nir_def *kd[3] = {0}; unsigned kc[3] = {0};
            nir_block *tgt = (top != &block->cf_node && !in_loop)
               ? nir_cf_node_as_block(nir_cf_node_prev(top)) : NULL;
            if (divlod_dedup >= 2) {
               nir_def *sdx[3] = {0}, *sdy[3] = {0};
               for (unsigned c = 0; c < nc; c++) {
                  nir_def *cur = coord; unsigned comp = c;
                  for (unsigned st = 0; st < 12; st++) {
                     nir_instr *ki = nir_def_instr(cur);
                     if (ki->type != nir_instr_type_alu) break;
                     nir_alu_instr *ka = nir_instr_as_alu(ki);
                     if (ka->op == nir_op_mov) {
                        comp = ka->src[0].swizzle[comp];
                        cur = ka->src[0].src.ssa;
                     } else if (nir_op_is_vec(ka->op)) {
                        comp = ka->src[comp].swizzle[0];
                        cur = ka->src[comp].src.ssa;
                     } else if (ka->op == nir_op_fadd) {
                        if (!nir_src_is_divergent(&ka->src[1].src)) {
                           comp = ka->src[0].swizzle[comp];
                           cur = ka->src[0].src.ssa;
                        } else if (!nir_src_is_divergent(&ka->src[0].src)) {
                           comp = ka->src[1].swizzle[comp];
                           cur = ka->src[1].src.ssa;
                        } else break;
                     } else if (ka->op == nir_op_ffma) {
                        if (!nir_src_is_divergent(&ka->src[0].src) && !nir_src_is_divergent(&ka->src[1].src)) {
                           comp = ka->src[2].swizzle[comp];
                           cur = ka->src[2].src.ssa;
                        } else break;
                     } else break;
                  }
                  kd[c] = cur; kc[c] = comp;

                  for (int gi = (int)n_sgrads - 1; gi >= 0; gi--) {
                     if (sgrads[gi].kd == cur && sgrads[gi].kc == comp &&
                         nir_block_dominates(sgrads[gi].blk, block)) {
                        sdx[c] = sgrads[gi].dx;
                        sdy[c] = sgrads[gi].dy;
                        break;
                     }
                  }
                  if (!sdx[c]) {
                     nir_def *sc = NULL;
                     nir_block *use_blk = NULL;
                     if (tgt) {
                        b.cursor = nir_after_block(tgt);
                        struct hash_table *memo = _mesa_pointer_hash_table_create(NULL);
                        nir_def *rm = grok_remat(&b, cur, tgt, memo, 0);
                        _mesa_hash_table_destroy(memo, NULL);
                        if (rm) {
                           sc = nir_channel(&b, rm, comp);
                           use_blk = tgt;
                        }
                     }
                     if (!sc) {
                        nir_instr *ci_def = nir_def_instr(cur);
                        use_blk = ci_def->block;
                        b.cursor = nir_after_instr_and_phis(ci_def);
                        sc = nir_channel(&b, cur, comp);
                     }
                     sdx[c] = nir_ddx(&b, sc);
                     sdy[c] = nir_ddy(&b, sc);
                     if (n_sgrads < ARRAY_SIZE(sgrads)) {
                        sgrads[n_sgrads].blk = use_blk;
                        sgrads[n_sgrads].kd = cur;
                        sgrads[n_sgrads].kc = comp;
                        sgrads[n_sgrads].dx = sdx[c];
                        sgrads[n_sgrads].dy = sdy[c];
                        n_sgrads++;
                     }
                  }
               }
               b.cursor = nir_before_instr(instr);
               dx = nc == 1 ? sdx[0] : nir_vec(&b, sdx, nc);
               dy = nc == 1 ? sdy[0] : nir_vec(&b, sdy, nc);
            } else if (divlod_dedup) {
               for (unsigned c = 0; c < nc; c++) {
                  nir_def *cur = coord; unsigned comp = c;
                  for (unsigned st = 0; st < 8; st++) {
                     nir_instr *ki = nir_def_instr(cur);
                     if (ki->type != nir_instr_type_alu) break;
                     nir_alu_instr *ka = nir_instr_as_alu(ki);
                     if (ka->op == nir_op_mov) { comp = ka->src[0].swizzle[comp]; cur = ka->src[0].src.ssa; }
                     else if (nir_op_is_vec(ka->op)) { comp = ka->src[comp].swizzle[0]; cur = ka->src[comp].src.ssa; }
                     else break;
                  }
                  kd[c] = cur; kc[c] = comp;
               }
               if (tgt) {
                  for (int gi = (int)n_grads - 1; gi >= 0; gi--) {
                     if (grads[gi].tex_blk == block && grads[gi].blk == tgt && grads[gi].nc == nc) {
                        bool eq = true;
                        for (unsigned c = 0; c < nc; c++)
                           if (grads[gi].kd[c] != kd[c] || grads[gi].kc[c] != kc[c]) { eq = false; break; }
                        if (eq) { dx = grads[gi].dx; dy = grads[gi].dy; break; }
                     }
                  }
               }
            }
            if (!dx) {
               nir_def *dc = NULL;
               nir_block *use_blk = NULL;
               if (tgt) {
                  b.cursor = nir_after_block(tgt);
                  struct hash_table *memo = _mesa_pointer_hash_table_create(NULL);
                  dc = grok_remat(&b, coord, tgt, memo, 0);
                  _mesa_hash_table_destroy(memo, NULL);
                  if (dc) use_blk = tgt;
               }
               if (!dc) {
                  use_blk = nir_def_instr(coord)->block;
                  if (divlod_dedup) {
                     for (int gi = (int)n_grads - 1; gi >= 0; gi--) {
                        if (grads[gi].tex_blk == block && grads[gi].blk == use_blk && grads[gi].nc == nc) {
                           bool eq = true;
                           for (unsigned c = 0; c < nc; c++)
                              if (grads[gi].kd[c] != kd[c] || grads[gi].kc[c] != kc[c]) { eq = false; break; }
                           if (eq) { dx = grads[gi].dx; dy = grads[gi].dy; break; }
                        }
                     }
                  }
                  if (!dx) {
                     b.cursor = nir_after_instr_and_phis(nir_def_instr(coord));
                     dc = coord;
                  }
               }
               if (!dx) {
                  dc = nir_channels(&b, dc, nir_component_mask(nc));
                  dx = nir_ddx(&b, dc);
                  dy = nir_ddy(&b, dc);
                  if (divlod_dedup && n_grads < 256) {
                     grads[n_grads].blk = use_blk;
                     grads[n_grads].tex_blk = block;
                     for (unsigned c = 0; c < nc; c++) { grads[n_grads].kd[c] = kd[c]; grads[n_grads].kc[c] = kc[c]; }
                     grads[n_grads].nc = nc;
                     grads[n_grads].dx = dx;
                     grads[n_grads].dy = dy;
                     n_grads++;
                  }
               }
            }

            b.cursor = nir_before_instr(instr);
            int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
            if (bi >= 0) {
               nir_def *bias = tex->src[bi].src.ssa;
               nir_def *sc = nir_fexp2(&b, nir_f2fN(&b, bias, 32));
               sc = nir_f2fN(&b, sc, dx->bit_size);
               dx = nir_fmul(&b, dx, sc);
               dy = nir_fmul(&b, dy, sc);
               nir_tex_instr_remove_src(tex, bi);
            }
            nir_tex_instr_add_src(tex, nir_tex_src_ddx, dx);
            nir_tex_instr_add_src(tex, nir_tex_src_ddy, dy);
            tex->op = nir_texop_txd;
            progress = true;
         }
      }
      any |= nir_progress(progress, impl, nir_metadata_control_flow);
   }
   return any;
}

/* Do not capture pointers owned by a different variant or its NIR. */
static bool
can_share_wave_nir(const struct ir3_shader_variant *so)
{
   if (so->constant_data || so->constant_data_size || so->imm_state.values)
      return false;
   const struct ir3_ubo_analysis_state *ubo = &so->const_state->ubo_state;
   for (unsigned i = 0; i < ARRAY_SIZE(ubo->range); i++) {
      if (ubo->range[i].ubo.global_base)
         return false;
   }
   return true;
}

struct ir3_context *
ir3_context_init(struct ir3_compiler *compiler, struct ir3_shader *shader,
                 struct ir3_shader_variant *so)
{
   MESA_TRACE_FUNC();

   struct ir3_context *ctx = rzalloc(NULL, struct ir3_context);

   if (compiler->gen == 4) {
      if (so->type == MESA_SHADER_VERTEX) {
         ctx->astc_srgb = so->key.vastc_srgb;
         memcpy(ctx->sampler_swizzles, so->key.vsampler_swizzles, sizeof(ctx->sampler_swizzles));
      } else if (so->type == MESA_SHADER_FRAGMENT ||
            ir3_shader_compute(so)) {
         ctx->astc_srgb = so->key.fastc_srgb;
         memcpy(ctx->sampler_swizzles, so->key.fsampler_swizzles, sizeof(ctx->sampler_swizzles));
      }
   } else if (compiler->gen == 3) {
      if (so->type == MESA_SHADER_VERTEX) {
         ctx->samples = so->key.vsamples;
      } else if (so->type == MESA_SHADER_FRAGMENT) {
         ctx->samples = so->key.fsamples;
      }
   }

   if (compiler->gen >= 6) {
      ctx->funcs = &ir3_a6xx_funcs;
   } else if (compiler->gen >= 4) {
      ctx->funcs = &ir3_a4xx_funcs;
   }

   ctx->compiler = compiler;
   ctx->so = so;
   ctx->def_ht =
      _mesa_hash_table_create(ctx, _mesa_hash_pointer, _mesa_key_pointer_equal);
   ctx->block_ht =
      _mesa_hash_table_create(ctx, _mesa_hash_pointer, _mesa_key_pointer_equal);
   ctx->continue_block_ht =
      _mesa_hash_table_create(ctx, _mesa_hash_pointer, _mesa_key_pointer_equal);
   ctx->sel_cond_conversions =
      _mesa_hash_table_create(ctx, _mesa_hash_pointer, _mesa_key_pointer_equal);
   ctx->predicate_conversions = _mesa_pointer_hash_table_create(ctx);

   /* TODO: maybe generate some sort of bitmask of what key
    * lowers vs what shader has (ie. no need to lower
    * texture clamp lowering if no texture sample instrs)..
    * although should be done further up the stack to avoid
    * creating duplicate variants..
    */

   struct ir3_wave_nir *wave = so->wave_nir;
   if (wave && wave->nir) {
      assert((so->type == MESA_SHADER_FRAGMENT ||
              so->type == MESA_SHADER_COMPUTE) && so->x_sched_press);
      ctx->s = nir_shader_clone(ctx, wave->nir);
      *so->const_state = wave->consts;
      so->shader_options = wave->options;
      so->prefetch_bary_type = wave->prefetch_bary_type;
      goto analyze;
   }

   ctx->s = nir_shader_clone(ctx, shader->nir);
   ir3_nir_lower_variant(so, &shader->options.nir_options, ctx->s);

   bool progress = false;
   bool needs_late_alg = false;

   /* We want to lower nir_op_imul as late as possible, to catch also
    * those generated by earlier passes (e.g,
    * nir_lower_locals_to_regs).  However, we want a final swing of a
    * few passes to have a chance at optimizing the result.
    */
   if (ir3_x_cas_licm_enabled())
      NIR_PASS(progress, ctx->s, ir3_nir_opt_cas_licm);
   if (ir3_x_lowbit_add_enabled(ctx->s->info.stage))
      NIR_PASS(progress, ctx->s, ir3_nir_opt_lowbit_add);
   if (ir3_x_mul_offset_enabled())
      NIR_PASS(progress, ctx->s, ir3_nir_opt_mul_offset);
   NIR_PASS(progress, ctx->s, ir3_nir_lower_imul);
   while (progress) {
      progress = false;
      NIR_PASS(progress, ctx->s, nir_opt_algebraic);
      NIR_PASS(progress, ctx->s, nir_opt_copy_prop_vars);
      NIR_PASS(progress, ctx->s, nir_opt_dead_write_vars);
      NIR_PASS(progress, ctx->s, nir_opt_dce);
      NIR_PASS(progress, ctx->s, nir_opt_constant_folding);
      needs_late_alg = true;
   }

   /* nir_opt_algebraic() above would have unfused our ffmas, re-fuse them. */
   if (needs_late_alg) {
      NIR_PASS(progress, ctx->s, nir_opt_algebraic_late);
      NIR_PASS(progress, ctx->s, nir_opt_dce);
   }

   /* This must run after the last nir_opt_algebraic or it gets undone. */
   if (compiler->has_branch_and_or)
      NIR_PASS(_, ctx->s, ir3_nir_opt_branch_and_or_not);

   if (compiler->has_bitwise_triops) {
      bool triops_progress = false;
      NIR_PASS(triops_progress, ctx->s, ir3_nir_opt_triops_bitwise);

      if (triops_progress) {
         NIR_PASS(_, ctx->s, nir_opt_dce);
      }
   }

   /* Enable the texture pre-fetch feature only a4xx onwards.  But
    * only enable it on generations that have been tested:
    */
   if ((so->type == MESA_SHADER_FRAGMENT) && compiler->info->props.has_fs_tex_prefetch) {
      NIR_PASS(_, ctx->s, ir3_nir_lower_tex_prefetch, &so->prefetch_bary_type);
   }

   /* We are generally fine with undefs. However, booleans are only allowed to
    * contain 0/1 but are stored in 16b registers. Undefs may cause such
    * registers to be uninitialized and contain values other than 0/1. This
    * especially happens with undef booleans in phi srcs, which are explicitly
    * left uninitialized. In general, such non-0/1 values don't cause problems
    * because we mostly use booleans by comparing them to 0. However, they do
    * cause problems in special cases like `inot(x)` which we lower to `sub(1,
    * x)` which only works if true==1. Lower 1b undefs to zero to make sure
    * booleans always contain a valid value.
    */
   NIR_PASS(_, ctx->s, nir_lower_undef_to_zero, should_lower_undef);

   /* nx2android IR3_X_NOVEC_CS=1: no ALU vectorization in compute shaders. In Ocarina of Time's translated kernels it grouped operations from
    * different points into one vector at the earliest of them (kernel 819c33c90234fcb6: 42 booleans of one vectorized iand made 20+ blocks
    * before their uses), and assembling and splitting the vectors cost moves: offline over 842 kernels, instructions -3.7% in the 223 that
    * spill (memory spill instructions -19%) and -0.9% in the rest, where 491 kernels gain waves (8 or 6 -> 10) */
   static int x_novec_cs = -1, x_novec_fs = -1, x_sink_all = -1;
   if (x_novec_cs < 0) { const char *e = getenv("IR3_X_NOVEC_CS"); x_novec_cs = e ? (atoi(e) > 0) : 1; }
   if (x_novec_fs < 0) { const char *e = getenv("IR3_X_NOVEC_FS"); x_novec_fs = e ? (atoi(e) > 0) : 1; }
   if (x_sink_all < 0) { const char *e = getenv("IR3_X_SINK_ALL"); x_sink_all = e ? atoi(e) : 2; }
   if (x_sink_all > 0) {
      nir_move_options opts = nir_move_const_undef | nir_move_copies | nir_move_load_ubo | nir_move_comparisons;
      if (x_sink_all >= 2 && !(so->type == MESA_SHADER_FRAGMENT && so->x_keep_alu_fs))
         opts |= nir_move_alu;
      NIR_PASS(_, ctx->s, nir_opt_sink, opts);
   }
   bool vectorized = false;
   if (!((x_novec_cs && !ctx->so->x_try_vec_cs && mesa_shader_stage_is_compute(ctx->s->info.stage)) ||
         (x_novec_fs && ctx->s->info.stage == MESA_SHADER_FRAGMENT)))
      NIR_PASS(vectorized, ctx->s, nir_opt_vectorize, ir3_nir_vectorize_filter,
               NULL);

   if (vectorized) {
      NIR_PASS(_, ctx->s, nir_opt_undef);
      NIR_PASS(_, ctx->s, nir_opt_copy_prop);
      NIR_PASS(_, ctx->s, nir_opt_dce);

      /* nir_opt_vectorize could replace swizzled movs with vectorized movs in a
       * different block. If this happens with swizzled movs in a then block, it
       * could leave this block empty. ir3 assumes only the else block can be
       * empty (e.g., when lowering predicates) so make sure ifs are in that
       * canonical form again.
       */
      NIR_PASS(_, ctx->s, nir_opt_if, 0);
   }

   /* before the final divergence analysis below, which then sees the new
    * derivatives too */
   NIR_PASS(_, ctx->s, grok_lower_divergent_implicit_lod);

   NIR_PASS(progress, ctx->s, nir_convert_to_lcssa, true, true);

   /* Scheduler pressure and rematerialization first affect the backend.
    * Save the lowering outputs together and give each retry a private NIR.
    * If the original was ineligible, use normal lowering for every retry.
    */
   if (wave && !so->x_sched_press && can_share_wave_nir(so)) {
      wave->nir = nir_shader_clone(wave, ctx->s);
      wave->consts = *so->const_state;
      wave->options = so->shader_options;
      wave->prefetch_bary_type = so->prefetch_bary_type;
   }

analyze:
   /* This has to go at the absolute end to make sure that all SSA defs are
    * correctly marked.
    */
   nir_divergence_analysis(ctx->s);

   /* Super crude heuristic to limit # of tex prefetch in small
    * shaders.  This completely ignores loops.. but that's really
    * not the worst of it's problems.  (A frag shader that has
    * loops is probably going to be big enough to not trigger a
    * lower threshold.)
    *
    *   1) probably want to do this in terms of ir3 instructions
    *   2) probably really want to decide this after scheduling
    *      (or at least pre-RA sched) so we have a rough idea about
    *      nops, and don't count things that get cp'd away
    *   3) blob seems to use higher thresholds with a mix of more
    *      SFU instructions.  Which partly makes sense, more SFU
    *      instructions probably means you want to get the real
    *      shader started sooner, but that considers where in the
    *      shader the SFU instructions are, which blob doesn't seem
    *      to do.
    *
    * This uses more conservative thresholds assuming a more alu
    * than sfu heavy instruction mix.
    */
   if (so->type == MESA_SHADER_FRAGMENT) {
      nir_function_impl *fxn = nir_shader_get_entrypoint(ctx->s);

      unsigned instruction_count = 0;
      nir_foreach_block (block, fxn) {
         nir_foreach_instr (instr, block) {
            /* Vectorized ALU instructions expand to one scalar instruction per
             * component.
             */
            if (instr->type == nir_instr_type_alu)
               instruction_count += nir_instr_as_alu(instr)->def.num_components;
            else
               instruction_count++;
         }
      }

      if (instruction_count < 50) {
         ctx->prefetch_limit = 2;
      } else if (instruction_count < 70) {
         ctx->prefetch_limit = 3;
      } else {
         ctx->prefetch_limit = IR3_MAX_SAMPLER_PREFETCH;
      }
   }

   if (shader_debug_enabled(so->type, ctx->s->info.internal) ||
                            ir3_shader_bisect_disasm_select(so)) {
      mesa_logi("NIR (final form) for %s shader %s:", ir3_shader_stage(so),
                so->name);
      nir_log_shaderi(ctx->s);
   }

   ir3_ibo_mapping_init(&so->image_mapping, ctx->s->info.num_textures);

   return ctx;
}

void
ir3_context_free(struct ir3_context *ctx)
{
   ralloc_free(ctx);
}

/*
 * Misc helpers
 */

/* allocate a n element value array (to be populated by caller) and
 * insert in def_ht
 */
struct ir3_instruction **
ir3_get_dst_ssa(struct ir3_context *ctx, nir_def *dst, unsigned n)
{
   struct ir3_instruction **value =
      ralloc_array(ctx->def_ht, struct ir3_instruction *, n);
   _mesa_hash_table_insert(ctx->def_ht, dst, value);
   return value;
}

struct ir3_instruction **
ir3_get_def(struct ir3_context *ctx, nir_def *def, unsigned n)
{
   struct ir3_instruction **value = ir3_get_dst_ssa(ctx, def, n);

   compile_assert(ctx, !ctx->last_dst);
   ctx->last_dst = value;
   ctx->last_dst_n = n;

   return value;
}

struct ir3_instruction *const *
ir3_get_src_maybe_shared(struct ir3_context *ctx, nir_src *src)
{
   struct hash_entry *entry;
   entry = _mesa_hash_table_search(ctx->def_ht, src->ssa);
   compile_assert(ctx, entry);
   return entry->data;
}

static struct ir3_instruction *
get_shared(struct ir3_builder *build, struct ir3_instruction *src, bool shared)
{
   if (!!(src->dsts[0]->flags & IR3_REG_SHARED) != shared) {
      if (src->opc == OPC_META_COLLECT) {
         /* We can't mov the result of a collect so mov its sources and create a
          * new collect.
          */
         struct ir3_instruction *new_srcs[src->srcs_count];

         for (unsigned i = 0; i < src->srcs_count; i++) {
            new_srcs[i] = get_shared(build, src->srcs[i]->def->instr, shared);
         }

         return ir3_create_collect(build, new_srcs, src->srcs_count);
      }

      struct ir3_instruction *mov =
         ir3_MOV(build, src,
                 (src->dsts[0]->flags & IR3_REG_HALF) ? TYPE_U16 : TYPE_U32);
      mov->dsts[0]->flags &= ~IR3_REG_SHARED;
      mov->dsts[0]->flags |= COND(shared, IR3_REG_SHARED);
      return mov;
   }

   return src;
}

struct ir3_instruction *const *
ir3_get_src_shared(struct ir3_context *ctx, nir_src *src, bool shared)
{
   unsigned num_components = nir_src_num_components(*src);
   struct ir3_instruction *const *value = ir3_get_src_maybe_shared(ctx, src);
   bool mismatch = false;
   for (unsigned i = 0; i < nir_src_num_components(*src); i++) {
      if (!!(value[i]->dsts[0]->flags & IR3_REG_SHARED) != shared) {
         mismatch = true;
         break;
      }
   }

   if (!mismatch)
      return value;

   struct ir3_instruction **new_value =
      ralloc_array(ctx, struct ir3_instruction *, num_components);
   for (unsigned i = 0; i < num_components; i++)
      new_value[i] = get_shared(&ctx->build, value[i], shared);

   return new_value;
}

void
ir3_put_def(struct ir3_context *ctx, nir_def *def)
{
   unsigned bit_size = ir3_bitsize(ctx, def->bit_size);

   if (bit_size <= 16) {
      for (unsigned i = 0; i < ctx->last_dst_n; i++) {
         struct ir3_instruction *dst = ctx->last_dst[i];
         ir3_set_dst_type(dst, true);
         ir3_fixup_src_type(dst);
         if (dst->opc == OPC_META_SPLIT) {
            ir3_set_dst_type(ssa(dst->srcs[0]), true);
            ir3_fixup_src_type(ssa(dst->srcs[0]));
            dst->srcs[0]->flags |= IR3_REG_HALF;
         }
      }
   }

   ctx->last_dst = NULL;
   ctx->last_dst_n = 0;
}

NORETURN void
ir3_context_error(struct ir3_context *ctx, const char *format, ...)
{
   struct hash_table *errors = NULL;
   va_list ap;
   va_start(ap, format);
   if (ctx->cur_instr) {
      errors = _mesa_hash_table_create(NULL, _mesa_hash_pointer,
                                       _mesa_key_pointer_equal);
      char *msg = ralloc_vasprintf(errors, format, ap);
      _mesa_hash_table_insert(errors, ctx->cur_instr, msg);
   } else {
      mesa_loge_v(format, ap);
   }
   va_end(ap);
   nir_log_shader_annotated(ctx->s, errors);
   ralloc_free(errors);
   ctx->error = true;
   UNREACHABLE("");
}

static struct ir3_instruction *
create_addr0(struct ir3_builder *build, struct ir3_instruction *src, int align)
{
   struct ir3_instruction *instr, *immed;

   instr = ir3_COV(build, src, TYPE_U32, TYPE_S16);
   bool shared = (src->dsts[0]->flags & IR3_REG_SHARED);

   switch (align) {
   case 1:
      /* src *= 1: */
      break;
   case 2:
      /* src *= 2	=> src <<= 1: */
      immed = create_immed_typed_shared(build, 1, TYPE_S16, shared);
      instr = ir3_SHL_B(build, instr, 0, immed, 0);
      break;
   case 3:
      /* src *= 3: */
      immed = create_immed_typed_shared(build, 3, TYPE_S16, shared);
      instr = ir3_MULL_U(build, instr, 0, immed, 0);
      break;
   case 4:
      /* src *= 4 => src <<= 2: */
      immed = create_immed_typed_shared(build, 2, TYPE_S16, shared);
      instr = ir3_SHL_B(build, instr, 0, immed, 0);
      break;
   case 8:
      /* src *= 8 => src <<= 3: */
      immed = create_immed_typed_shared(build, 3, TYPE_S16, shared);
      instr = ir3_SHL_B(build, instr, 0, immed, 0);
      break;
   default:
      UNREACHABLE("bad align");
      return NULL;
   }

   instr->dsts[0]->flags |= IR3_REG_HALF;

   instr = ir3_MOV(build, instr, TYPE_S16);
   instr->dsts[0]->num = regid(REG_A0, 0);
   instr->dsts[0]->flags &= ~IR3_REG_SHARED;

   return instr;
}

/* caches addr values to avoid generating multiple cov/shl/mova
 * sequences for each use of a given NIR level src as address
 */
struct ir3_instruction *
ir3_get_addr0(struct ir3_context *ctx, struct ir3_instruction *src, int align)
{
   struct ir3_instruction *addr;
   unsigned idx = align - 1;

   compile_assert(ctx, idx < ARRAY_SIZE(ctx->addr0_ht));

   if (!ctx->addr0_ht[idx]) {
      ctx->addr0_ht[idx] = _mesa_hash_table_create(ctx, _mesa_hash_pointer,
                                                   _mesa_key_pointer_equal);
   } else {
      struct hash_entry *entry;
      entry = _mesa_hash_table_search(ctx->addr0_ht[idx], src);
      if (entry)
         return entry->data;
   }

   addr = create_addr0(&ctx->build, src, align);
   _mesa_hash_table_insert(ctx->addr0_ht[idx], src, addr);

   return addr;
}

struct ir3_instruction *
ir3_get_predicate(struct ir3_context *ctx, struct ir3_instruction *src)
{
   src = ir3_get_cond_for_nonzero_compare(src);

   struct hash_entry *src_entry =
      _mesa_hash_table_search(ctx->predicate_conversions, src);
   if (src_entry)
      return src_entry->data;

   struct ir3_builder b = ir3_builder_at(ir3_after_instr_and_phis(src));
   struct ir3_instruction *cond;

   /* NOTE: we use cpms.s.ne x, 0 to move x into a predicate register */
   struct ir3_instruction *zero =
      create_immed_typed_shared(&b, 0, is_half(src) ? TYPE_U16 : TYPE_U32,
                                src->dsts[0]->flags & IR3_REG_SHARED);
   cond = ir3_CMPS_S(&b, src, 0, zero, 0);
   cond->cat2.condition = IR3_COND_NE;

   /* condition always goes in predicate register: */
   cond->dsts[0]->flags |= IR3_REG_PREDICATE;

   /* The builders will mark the dst as shared when both srcs are shared.
    * Predicates can't be shared but do support the scalar ALU when marked as
    * uniform.
    */
   if (cond->dsts[0]->flags & IR3_REG_SHARED) {
      cond->dsts[0]->flags &= ~IR3_REG_SHARED;

      if (ctx->compiler->info->props.has_scalar_predicates) {
         cond->dsts[0]->flags |= IR3_REG_UNIFORM;
      }
   }

   _mesa_hash_table_insert(ctx->predicate_conversions, src, cond);

   /* If we are currently emitting instructions after src, update the context
    * builder to point after the predicate conversion. Otherwise, we will insert
    * its uses before its def.
    */
   if (ctx->build.cursor.option == IR3_CURSOR_AFTER_INSTR &&
       ctx->build.cursor.instr == src) {
      ctx->build = b;
   }

   return cond;
}

/*
 * Array helpers
 */

void
ir3_declare_array(struct ir3_context *ctx, nir_intrinsic_instr *decl)
{
   struct ir3_array *arr = rzalloc(ctx, struct ir3_array);
   arr->id = ++ctx->num_arrays;
   /* NOTE: sometimes we get non array regs, for example for arrays of
    * length 1.  See fs-const-array-of-struct-of-array.shader_test.  So
    * treat a non-array as if it was an array of length 1.
    *
    * It would be nice if there was a nir pass to convert arrays of
    * length 1 to ssa.
    */
   arr->length = nir_intrinsic_num_components(decl) *
                 MAX2(1, nir_intrinsic_num_array_elems(decl));

   compile_assert(ctx, arr->length > 0);
   arr->r = &decl->def;
   arr->half = ir3_bitsize(ctx, nir_intrinsic_bit_size(decl)) <= 16;
   list_addtail(&arr->node, &ctx->ir->array_list);
}

struct ir3_array *
ir3_get_array(struct ir3_context *ctx, nir_def *reg)
{
   foreach_array (arr, &ctx->ir->array_list) {
      if (arr->r == reg)
         return arr;
   }
   ir3_context_error(ctx, "bogus reg: r%d\n", reg->index);
   return NULL;
}

/* relative (indirect) if address!=NULL */
struct ir3_instruction *
ir3_create_array_load(struct ir3_context *ctx, struct ir3_array *arr, int n,
                      struct ir3_instruction *address)
{
   struct ir3_block *block = ctx->block;
   struct ir3_instruction *mov;
   struct ir3_register *src;
   unsigned flags = 0;

   mov = ir3_build_instr(&ctx->build, OPC_MOV, 1, 1);
   if (arr->half) {
      mov->cat1.src_type = TYPE_U16;
      mov->cat1.dst_type = TYPE_U16;
      flags |= IR3_REG_HALF;
   } else {
      mov->cat1.src_type = TYPE_U32;
      mov->cat1.dst_type = TYPE_U32;
   }

   mov->barrier_class = IR3_BARRIER_ARRAY_R;
   mov->barrier_conflict = IR3_BARRIER_ARRAY_W;
   __ssa_dst(mov)->flags |= flags;
   src = ir3_src_create(mov, 0,
                        IR3_REG_ARRAY | COND(address, IR3_REG_RELATIV) | flags);
   src->def = (arr->last_write && arr->last_write->instr->block == block)
                 ? arr->last_write
                 : NULL;
   src->size = arr->length;
   src->array.id = arr->id;
   src->array.offset = n;
   src->array.base = INVALID_REG;

   if (address)
      ir3_instr_set_address(mov, address);

   return mov;
}

/* relative (indirect) if address!=NULL */
void
ir3_create_array_store(struct ir3_context *ctx, struct ir3_array *arr, int n,
                       struct ir3_instruction *src,
                       struct ir3_instruction *address)
{
   struct ir3_block *block = ctx->block;
   struct ir3_instruction *mov;
   struct ir3_register *dst;
   unsigned flags = 0;

   mov = ir3_build_instr(&ctx->build, OPC_MOV, 1, 1);
   if (arr->half) {
      mov->cat1.src_type = TYPE_U16;
      mov->cat1.dst_type = TYPE_U16;
      flags |= IR3_REG_HALF;
   } else {
      mov->cat1.src_type = TYPE_U32;
      mov->cat1.dst_type = TYPE_U32;
   }
   mov->barrier_class = IR3_BARRIER_ARRAY_W;
   mov->barrier_conflict = IR3_BARRIER_ARRAY_R | IR3_BARRIER_ARRAY_W;
   dst = ir3_dst_create(
      mov, INVALID_REG,
      IR3_REG_SSA | IR3_REG_ARRAY | flags | COND(address, IR3_REG_RELATIV));
   dst->instr = mov;
   dst->size = arr->length;
   dst->array.id = arr->id;
   dst->array.offset = n;
   dst->array.base = INVALID_REG;
   ir3_src_create(mov, INVALID_REG, IR3_REG_SSA | flags |
                  (src->dsts[0]->flags & IR3_REG_SHARED))->def = src->dsts[0];

   if (arr->last_write && arr->last_write->instr->block == block)
      ir3_reg_set_last_array(mov, dst, arr->last_write);

   if (address)
      ir3_instr_set_address(mov, address);

   arr->last_write = dst;
}

void
ir3_lower_imm_offset(struct ir3_context *ctx, nir_intrinsic_instr *intr,
                     nir_src *offset_src, unsigned imm_offset_bits,
                     struct ir3_instruction **offset, unsigned *imm_offset)
{
   nir_const_value *nir_const_offset = nir_src_as_const_value(*offset_src);
   int base = nir_intrinsic_base(intr);
   unsigned imm_offset_bound = (1 << imm_offset_bits);
   assert(base >= 0 && base < imm_offset_bound);

   if (nir_const_offset) {
      /* If both the offset and the base (immed offset) are constants, lower the
       * offset to a multiple of the bound and the immed offset to the
       * remainder. This ensures that the offset register can often be reused
       * among multiple contiguous accesses.
       */
      uint32_t full_offset = base + nir_const_offset->u32;
      *offset = create_immed(&ctx->build,
                             ROUND_DOWN_TO(full_offset, imm_offset_bound));
      *imm_offset = full_offset % imm_offset_bound;
   } else {
      *offset = ir3_get_src(ctx, offset_src)[0];
      *imm_offset = base;
   }
}
