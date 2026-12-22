/*
 * Copyright © 2019 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "tu_shader.h"

#include <initializer_list>

#include "nir/nir_control_flow.h"
#include "nir/nir_loop_analyze.h"
#include "nir/nir_serialize.h"
#include "nir/nir_xfb_info.h"
#include "spirv/nir_spirv.h"
#include "util/blob.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "vk_nir.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"
#include "vk_util.h"

#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"
#include "tu_descriptor_set.h"
#include "tu_device.h"
#include "tu_lrz.h"
#include "tu_pipeline.h"
#include "tu_rmv.h"
#include "tu_sampler.h"
#include "tu_subsampled_image.h"

static void
init_ir3_nir_options(struct ir3_shader_nir_options *options,
                     const struct tu_shader_key *key)
{
   *options = {
      .robust_modes = static_cast<nir_variable_mode>(
         (key->robust_storage_access2 ? nir_var_mem_ssbo : 0) |
         (key->robust_uniform_access2 ? nir_var_mem_ubo : 0)),
   };
}

static const struct spirv_to_nir_options tu_spirv_options = {
   /* Use 16-bit math for RelaxedPrecision ALU ops */
   .mediump_16bit_alu = true,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,

   /* Accessed via stg/ldg */
   .phys_ssbo_addr_format = nir_address_format_64bit_global,

   /* Accessed via the const register file */
   .push_const_addr_format = nir_address_format_logical,

   /* Accessed via ldl/stl */
   .shared_addr_format = nir_address_format_32bit_offset,

   /* Accessed via stg/ldg (not used with Vulkan?) */
   .global_addr_format = nir_address_format_64bit_global,

   .min_ubo_alignment = 64,
   .min_ssbo_alignment = 4,
};

static nir_shader *
tu_spirv_to_nir_library(struct tu_device *dev,
                        const uint32_t *words,
                        size_t word_count)
{
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);
   spirv_to_nir_options spirv_options = tu_spirv_options;
   spirv_options.create_library = true;

   nir_shader *nir = spirv_to_nir(words, word_count, NULL, MESA_SHADER_COMPUTE, "main", &spirv_options, nir_options);

   NIR_PASS(_, nir, nir_lower_system_values);

   /* We have to lower away local constant initializers right before we
    * inline functions.  That way they get properly initialized at the top
    * of the function and not at the top of its caller.
    */
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_exported(nir);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_deref);

   /* We can't deal with constant data, get rid of it */
   nir_lower_constant_to_temp(nir);

   /* We can go ahead and lower the rest of the constant initializers.  We do
    * this here so that nir_remove_dead_variables and split_per_member_structs
    * below see the corresponding stores.
    */
   NIR_PASS(_, nir, nir_lower_variable_initializers, static_cast<nir_variable_mode>(~0));

   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);

   NIR_PASS(_, nir, nir_lower_mediump_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   /* Do some optimizations to clean up the shader now.  By optimizing the
    * functions in the library, we avoid having to re-do that work every
    * time we inline a copy of a function.  Reducing basic blocks also helps
    * with compile times.
    */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_gcm, true);

   nir_opt_peephole_select_options peephole_select_options = {};
   peephole_select_options.limit = 1;
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);
   NIR_PASS(_, nir, nir_opt_dce);

   return nir;
}

static const uint32_t float32_spv[] = {
#include "float32_spv.h"
};

#include "float64_spv.h"

static void
tu_init_softfloat32(struct tu_device *dev)
{
   if (dev->float32_shader)
      return;

   mtx_lock(&dev->softfloat_mutex);
   if (!dev->float32_shader) {
      dev->float32_shader = tu_spirv_to_nir_library(dev, float32_spv,
                                                    ARRAY_SIZE(float32_spv));
   }
   mtx_unlock(&dev->softfloat_mutex);
}

static void
tu_init_softfloat64(struct tu_device *dev)
{
   if (dev->float64_shader)
      return;

   mtx_lock(&dev->softfloat_mutex);
   if (!dev->float64_shader) {
      dev->float64_shader = tu_spirv_to_nir_library(dev, float64_spv_source,
                                                    ARRAY_SIZE(float64_spv_source));
   }
   mtx_unlock(&dev->softfloat_mutex);
}

void
tu_destroy_softfloat(struct tu_device *dev)
{
   if (dev->float32_shader)
      ralloc_free(dev->float32_shader);
   if (dev->float64_shader)
      ralloc_free(dev->float64_shader);
}

static void
tu_nir_lower_softfloat32(struct tu_device *dev, nir_shader *nir)
{
   tu_init_softfloat32(dev);

   NIR_PASS(_, nir, nir_lower_floats, dev->float32_shader);

   /* Cleanup the result before linking to minimize shader size. */
   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(dev->compiler, &optimize_options, nir);

}

static void
tu_nir_lower_softfloat64(struct tu_device *dev, nir_shader *nir)
{
   tu_init_softfloat64(dev);

   NIR_PASS(_, nir, nir_lower_doubles, dev->float64_shader,
            nir_lower_fp64_full_software);

   /* Cleanup the result before linking to minimize shader size. */
   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(dev->compiler, &optimize_options, nir);
}

static bool
tu_nir_is_nan_guard_zero(nir_def *def, nir_def **out_val)
{
   if (nir_def_instr(def)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *sel = nir_instr_as_alu(nir_def_instr(def));
   if (sel->op != nir_op_bcsel)
      return false;

   /* Match bcsel(fneu(x, x), 0.0, x) emitted for Maxwell NaN->0 texture coords */
   nir_def *cond_def = sel->src[0].src.ssa;
   if (nir_def_instr(cond_def)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *cmp = nir_instr_as_alu(nir_def_instr(cond_def));
   if (cmp->op != nir_op_fneu)
      return false;
   if (cmp->src[0].src.ssa != cmp->src[1].src.ssa)
      return false;
   nir_def *x = cmp->src[0].src.ssa;
   if (sel->src[2].src.ssa != x)
      return false;

   if (!nir_src_is_const(sel->src[1].src))
      return false;
   for (unsigned c = 0; c < def->num_components; c++) {
      uint8_t c_cond = sel->src[0].swizzle[c];
      if (cmp->src[0].swizzle[c_cond] != cmp->src[1].swizzle[c_cond])
         return false;
      if (sel->src[2].swizzle[c] != cmp->src[0].swizzle[c_cond])
         return false;
      if (sel->src[2].swizzle[c] != c)
         return false;
      if (nir_src_comp_as_float(sel->src[1].src, sel->src[1].swizzle[c]) != 0.0)
         return false;
   }
   if (x->num_components != def->num_components)
      return false;

   *out_val = x;
   return true;
}

static bool
tu_nir_elide_tex_nan_guards(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < tex->num_srcs; i++) {
               if (tex->src[i].src_type != nir_tex_src_coord &&
                   tex->src[i].src_type != nir_tex_src_lod &&
                   tex->src[i].src_type != nir_tex_src_bias &&
                   tex->src[i].src_type != nir_tex_src_ddx &&
                   tex->src[i].src_type != nir_tex_src_ddy &&
                   tex->src[i].src_type != nir_tex_src_comparator &&
                   tex->src[i].src_type != nir_tex_src_min_lod)
                  continue;
               nir_def *clean = NULL;
               if (tu_nir_is_nan_guard_zero(tex->src[i].src.ssa, &clean)) {
                  nir_src_rewrite(&tex->src[i].src, clean);
                  impl_progress = true;
               }
            }
         }
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}



/* IR3_X_SUBWARP_REDUCE=1: collapse translator-unrolled 32-lane subwarp shuffle
 * reductions (k=0..31 masked by active subwarp ballot(true)) into a single native
 * nir_intrinsic_reduce(..., cluster_size = 32). Bit-exact for associative/commutative
 * 32-bit integer ops (imin, imax, umin, umax, iadd, iand, ior, ixor).
 */
static nir_def *
tu_strip_mov(nir_def *d, unsigned *comp)
{
   for (int step = 0; step < 8 && d; step++) {
      nir_instr *ins = nir_def_instr(d);
      if (ins->type != nir_instr_type_alu)
         break;
      nir_alu_instr *a = nir_instr_as_alu(ins);
      if (a->op == nir_op_mov) {
         *comp = a->src[0].swizzle[*comp];
         d = a->src[0].src.ssa;
      } else if (nir_op_is_vec(a->op)) {
         d = a->src[*comp].src.ssa;
         *comp = a->src[*comp].swizzle[0];
      } else {
         break;
      }
   }
   return d;
}

static bool
tu_is_subwarp_id_shr5(nir_def *d)
{
   unsigned c = 0;
   d = tu_strip_mov(d, &c);
   if (!d || c != 0 || nir_def_instr(d)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(nir_def_instr(d));
   if (a->op != nir_op_ushr || !nir_src_is_const(a->src[1].src) ||
       nir_src_comp_as_uint(a->src[1].src, a->src[1].swizzle[0]) != 5)
      return false;
   unsigned c0 = a->src[0].swizzle[0];
   nir_def *s0 = tu_strip_mov(a->src[0].src.ssa, &c0);
   if (!s0 || c0 != 0 || nir_def_instr(s0)->type != nir_instr_type_intrinsic)
      return false;
   return nir_instr_as_intrinsic(nir_def_instr(s0))->intrinsic == nir_intrinsic_load_subgroup_invocation;
}

static bool
tu_is_ballot_true_comp(nir_def *d, unsigned comp, unsigned expect_comp)
{
   d = tu_strip_mov(d, &comp);
   if (!d || comp != expect_comp || nir_def_instr(d)->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(d));
   if (intr->intrinsic != nir_intrinsic_ballot)
      return false;
   return nir_src_is_const(intr->src[0]) && nir_src_as_bool(intr->src[0]);
}

static bool
tu_is_active_subwarp_ballot(nir_def *mask)
{
   /* Match bcsel tree selecting ballot(true)[subgroup_invocation >> 5],
    * or directly ballot(true).x on wave32.
    */
   unsigned comp = 0;
   nir_def *cur = tu_strip_mov(mask, &comp);
   if (!cur)
      return false;
   if (tu_is_ballot_true_comp(cur, comp, 0))
      return true;
   /* Expect nested bcsel(ieq(subwarp, k), ballot(true)[k], next) down to ballot(true).x */
   for (int depth = 0; depth < 4; depth++) {
      if (nir_def_instr(cur)->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *sel = nir_instr_as_alu(nir_def_instr(cur));
      if (sel->op != nir_op_bcsel)
         return false;
      unsigned cc = sel->src[0].swizzle[comp];
      nir_def *cond = tu_strip_mov(sel->src[0].src.ssa, &cc);
      if (!cond || nir_def_instr(cond)->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *cmp = nir_instr_as_alu(nir_def_instr(cond));
      if (cmp->op != nir_op_ieq && cmp->op != nir_op_ine)
         return false;
      nir_def *lhs = cmp->src[0].src.ssa, *rhs = cmp->src[1].src.ssa;
      uint32_t kval = 0;
      if (tu_is_subwarp_id_shr5(lhs) && nir_src_is_const(cmp->src[1].src))
         kval = nir_src_comp_as_uint(cmp->src[1].src, cmp->src[1].swizzle[cc]);
      else if (tu_is_subwarp_id_shr5(rhs) && nir_src_is_const(cmp->src[0].src))
         kval = nir_src_comp_as_uint(cmp->src[0].src, cmp->src[0].swizzle[cc]);
      else
         return false;
      if (kval > 3)
         return false;
      unsigned tc = sel->src[1].swizzle[comp], fc = sel->src[2].swizzle[comp];
      nir_def *tdef = sel->src[1].src.ssa, *fdef = sel->src[2].src.ssa;
      if (cmp->op == nir_op_ine) {
         nir_def *tmp = tdef; tdef = fdef; fdef = tmp;
         unsigned tmpc = tc; tc = fc; fc = tmpc;
      }
      if (!tu_is_ballot_true_comp(tdef, tc, kval))
         return false;
      if (tu_is_ballot_true_comp(fdef, fc, 0))
         return true;
      cur = tu_strip_mov(fdef, &fc);
      comp = fc;
      if (!cur)
         return false;
   }
   return false;
}

static bool
tu_match_bit_test(nir_def *cond, nir_def **mask_out, unsigned *bit_out, bool *inverted_out)
{
   unsigned cc = 0;
   cond = tu_strip_mov(cond, &cc);
   if (!cond || cond->bit_size != 1 || nir_def_instr(cond)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *c = nir_instr_as_alu(nir_def_instr(cond));
   bool inv = false;
   if (c->op == nir_op_inot) {
      inv = true;
      cc = c->src[0].swizzle[cc];
      cond = tu_strip_mov(c->src[0].src.ssa, &cc);
      if (!cond || nir_def_instr(cond)->type != nir_instr_type_alu)
         return false;
      c = nir_instr_as_alu(nir_def_instr(cond));
   }

   /* ilt(mask, 0) / ige(mask, 0) -> bit 31 */
   if (c->op == nir_op_ilt || c->op == nir_op_ige) {
      if (nir_src_is_const(c->src[1].src) && nir_src_comp_as_int(c->src[1].src, c->src[1].swizzle[cc]) == 0) {
         unsigned mc = c->src[0].swizzle[cc];
         nir_def *m = tu_strip_mov(c->src[0].src.ssa, &mc);
         if (m && mc == 0 && m->bit_size == 32) {
            *mask_out = m; *bit_out = 31; *inverted_out = (c->op == nir_op_ige) ^ inv;
            return true;
         }
      }
      return false;
   }
   /* uge(mask, 0x80000000) / ult(mask, 0x80000000) / ult(0x7fffffff, mask) -> bit 31 */
   if (c->op == nir_op_uge || c->op == nir_op_ult) {
      if (nir_src_is_const(c->src[1].src) && nir_src_comp_as_uint(c->src[1].src, c->src[1].swizzle[cc]) == 0x80000000u) {
         unsigned mc = c->src[0].swizzle[cc];
         nir_def *m = tu_strip_mov(c->src[0].src.ssa, &mc);
         if (m && mc == 0 && m->bit_size == 32) {
            *mask_out = m; *bit_out = 31; *inverted_out = (c->op == nir_op_ult) ^ inv;
            return true;
         }
      }
      if (nir_src_is_const(c->src[0].src) && nir_src_comp_as_uint(c->src[0].src, c->src[0].swizzle[cc]) == 0x7fffffffu) {
         unsigned mc = c->src[1].swizzle[cc];
         nir_def *m = tu_strip_mov(c->src[1].src.ssa, &mc);
         if (m && mc == 0 && m->bit_size == 32) {
            *mask_out = m; *bit_out = 31; *inverted_out = (c->op == nir_op_uge) ^ inv;
            return true;
         }
      }
      return false;
   }

   if (c->op != nir_op_ine && c->op != nir_op_ieq)
      return false;
   inv ^= (c->op == nir_op_ieq);
   nir_def *expr = NULL;
   unsigned ec = 0;
   if (nir_src_is_const(c->src[1].src) && nir_src_comp_as_uint(c->src[1].src, c->src[1].swizzle[cc]) == 0) {
      ec = c->src[0].swizzle[cc]; expr = c->src[0].src.ssa;
   } else if (nir_src_is_const(c->src[0].src) && nir_src_comp_as_uint(c->src[0].src, c->src[0].swizzle[cc]) == 0) {
      ec = c->src[1].swizzle[cc]; expr = c->src[1].src.ssa;
   } else {
      return false;
   }
   expr = tu_strip_mov(expr, &ec);
   if (!expr || expr->bit_size != 32 || nir_def_instr(expr)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *e = nir_instr_as_alu(nir_def_instr(expr));

   if (e->op == nir_op_iand) {
      nir_def *lhs = NULL; unsigned lc = 0; uint32_t imm = 0;
      if (nir_src_is_const(e->src[1].src)) {
         lc = e->src[0].swizzle[ec]; lhs = e->src[0].src.ssa;
         imm = nir_src_comp_as_uint(e->src[1].src, e->src[1].swizzle[ec]);
      } else if (nir_src_is_const(e->src[0].src)) {
         lc = e->src[1].swizzle[ec]; lhs = e->src[1].src.ssa;
         imm = nir_src_comp_as_uint(e->src[0].src, e->src[0].swizzle[ec]);
      } else {
         return false;
      }
      if (imm == 0 || (imm & (imm - 1u)) != 0)
         return false;
      unsigned b = (unsigned)__builtin_ctz(imm);
      lhs = tu_strip_mov(lhs, &lc);
      if (!lhs) return false;
      if (b == 0 && nir_def_instr(lhs)->type == nir_instr_type_alu) {
         nir_alu_instr *sh = nir_instr_as_alu(nir_def_instr(lhs));
         if ((sh->op == nir_op_ushr || sh->op == nir_op_ishr) && nir_src_is_const(sh->src[1].src)) {
            uint32_t k = nir_src_comp_as_uint(sh->src[1].src, sh->src[1].swizzle[lc]);
            if (k < 32) {
               unsigned mc = sh->src[0].swizzle[lc];
               nir_def *m = tu_strip_mov(sh->src[0].src.ssa, &mc);
               if (m && mc == 0 && m->bit_size == 32) {
                  *mask_out = m; *bit_out = k; *inverted_out = inv;
                  return true;
               }
            }
         }
      }
      if (lc == 0 && lhs->bit_size == 32) {
         *mask_out = lhs; *bit_out = b; *inverted_out = inv;
         return true;
      }
      return false;
   }
   if (e->op == nir_op_ubitfield_extract) {
      if (!nir_src_is_const(e->src[1].src) || !nir_src_is_const(e->src[2].src))
         return false;
      uint32_t off = nir_src_comp_as_uint(e->src[1].src, e->src[1].swizzle[ec]);
      uint32_t bits = nir_src_comp_as_uint(e->src[2].src, e->src[2].swizzle[ec]);
      if (bits != 1 || off >= 32)
         return false;
      unsigned mc = e->src[0].swizzle[ec];
      nir_def *m = tu_strip_mov(e->src[0].src.ssa, &mc);
      if (m && mc == 0 && m->bit_size == 32) {
         *mask_out = m; *bit_out = off; *inverted_out = inv;
         return true;
      }
      return false;
   }
   if (e->op == nir_op_ushr || e->op == nir_op_ishr) {
      if (nir_src_is_const(e->src[1].src) &&
          nir_src_comp_as_uint(e->src[1].src, e->src[1].swizzle[ec]) == 31) {
         unsigned mc = e->src[0].swizzle[ec];
         nir_def *m = tu_strip_mov(e->src[0].src.ssa, &mc);
         if (m && mc == 0 && m->bit_size == 32) {
            *mask_out = m; *bit_out = 31; *inverted_out = inv;
            return true;
         }
      }
   }
   return false;
}

static bool
tu_match_subwarp_base(nir_def *d)
{
   unsigned c = 0;
   d = tu_strip_mov(d, &c);
   if (!d || c != 0 || nir_def_instr(d)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(nir_def_instr(d));
   if (a->op != nir_op_iand)
      return false;
   nir_def *s = NULL; unsigned sc = 0; uint32_t m = 0;
   if (nir_src_is_const(a->src[1].src)) {
      sc = a->src[0].swizzle[0]; s = a->src[0].src.ssa;
      m = nir_src_comp_as_uint(a->src[1].src, a->src[1].swizzle[0]);
   } else if (nir_src_is_const(a->src[0].src)) {
      sc = a->src[1].swizzle[0]; s = a->src[1].src.ssa;
      m = nir_src_comp_as_uint(a->src[0].src, a->src[0].swizzle[0]);
   }
   if (m != 0xffffffe0u)
      return false;
   s = tu_strip_mov(s, &sc);
   if (!s || sc != 0 || nir_def_instr(s)->type != nir_instr_type_intrinsic)
      return false;
   return nir_instr_as_intrinsic(nir_def_instr(s))->intrinsic == nir_intrinsic_load_subgroup_invocation;
}

static bool
tu_match_subwarp_shuffle(nir_def *d, nir_def **val_out, unsigned expect_k)
{
   unsigned c = 0;
   d = tu_strip_mov(d, &c);
   if (!d || c != 0 || d->bit_size != 32 || nir_def_instr(d)->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(d));
   if (intr->intrinsic != nir_intrinsic_shuffle)
      return false;
   nir_def *idx = intr->src[1].ssa;
   unsigned ic = 0;
   idx = tu_strip_mov(idx, &ic);
   if (!idx || ic != 0)
      return false;
   if (expect_k == 0) {
      if (!tu_match_subwarp_base(idx))
         return false;
   } else {
      if (nir_def_instr(idx)->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *a = nir_instr_as_alu(nir_def_instr(idx));
      if (a->op != nir_op_ior && a->op != nir_op_iadd)
         return false;
      nir_def *base = NULL; uint32_t k = 0;
      if (nir_src_is_const(a->src[1].src)) {
         base = a->src[0].src.ssa;
         k = nir_src_comp_as_uint(a->src[1].src, a->src[1].swizzle[0]);
      } else if (nir_src_is_const(a->src[0].src)) {
         base = a->src[1].src.ssa;
         k = nir_src_comp_as_uint(a->src[0].src, a->src[0].swizzle[0]);
      } else {
         return false;
      }
      if (k != expect_k || !tu_match_subwarp_base(base))
         return false;
   }
   unsigned vc = 0;
   nir_def *v = tu_strip_mov(intr->src[0].ssa, &vc);
   if (!v || vc != 0 || v->bit_size != 32)
      return false;
   *val_out = v;
   return true;
}

static bool
tu_reduce_op_identity(nir_op op, uint32_t *ident_out)
{
   switch (op) {
   case nir_op_imin: *ident_out = 0x7fffffffu; return true;
   case nir_op_imax: *ident_out = 0x80000000u; return true;
   case nir_op_umin: *ident_out = 0xffffffffu; return true;
   case nir_op_umax: *ident_out = 0x00000000u; return true;
   case nir_op_iadd: *ident_out = 0x00000000u; return true;
   case nir_op_iand: *ident_out = 0xffffffffu; return true;
   case nir_op_ior:  *ident_out = 0x00000000u; return true;
   case nir_op_ixor: *ident_out = 0x00000000u; return true;
   default: return false;
   }
}

static bool
tu_nir_opt_subwarp_reduce(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *sel = nir_instr_as_alu(instr);
            if (sel->op != nir_op_bcsel || sel->def.num_components != 1 || sel->def.bit_size != 32)
               continue;
            nir_def *mask = NULL;
            unsigned bit = 0;
            bool inv = false;
            if (!tu_match_bit_test(sel->src[0].src.ssa, &mask, &bit, &inv) || bit != 31)
               continue;
            if (!tu_is_active_subwarp_ballot(mask))
               continue;

            nir_def *tarm = inv ? sel->src[2].src.ssa : sel->src[1].src.ssa;
            nir_def *farm = inv ? sel->src[1].src.ssa : sel->src[2].src.ssa;
            unsigned tc = 0, fc = 0;
            tarm = tu_strip_mov(tarm, &tc);
            farm = tu_strip_mov(farm, &fc);
            if (!tarm || !farm || tc != 0 || fc != 0 || nir_def_instr(tarm)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *op31 = nir_instr_as_alu(nir_def_instr(tarm));
            uint32_t ident = 0;
            if (!tu_reduce_op_identity(op31->op, &ident))
               continue;
            nir_op red_op = op31->op;

            nir_def *val = NULL;
            nir_def *prev = NULL;
            unsigned s0c = op31->src[0].swizzle[0], s1c = op31->src[1].swizzle[0];
            nir_def *o0 = tu_strip_mov(op31->src[0].src.ssa, &s0c);
            nir_def *o1 = tu_strip_mov(op31->src[1].src.ssa, &s1c);
            if (o0 == farm && s0c == 0 && s1c == 0 && tu_match_subwarp_shuffle(o1, &val, 31))
               prev = farm;
            else if (o1 == farm && s1c == 0 && s0c == 0 && tu_match_subwarp_shuffle(o0, &val, 31))
               prev = farm;
            else
               continue;

            /* Walk backwards k = 30 down to 1 */
            nir_block *outer_blk = nir_def_instr(prev)->block;
            if (!nir_block_dominates(outer_blk, block))
               continue;
            if (!nir_block_dominates(nir_def_instr(mask)->block, outer_blk) ||
                !nir_block_dominates(nir_def_instr(val)->block, outer_blk))
               continue;

            bool ok = true;
            nir_def *cur = prev;
            for (int k = 30; k >= 1; k--) {
               if (!cur || nir_def_instr(cur)->block != outer_blk ||
                   nir_def_instr(cur)->type != nir_instr_type_alu) {
                  ok = false; break;
               }
               nir_alu_instr *sk = nir_instr_as_alu(nir_def_instr(cur));
               if (sk->op != nir_op_bcsel) { ok = false; break; }
               nir_def *mk = NULL; unsigned bk = 0; bool ik = false;
               if (!tu_match_bit_test(sk->src[0].src.ssa, &mk, &bk, &ik) || mk != mask || bk != (unsigned)k) {
                  ok = false; break;
               }
               nir_def *tk = ik ? sk->src[2].src.ssa : sk->src[1].src.ssa;
               nir_def *fk = ik ? sk->src[1].src.ssa : sk->src[2].src.ssa;
               unsigned tkc = 0, fkc = 0;
               tk = tu_strip_mov(tk, &tkc);
               fk = tu_strip_mov(fk, &fkc);
               if (!tk || !fk || tkc != 0 || fkc != 0 || nir_def_instr(tk)->type != nir_instr_type_alu) {
                  ok = false; break;
               }
               nir_alu_instr *opk = nir_instr_as_alu(nir_def_instr(tk));
               if (opk->op != red_op) { ok = false; break; }
               unsigned a0c = opk->src[0].swizzle[0], a1c = opk->src[1].swizzle[0];
               nir_def *a0 = tu_strip_mov(opk->src[0].src.ssa, &a0c);
               nir_def *a1 = tu_strip_mov(opk->src[1].src.ssa, &a1c);
               nir_def *vk = NULL;
               if (a0 == fk && a0c == 0 && a1c == 0 && tu_match_subwarp_shuffle(a1, &vk, (unsigned)k) && vk == val)
                  cur = fk;
               else if (a1 == fk && a1c == 0 && a0c == 0 && tu_match_subwarp_shuffle(a0, &vk, (unsigned)k) && vk == val)
                  cur = fk;
               else {
                  ok = false; break;
               }
            }
            if (!ok)
               continue;

            /* Verify k = 0: bcsel(bit0, shuffle(val, base), IDENT) */
            if (!cur || nir_def_instr(cur)->block != outer_blk ||
                nir_def_instr(cur)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *s0 = nir_instr_as_alu(nir_def_instr(cur));
            if (s0->op != nir_op_bcsel)
               continue;
            nir_def *m0 = NULL; unsigned b0 = 0; bool i0 = false;
            if (!tu_match_bit_test(s0->src[0].src.ssa, &m0, &b0, &i0) || m0 != mask || b0 != 0)
               continue;
            nir_def *t0 = i0 ? s0->src[2].src.ssa : s0->src[1].src.ssa;
            nir_def *f0 = i0 ? s0->src[1].src.ssa : s0->src[2].src.ssa;
            nir_def *v0 = NULL;
            if (!nir_src_is_const(i0 ? s0->src[1].src : s0->src[2].src))
               continue;
            uint32_t c0val = nir_src_comp_as_uint(i0 ? s0->src[1].src : s0->src[2].src,
                                                  i0 ? s0->src[1].swizzle[0] : s0->src[2].swizzle[0]);
            if (c0val != ident)
               continue;
            if (!tu_match_subwarp_shuffle(t0, &v0, 0) || v0 != val) {
               /* Also accept OP(IDENT, shuffle(val, base)) */
               unsigned t0c = 0;
               nir_def *t0s = tu_strip_mov(t0, &t0c);
               if (!t0s || t0c != 0 || nir_def_instr(t0s)->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *op0 = nir_instr_as_alu(nir_def_instr(t0s));
               if (op0->op != red_op)
                  continue;
               bool m_op0 = false;
               if (nir_src_is_const(op0->src[0].src) &&
                   nir_src_comp_as_uint(op0->src[0].src, op0->src[0].swizzle[0]) == ident &&
                   tu_match_subwarp_shuffle(op0->src[1].src.ssa, &v0, 0) && v0 == val)
                  m_op0 = true;
               else if (nir_src_is_const(op0->src[1].src) &&
                        nir_src_comp_as_uint(op0->src[1].src, op0->src[1].swizzle[0]) == ident &&
                        tu_match_subwarp_shuffle(op0->src[0].src.ssa, &v0, 0) && v0 == val)
                  m_op0 = true;
               if (!m_op0)
                  continue;
            }

            /* Matched full 32-lane subwarp reduction! Emit native nir_reduce in outer_blk. */
            b.cursor = nir_before_instr(&s0->instr);
            nir_def *reduced = nir_reduce(&b, val, .reduction_op = red_op, .cluster_size = 32);
            nir_def_rewrite_uses(&sel->def, reduced);
            impl_progress = true;
         }
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}

/* IR3_X_3D_LOD0=1: lower implicit-LOD 3D texture samples to explicit lod=0 in fragment shaders */

/* IR3_X_SUBWARP_SHFL=1: collapse translator if/else 32-lane subwarp reduction
 * into native nir_intrinsic_reduce(val, .reduction_op = op, .cluster_size = 32).
 */
static bool
tu_if_reduce_op_ok(nir_op op)
{
   switch (op) {
   case nir_op_fadd:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_iadd:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
      return true;
   default:
      return false;
   }
}

static bool
tu_match_bfly_shuffle(nir_def *d, nir_def *expect_val, uint32_t expect_mask)
{
   unsigned c = 0;
   d = tu_strip_mov(d, &c);
   if (!d || c != 0)
      return false;
   if (nir_def_instr(d)->type == nir_instr_type_alu) {
      nir_alu_instr *sel = nir_instr_as_alu(nir_def_instr(d));
      if (sel->op == nir_op_bcsel) {
         unsigned sc1 = sel->src[1].swizzle[0], sc2 = sel->src[2].swizzle[0];
         nir_def *s1 = tu_strip_mov(sel->src[1].src.ssa, &sc1);
         nir_def *s2 = tu_strip_mov(sel->src[2].src.ssa, &sc2);
         if (s2 == expect_val && sc2 == 0) {
            d = s1;
         } else {
            return false;
         }
      }
   }
   if (!d || nir_def_instr(d)->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(nir_def_instr(d));
   if (intr->intrinsic != nir_intrinsic_shuffle)
      return false;
   unsigned vc = 0;
   nir_def *v = tu_strip_mov(intr->src[0].ssa, &vc);
   if (v != expect_val || vc != 0)
      return false;
   nir_def *idx = intr->src[1].ssa;
   if (nir_def_instr(idx)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *ia = nir_instr_as_alu(nir_def_instr(idx));
   if (ia->op != nir_op_ior && ia->op != nir_op_iadd)
      return false;
   nir_def *xdef = NULL;
   for (int i = 0; i < 2; i++) {
      nir_def *cand = ia->src[i].src.ssa;
      bool is_base = tu_match_subwarp_base(cand);
      if (!is_base && nir_def_instr(cand)->type == nir_instr_type_alu) {
         nir_alu_instr *ba = nir_instr_as_alu(nir_def_instr(cand));
         if (ba->op == nir_op_iand) {
            for (int j = 0; j < 2; j++) {
               if (nir_src_is_const(ba->src[j].src)) {
                  uint32_t bm = nir_src_comp_as_uint(ba->src[j].src, ba->src[j].swizzle[0]);
                  if (bm == 0x60u || bm == 0x20u || bm == 0xffffffe0u) {
                     unsigned sc = ba->src[1 - j].swizzle[0];
                     nir_def *sv = tu_strip_mov(ba->src[1 - j].src.ssa, &sc);
                     if (sv && sc == 0 && nir_def_instr(sv)->type == nir_instr_type_intrinsic &&
                         nir_instr_as_intrinsic(nir_def_instr(sv))->intrinsic == nir_intrinsic_load_subgroup_invocation) {
                        is_base = true;
                        break;
                     }
                  }
               }
            }
         }
      }
      if (is_base) {
         xdef = ia->src[1 - i].src.ssa;
         break;
      }
   }
   if (!xdef || nir_def_instr(xdef)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *xa = nir_instr_as_alu(nir_def_instr(xdef));
   if (xa->op != nir_op_ixor)
      return false;
   for (int i = 0; i < 2; i++) {
      if (nir_src_is_const(xa->src[i].src) &&
          nir_src_comp_as_uint(xa->src[i].src, xa->src[i].swizzle[0]) == expect_mask) {
         nir_def *lo = xa->src[1 - i].src.ssa;
         if (nir_def_instr(lo)->type == nir_instr_type_alu) {
            nir_alu_instr *la = nir_instr_as_alu(nir_def_instr(lo));
            if (la->op == nir_op_iand) {
               for (int j = 0; j < 2; j++) {
                  if (nir_src_is_const(la->src[j].src) &&
                      nir_src_comp_as_uint(la->src[j].src, la->src[j].swizzle[0]) == 31u)
                     return true;
               }
            }
         }
      }
   }
   return false;
}

static bool
tu_block_is_pure_ptrjump(nir_block *blk, nir_op expect_op, nir_def *expect_val,
                         unsigned cluster_size)
{
   bool saw_shfl = false;
   bool saw_op = false;
   bool saw_val = false;
   uint32_t expect_cmask = (cluster_size == 4) ? 0xfu :
                           (cluster_size == 8) ? 0xffu :
                           (cluster_size == 16) ? 0xffffu : 0u;
   bool saw_cmask = (expect_cmask == 0u);
   nir_foreach_instr(instr, blk) {
      if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *a = nir_instr_as_alu(instr);
         if (a->op == expect_op)
            saw_op = true;
         for (unsigned i = 0; i < nir_op_infos[a->op].num_inputs; i++) {
            if (a->src[i].src.ssa == expect_val)
               saw_val = true;
            if (!saw_cmask && a->op == nir_op_ishl && i == 0 &&
                nir_src_is_const(a->src[0].src) && nir_src_bit_size(a->src[0].src) == 32 &&
                nir_src_comp_as_uint(a->src[0].src, a->src[0].swizzle[0]) == expect_cmask)
               saw_cmask = true;
         }
         continue;
      }
      if (instr->type == nir_instr_type_load_const)
         continue;
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
         if (ii->intrinsic == nir_intrinsic_shuffle) {
            saw_shfl = true;
            if (ii->src[0].ssa == expect_val)
               saw_val = true;
            continue;
         }
         if (ii->intrinsic == nir_intrinsic_load_subgroup_invocation ||
             ii->intrinsic == nir_intrinsic_ballot ||
             ii->intrinsic == nir_intrinsic_load_subgroup_lt_mask ||
             ii->intrinsic == nir_intrinsic_load_subgroup_le_mask ||
             ii->intrinsic == nir_intrinsic_load_subgroup_gt_mask ||
             ii->intrinsic == nir_intrinsic_load_subgroup_ge_mask ||
             ii->intrinsic == nir_intrinsic_load_subgroup_eq_mask ||
             ii->intrinsic == nir_intrinsic_load_subgroup_size ||
             ii->intrinsic == nir_intrinsic_load_local_invocation_id ||
             ii->intrinsic == nir_intrinsic_load_local_invocation_index)
            continue;
         return false;
      }
      return false;
   }
   return saw_shfl && saw_op && saw_val && saw_cmask;
}

static bool
tu_nir_opt_subwarp_if_reduce(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE)
      return false;
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block_safe(block, impl) {
         nir_cf_node *next_cf = nir_cf_node_next(&block->cf_node);
         if (!next_cf || next_cf->type != nir_cf_node_if)
            continue;
         nir_if *nif = nir_cf_node_as_if(next_cf);
         if (exec_list_length(&nif->then_list) != 1 ||
             exec_list_length(&nif->else_list) != 1)
            continue;
         nir_cf_node *tcf = exec_node_data(nir_cf_node, exec_list_get_head(&nif->then_list), node);
         nir_cf_node *ecf = exec_node_data(nir_cf_node, exec_list_get_head(&nif->else_list), node);
         if (tcf->type != nir_cf_node_block || ecf->type != nir_cf_node_block)
            continue;
         nir_block *tblk = nir_cf_node_as_block(tcf);
         nir_block *eblk = nir_cf_node_as_block(ecf);

         nir_def *cond = nif->condition.ssa;
         if (nir_def_instr(cond)->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *ca = nir_instr_as_alu(nir_def_instr(cond));
         bool swapped = false;
         if (ca->op == nir_op_ieq)
            swapped = false;
         else if (ca->op == nir_op_ine)
            swapped = true;
         else
            continue;
         nir_def *bmask = NULL;
         for (int i = 0; i < 2; i++) {
            if (nir_src_is_const(ca->src[i].src) &&
                nir_src_comp_as_uint(ca->src[i].src, ca->src[i].swizzle[0]) == 0xffffffffu) {
               bmask = ca->src[1 - i].src.ssa;
               break;
            }
         }
         if (!bmask || !tu_is_active_subwarp_ballot(bmask))
            continue;
         if (nir_def_instr(bmask)->block->cf_node.parent != block->cf_node.parent)
            continue;

         nir_block *bfly_blk = swapped ? eblk : tblk;
         nir_block *ptr_blk  = swapped ? tblk : eblk;

         nir_cf_node *after_cf = nir_cf_node_next(&nif->cf_node);
         if (!after_cf || after_cf->type != nir_cf_node_block)
            continue;
         nir_block *join_blk = nir_cf_node_as_block(after_cf);

         nir_foreach_phi_safe(phi, join_blk) {
            if (phi->def.bit_size != 32 || phi->def.num_components != 1)
               continue;
            nir_def *bfly_res = NULL, *ptr_res = NULL;
            nir_foreach_phi_src(psrc, phi) {
               if (psrc->pred == bfly_blk) bfly_res = psrc->src.ssa;
               else if (psrc->pred == ptr_blk) ptr_res = psrc->src.ssa;
            }
            if (!bfly_res || !ptr_res)
               continue;

            static const uint32_t all_masks[5] = { 16u, 8u, 4u, 2u, 1u };
            unsigned matched_csz = 0;
            nir_def *cur = NULL;
            nir_op red_op = nir_num_opcodes;
            for (int start_st = 0; start_st <= 3; start_st++) {
               /* start_st: 0 -> 5 stages (csz=32), 1 -> 4 (16), 2 -> 3 (8), 3 -> 2 (4) */
               nir_def *c = bfly_res;
               nir_op rop = nir_num_opcodes;
               bool ok = true;
               for (int st = start_st; st < 5; st++) {
                  unsigned cc = 0;
                  c = tu_strip_mov(c, &cc);
                  if (!c || cc != 0 || nir_def_instr(c)->block != bfly_blk ||
                      nir_def_instr(c)->type != nir_instr_type_alu) {
                     ok = false; break;
                  }
                  nir_alu_instr *op_i = nir_instr_as_alu(nir_def_instr(c));
                  if (st == start_st) {
                     if (!tu_if_reduce_op_ok(op_i->op)) { ok = false; break; }
                     rop = op_i->op;
                  } else if (op_i->op != rop) {
                     ok = false; break;
                  }
                  unsigned c0 = op_i->src[0].swizzle[0], c1 = op_i->src[1].swizzle[0];
                  nir_def *s0 = tu_strip_mov(op_i->src[0].src.ssa, &c0);
                  nir_def *s1 = tu_strip_mov(op_i->src[1].src.ssa, &c1);
                  if (c0 != 0 || c1 != 0) { ok = false; break; }
                  if (tu_match_bfly_shuffle(s1, s0, all_masks[st]))
                     c = s0;
                  else if (tu_match_bfly_shuffle(s0, s1, all_masks[st]))
                     c = s1;
                  else {
                     ok = false; break;
                  }
               }
               if (ok && c &&
                   nir_def_instr(c)->block != bfly_blk &&
                   nir_def_instr(c)->block != ptr_blk) {
                  matched_csz = 32u >> start_st;
                  cur = c;
                  red_op = rop;
                  break;
               }
            }
            if (!matched_csz || !cur)
               continue;
            if (!tu_block_is_pure_ptrjump(ptr_blk, red_op, cur, matched_csz))
               continue;

            b.cursor = nir_after_block(block);
            nir_def *red = nir_reduce(&b, cur, .reduction_op = red_op, .cluster_size = matched_csz);
            nir_def_replace(&phi->def, red);
            impl_progress = true;
         }
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}



static bool
tu_nir_3d_implicit_to_lod0(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_3D)
               continue;
            if (nir_tex_instr_src_index(tex, nir_tex_src_lod) >= 0 ||
                nir_tex_instr_src_index(tex, nir_tex_src_bias) >= 0 ||
                nir_tex_instr_src_index(tex, nir_tex_src_ddx) >= 0 ||
                nir_tex_instr_src_index(tex, nir_tex_src_ddy) >= 0)
               continue;
            b.cursor = nir_before_instr(instr);
            tex->op = nir_texop_txl;
            nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(&b, 0.0f));
            impl_progress = true;
         }
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}

/* IR3_X_CUBEMAP_FUSE=1: unroll a small constant-trip outer fragment loop wrapping a
 * dynamic-trip texture accumulation loop, hoist loop-invariant ALU, and lockstep-fuse
 * the resulting identical-condition / identical-trip inner loops so all faces issue
 * texture fetches in parallel before a single (sy) stall and share UBO loads.
 */
static bool
tu_licm_pure_alu_filter(nir_instr *instr, nir_loop *loop, bool is_before_break)
{
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov || alu->def.bit_size > 32)
         return false;
      return true;
   }
   return false;
}

static bool
tu_loop_is_pure_tex_accum(nir_loop *loop, bool *has_tex_out)
{
   bool has_tex = false;
   foreach_list_typed(nir_cf_node, n, node, &loop->body) {
      if (n->type == nir_cf_node_loop)
         return false;
      if (n->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(n);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex) {
               has_tex = true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
               if (!(nir_intrinsic_infos[intrin->intrinsic].flags & NIR_INTRINSIC_CAN_REORDER))
                  return false;
            }
         }
      } else if (n->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(n);
         for (int s = 0; s < 2; s++) {
            struct exec_list *lst = s ? &nif->else_list : &nif->then_list;
            foreach_list_typed(nir_cf_node, cn, node, lst) {
               if (cn->type != nir_cf_node_block)
                  return false;
               nir_foreach_instr(instr, nir_cf_node_as_block(cn)) {
                  if (instr->type == nir_instr_type_jump)
                     continue;
                  if (instr->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                     if (!(nir_intrinsic_infos[intrin->intrinsic].flags & NIR_INTRINSIC_CAN_REORDER))
                        return false;
                  }
               }
            }
         }
      }
   }
   if (has_tex_out)
      *has_tex_out = has_tex;
   return has_tex;
}

static bool
tu_simple_unroll_nested_outer(nir_function_impl *impl, nir_loop *loop)
{
   nir_loop_terminator *limiting_term = loop->info->limiting_terminator;
   if (!limiting_term || !loop->info->exact_trip_count_known)
      return false;
   if (loop->info->max_trip_count < 1 || loop->info->max_trip_count > 7)
      return false;
   if (loop->info->complex_loop || !list_is_singular(&loop->info->loop_terminator_list))
      return false;
   if (limiting_term->nif->cf_node.parent != &loop->cf_node)
      return false;
   if (!nir_is_trivial_loop_if(limiting_term->nif, limiting_term->break_block))
      return false;

   bool found_inner_tex = false;
   foreach_list_typed(nir_cf_node, cn, node, &loop->body) {
      if (cn->type == nir_cf_node_loop) {
         bool ht = false;
         if (!tu_loop_is_pure_tex_accum(nir_cf_node_as_loop(cn), &ht))
            return false;
         found_inner_tex |= ht;
      } else if (cn->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(cn);
         for (int s = 0; s < 2; s++) {
            struct exec_list *lst = s ? &nif->else_list : &nif->then_list;
            foreach_list_typed(nir_cf_node, icn, node, lst) {
               if (icn->type == nir_cf_node_loop) {
                  bool ht = false;
                  if (!tu_loop_is_pure_tex_accum(nir_cf_node_as_loop(icn), &ht))
                     return false;
                  found_inner_tex |= ht;
               }
            }
         }
      }
   }
   if (!found_inner_tex)
      return false;

   nir_rematerialize_derefs_in_use_blocks_impl(impl);
   nir_convert_loop_to_lcssa(loop);

   foreach_list_typed_safe(nir_cf_node, node, node, &loop->body) {
      if (node->type == nir_cf_node_block)
         nir_lower_phis_to_regs_block(nir_cf_node_as_block(node), false);
   }
   nir_block *block_after_loop = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
   nir_lower_phis_to_regs_block(block_after_loop, false);

   nir_instr *last_instr = nir_block_last_instr(nir_loop_last_block(loop));
   if (last_instr && last_instr->type == nir_instr_type_jump)
      nir_instr_remove(last_instr);

   nir_block *first_break_block = limiting_term->continue_from_then ?
      nir_if_first_else_block(limiting_term->nif) : nir_if_first_then_block(limiting_term->nif);
   nir_block *first_continue_block = limiting_term->continue_from_then ?
      nir_if_first_then_block(limiting_term->nif) : nir_if_first_else_block(limiting_term->nif);

   nir_block *header_blk = nir_loop_first_block(loop);
   nir_cf_list lp_header;
   nir_cf_extract(&lp_header, nir_before_block(header_blk),
                  nir_before_cf_node(&limiting_term->nif->cf_node));

   nir_cf_list continue_from_lst;
   nir_cf_extract(&continue_from_lst, nir_before_block(first_continue_block),
                  nir_after_block(limiting_term->continue_from_block));
   nir_cf_reinsert(&continue_from_lst, nir_after_cf_node(&limiting_term->nif->cf_node));

   nir_cf_list loop_body;
   nir_cf_extract(&loop_body, nir_after_cf_node(&limiting_term->nif->cf_node),
                  nir_after_block(nir_loop_last_block(loop)));

   struct hash_table *remap_table = _mesa_pointer_hash_table_create(NULL);
   nir_cf_list_clone_and_reinsert(&lp_header, loop->cf_node.parent,
                                  nir_before_cf_node(&loop->cf_node), remap_table);
   for (unsigned i = 0; i < loop->info->max_trip_count; i++) {
      nir_cf_list_clone_and_reinsert(&loop_body, loop->cf_node.parent,
                                     nir_before_cf_node(&loop->cf_node), remap_table);
      nir_cf_list_clone_and_reinsert(&lp_header, loop->cf_node.parent,
                                     nir_before_cf_node(&loop->cf_node), remap_table);
   }

   nir_instr *break_instr = nir_block_last_instr(limiting_term->break_block);
   nir_instr_remove(break_instr);
   nir_cf_list break_list;
   nir_cf_extract(&break_list, nir_before_block(first_break_block),
                  nir_after_block(limiting_term->break_block));
   nir_cf_list_clone_and_reinsert(&break_list, loop->cf_node.parent,
                                  nir_before_cf_node(&loop->cf_node), remap_table);

   nir_cf_node_remove(&loop->cf_node);
   nir_cf_delete(&lp_header);
   nir_cf_delete(&loop_body);
   nir_cf_delete(&break_list);
   _mesa_hash_table_destroy(remap_table, NULL);

   nir_progress(true, impl, nir_metadata_none);
   return true;
}

struct tu_if_loop_info {
   nir_if *nif;
   nir_block *pre_blk;
   nir_loop *loop;
   nir_block *hdr_blk;
   nir_if *term_if;
   nir_block *break_blk;
   nir_block *post_blk;
   nir_block *else_blk;
   nir_block *merge_blk;
   nir_phi_instr *ind_phi;
   nir_def *ind_step;
   nir_def *limit_def;
   bool break_on_then;
};

static bool
tu_match_if_tex_loop(nir_if *nif, struct tu_if_loop_info *out)
{
   memset(out, 0, sizeof(*out));
   if (!exec_list_is_singular(&nif->else_list))
      return false;
   nir_cf_node *en = exec_node_data(nir_cf_node, exec_list_get_head(&nif->else_list), node);
   if (en->type != nir_cf_node_block || !exec_list_is_empty(&nir_cf_node_as_block(en)->instr_list))
      return false;
   out->else_blk = nir_cf_node_as_block(en);

   int idx = 0;
   nir_cf_node *tn[3] = {NULL, NULL, NULL};
   foreach_list_typed(nir_cf_node, n, node, &nif->then_list) {
      if (idx >= 3) return false;
      tn[idx++] = n;
   }
   if (idx != 3 || tn[0]->type != nir_cf_node_block ||
       tn[1]->type != nir_cf_node_loop || tn[2]->type != nir_cf_node_block)
      return false;
   out->nif = nif;
   out->pre_blk = nir_cf_node_as_block(tn[0]);
   out->loop = nir_cf_node_as_loop(tn[1]);
   out->post_blk = nir_cf_node_as_block(tn[2]);
   if (nir_loop_has_continue_construct(out->loop))
      return false;
   bool has_tex = false;
   if (!tu_loop_is_pure_tex_accum(out->loop, &has_tex))
      return false;

   int lidx = 0;
   nir_cf_node *ln[3] = {NULL, NULL, NULL};
   foreach_list_typed(nir_cf_node, n, node, &out->loop->body) {
      if (lidx >= 3) return false;
      ln[lidx++] = n;
   }
   if (lidx != 3 || ln[0]->type != nir_cf_node_block ||
       ln[1]->type != nir_cf_node_if || ln[2]->type != nir_cf_node_block)
      return false;
   out->hdr_blk = nir_cf_node_as_block(ln[0]);
   out->term_if = nir_cf_node_as_if(ln[1]);
   nir_block *cont_blk = nir_cf_node_as_block(ln[2]);
   if (!exec_list_is_empty(&cont_blk->instr_list))
      return false;

   if (!exec_list_is_singular(&out->term_if->then_list) || !exec_list_is_singular(&out->term_if->else_list))
      return false;
   nir_block *tb = nir_if_first_then_block(out->term_if);
   nir_block *eb = nir_if_first_else_block(out->term_if);
   if (nir_block_ends_in_break(tb) && exec_list_is_empty(&eb->instr_list) &&
       exec_list_is_singular(&tb->instr_list)) {
      out->break_on_then = true;
      out->break_blk = tb;
   } else if (nir_block_ends_in_break(eb) && exec_list_is_empty(&tb->instr_list) &&
              exec_list_is_singular(&eb->instr_list)) {
      out->break_on_then = false;
      out->break_blk = eb;
   } else {
      return false;
   }

   nir_def *cond = out->term_if->condition.ssa;
   bool inverted = false;
   if (nir_def_instr(cond)->type == nir_instr_type_alu &&
       nir_instr_as_alu(nir_def_instr(cond))->op == nir_op_inot) {
      cond = nir_instr_as_alu(nir_def_instr(cond))->src[0].src.ssa;
      inverted = true;
   }
   if (nir_def_instr(cond)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *cmp = nir_instr_as_alu(nir_def_instr(cond));
   /* Unwrap unordered !(a < b) lowered as ior(fge(a, b), fneu(b, b)) or ior(fge(a, b), fneu(a, a)) */
   if (cmp->op == nir_op_ior) {
      for (int i = 0; i < 2; i++) {
         nir_def *a = cmp->src[i].src.ssa, *b = cmp->src[1 - i].src.ssa;
         if (nir_def_instr(a)->type == nir_instr_type_alu &&
             nir_def_instr(b)->type == nir_instr_type_alu) {
            nir_alu_instr *aa = nir_instr_as_alu(nir_def_instr(a));
            nir_alu_instr *bb = nir_instr_as_alu(nir_def_instr(b));
            if ((aa->op == nir_op_fge || aa->op == nir_op_flt) && bb->op == nir_op_fneu) {
               cmp = aa;
               break;
            }
         }
      }
   }
   if (cmp->op == nir_op_fge || cmp->op == nir_op_fgeu || cmp->op == nir_op_ige || cmp->op == nir_op_uge) {
      inverted = !inverted;
   } else if (cmp->op != nir_op_flt && cmp->op != nir_op_ilt && cmp->op != nir_op_ult) {
      return false;
   }
   if (inverted != out->break_on_then)
      return false;

   nir_def *lhs = cmp->src[0].src.ssa;
   nir_def *rhs = cmp->src[1].src.ssa;
   if (nir_def_instr(lhs)->type == nir_instr_type_alu &&
       nir_instr_as_alu(nir_def_instr(lhs))->op == nir_op_bcsel) {
      nir_alu_instr *bs = nir_instr_as_alu(nir_def_instr(lhs));
      if (nir_src_is_const(bs->src[1].src) && nir_src_comp_as_float(bs->src[1].src, 0) == 0.0f)
         lhs = bs->src[2].src.ssa;
   }
   if (nir_def_instr(lhs)->type == nir_instr_type_alu &&
       nir_instr_as_alu(nir_def_instr(lhs))->op == nir_op_i2f32) {
      lhs = nir_instr_as_alu(nir_def_instr(lhs))->src[0].src.ssa;
   }
   if (nir_def_instr(lhs)->type != nir_instr_type_alu ||
       nir_instr_as_alu(nir_def_instr(lhs))->op != nir_op_iadd)
      return false;
   nir_alu_instr *add = nir_instr_as_alu(nir_def_instr(lhs));
   nir_def *phi_def = NULL;
   for (int i = 0; i < 2; i++) {
      if (nir_src_is_const(add->src[i].src) && nir_src_as_uint(add->src[i].src) == 1) {
         phi_def = add->src[1 - i].src.ssa;
         break;
      }
   }
   if (!phi_def || nir_def_instr(phi_def)->type != nir_instr_type_phi)
      return false;
   nir_phi_instr *iphi = nir_instr_as_phi(nir_def_instr(phi_def));
   if (iphi->instr.block != out->hdr_blk)
      return false;
   bool init0 = false, back_step = false;
   nir_foreach_phi_src(ps, iphi) {
      if (ps->pred == out->pre_blk && nir_src_is_const(ps->src) && nir_src_as_uint(ps->src) == 0)
         init0 = true;
      else if (ps->pred == cont_blk && ps->src.ssa == lhs)
         back_step = true;
   }
   if (!init0 || !back_step)
      return false;

   out->ind_phi = iphi;
   out->ind_step = lhs;
   out->limit_def = rhs;
   out->merge_blk = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   return true;
}

static bool
tu_instr_is_pure_reorderable(nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu || instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
      return !!(nir_intrinsic_infos[intrin->intrinsic].flags & NIR_INTRINSIC_CAN_REORDER);
   }
   return false;
}

static bool
tu_src_in_set(nir_src *src, void *state)
{
   struct set *s = (struct set *)state;
   if (_mesa_set_search(s, src->ssa))
      return false;
   return true;
}

static bool
tu_def_add_to_set(nir_def *def, void *state)
{
   _mesa_set_add((struct set *)state, def);
   return true;
}

static bool
tu_fuse_consecutive_if_loops(nir_function_impl *impl)
{
   struct tu_if_loop_info infos[8];
   int n = 0;

   foreach_list_typed(nir_cf_node, cf, node, &impl->body) {
      if (cf->type != nir_cf_node_if)
         continue;
      struct tu_if_loop_info cur;
      if (!tu_match_if_tex_loop(nir_cf_node_as_if(cf), &cur))
         continue;
      if (n == 0) {
         infos[n++] = cur;
      } else if (n < 8 &&
                 cur.nif->condition.ssa == infos[0].nif->condition.ssa &&
                 cur.limit_def == infos[0].limit_def &&
                 cur.break_on_then == infos[0].break_on_then &&
                 nir_cf_node_next(&infos[n - 1].merge_blk->cf_node) == &cur.nif->cf_node) {
         infos[n++] = cur;
      } else {
         break;
      }
   }

   if (n < 2)
      return false;

   struct set *dep_set = _mesa_pointer_set_create(NULL);
   for (int m = 0; m < n - 1; m++) {
      nir_foreach_block_in_cf_node(blk, &infos[m].nif->cf_node) {
         nir_foreach_instr(instr, blk)
            nir_foreach_def(instr, tu_def_add_to_set, dep_set);
      }
      nir_foreach_phi(phi, infos[m].merge_blk)
         _mesa_set_add(dep_set, &phi->def);

      nir_foreach_instr(instr, infos[m].merge_blk) {
         if (instr->type == nir_instr_type_phi)
            continue;
         bool uses_dep = !nir_foreach_src(instr, tu_src_in_set, dep_set);
         if (uses_dep) {
            nir_foreach_def(instr, tu_def_add_to_set, dep_set);
         } else if (!tu_instr_is_pure_reorderable(instr)) {
            _mesa_set_destroy(dep_set, NULL);
            return false;
         }
      }
      nir_foreach_block_in_cf_node(blk, &infos[m + 1].nif->cf_node) {
         nir_foreach_instr(instr, blk) {
            if (!nir_foreach_src(instr, tu_src_in_set, dep_set)) {
               _mesa_set_destroy(dep_set, NULL);
               return false;
            }
         }
      }
   }

   nir_block *before_if0 = nir_cf_node_as_block(nir_cf_node_prev(&infos[0].nif->cf_node));

   _mesa_set_clear(dep_set, NULL);
   for (int m = 0; m < n - 1; m++) {
      nir_foreach_block_in_cf_node(blk, &infos[m].nif->cf_node) {
         nir_foreach_instr(instr, blk)
            nir_foreach_def(instr, tu_def_add_to_set, dep_set);
      }
      nir_foreach_phi(phi, infos[m].merge_blk)
         _mesa_set_add(dep_set, &phi->def);

      nir_foreach_instr_safe(instr, infos[m].merge_blk) {
         if (instr->type == nir_instr_type_phi)
            continue;
         bool uses_dep = !nir_foreach_src(instr, tu_src_in_set, dep_set);
         if (uses_dep) {
            nir_foreach_def(instr, tu_def_add_to_set, dep_set);
         } else {
            nir_instr_move(nir_after_block(before_if0), instr);
         }
      }
   }

   nir_block *cont0 = nir_loop_last_block(infos[0].loop);
   nir_block *post0_first = infos[0].post_blk;
   nir_block *merge0 = infos[0].merge_blk;

   for (int m = 1; m < n; m++) {
      struct tu_if_loop_info *im = &infos[m];
      nir_block *contm = nir_loop_last_block(im->loop);

      nir_foreach_instr_safe(instr, im->pre_blk)
         nir_instr_move(nir_after_block(infos[0].pre_blk), instr);

      nir_def_rewrite_uses(&im->ind_phi->def, &infos[0].ind_phi->def);
      nir_instr_remove(&im->ind_phi->instr);

      nir_foreach_phi_safe(phi, im->hdr_blk) {
         nir_foreach_phi_src(ps, phi) {
            if (ps->pred == im->pre_blk) ps->pred = infos[0].pre_blk;
            else if (ps->pred == contm) ps->pred = cont0;
         }
         nir_instr_move(nir_before_block(infos[0].hdr_blk), &phi->instr);
      }

      nir_foreach_instr_safe(instr, im->hdr_blk)
         nir_instr_move(nir_after_block(infos[0].hdr_blk), instr);

      nir_foreach_phi_safe(phi, im->post_blk) {
         nir_foreach_phi_src(ps, phi) {
            if (ps->pred == im->break_blk) ps->pred = infos[0].break_blk;
         }
         nir_instr_move(nir_before_block(post0_first), &phi->instr);
      }
      nir_foreach_instr_safe(instr, im->post_blk)
         nir_instr_move(nir_after_block(post0_first), instr);

      nir_foreach_phi_safe(phi, im->merge_blk) {
         nir_foreach_phi_src(ps, phi) {
            if (ps->pred == im->post_blk) ps->pred = infos[0].post_blk;
            else if (ps->pred == im->else_blk) ps->pred = infos[0].else_blk;
         }
         nir_instr_move(nir_before_block(merge0), &phi->instr);
      }

      if (m < n - 1) {
         nir_foreach_instr_safe(instr, im->merge_blk)
            nir_instr_move(nir_after_block(merge0), instr);
      }
   }

   for (int m = 1; m < n; m++) {
      nir_cf_node_remove(&infos[m].nif->cf_node);
   }

   _mesa_set_destroy(dep_set, NULL);
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

static bool
tu_nir_opt_cubemap_loop(nir_shader *nir, struct ir3_compiler *compiler)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_loop_analysis, nir_var_all, false);

   bool unrolled = false;
   foreach_list_typed_safe(nir_cf_node, cf, node, &impl->body) {
      if (cf->type == nir_cf_node_loop) {
         if (tu_simple_unroll_nested_outer(impl, nir_cf_node_as_loop(cf))) {
            unrolled = true;
            break;
         }
      }
   }
   if (!unrolled)
      return false;

   NIR_PASS(_, nir, nir_repair_ssa);
   struct ir3_optimize_options opt = {};
   ir3_optimize_loop(compiler, &opt, nir);
   NIR_PASS(_, nir, nir_opt_licm, tu_licm_pure_alu_filter);
   ir3_optimize_loop(compiler, &opt, nir);

   if (tu_fuse_consecutive_if_loops(impl)) {
      ir3_optimize_loop(compiler, &opt, nir);
      NIR_PASS(_, nir, nir_opt_licm, tu_licm_pure_alu_filter);
      ir3_optimize_loop(compiler, &opt, nir);
   }
   return true;
}

nir_shader *
tu_spirv_to_nir(struct tu_device *dev,
                void *mem_ctx,
                VkPipelineCreateFlags2KHR pipeline_flags,
                const VkPipelineShaderStageCreateInfo *stage_info,
                const struct tu_shader_key *key,
                mesa_shader_stage stage)
{
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);

   nir_shader *nir;
   VkResult result =
      vk_pipeline_shader_stage_to_nir(&dev->vk, pipeline_flags, stage_info,
                                      &tu_spirv_options, nir_options,
                                      mem_ctx, &nir);
   if (result != VK_SUCCESS)
      return NULL;

   if (stage == MESA_SHADER_FRAGMENT) {
      bool progress = false;
      NIR_PASS(progress, nir, nir_lower_terminate_to_demote);
      if (progress) {
         NIR_PASS(_, nir, nir_lower_halt_to_return);
         NIR_PASS(_, nir, nir_lower_returns);
      }
   }

   /* ir3 uses num_ubos and num_ssbos to track the number of *bindful*
    * UBOs/SSBOs, but spirv_to_nir sets them to the total number of objects
    * which is useless for us, so reset them here.
    */
   nir->info.num_ubos = 0;
   nir->info.num_ssbos = 0;

   if (dev->physical_device->compiler_options.compute_round_robin) {
      nir->info.occupancy_bounded_workgroup_fairness = true;
   }

   if (TU_DEBUG(NIR)) {
      fprintf(stderr, "translated nir:\n");
      nir_print_shader(nir, stderr);
   }

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   /* Older glslang missing bf6efd0316d8 ("SPV: Fix #2293: keep relaxed
    * precision on arg passed to relaxed param") will pass function args through
    * a highp temporary, so we need the nir_opt_find_array_copies() and a copy
    * prop before we lower mediump vars, or you'll be unable to optimize out
    * array copies after lowering.  We do this before splitting copies, since
    * that works against nir_opt_find_array_copies().
    * */
   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);

   if (stage == MESA_SHADER_FRAGMENT) {
      /* We currently assume gl_PrimitiveID lives in a varying in fragment
       * shaders but spirv_to_nir gives us a sysval.
       */
      const nir_lower_sysvals_to_varyings_options sysval_options = {
         .primitive_id = true,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysval_options);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if (nir->info.ray_queries > 0) {
      NIR_PASS(_, nir, nir_opt_ray_queries);
      NIR_PASS(_, nir, nir_opt_ray_query_ranges);
      NIR_PASS(_, nir, tu_nir_lower_ray_queries);
   }

   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);

   NIR_PASS(_, nir, nir_lower_mediump_vars,
            nir_var_function_temp | nir_var_shader_temp | nir_var_mem_shared);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_is_helper_invocation);

   if (key->lower_view_index_to_device_index)
      NIR_PASS(_, nir, nir_lower_view_index_to_device_index);

   static int x_fast_nan = -1;
   if (x_fast_nan < 0) { const char *e = getenv("IR3_X_FAST_NAN"); x_fast_nan = e ? atoi(e) : 1; }
   if (x_fast_nan > 0)
      NIR_PASS(_, nir, tu_nir_elide_tex_nan_guards);

   static int x_3d_lod0 = -1;
   if (x_3d_lod0 < 0) { const char *e = getenv("IR3_X_3D_LOD0"); x_3d_lod0 = e ? (atoi(e) > 0) : 1; }
   if (x_3d_lod0)
      NIR_PASS(_, nir, tu_nir_3d_implicit_to_lod0);

   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(dev->compiler, &optimize_options, nir);

   static int x_subwarp_red = -1;
   if (x_subwarp_red < 0) { const char *e = getenv("IR3_X_SUBWARP_REDUCE"); x_subwarp_red = e ? atoi(e) : 1; }
   static int x_subwarp_shfl = -1;
   if (x_subwarp_shfl < 0) { const char *e = getenv("IR3_X_SUBWARP_SHFL"); x_subwarp_shfl = e ? atoi(e) : 1; }
   bool x_opt_prog = false;
   if (x_subwarp_red > 0)
      NIR_PASS(x_opt_prog, nir, tu_nir_opt_subwarp_reduce);
   if (x_subwarp_shfl > 0) {
      bool p2 = false;
      NIR_PASS(p2, nir, tu_nir_opt_subwarp_if_reduce);
      x_opt_prog |= p2;
   }
   if (x_opt_prog)
      ir3_optimize_loop(dev->compiler, &optimize_options, nir);



   nir_opt_peephole_select_options peephole_select_options = {
      .limit = 0,
      .discard_ok = true,
   };
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);

   if (nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 32)) {
      tu_nir_lower_softfloat32(dev, nir);
   }

   if (nir->info.bit_sizes_float & 64) {
      tu_nir_lower_softfloat64(dev, nir);
   }

   return nir;
}

static void
lower_load_push_constant(struct tu_device *dev,
                         nir_builder *b,
                         nir_intrinsic_instr *instr,
                         struct tu_shader *shader,
                         const struct tu_pipeline_layout *layout,
                         uint32_t push_consts_offset_vec4)
{
   uint32_t base = nir_intrinsic_base(instr);
   assert(base % 4 == 0);

   if (tu6_shared_constants_enable(layout, dev->compiler)) {
      /* All stages share the same range.  We could potentially add
       * push_constant_offset to layout and apply it, but this is good for
       * now.
       */
      base += dev->compiler->shared_consts_base_offset * 4;
   } else {
      assert(base >= shader->const_state.push_consts.lo_dwords);
      base -= shader->const_state.push_consts.lo_dwords;
      base += push_consts_offset_vec4 * 4;
   }

   nir_def *load =
      nir_load_const_ir3(b, instr->num_components, instr->def.bit_size,
                         nir_ushr_imm(b, instr->src[0].ssa, 2), .base = base);

   nir_def_replace(&instr->def, load);
}

/* nx2android, TU_X_DRAWID_DESC: the draw number in this stage. The vertex
 * shader has it (and writes it to VARYING_SLOT_VAR31: tu_x_drawid_out), a
 * geometry shader reads it from its first input vertex, the fragment shader
 * as a flat input. Elsewhere 0.
 */
static nir_def *
tu_x_draw_id(nir_builder *b, struct tu_shader *shader)
{
   nir_shader *s = b->shader;
   nir_io_semantics sem = {};
   sem.location = VARYING_SLOT_VAR31;
   sem.num_slots = 1;

   switch (s->info.stage) {
   case MESA_SHADER_VERTEX:
      return nir_load_draw_id(b);
   case MESA_SHADER_FRAGMENT:
      if (shader->x_drawid_in_base < 0) {
         shader->x_drawid_in_base = s->num_inputs++;
         s->info.inputs_read |= VARYING_BIT_VAR(31);
      }
      return nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                            .base = shader->x_drawid_in_base,
                            .dest_type = nir_type_uint32,
                            .io_semantics = sem);
   case MESA_SHADER_GEOMETRY:
      if (shader->x_drawid_in_base < 0) {
         shader->x_drawid_in_base = s->num_inputs++;
         s->info.inputs_read |= VARYING_BIT_VAR(31);
      }
      return nir_load_per_vertex_input(b, 1, 32, nir_imm_int(b, 0),
                                       nir_imm_int(b, 0),
                                       .base = shader->x_drawid_in_base,
                                       .dest_type = nir_type_uint32,
                                       .io_semantics = sem);
   default:
      return nir_imm_int(b, 0);
   }
}

/* The vertex shader writes the draw number for the stages after it; a
 * geometry shader hands it on with every vertex it emits.
 */
static void
tu_x_drawid_out(nir_shader *nir, struct tu_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_io_semantics sem = {};
   sem.location = VARYING_SLOT_VAR31;
   sem.num_slots = 1;

   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_store_output(&b, nir_load_draw_id(&b), nir_imm_int(&b, 0),
                       .base = nir->num_outputs++,
                       .write_mask = 1,
                       .src_type = nir_type_uint32,
                       .io_semantics = sem);
      nir->info.outputs_written |= VARYING_BIT_VAR(31);
      nir_progress(true, impl, nir_metadata_control_flow);
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      nir_builder b = nir_builder_at(nir_before_impl(impl));
      nir_def *id = tu_x_draw_id(&b, shader);
      unsigned base = nir->num_outputs++;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_emit_vertex)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_store_output(&b, id, nir_imm_int(&b, 0),
                             .base = base,
                             .write_mask = 1,
                             .src_type = nir_type_uint32,
                             .io_semantics = sem);
         }
      }
      nir->info.outputs_written |= VARYING_BIT_VAR(31);
      nir_progress(true, impl, nir_metadata_control_flow);
   }
}

static void
lower_vulkan_resource_index(struct tu_device *dev, nir_builder *b,
                            nir_intrinsic_instr *instr,
                            struct tu_shader *shader,
                            const struct tu_pipeline_layout *layout)
{
   struct ir3_compiler *compiler = dev->compiler;
   nir_def *vulkan_idx = instr->src[0].ssa;

   unsigned set = nir_intrinsic_desc_set(instr);
   unsigned binding = nir_intrinsic_binding(instr);
   struct tu_descriptor_set_layout *set_layout = layout->set[set].layout;
   struct tu_descriptor_set_binding_layout *binding_layout =
      &set_layout->binding[binding];
   nir_def *base;

   if (binding_layout->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      return;

   shader->active_desc_sets |= 1u << set;

   /* (the stages a draw writes the state of, tu_x_emit_ubo_state: a compute
    * shader, whose dispatch writes none, hung the GPU reading entries nothing
    * had set)
    */
   /* Nor the firmware mesh path's shaders (tu_x_fwmesh_draw draws without
    * tu6_draw_common, so nothing writes their state either): with them on it
    * Donkey Kong Bananza's terrain, its mesh shaders, was not drawn.
    */
   const bool x_ubo_stage = (b->shader->info.stage == MESA_SHADER_VERTEX ||
                             b->shader->info.stage == MESA_SHADER_GEOMETRY ||
                             b->shader->info.stage == MESA_SHADER_FRAGMENT) &&
                            !shader->fwmesh_vs && !shader->fwmesh_kernel;
   if (tu_x_ubo_state() && x_ubo_stage &&
       dev->physical_device->info->props.max_draw_states > TU_X_UBO_DRAW_STATE &&
       binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
       binding_layout->array_size == 1 && set < MAX_SETS &&
       binding < TU_X_UBO_BINDINGS) {
      /* a by-address uniform buffer: the stage's slot for it, marked so that
       * its loads take the stage's uniform buffer state (lower_ssbo_ubo_intrinsic)
       */
      struct tu_const_state *cst = &shader->const_state;
      unsigned slot = 0;
      while (slot < cst->num_x_ubos && (cst->x_ubos[slot].set != set ||
                                        cst->x_ubos[slot].binding != binding))
         slot++;
      /* Its index in the stage's uniform buffer state is fixed by the set's
       * layout (0 is left free as ir3 leaves it; tu_lower_io keeps
       * 1..2 * TU_X_UBO_SLOTS from the driver's own buffers): 1 + the
       * register the host gave the binding (struct tu_x_ubo_regs), so a
       * bind of a register is a state entry whatever the shader; for a
       * binding it gave none, 1 + TU_X_UBO_SLOTS + its rank among those by
       * binding number.
       */
      unsigned idx = set_layout->x_ubo_reg[binding];
      if (!idx) {
         unsigned rank = 0;
         for (unsigned j = 0; j < binding && j < set_layout->binding_count; j++)
            rank += set_layout->binding[j].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC &&
                    set_layout->binding[j].array_size == 1 &&
                    !set_layout->x_ubo_reg[j];
         (void) rank;
         idx = 0;   /* (no register: the bindless way, as before; the driver's own
                     * buffers then start at 1 + TU_X_UBO_SLOTS) */
      }
      if (!idx)
         slot = 2 * TU_X_UBO_SLOTS;   /* (not one of them: the bindless way below) */
      if (slot == cst->num_x_ubos && slot < 2 * TU_X_UBO_SLOTS) {
         cst->x_ubos[slot].ubo.idx = idx;
         cst->x_ubos[slot].ubo.size = 0;
         cst->x_ubos[slot].set = set;
         cst->x_ubos[slot].binding = binding;
         cst->num_x_ubos++;
      }
      if (slot < 2 * TU_X_UBO_SLOTS) {
         nir_def *def = nir_vec3(b, nir_imm_int(b, TU_X_UBO_MARK),
                                 nir_imm_int(b, slot), nir_imm_int(b, 0));
         nir_def_replace(&instr->def, def);
         return;
      }
   }

   if (vk_descriptor_type_is_dynamic(binding_layout->type)) {
      int offset = 0;
      for (unsigned i = 0; i < set; i++) {
         if (shader->dynamic_descriptor_sizes[i] >= 0) {
            offset += shader->dynamic_descriptor_sizes[i];
         } else {
            offset = -1;
            break;
         }
      }

      if (offset < 0) {
         /* With independent sets, we don't know
          * layout->set[set].dynamic_offset_start until after link time which
          * with fast linking means after the shader is compiled. We have to
          * get it from the const file instead.
          */
         base = nir_imm_int(b, binding_layout->dynamic_offset_offset / (4 * FDL6_TEX_CONST_DWORDS));
         nir_def *dynamic_offset_start;
         if (compiler->info->props.load_shader_consts_via_preamble) {
            dynamic_offset_start =
               ir3_load_driver_ubo(b, 1, &shader->const_state.dynamic_offsets_ubo, set);
         } else {
            dynamic_offset_start = nir_load_const_ir3(
               b, 1, 32, nir_imm_int(b, 0),
               .base = shader->const_state.dynamic_offset_loc + set);
         }
         base = nir_iadd(b, base, dynamic_offset_start);
      } else {
         base = nir_imm_int(b, (offset +
            binding_layout->dynamic_offset_offset) / (4 * FDL6_TEX_CONST_DWORDS));
         if (tu_x_drawid_desc() && set < TU_X_DYN_AREA_SETS)
            base = nir_iadd(b, base,
                            nir_imul_imm(b, tu_x_draw_id(b, shader),
                                         TU_X_DYN_AREA_DESCS));
      }
      assert(dev->physical_device->reserved_set_idx >= 0);
      set = dev->physical_device->reserved_set_idx;
   } else
      base = nir_imm_int(b, binding_layout->offset / (4 * FDL6_TEX_CONST_DWORDS));

   unsigned stride = binding_layout->size / (4 * FDL6_TEX_CONST_DWORDS);
   assert(util_is_power_of_two_nonzero(stride));
   nir_def *shift = nir_imm_int(b, util_logbase2(stride));

   nir_def *def = nir_vec3(b, nir_imm_int(b, set),
                               nir_iadd(b, base,
                                        nir_ishl(b, vulkan_idx, shift)),
                               shift);

   nir_def_replace(&instr->def, def);
}

static void
lower_vulkan_resource_reindex(nir_builder *b, nir_intrinsic_instr *instr)
{
   nir_def *old_index = instr->src[0].ssa;
   nir_def *delta = instr->src[1].ssa;
   nir_def *shift = nir_channel(b, old_index, 2);

   nir_def *new_index =
      nir_vec3(b, nir_channel(b, old_index, 0),
               nir_iadd(b, nir_channel(b, old_index, 1),
                        nir_ishl(b, delta, shift)),
               shift);

   nir_def_replace(&instr->def, new_index);
}

static void
lower_load_vulkan_descriptor(nir_builder *b, nir_intrinsic_instr *intrin)
{
   nir_def *old_index = intrin->src[0].ssa;
   /* Loading the descriptor happens as part of the load/store instruction so
    * this is a no-op. We just need to turn the shift into an offset of 0.
    */
   nir_def *new_index =
      nir_vec3(b, nir_channel(b, old_index, 0),
               nir_channel(b, old_index, 1),
               nir_imm_int(b, 0));
   nir_def_replace(&intrin->def, new_index);
}

static nir_def *
bindless_resource_ir3(nir_builder *b, unsigned base, nir_def *desc_offset,
                      bool can_speculate_descriptor)
{
   return nir_bindless_resource_ir3(b, 32, desc_offset,
                                    .desc_set = base,
                                    .access = can_speculate_descriptor ?
                                    ACCESS_CAN_SPECULATE :
                                    static_cast<gl_access_qualifier>(0));
}

static bool
lower_ssbo_ubo_intrinsic(struct tu_device *dev, struct tu_shader *shader,
                         nir_builder *b, nir_intrinsic_instr *intrin)
{
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intrin->intrinsic];

   /* The bindless base is part of the instruction, which means that part of
    * the "pointer" has to be constant. We solve this in the same way the blob
    * does, by generating a bunch of if-statements. In the usual case where
    * the descriptor set is constant we can skip that, though).
    */

   unsigned buffer_src;
   if (intrin->intrinsic == nir_intrinsic_store_ssbo) {
      /* This has the value first */
      buffer_src = 1;
   } else {
      buffer_src = 0;
   }

   /* Don't lower non-bindless UBO loads of driver params */
   if (intrin->src[buffer_src].ssa->num_components == 1)
      return false;

   nir_scalar scalar_idx = nir_scalar_resolved(intrin->src[buffer_src].ssa, 0);
   nir_def *descriptor_idx = nir_channel(b, intrin->src[buffer_src].ssa, 1);

   /* TU_X_UBO_STATE: a by-address uniform buffer (lower_vulkan_resource_index
    * marked it) is loaded through the stage's uniform buffer state, by an
    * index given to it at its first load
    */
   if (intrin->intrinsic == nir_intrinsic_load_ubo &&
       nir_scalar_is_const(scalar_idx) &&
       nir_scalar_as_uint(scalar_idx) == TU_X_UBO_MARK) {
      nir_scalar slot = nir_scalar_resolved(intrin->src[buffer_src].ssa, 1);
      assert(nir_scalar_is_const(slot) &&
             nir_scalar_as_uint(slot) < shader->const_state.num_x_ubos);
      struct ir3_driver_ubo *ubo =
         &shader->const_state.x_ubos[nir_scalar_as_uint(slot)].ubo;
      nir_src_rewrite(&intrin->src[buffer_src], ir3_get_driver_ubo(b, ubo));
      return true;
   }

   if (intrin->intrinsic == nir_intrinsic_load_ubo &&
       dev->physical_device->compiler_options.allow_oob_indirect_ubo_loads) {
      nir_scalar offset = nir_scalar_resolved(intrin->src[1].ssa, 0);
      if (!nir_scalar_is_const(offset)) {
         nir_intrinsic_set_range(intrin, ~0);
      }
   }

   nir_def *results[MAX_SETS] = { NULL };

   if (nir_scalar_is_const(scalar_idx)) {
      bool can_speculate_descriptor = intrin->instr.pass_flags;
      nir_def *bindless =
         bindless_resource_ir3(b, nir_scalar_as_uint(scalar_idx),
                               descriptor_idx, can_speculate_descriptor);
      nir_src_rewrite(&intrin->src[buffer_src], bindless);
      return true;
   }

   nir_def *base_idx = nir_mov_scalar(b, scalar_idx);
   for (unsigned i = 0; i < dev->physical_device->info->props.max_sets; i++) {
      /* if (base_idx == i) { ... */
      nir_if *nif = nir_push_if(b, nir_ieq_imm(b, base_idx, i));

      nir_def *bindless = bindless_resource_ir3(b, i, descriptor_idx, false);

      nir_intrinsic_instr *copy =
         nir_intrinsic_instr_create(b->shader, intrin->intrinsic);

      copy->num_components = intrin->num_components;

      for (unsigned src = 0; src < info->num_srcs; src++) {
         if (src == buffer_src)
            copy->src[src] = nir_src_for_ssa(bindless);
         else
            copy->src[src] = nir_src_for_ssa(intrin->src[src].ssa);
      }

      for (unsigned idx = 0; idx < info->num_indices; idx++) {
         copy->const_index[idx] = intrin->const_index[idx];
      }

      if (info->has_dest) {
         nir_def_init(&copy->instr, &copy->def,
                      intrin->def.num_components,
                      intrin->def.bit_size);
         results[i] = &copy->def;
      }

      nir_builder_instr_insert(b, &copy->instr);

      /* } else { ... */
      nir_push_else(b, nif);
   }

   nir_def *result =
      nir_undef(b, intrin->def.num_components, intrin->def.bit_size);
   for (int i = dev->physical_device->info->props.max_sets - 1; i >= 0; i--) {
      nir_pop_if(b, NULL);
      if (info->has_dest)
         result = nir_if_phi(b, results[i], result);
   }

   if (info->has_dest)
      nir_def_rewrite_uses(&intrin->def, result);
   nir_instr_remove(&intrin->instr);
   return true;
}

/* Returns whether the descriptor contents can be speculatively prefetched.
 *
 * This is true whenever the access is definitely within bounds of the
 * descriptor array, because the descriptor array must be backed by valid
 * memory. If it wasn't definitely in bounds, then speculating that load
 * outside of a potential bounds check conditional or executing it when the
 * shader has 0 invocations could cause a fault from accessing outside of the
 * descriptor set.
 *
 * This is necessary but not sufficient for the loaded descriptor to be used
 * speculatively, see can_speculate_resource() for that.
 */
static bool
can_speculate_descriptor_load(nir_src array_index,
                              const struct tu_descriptor_set_layout *set_layout,
                              unsigned binding)
{
   return nir_src_is_const(array_index) &&
       (!set_layout->has_variable_descriptors ||
        binding != set_layout->binding_count - 1) &&
       nir_src_as_uint(array_index) < set_layout->binding[binding].array_size;
}

static nir_def *
build_bindless(struct tu_device *dev, nir_builder *b,
               nir_deref_instr *deref, unsigned combined_descriptor_offset,
               struct tu_shader *shader,
               const struct tu_pipeline_layout *layout,
               uint32_t read_only_input_attachments,
               bool dynamic_renderpass,
               bool *descriptor_valid)
{
   nir_variable *var = nir_deref_instr_get_variable(deref);

   unsigned set = var->data.descriptor_set;
   unsigned binding = var->data.binding;
   const struct tu_descriptor_set_layout *set_layout =
      layout->set[set].layout;
   const struct tu_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   shader->active_desc_sets |= 1u << set;

   nir_def *desc_offset;
   unsigned descriptor_stride;
   unsigned offset = 0;
   /* Samplers come second in combined image/sampler descriptors, see
      * write_combined_image_sampler_descriptor().
      */
   if (bind_layout->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      offset = combined_descriptor_offset;
   }
   desc_offset =
      nir_imm_int(b, (bind_layout->offset / (4 * FDL6_TEX_CONST_DWORDS)) +
                  offset);
   descriptor_stride = bind_layout->size / (4 * FDL6_TEX_CONST_DWORDS);

   bool can_speculate_descriptor = true;

   if (deref->deref_type != nir_deref_type_var) {
      assert(deref->deref_type == nir_deref_type_array);

      nir_def *arr_index = deref->arr.index.ssa;
      desc_offset = nir_iadd(b, desc_offset,
                             nir_imul_imm(b, arr_index, descriptor_stride));
      can_speculate_descriptor =
         can_speculate_descriptor_load(deref->arr.index, set_layout, binding);
   }

   *descriptor_valid = !bind_layout->partially_bound &&
      can_speculate_descriptor;

   return bindless_resource_ir3(b, set, desc_offset, can_speculate_descriptor);
}

/* Loads num_dwords dwords of a bindless descriptor, starting at first_dword,
 * from the descriptor set memory, using the descriptor set base addresses
 * provided in shader consts.
 */
static nir_def *
load_descriptor_dwords(nir_builder *b,
                       nir_def *desc,
                       struct tu_device *dev,
                       struct tu_shader *shader,
                       unsigned first_dword,
                       unsigned num_dwords)
{
   assert(nir_def_is_intrinsic(desc));
   nir_intrinsic_instr *bindless = nir_def_as_intrinsic(desc);
   assert(bindless->intrinsic == nir_intrinsic_bindless_resource_ir3);

   nir_def *set_base;

   if (dev->compiler->info->props.load_shader_consts_via_preamble) {
      set_base =
         ir3_load_driver_ubo(b, 2, &shader->const_state.bindless_base_addrs_ubo, nir_intrinsic_desc_set(bindless) * 2);
   } else {
      const unsigned dword_base =
         shader->const_state.bindless_base_const_offset_vec4 * 4 + nir_intrinsic_desc_set(bindless) * 2;

      set_base = nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0), .base = dword_base);
   }

   nir_def *descriptor_offset =
      nir_iadd_imm(b, nir_imul_imm(b, bindless->src[0].ssa, FDL6_TEX_CONST_DWORDS * 4), first_dword * 4);
   return nir_load_global_offset(
      b, num_dwords, 32, nir_pack_64_2x32(b, set_base), descriptor_offset,
      .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
      .align_mul = 4, .align_offset = 0);
}

static nir_def *
build_encoded_buffer_size(nir_builder *b, nir_def *desc, struct tu_device *dev, struct tu_shader *shader)
{
   if (dev->compiler->info->props.has_resbase)
      return nir_resbase_ir3(b, 32, desc);

   return load_descriptor_dwords(b, desc, dev, shader, FDL6_EMULATED_BUFFER_SIZE_DWORD, 2);
}

static nir_def *
build_texel_buffer_size(
   nir_builder *b, nir_def *desc, struct tu_device *dev, struct tu_shader *shader, nir_def **offset_out)
{
   nir_def *encoded_data = build_encoded_buffer_size(b, desc, dev, shader);
   nir_def *encoded_data_lo = nir_channel(b, encoded_data, 0);
   nir_def *encoded_data_hi = nir_channel(b, encoded_data, 1);

   nir_def *size_lo = nir_ishr_imm(b, encoded_data_lo, 6);
   nir_def *size_hi = nir_ishl_imm(b, encoded_data_hi, 20);
   nir_def *size = nir_iand_imm(b, nir_ior(b, size_lo, size_hi),
                                TU_D3D12_MAX_TEXEL_BUFFER_ELEMENTS);

   if (offset_out)
      *offset_out = nir_ishr_imm(b, encoded_data_hi, 10);

   return size;
}

static nir_def *
build_texel_buffer_as_image_coords(
   nir_builder *b, nir_def *offset, nir_def *desc, struct tu_device *dev, struct tu_shader *shader)
{
   nir_def *base_offset = nullptr;
   nir_def *real_size = build_texel_buffer_size(b, desc, dev, shader, &base_offset);
   nir_def *oob = nir_uge(b, offset, real_size);

   offset = nir_iadd(b, offset, base_offset);

   nir_def *x = nir_umod_imm(b, offset, TU_TEXEL_BUFFER_MAX_WIDTH);
   nir_def *tmp = nir_udiv_imm(b, offset, TU_TEXEL_BUFFER_MAX_WIDTH);
   nir_def *y = nir_umod_imm(b, tmp, TU_TEXEL_BUFFER_MAX_HEIGHT);
   nir_def *z = nir_udiv_imm(b, tmp, TU_TEXEL_BUFFER_MAX_HEIGHT);

   /* If the read is out of bounds of the actual texel buffer's size, set Z to
    * a larger depth than the emulated descriptor could have, so that we get
    * normal out-of-bounds access behavior.
    */
   z = nir_bcsel(b, oob, nir_imm_int(b, 0xff), z);

   nir_def *coord3d = nir_vec3(b, x, y, z);
   return coord3d;
}

static void
lower_texel_buffers_to_image(
   nir_builder *b, nir_intrinsic_instr *instr, nir_def *bindless, struct tu_device *dev, struct tu_shader *shader)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap: {
      b->cursor = nir_before_instr(&instr->instr);

      nir_def *coord = nir_channel(b, instr->src[1].ssa, 0);
      nir_def *coord3d = build_texel_buffer_as_image_coords(b, coord, bindless, dev, shader);
      nir_src_rewrite(&instr->src[1], nir_pad_vector(b, coord3d, 4));
      nir_intrinsic_set_image_dim(instr, GLSL_SAMPLER_DIM_3D);
      break;
   }
   case nir_intrinsic_bindless_image_size: {
      nir_def_replace(&instr->def, build_texel_buffer_size(b, bindless, dev, shader, nullptr));
      break;
   }
   default:
      break;
   }
}

static void
lower_image_deref(struct tu_device *dev, nir_builder *b,
                  nir_intrinsic_instr *instr, struct tu_shader *shader,
                  const struct tu_pipeline_layout *layout)
{
   bool descriptor_valid = true;
   nir_deref_instr *deref = nir_src_as_deref(instr->src[0]);
   nir_def *bindless = build_bindless(dev, b, deref, 0, shader, layout, 0, false,
                                      &descriptor_valid);
   if ((instr->intrinsic == nir_intrinsic_image_deref_load ||
        instr->intrinsic == nir_intrinsic_image_deref_sparse_load ||
        instr->intrinsic == nir_intrinsic_image_deref_size ||
        instr->intrinsic == nir_intrinsic_image_deref_samples) &&
       descriptor_valid) {
      nir_intrinsic_set_access(instr,
                               static_cast<gl_access_qualifier>(nir_intrinsic_access(instr) |
                                                                ACCESS_CAN_SPECULATE));
   }

   nir_rewrite_image_intrinsic(instr, bindless,
                               nir_image_intrinsic_type_bindless);

   if (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
       nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_BUF) {
      lower_texel_buffers_to_image(b, instr, bindless, dev, shader);
   }
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *instr,
                struct tu_device *dev,
                struct tu_shader *shader,
                const struct tu_pipeline_layout *layout,
                struct ir3_const_allocations *const_allocs)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      lower_load_push_constant(
         dev, b, instr, shader, layout,
         const_allocs->consts[IR3_CONST_ALLOC_PUSH_CONSTS].offset_vec4);
      return true;

   case nir_intrinsic_load_vulkan_descriptor:
      lower_load_vulkan_descriptor(b, instr);
      return true;

   case nir_intrinsic_vulkan_resource_index:
      lower_vulkan_resource_index(dev, b, instr, shader, layout);
      return true;
   case nir_intrinsic_vulkan_resource_reindex:
      lower_vulkan_resource_reindex(b, instr);
      return true;

   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_uav_ir3:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      return lower_ssbo_ubo_intrinsic(dev, shader, b, instr);

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
      lower_image_deref(dev, b, instr, shader, layout);
      return true;

   case nir_intrinsic_load_frag_size_ir3:
   case nir_intrinsic_load_frag_offset_ir3:
   case nir_intrinsic_load_gmem_frag_scale_ir3:
   case nir_intrinsic_load_gmem_frag_offset_ir3: {
      if (!dev->compiler->info->props.load_shader_consts_via_preamble)
         return false;

      unsigned param;
      switch (instr->intrinsic) {
      case nir_intrinsic_load_frag_size_ir3:
         param = IR3_DP_FS(frag_size);
         break;
      case nir_intrinsic_load_frag_offset_ir3:
         param = IR3_DP_FS(frag_offset);
         break;
      case nir_intrinsic_load_gmem_frag_scale_ir3:
         param = IR3_DP_FS(gmem_frag_scale);
         break;
      case nir_intrinsic_load_gmem_frag_offset_ir3:
         param = IR3_DP_FS(gmem_frag_offset);
         break;
      default:
         UNREACHABLE("bad intrinsic");
      }

      unsigned base = param - IR3_DP_FS_DYNAMIC;

      nir_def *view = instr->src[0].ssa;
      nir_def *offset = nir_imul_imm(b, view, 2);
      nir_def *result =
         ir3_load_driver_ubo_indirect(b, 2, &shader->const_state.fdm_ubo,
                                      base, offset, nir_intrinsic_range(instr) * 2);

      nir_def_replace(&instr->def, result);
      return true;
   }
   case nir_intrinsic_load_frag_invocation_count:
   case nir_intrinsic_load_alpha_to_coverage_enable_ir3: {
      if (!dev->compiler->info->props.load_shader_consts_via_preamble)
         return false;

      unsigned offset =
         instr->intrinsic == nir_intrinsic_load_frag_invocation_count ?
         IR3_DP_FS(frag_invocation_count) :
         IR3_DP_FS(alpha_to_coverage_enable);
      nir_def *result =
         ir3_load_driver_ubo(b, 1, &shader->const_state.fdm_ubo,
                             offset - IR3_DP_FS_DYNAMIC);

      nir_def_replace(&instr->def, result);
      return true;
   }

   default:
      return false;
   }
}

static void
lower_tex_subsampled(const struct tu_sampler *sampler,
                     struct tu_device *dev,
                     struct tu_shader *shader,
                     const struct tu_pipeline_layout *layout,
                     nir_builder *b,
                     nir_tex_instr *tex)
{
   /* Only these ops are allowed with subsampled images */
   if (tex->op != nir_texop_tex &&
       tex->op != nir_texop_txl)
      return;

   b->cursor = nir_before_instr(&tex->instr);

   bool descriptor_valid = true;

   int tex_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   assert(tex_src_idx >= 0);
   nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);
   nir_def *bindless = build_bindless(dev, b, deref, 2, shader, layout,
                                      0, /* read_only_input_attachments (not used) */
                                      false, /* dynamic_renderpass (not used)*/
                                      &descriptor_valid);

   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *coord_xy = nir_channels(b, coord, 0x3);
   nir_def *layer = NULL;
   if (coord->num_components > 2)
      layer = nir_channel(b, coord, 2);

   /* In order to avoid problems in the math for finding the bin with
    * an x or y coordinate of exactly 1.0, where we would overflow into the
    * next bin, we have to clamp to some 1.0 - epsilon. The largest possible
    * framebuffer is 2^14 pixels currently, and we cannot shift the coordinate
    * to before the pixel center, so we use 2^-15.
    */
   const float epsilon = 0x1p-15f;
   nir_def *clamped_coord_xy =
      nir_fmax(b, nir_fmin(b, coord_xy, nir_imm_float(b, 1.0f - epsilon)),
               nir_imm_float(b, 0.0));

   nir_def *clamped_coord = clamped_coord_xy;
   if (layer) {
      clamped_coord = nir_vec3(b, nir_channel(b, clamped_coord_xy, 0),
                               nir_channel(b, clamped_coord_xy, 1),
                               layer);
   }

   nir_def *transformed_coord_xy =
      tu_get_subsampled_coordinates(b, clamped_coord, bindless,
                                    descriptor_valid);

   /* Due to VUID-VkSamplerCreateInfo-flags-02577 we only have to handle
    * CLAMP_TO_EDGE and CLAMP_TO_BORDER. We implicitly do CLAMP_TO_EDGE to
    * prevent OOB accesses to the metadata anyway, so we just fixup the
    * coordinates to pass the original coordinates if OOB.
    */
   if (sampler->vk.address_mode_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
      nir_def *x = nir_channel(b, coord, 0);
      nir_def *oob = nir_fneu(b, nir_fsat(b, x), x);
      transformed_coord_xy =
         nir_vec2(b, nir_bcsel(b, oob, x,
                               nir_channel(b, transformed_coord_xy, 0)),
                  nir_channel(b, transformed_coord_xy, 1));
   }

   if (sampler->vk.address_mode_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
      nir_def *y = nir_channel(b, coord, 1);
      nir_def *oob = nir_fneu(b, nir_fsat(b, y), y);
      transformed_coord_xy =
         nir_vec2(b, nir_channel(b, transformed_coord_xy, 0),
                  nir_bcsel(b, oob, y,
                               nir_channel(b, transformed_coord_xy, 1)));
   }

   nir_def *transformed_coord = transformed_coord_xy;
   if (layer) {
      transformed_coord = nir_vec3(b, nir_channel(b, transformed_coord_xy, 0),
                                   nir_channel(b, transformed_coord_xy, 1),
                                   layer);
   }

   nir_tex_instr_add_src(tex, nir_tex_src_coord, transformed_coord);
}

static void
lower_tex_ycbcr(const struct vk_ycbcr_conversion_state *ycbcr_sampler,
                nir_builder *builder,
                nir_tex_instr *tex)
{
   if (ycbcr_sampler->ycbcr_model == VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY)
      return;

   /* Skip if not actually a YCbCr format.  CtsGraphics, for example, tries to create
    * YcbcrConversions for RGB formats.
    */
   if (!vk_format_get_ycbcr_info(ycbcr_sampler->format))
      return;

   builder->cursor = nir_after_instr(&tex->instr);

   uint8_t bits = vk_format_get_bpc(ycbcr_sampler->format);
   uint32_t bpcs[3] = {bits, bits, bits}; /* We only support uniform formats */
   nir_def *result = nir_convert_ycbcr_to_rgb(builder,
                                              ycbcr_sampler->ycbcr_model,
                                              ycbcr_sampler->ycbcr_range,
                                              &tex->def,
                                              bpcs);
   nir_def_rewrite_uses_after(&tex->def, result);

   builder->cursor = nir_before_instr(&tex->instr);
}

static void
lower_tex_immutable(struct tu_device *dev,
                    struct tu_shader *shader,
                    const struct tu_pipeline_layout *layout,
                    nir_builder *builder,
                    nir_tex_instr *tex)
{
   int deref_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   assert(deref_src_idx >= 0);
   nir_deref_instr *deref = nir_src_as_deref(tex->src[deref_src_idx].src);

   nir_variable *var = nir_deref_instr_get_variable(deref);
   const struct tu_descriptor_set_layout *set_layout =
      layout->set[var->data.descriptor_set].layout;
   const struct tu_descriptor_set_binding_layout *binding =
      &set_layout->binding[var->data.binding];

   /* For the following instructions, we don't apply any change */
   if (tex->op == nir_texop_txs ||
       tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_lod)
      return;

   unsigned array_index = 0;
   if (deref->deref_type != nir_deref_type_var) {
      assert(deref->deref_type == nir_deref_type_array);
      if (!nir_src_is_const(deref->arr.index))
         return;
      array_index = nir_src_as_uint(deref->arr.index);
      array_index = MIN2(array_index, binding->array_size - 1);
   }

   const struct vk_ycbcr_conversion_state *ycbcr_samplers =
      tu_immutable_ycbcr_samplers(set_layout, binding);
   if (ycbcr_samplers) {
      const struct vk_ycbcr_conversion_state *ycbcr_sampler = ycbcr_samplers + array_index;
      lower_tex_ycbcr(ycbcr_sampler, builder, tex);
   }

   const struct tu_sampler *samplers =
      tu_immutable_samplers(set_layout, binding);
   if (samplers) {
      const struct tu_sampler *sampler = samplers + array_index;
      if (sampler->vk.flags & VK_SAMPLER_CREATE_SUBSAMPLED_BIT_EXT)
         lower_tex_subsampled(sampler, dev, shader, layout, builder, tex);
   }
}

static void
lower_tex_texel_buffer_to_image(
   nir_builder *b, nir_tex_instr *tex, uint32_t tex_bindless_idx, struct tu_device *dev, struct tu_shader *shader)
{
   if (tex->op == nir_texop_txf) {
      int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (coord_idx >= 0) {
         nir_def *coord = tex->src[coord_idx].src.ssa;
         if (coord->num_components > 1)
            coord = nir_channel(b, coord, 0);
         nir_def *coord3d =
            build_texel_buffer_as_image_coords(b, coord, tex->src[tex_bindless_idx].src.ssa, dev, shader);
         nir_src_rewrite(&tex->src[coord_idx].src, coord3d);

         tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
         tex->coord_components = 3;
      }
   } else if (tex->op == nir_texop_txs) {
      nir_def_replace(&tex->def, build_texel_buffer_size(b, tex->src[tex_bindless_idx].src.ssa, dev, shader, nullptr));
   }
}

static bool
lower_tex_impl(nir_builder *b, nir_tex_instr *tex, struct tu_device *dev,
          struct tu_shader *shader, const struct tu_pipeline_layout *layout,
          uint32_t read_only_input_attachments, bool dynamic_renderpass,
          bool ref)
{
   bool descriptor_valid = true;
   int sampler_src_idx = nir_tex_instr_src_index(tex, ref ? nir_tex_src_sampler_2_deref : nir_tex_src_sampler_deref);
   if (sampler_src_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[sampler_src_idx].src);
      nir_def *bindless = build_bindless(dev, b, deref, 1, shader, layout,
                                         read_only_input_attachments,
                                         dynamic_renderpass,
                                         &descriptor_valid);
      nir_src_rewrite(&tex->src[sampler_src_idx].src, bindless);
      tex->src[sampler_src_idx].src_type = ref ? nir_tex_src_sampler_2_handle : nir_tex_src_sampler_handle;
   }

   int tex_src_idx = nir_tex_instr_src_index(tex, ref ? nir_tex_src_texture_2_deref : nir_tex_src_texture_deref);
   if (tex_src_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);
      nir_def *bindless = build_bindless(dev, b, deref, 0, shader, layout,
                                         read_only_input_attachments,
                                         dynamic_renderpass,
                                         &descriptor_valid);
      nir_src_rewrite(&tex->src[tex_src_idx].src, bindless);
      tex->src[tex_src_idx].src_type = ref ? nir_tex_src_texture_2_handle : nir_tex_src_texture_handle;

      /* for the input attachment case: */
      if (!nir_def_is_intrinsic(bindless))
         tex->src[tex_src_idx].src_type = nir_tex_src_texture_offset;
   }

   if (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      lower_tex_texel_buffer_to_image(b, tex, tex_src_idx, dev, shader);
   }

   if (!descriptor_valid)
      tex->can_speculate = false;

   return true;
}

static bool
lower_input_attachment(nir_builder *b, nir_tex_instr *tex,
                       struct tu_shader *shader,
                       const struct tu_pipeline_layout *layout,
                       uint32_t read_only_input_attachments,
                       bool dynamic_renderpass)
{
   if (dynamic_renderpass &&
       ((tex->input_attachment_depth || tex->input_attachment_stencil) ?
        (read_only_input_attachments & 0x1) :
        (read_only_input_attachments & (1u << (tex->texture_index + 1)))))
      return false;

   if (TU_DEBUG(DYNAMIC))
      return false;

   uint32_t idx;
   /* With dynamic renderpasses, we reserve the first two attachments for
    * input attachments without an InputAttachmentIndex, which must be for
    * depth/stencil if they are not read-only, and shift over the rest of
    * the indices.
    */
   if (tex->input_attachment_depth) {
      assert(dynamic_renderpass);
      idx = 0;
   } else if (tex->input_attachment_stencil) {
      assert(dynamic_renderpass);
      idx = 1;
   } else if (dynamic_renderpass) {
      idx = (tex->texture_index + 1) * 2;
      /* D24S8 workaround: stencil of D24S8 will be sampled as uint */
      if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
         idx += 1;
   } else {
      idx = tex->texture_index * 2;
      if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
         idx += 1;
   }

   unsigned offset_range = 1;
   int offset_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   int handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   nir_def *offset = NULL;
   if (offset_idx >= 0) {
      offset = tex->src[offset_idx].src.ssa;
      offset_range = tex->texture_array_size;
      if (offset_range == 0) {
         /* If the array size is unspecified, it comes from the pipeline
          * layout.
          */
         nir_deref_instr *deref =
            nir_src_as_deref(tex->src[handle_idx].src);
         nir_variable *var = nir_deref_instr_get_variable(deref);

         unsigned set = var->data.descriptor_set;
         unsigned binding = var->data.binding;
         const struct tu_descriptor_set_layout *set_layout =
            layout->set[set].layout;
         const struct tu_descriptor_set_binding_layout *bind_layout =
            &set_layout->binding[binding];
         offset_range = bind_layout->array_size;
      }
   }

   /* Record which input attachments are used for tracking feedback loops */
   if (dynamic_renderpass)
      shader->fs.dynamic_input_attachments_used |= (1u << (idx / 2));

   BITSET_SET_RANGE_INSIDE_WORD(b->shader->info.textures_used, idx, (idx + offset_range * 2) - 2);

   nir_def *handle = offset ?
      nir_iadd_imm(b, nir_imul_imm(b, offset, 2), idx) : nir_imm_int(b, idx);

   if (offset_idx >= 0)
      nir_src_rewrite(&tex->src[offset_idx].src, handle);
   else
      nir_tex_instr_add_src(tex, nir_tex_src_texture_offset, handle);

   nir_tex_instr_remove_src(tex, handle_idx);
   tex->texture_index = 0;

   return true;
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, struct tu_device *dev,
          struct tu_shader *shader, const struct tu_pipeline_layout *layout,
          uint32_t read_only_input_attachments, bool dynamic_renderpass)
{
   tex->can_speculate = true;

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
      if (lower_input_attachment(b, tex, shader, layout,
                                 read_only_input_attachments,
                                 dynamic_renderpass))
         return true;
   }

   if (tex->op == nir_texop_block_match_sad_qcom ||
       tex->op == nir_texop_block_match_ssd_qcom ||
       tex->op == nir_texop_sample_weighted_qcom) {
      lower_tex_impl(b, tex, dev, shader, layout, read_only_input_attachments, dynamic_renderpass, false);
      lower_tex_impl(b, tex, dev, shader, layout, read_only_input_attachments, dynamic_renderpass, true);
   } else {
      lower_tex_immutable(dev, shader, layout, b, tex);
      lower_tex_impl(b, tex, dev, shader, layout, read_only_input_attachments, dynamic_renderpass, false);
   }

   return true;
}

struct lower_instr_params {
   struct tu_device *dev;
   struct tu_shader *shader;
   const struct tu_pipeline_layout *layout;
   uint32_t read_only_input_attachments;
   bool dynamic_renderpass;
   struct ir3_const_allocations *const_allocs;
};

static bool
lower_instr(nir_builder *b, nir_instr *instr, void *cb_data)
{
   struct lower_instr_params *params = static_cast<struct lower_instr_params *>(cb_data);
   b->cursor = nir_before_instr(instr);
   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), params->dev, params->shader, params->layout,
                       params->read_only_input_attachments,
                       params->dynamic_renderpass);
   case nir_instr_type_intrinsic:
      return lower_intrinsic(b, nir_instr_as_intrinsic(instr), params->dev,
                             params->shader, params->layout,
                             params->const_allocs);
   default:
      return false;
   }
}

/* Since we always push inline uniforms into constant memory, lower loads of
 * them to load_uniform which turns into constant memory loads.
 */
static bool
lower_inline_ubo(nir_builder *b, nir_intrinsic_instr *intrin, void *cb_data)
{
   if (intrin->intrinsic != nir_intrinsic_load_ubo)
      return false;

   struct lower_instr_params *params = static_cast<struct lower_instr_params *>(cb_data);
   struct tu_shader *shader = params->shader;
   const struct tu_pipeline_layout *layout = params->layout;

   nir_binding binding = nir_chase_binding(intrin->src[0]);

   if (!binding.success)
      return false;

   struct tu_descriptor_set_layout *set_layout = layout->set[binding.desc_set].layout;
   struct tu_descriptor_set_binding_layout *binding_layout =
      &set_layout->binding[binding.binding];

   if (binding_layout->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      return false;

   /* lookup the const offset of the inline UBO */
   struct tu_const_state *const_state = &shader->const_state;

   unsigned base = UINT_MAX;
   unsigned range;
   bool use_load = false;
   bool use_ldg_k =
      params->dev->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk;

   for (unsigned i = 0; i < const_state->num_inline_ubos; i++) {
      if (!const_state->ubos[i].mesh_ring &&
          const_state->ubos[i].base == binding.desc_set &&
          const_state->ubos[i].offset == binding_layout->offset) {
         range = const_state->ubos[i].size_vec4 * 16;
         if (use_ldg_k) {
            base = i * 2;
         } else {
            use_load = const_state->ubos[i].push_address;
            base = const_state->ubos[i].const_offset_vec4 * 4;
         }
         break;
      }
   }

   if (base == UINT_MAX) {
      /* Assume we're loading out-of-bounds from a 0-sized inline uniform
       * filtered out below.
       */
      nir_def_rewrite_uses(&intrin->def,
                               nir_undef(b, intrin->num_components,
                                             intrin->def.bit_size));
      return true;
   }

   nir_def *offset = intrin->src[1].ssa;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *val;

   if (use_load || use_ldg_k) {
      nir_def *base_addr;
      if (use_ldg_k) {
         base_addr = ir3_load_driver_ubo(b, 2,
                                         &params->shader->const_state.inline_uniforms_ubo,
                                         base);
      } else {
         base_addr =
            nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0), .base = base);
      }
      val = nir_load_global_offset(
         b, intrin->num_components, intrin->def.bit_size,
         nir_pack_64_2x32(b, base_addr), offset,
         .access = static_cast<enum gl_access_qualifier>(
            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
         .align_mul = 16, .align_offset = 0, .range = range);
   } else {
      val =
         nir_load_const_ir3(b, intrin->num_components, intrin->def.bit_size,
                            nir_ishr_imm(b, offset, 2), .base = base);
   }

   nir_def_replace(&intrin->def, val);
   return true;
}

static bool
shader_uses_mesh_ring(nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic ==
                   nir_intrinsic_load_mesh_ring_ir3)
               return true;
         }
      }
   }
   return false;
}

static bool
lower_mesh_ring(nir_builder *b, nir_intrinsic_instr *intrin, void *cb_data)
{
   if (intrin->intrinsic != nir_intrinsic_load_mesh_ring_ir3)
      return false;

   struct lower_instr_params *params = (struct lower_instr_params *) cb_data;
   struct tu_const_state *const_state = &params->shader->const_state;
   unsigned i = const_state->num_inline_ubos - 1;
   assert(const_state->ubos[i].mesh_ring);

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *addr;
   if (params->dev->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk) {
      addr = ir3_load_driver_ubo(b, 2, &const_state->inline_uniforms_ubo, i * 2);
   } else {
      addr = nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0),
                                .base = const_state->ubos[i].const_offset_vec4 * 4);
   }

   nir_def_replace(&intrin->def, addr);
   return true;
}

/* Returns whether we can speculatively access through a Vulkan descriptor.
 * Used for SSBO/UBO accesses, where vtn produces
 * vulkan_resource_index/load_vulkan_descriptor. See build_bindless() for the
 * image case.
 *
 * Instructions using descriptors are all bounds-checked, so they are valid to
 * speculate as long as the descriptor is valid. There are two cases:
 *
 * 1. If the descriptor set is fully bound (i.e. no PARTIALLY_BOUND_BIT), then
 *    all descriptors statically used must be valid. That means the descriptor
 *    and load using the descriptor is free to speculate as long as it
 *    is always in-bounds.
 * 2. If the descriptor set isn't fully bound, the descriptor contents may not
 *    be valid if no shader invocation dynamically executes the access. This
 *    is even true if the access post-dominates the exit, because early
 *    preambles can execute speculative resource access even when there would
 *    be no shader invocations dynamically executed. However it may still be
 *    valid to speculatively prefetch the descriptor, as long as the
 *    descriptor is always in-bounds, since descriptor sets must have memory
 *    backing them if they are statically used.
 */
static bool
can_speculate_resource(nir_def *def,
                       const struct tu_pipeline_layout *layout,
                       bool *can_speculate_descriptor)
{
   *can_speculate_descriptor = false;

   /* We're looking for a pattern like this:
    *
    * %desc_index = vulkan_resource_index %const (desc_set=..., binding=...)
    * %desc_with_offset = load_vulkan_descriptor %desc_index
    * %desc = vec2 %desc_with_offset.x, %desc_with_offset.y
    */
   nir_scalar comp1 = nir_scalar_resolved(def, 0);
   nir_scalar comp2 = nir_scalar_resolved(def, 1);

   if (comp1.def != comp2.def || comp1.comp != 0 || comp2.comp != 1)
      return false;

   nir_instr *instr = nir_def_instr(comp1.def);

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return false;

   nir_instr *resource = nir_def_instr(intr->src[0].ssa);
   if (resource->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *resource_intr = nir_instr_as_intrinsic(resource);
   if (resource_intr->intrinsic != nir_intrinsic_vulkan_resource_index)
      return false;

   unsigned set = nir_intrinsic_desc_set(resource_intr);
   unsigned binding = nir_intrinsic_binding(resource_intr);
   struct tu_descriptor_set_layout *set_layout = layout->set[set].layout;
   struct tu_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   *can_speculate_descriptor =
      can_speculate_descriptor_load(resource_intr->src[0], set_layout,
                                    binding);

   return *can_speculate_descriptor && !bind_layout->partially_bound;
}

static bool
set_speculate_intrinsic(nir_intrinsic_instr *intrin,
                        const struct tu_pipeline_layout *layout)
{
   bool can_speculate = false, can_speculate_descriptor = false;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_uav_ir3:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      can_speculate = can_speculate_resource(intrin->src[0].ssa, layout,
                                             &can_speculate_descriptor);
      break;

   case nir_intrinsic_store_ssbo:
      can_speculate = can_speculate_resource(intrin->src[1].ssa, layout,
                                             &can_speculate_descriptor);
      break;

   default:
      return false;
   }

   if ((intrin->intrinsic == nir_intrinsic_load_ubo ||
        intrin->intrinsic == nir_intrinsic_load_ssbo ||
        intrin->intrinsic == nir_intrinsic_load_uav_ir3 ||
        intrin->intrinsic == nir_intrinsic_get_ssbo_size) &&
       can_speculate) {
      nir_intrinsic_set_access(intrin,
                               static_cast<gl_access_qualifier>(nir_intrinsic_access(intrin) |
                                                                ACCESS_CAN_SPECULATE));
   }

   /* We need to communicate this to descriptor lowering, which happens in a
    * separate pass afterwards and which destroys load_vulkan_descriptor
    * intrinsics. We stuff the information in the pass_flags.
    */
   intrin->instr.pass_flags = can_speculate_descriptor;
   return true;
}

static bool
set_speculate_instr(nir_builder *b, nir_instr *instr, void *cb_data)
{
   struct lower_instr_params *params = static_cast<struct lower_instr_params *>(cb_data);
   if (instr->type == nir_instr_type_intrinsic) {
      return set_speculate_intrinsic(nir_instr_as_intrinsic(instr),
                                     params->layout);
   }

   return false;
}

/* Figure out the range of push constants that we're actually going to push to
 * the shader, and tell the backend to reserve this range when pushing UBO
 * constants.
 */

static void
gather_push_constants(nir_shader *shader, struct tu_shader *tu_shader)
{
   uint32_t min = UINT32_MAX, max = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_push_constant)
               continue;

            uint32_t base = nir_intrinsic_base(intrin);
            uint32_t range = nir_intrinsic_range(intrin);
            min = MIN2(min, base);
            max = MAX2(max, base + range);
         }
      }
   }

   if (min >= max) {
      tu_shader->const_state.push_consts = (struct tu_push_constant_range) {};
      return;
   }

   /* CP_LOAD_STATE OFFSET and NUM_UNIT for SHARED_CONSTS are in units of
    * dwords while loading regular consts is in units of vec4's.
    * So we unify the unit here as dwords for tu_push_constant_range, then
    * we should consider correct unit when emitting.
    *
    * Note there's an alignment requirement of 16 dwords on OFFSET. Expand
    * the range and change units accordingly.
    */
   tu_shader->const_state.push_consts.lo_dwords += (min / 4) / 4 * 4;
   tu_shader->const_state.push_consts.dwords =
      align(max, 16) / 4 - tu_shader->const_state.push_consts.lo_dwords;
}

static bool
shader_uses_push_consts(nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic == nir_intrinsic_load_push_constant)
               return true;
         }
      }
   }
   return false;
}

static bool
tu_lower_io(nir_shader *shader, struct tu_device *dev,
            struct tu_shader *tu_shader,
            const struct ir3_shader_key *ir3_key,
            const struct tu_pipeline_layout *layout,
            uint32_t read_only_input_attachments,
            bool dynamic_renderpass,
            struct ir3_const_allocations *const_allocs)
{
   /* Allocate driver params as early as possible as a workaround for the
    * following case:
    * - CP_DRAW_INDIRECT_MULTI_1_DST_OFF apparently tries to upload consts
    *   even when there are 0 instances.
    * - With zero instances, the draw state for VS constlen is not applied.
    * - constlen therefor uses stale value and if
    *   CP_DRAW_INDIRECT_MULTI_1_DST_OFF is higher than 0x3f - GPU hangs.
    *
    * To not rely on undefined behaviour, we will always allocate enough space
    * to upload driver params.
    */
   /* TU_X_UBO_STATE: indices 1..TU_X_UBO_SLOTS of the stage's uniform buffer
    * state are the by-address buffers' (lower_vulkan_resource_index); the
    * driver's own buffers come after them.
    */
   if (tu_x_ubo_state())
      shader->info.num_ubos = MAX2(shader->info.num_ubos, 1 + TU_X_UBO_SLOTS);

   if (shader->info.stage == MESA_SHADER_VERTEX) {
      uint32_t num_driver_params =
         ir3_nir_scan_driver_consts(dev->compiler, shader, ir3_key, nullptr);
      ir3_alloc_driver_params(const_allocs, &num_driver_params, dev->compiler,
                              shader->info.stage);
   }

   struct tu_const_state *const_state = &tu_shader->const_state;
   const_state->push_consts = (struct tu_push_constant_range) {
      .lo_dwords = 0,
      .dwords = layout->push_constant_size / 4,
      .type = tu_push_consts_type(layout, dev->compiler),
   };

   if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE) {
      gather_push_constants(shader, tu_shader);
   } else if (const_state->push_consts.type ==
            IR3_PUSH_CONSTS_SHARED_PREAMBLE) {
      /* Disable pushing constants for this stage if none were loaded in the
       * shader.  If all stages don't load their declared push constants, as
       * is often the case under zink, then we could additionally skip
       * emitting SP_SHARED_CONSTANT_GFX entirely.
       */
      if (!shader_uses_push_consts(shader))
         const_state->push_consts = (struct tu_push_constant_range) {};
   }

   if (tu_shader->fwmesh_kernel) {   /* the firmware's c0-c3, the first constants (tu_shader_create) */
      const_state->push_consts = (struct tu_push_constant_range) {
         .lo_dwords = 0,
         .dwords = 16,
         .type = IR3_PUSH_CONSTS_PER_STAGE,
      };
   }

   if (const_state->push_consts.type != IR3_PUSH_CONSTS_SHARED) {
      uint32_t offset_align_vec4 = 1;
      if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE)
         offset_align_vec4 = dev->compiler->const_upload_unit;

      unsigned push_consts_vec4 =
         align(DIV_ROUND_UP(const_state->push_consts.dwords, 4),
               dev->compiler->const_upload_unit);

      ir3_const_alloc(const_allocs, IR3_CONST_ALLOC_PUSH_CONSTS,
                      push_consts_vec4, offset_align_vec4);
   }

   bool unknown_dynamic_size = false;
   bool unknown_dynamic_offset = false;
   for (unsigned i = 0; i < layout->num_sets; i++) {
      if (tu_shader->dynamic_descriptor_sizes[i] == -1) {
         unknown_dynamic_size = true;
      } else if (unknown_dynamic_size &&
                 tu_shader->dynamic_descriptor_sizes[i] > 0) {
         /* If there is an unknown size followed by a known size, then we may
          * need to dynamically determine the offset when linking.
          */
         unknown_dynamic_offset = true;
      }
   }

   if (unknown_dynamic_offset) {
      const_state->dynamic_offset_loc =
         const_allocs->max_const_offset_vec4 * 4;
      assert(dev->physical_device->reserved_set_idx >= 0);
      ir3_const_alloc(
         const_allocs, IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET,
         DIV_ROUND_UP(dev->physical_device->reserved_set_idx, 4), 1);
   } else {
      const_state->dynamic_offset_loc = UINT32_MAX;
   }

   /* Reserve space for inline uniforms, so we can always load them from
    * constants and not setup a UBO descriptor for them.
    */
   size_t ldgk_consts = 0;
   bool use_ldg_k =
      dev->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk;
   for (unsigned set = 0; set < layout->num_sets; set++) {
      const struct tu_descriptor_set_layout *desc_layout =
         layout->set[set].layout;

      if (!desc_layout || !desc_layout->has_inline_uniforms)
         continue;

      for (unsigned b = 0; b < desc_layout->binding_count; b++) {
         const struct tu_descriptor_set_binding_layout *binding =
            &desc_layout->binding[b];

         if (binding->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
            continue;
         if (!(binding->shader_stages &
               mesa_to_vk_shader_stage(shader->info.stage)))
            continue;

         if (binding->size == 0)
            continue;

         /* If we don't know the size at compile time due to a variable
          * descriptor count, then with descriptor buffers we cannot know
          * how much space the real inline uniform has. In this case we fall
          * back to pushing the address and using ldg, which is slower than
          * setting up a descriptor but setting up our own descriptor with
          * descriptor_buffer is also painful and has to be done on the GPU
          * and doesn't avoid the UBO getting pushed anyway and faulting if a
          * out-of-bounds access is hidden behind an if and not dynamically
          * executed. Given the small max size, there shouldn't be much reason
          * to use variable size anyway.
          */
         bool push_address = !use_ldg_k && desc_layout->has_variable_descriptors &&
            b == desc_layout->binding_count - 1;

         if (push_address) {
            perf_debug(dev,
                       "falling back to ldg for variable-sized inline "
                       "uniform block");
         }

         assert(const_state->num_inline_ubos < ARRAY_SIZE(const_state->ubos));
         unsigned size_vec4 = push_address ? 1 : DIV_ROUND_UP(binding->size, 16);
         const_state->ubos[const_state->num_inline_ubos++] =
            (struct tu_inline_ubo) {
               .base = set,
               .offset = binding->offset,
               .push_address = push_address,
               .const_offset_vec4 =
                  const_allocs->max_const_offset_vec4 + ldgk_consts,
               .size_vec4 = size_vec4,
            };

         if (!use_ldg_k) {
            ldgk_consts += align(size_vec4, dev->compiler->const_upload_unit);
         }
      }
   }

   if (shader_uses_mesh_ring(shader)) {
      const_state->ubos[const_state->num_inline_ubos++] =
         (struct tu_inline_ubo) {
            .push_address = !use_ldg_k,
            .mesh_ring = true,
            .const_offset_vec4 =
               const_allocs->max_const_offset_vec4 + ldgk_consts,
            .size_vec4 = 1,
         };

      if (!use_ldg_k)
         ldgk_consts += align(1, dev->compiler->const_upload_unit);
   }

   ir3_const_alloc(const_allocs, IR3_CONST_ALLOC_INLINE_UNIFORM_ADDRS, ldgk_consts, 1);

   if (dev->physical_device->compiler_options.enable_ssbo_emulation ||
       (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
        !dev->compiler->info->props.has_resbase)) {
      const_state->num_bindless_base_addresses = layout->num_sets;

      if (dev->physical_device->reserved_set_idx >= 0) {
         const_state->num_bindless_base_addresses =
            MAX2(layout->num_sets,
                 static_cast<unsigned>(dev->physical_device->reserved_set_idx) + 1);
      }

      if (!dev->compiler->info->props.load_shader_consts_via_preamble) {
         ir3_const_alloc(const_allocs, IR3_CONST_ALLOC_BINDLESS_BASE_ADDRS,
                         DIV_ROUND_UP(const_state->num_bindless_base_addresses * 2, 4), 1);
         const_state->bindless_base_const_offset_vec4 =
            const_allocs->consts[IR3_CONST_ALLOC_BINDLESS_BASE_ADDRS].offset_vec4;
      }
   }

   struct lower_instr_params params = {
      .dev = dev,
      .shader = tu_shader,
      .layout = layout,
      .read_only_input_attachments = read_only_input_attachments,
      .dynamic_renderpass = dynamic_renderpass,
      .const_allocs = const_allocs,
   };

   bool progress = false;
   if (const_state->num_inline_ubos) {
      progress |= nir_shader_intrinsics_pass(shader, lower_inline_ubo,
                                               nir_metadata_none,
                                               &params);
      progress |= nir_shader_intrinsics_pass(shader, lower_mesh_ring,
                                             nir_metadata_control_flow,
                                             &params);
   }

   progress |= nir_shader_instructions_pass(shader,
                                            set_speculate_instr,
                                            nir_metadata_none,
                                            &params);

   progress |= nir_shader_instructions_pass(shader,
                                            lower_instr,
                                            nir_metadata_none,
                                            &params);

   /* Remove now-unused variables so that when we gather the shader info later
    * they won't be counted.
    */

   if (progress)
      nir_opt_dce(shader);

   progress |=
      nir_remove_dead_variables(shader,
                                nir_var_uniform | nir_var_mem_ubo | nir_var_mem_ssbo,
                                NULL);

   return progress;
}

struct lower_fdm_options {
   unsigned num_views;
   bool adjust_fragcoord;
   bool use_layer;
   bool adjust_gmem_fragcoord;
   bool gmem_depth_stencil;
   uint32_t gmem_input_attachment;
};

static bool
lower_fdm_filter(const nir_instr *instr, const void *data)
{
   const struct lower_fdm_options *options =
      static_cast<const struct lower_fdm_options *>(data);

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   return intrin->intrinsic == nir_intrinsic_load_frag_size ||
      intrin->intrinsic == nir_intrinsic_load_input_attachment_coord ||
      intrin->intrinsic == nir_intrinsic_load_depth_input_attachment_coord ||
      intrin->intrinsic == nir_intrinsic_load_stencil_input_attachment_coord ||
      (intrin->intrinsic == nir_intrinsic_load_frag_coord &&
       options->adjust_fragcoord);
}

static nir_def *
lower_fdm_instr(struct nir_builder *b, nir_instr *instr, void *data)
{
   const struct lower_fdm_options *options =
      static_cast<const struct lower_fdm_options *>(data);

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);

   gl_varying_slot slot = options->use_layer ?
      VARYING_SLOT_LAYER : VARYING_SLOT_VIEW_INDEX;
   nir_variable *layer_var =
      nir_find_variable_with_location(b->shader, nir_var_shader_in,
                                      slot);

   if (layer_var == NULL) {
      layer_var = nir_variable_create(b->shader, nir_var_shader_in,
                                      glsl_int_type(), NULL);
      layer_var->data.location = slot;
      layer_var->data.interpolation = INTERP_MODE_FLAT;
      layer_var->data.driver_location = b->shader->num_inputs++;
   }

   nir_def *layer = nir_load_var(b, layer_var);

   nir_def *view = layer;
   if (options->num_views == 1) {
      /* If FDM is not per-layer, force frag_size/frag_offset to use layer 0.
       */
      view = nir_imm_int(b, 0);
   }

   nir_def *frag_size =
      nir_load_frag_size_ir3(b, view, .range = options->num_views);

   if (intrin->intrinsic == nir_intrinsic_load_frag_coord ||
       intrin->intrinsic == nir_intrinsic_load_input_attachment_coord ||
       intrin->intrinsic == nir_intrinsic_load_depth_input_attachment_coord ||
       intrin->intrinsic == nir_intrinsic_load_stencil_input_attachment_coord) {
      nir_def *frag_offset =
         nir_load_frag_offset_ir3(b, view, .range = options->num_views);
      nir_def *unscaled_coord = nir_load_frag_coord_unscaled_ir3(b);
      nir_def *unscaled_xy = nir_trim_vector(b, unscaled_coord, 2);
      nir_def *xy = unscaled_xy;
      if (options->adjust_fragcoord)
         xy = nir_fmul(b, nir_fsub(b, unscaled_xy, frag_offset), nir_i2f32(b, frag_size));

      if (intrin->intrinsic == nir_intrinsic_load_frag_coord) {
         return nir_vec4(b,
                         nir_channel(b, xy, 0),
                         nir_channel(b, xy, 1),
                         nir_channel(b, unscaled_coord, 2),
                         nir_channel(b, unscaled_coord, 3));
      } else {
         if (options->adjust_fragcoord) {
            /* Calculate fragment coordinates in rendering space. This is the
             * space used to access attachments in GMEM.
             */
            nir_def *gmem_xy = unscaled_xy;
            if (options->adjust_gmem_fragcoord) {
               nir_def *gmem_frag_offset =
                  nir_load_gmem_frag_offset_ir3(b, view, .range = options->num_views);
               nir_def *gmem_frag_scale =
                  nir_load_gmem_frag_scale_ir3(b, view, .range = options->num_views);
               gmem_xy = nir_fadd(b, nir_fmul(b, unscaled_xy, gmem_frag_scale),
                                  gmem_frag_offset);
            }

            /* Select between gmem_xy (the xy coordinates in rendering space) and
             * xy (the xy coordinates in framebuffer space) depending on whether
             * the input attachment is in GMEM or not.
             */
            if (intrin->intrinsic == nir_intrinsic_load_depth_input_attachment_coord ||
                intrin->intrinsic == nir_intrinsic_load_stencil_input_attachment_coord) {
               if (options->gmem_depth_stencil)
                  xy = gmem_xy;
            } else {
               unsigned base = nir_intrinsic_base(intrin);
               nir_def *offset = intrin->src[0].ssa;
               nir_def *is_gmem =
                  nir_i2b(b, nir_iand(b, nir_ishr(b, nir_imm_int(b, options->gmem_input_attachment >> base), offset),
                                      nir_imm_int(b, 1)));
               xy = nir_bcsel(b, is_gmem, gmem_xy, xy);
            }
         }

         xy = nir_f2i32(b, xy);
         return nir_vec3(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                         layer);
      }
   }

   assert(intrin->intrinsic == nir_intrinsic_load_frag_size);
   return frag_size;
}

static bool
tu_nir_lower_fdm(nir_shader *shader, const struct lower_fdm_options *options)
{
   return nir_shader_lower_instructions(shader, lower_fdm_filter,
                                        lower_fdm_instr,
                                        const_cast<struct lower_fdm_options *>(options));
}

static bool
lower_ssbo_descriptor_instr(nir_builder *b, nir_intrinsic_instr *intrin,
                            void *cb_data)
{
   struct tu_device *dev = static_cast<struct tu_device *>(cb_data);

   /* Descriptor index has to be adjusted in the following cases:
    *  - isam loads, when the 16-bit descriptor cannot also be used for 32-bit
    *    loads -- next-index descriptor will be able to do that;
    *  - 8-bit SSBO loads and stores -- next-index descriptor is dedicated to
    *    storage accesses of that size.
    */
   if ((dev->physical_device->info->props.storage_16bit &&
        !dev->physical_device->info->props.has_isam_v &&
        intrin->intrinsic == nir_intrinsic_load_ssbo &&
        (nir_intrinsic_access(intrin) & ACCESS_CAN_REORDER) &&
        intrin->def.bit_size > 16) ||
       (dev->physical_device->info->props.storage_8bit &&
        ((intrin->intrinsic == nir_intrinsic_load_ssbo && intrin->def.bit_size == 8) ||
         (intrin->intrinsic == nir_intrinsic_store_ssbo && intrin->src[0].ssa->bit_size == 8)))) {
      unsigned buffer_src;
      if (intrin->intrinsic == nir_intrinsic_store_ssbo) {
         /* This has the value first */
         buffer_src = 1;
      } else {
         buffer_src = 0;
      }

      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *buffer = intrin->src[buffer_src].ssa;
      assert(nir_def_is_intrinsic(buffer));
      nir_intrinsic_instr *bindless =
         nir_def_as_intrinsic(buffer);
      assert(bindless->intrinsic == nir_intrinsic_bindless_resource_ir3);
      nir_def *descriptor_idx = bindless->src[0].ssa;
      descriptor_idx = nir_iadd_imm(b, descriptor_idx, 1);
      nir_def *new_buffer =
         nir_bindless_resource_ir3(b, 32, descriptor_idx,
                                   .desc_set = nir_intrinsic_desc_set(bindless),
                                   .access = nir_intrinsic_access(bindless));
      nir_src_rewrite(&intrin->src[buffer_src], new_buffer);

      return true;
   }

   return false;
}

static bool
tu_nir_lower_ssbo_descriptor(nir_shader *shader,
                             struct tu_device *dev)
{
   return nir_shader_intrinsics_pass(shader, lower_ssbo_descriptor_instr,
                                     nir_metadata_control_flow,
                                     dev);
}

static nir_def *
build_ssbo_size(nir_builder *b, nir_def *desc, struct tu_device *dev, struct tu_shader *shader)
{
   nir_def *encoded_data = build_encoded_buffer_size(b, desc, dev, shader);
   nir_def *encoded_data_lo = nir_channel(b, encoded_data, 0);
   nir_def *encoded_data_hi = nir_channel(b, encoded_data, 1);

   nir_def *size_lo = nir_ishr_imm(b, encoded_data_lo, 6);
   nir_def *size_hi = nir_ishl_imm(b, encoded_data_hi, 20);

   return nir_ior(b, size_lo, size_hi);
}

struct lower_ssbo_address_size_state {
   struct tu_device *dev;
   struct tu_shader *shader;
};

static bool
lower_ssbo_address_size(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo_address:
   case nir_intrinsic_get_ssbo_size:
      break;
   default:
      return false;
   }

   auto state = static_cast<const lower_ssbo_address_size_state *>(data);
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic == nir_intrinsic_load_ssbo_address) {
      nir_def *base = nir_pack_64_2x32(b, load_descriptor_dwords(b, nir_get_io_index_src(intr)->ssa, state->dev,
                                                                 state->shader, FDL6_EMULATED_SSBO_ADDR_DWORD, 2));
      nir_def *offset = intr->src[1].ssa;

      nir_foreach_use_safe (use, &intr->def) {
         nir_instr *use_instr = nir_src_use_instr(use);
         b->cursor = nir_before_instr(use_instr);

         nir_intrinsic_instr *use_intr = nir_instr_as_intrinsic(use_instr);

         switch (use_intr->intrinsic) {
         case nir_intrinsic_global_atomic:
         case nir_intrinsic_global_atomic_swap: {
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, offset));
            nir_src_rewrite(nir_get_io_offset_src(use_intr), addr);
            break;
         }
         case nir_intrinsic_load_global: {
            nir_def *load = nir_load_global_offset(
               b, use_intr->def.num_components, use_intr->def.bit_size, base,
               offset, .access = nir_intrinsic_access(use_intr));
            nir_def_replace(&use_intr->def, load);
            break;
         }
         case nir_intrinsic_store_global: {
            nir_store_global_offset(b, nir_get_io_data_src(use_intr)->ssa, base, offset,
                                    .access = nir_intrinsic_access(use_intr));
            nir_instr_remove(use_instr);
            break;
         }
         default:
            UNREACHABLE("unexpected use of @load_ssbo_address");
         }
      }
   } else {
      nir_def *ssbo_size = build_ssbo_size(b, nir_get_io_index_src(intr)->ssa, state->dev, state->shader);
      nir_def_replace(&intr->def, ssbo_size);
   }

   return true;
}

static bool
tu_nir_lower_ssbo_address_size(
   nir_shader *shader, const struct lower_ssbo_address_size_state *state)
{
   return nir_shader_intrinsics_pass(shader, lower_ssbo_address_size,
                                     nir_metadata_control_flow,
                                     const_cast<struct lower_ssbo_address_size_state *>(state));
}

struct lower_fdm_state {
   nir_variable *layer_var;
   nir_variable *viewport_var;
};

static bool
lower_layered_fdm_instr(nir_builder *b, nir_intrinsic_instr *intrin,
                        void *cb)
{
   struct lower_fdm_state *state = static_cast<struct lower_fdm_state *>(cb);
   if (intrin->intrinsic != nir_intrinsic_store_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
   if (!nir_deref_mode_is(deref, nir_var_shader_out))
       return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (var != state->layer_var)
      return false;

   /* Ok, we've finally got a store to gl_Layer. Mirror a store to
    * gl_ViewportIndex.
    */
   if (!state->viewport_var) {
      state->viewport_var =
         nir_create_variable_with_location(b->shader,
                                           nir_var_shader_out,
                                           VARYING_SLOT_VIEWPORT,
                                           glsl_int_type());
      state->viewport_var->data.interpolation = INTERP_MODE_FLAT;
   }

   b->cursor = nir_after_instr(&intrin->instr);
   nir_store_var(b, state->viewport_var, intrin->src[1].ssa, 0x1);
   return true;
}

static bool
tu_nir_lower_layered_fdm(nir_shader *shader,
                         bool *per_layer_viewport)
{
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(shader);

   /* If viewport is alreay written, there's nothing to do and we will fall
    * back.
    */
   if (shader->info.outputs_written & VARYING_BIT_VIEWPORT) {
      *per_layer_viewport = false;
      return nir_no_progress(entrypoint);
   }

   *per_layer_viewport = true;

   struct lower_fdm_state state = {};

   state.layer_var =
      nir_find_variable_with_location(shader, nir_var_shader_out,
                                      VARYING_SLOT_LAYER);

   /* If layer is never written, it will get the default value of 0 and we can
    * also leave the viewport with the default value of 0.
    */
   if (!state.layer_var)
      return nir_no_progress(entrypoint);

   state.viewport_var =
      nir_find_variable_with_location(shader, nir_var_shader_out,
                                      VARYING_SLOT_VIEWPORT);


   return nir_shader_intrinsics_pass(shader, lower_layered_fdm_instr,
                                     nir_metadata_control_flow, &state);
}

static bool
lower_view_to_zero_filter(const nir_instr *instr, const void *cb)
{
   return instr->type == nir_instr_type_intrinsic;
}

static nir_def *
lower_view_to_zero(nir_builder *b, nir_instr *instr, void *cb)
{
   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   if (intrin->intrinsic != nir_intrinsic_load_view_index)
      return NULL;

   return nir_imm_int(b, 0);
}

static bool
tu_nir_lower_view_to_zero(nir_shader *shader)
{
   return nir_shader_lower_instructions(shader, lower_view_to_zero_filter,
                                        lower_view_to_zero, NULL);
}

static bool
lower_alpha_to_coverage(nir_shader *shader)
{
   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(shader));
   b.cursor = nir_before_cf_list(&nir_shader_get_entrypoint(shader)->body);
   nir_def *a2c_enabled =
      nir_ine_imm(&b, nir_load_alpha_to_coverage_enable_ir3(&b), 0);

   NIR_PASS(_, shader, nir_lower_alpha_to_coverage, false, a2c_enabled);
   NIR_PASS(_, shader, tu_nir_lower_demote_samples);

   return true;
}

static void
shared_type_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   unsigned comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = comp_size;
}

static uint32_t
tu_xs_get_immediates_packet_size_dwords(const struct ir3_shader_variant *xs)
{
   const struct ir3_const_state *const_state = ir3_const_state(xs);
   uint32_t base = const_state->allocs.max_const_offset_vec4;
   const struct ir3_imm_const_state *imm_state = &xs->imm_state;
   int32_t size = xs->compiler->info->props.load_shader_consts_via_preamble ?
      0 : DIV_ROUND_UP(imm_state->count, 4);

   /* truncate size to avoid writing constants that shader
    * does not use:
    */
   size = MIN2(size + base, xs->constlen) - base;

   return MAX2(size, 0) * 4;
}

/* We allocate fixed-length substreams for shader state, however some
 * parts of the state may have unbound length. Their additional space
 * requirements should be calculated here.
 */
static uint32_t
tu_xs_get_additional_cs_size_dwords(const struct ir3_shader_variant *xs)
{
   const struct ir3_const_state *const_state = ir3_const_state(xs);

   uint32_t size = tu_xs_get_immediates_packet_size_dwords(xs);

   /* Variable number of UBO upload ranges. */
   size += 4 * const_state->ubo_state.num_enabled;

   /* Variable number of dwords for the primitive map */
   size += xs->input_size;

   size += xs->constant_data_size / 4;

   return size;
}

template <chip CHIP>
void
tu6_emit_xs(struct tu_crb &crb,
            struct tu_device *device,
            mesa_shader_stage stage, /* xs->type, but xs may be NULL */
            const struct ir3_shader_variant *xs,
            const struct tu_pvtmem_config *pvtmem,
            uint64_t binary_iova)
{
   if (!xs) {
      /* shader stage disabled */
      if (CHIP >= A8XX) {
         switch (stage) {
         case MESA_SHADER_VERTEX:
            crb.add(A6XX_SP_VS_BASE());
            break;
         case MESA_SHADER_TESS_CTRL:
            crb.add(A6XX_SP_HS_BASE());
            break;
         case MESA_SHADER_TESS_EVAL:
            crb.add(A6XX_SP_DS_BASE());
            break;
         case MESA_SHADER_GEOMETRY:
            crb.add(A6XX_SP_GS_BASE());
            break;
         case MESA_SHADER_FRAGMENT:
            crb.add(A6XX_SP_PS_BASE());
            break;
         case MESA_SHADER_COMPUTE:
            crb.add(A6XX_SP_CS_BASE());
            break;
         }
      }
      return;
   }

   /* emit program binary & private memory layout
    * binary_iova should be aligned to 1 instrlen unit (128 bytes)
    */

   assert((binary_iova & 0x7f) == 0);
   assert((pvtmem->iova & 0x1f) == 0);

   enum a6xx_threadsize thrsz =
      xs->info.double_threadsize ? THREAD128 : THREAD64;
   switch (stage) {
   case MESA_SHADER_VERTEX:
      crb.add(A6XX_SP_VS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .mergedregs = xs->mergedregs,
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_VS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_VS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_VS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_VS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_VS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_VS_VGS_CNTL(A7XX, 0));
      break;

   case MESA_SHADER_TESS_CTRL:
      crb.add(A6XX_SP_HS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_HS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_HS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_HS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_HS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_HS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_HS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_HS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_HS_VGS_CNTL(A7XX, 0));

      break;

   case MESA_SHADER_TESS_EVAL:
      crb.add(A6XX_SP_DS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_DS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_DS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_DS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_DS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_DS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_DS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_DS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_DS_VGS_CNTL(A7XX, 0));
      break;

   case MESA_SHADER_GEOMETRY:
      crb.add(A6XX_SP_GS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_GS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_GS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_GS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_GS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_GS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_GS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_GS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_GS_VGS_CNTL(A7XX, 0));
      break;

   case MESA_SHADER_FRAGMENT:
      crb.add(A6XX_SP_PS_CNTL_0(
            .halfregfootprint = xs->info.max_half_reg + 1,
            .fullregfootprint = xs->info.max_reg + 1,
            .branchstack = ir3_shader_branchstack_hw(xs), .threadsize = thrsz,
            .varying = xs->total_in != 0, .lodpixmask = xs->need_full_quad,
            /* inoutregoverlap had no effect on perf in anholt's testing:
             * https://gitlab.freedesktop.org/anholt/mesa/-/commits/tu-inout-reg
             */
            .inoutregoverlap = true, .pixlodenable = xs->need_pixlod,
            .earlypreamble = xs->early_preamble,
            .mergedregs = xs->mergedregs, ));
      if (CHIP >= A8XX) {
         crb.add(RB_PS_CNTL(CHIP,
            .pixlodenable = xs->need_pixlod,
            .lodpixmask = xs->need_full_quad,
         ));
      }
      crb.add(A6XX_SP_PS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_PS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_PS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_PS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_PS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_PS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_PS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_PS_VGS_CNTL(A7XX, 0));

      break;

   case MESA_SHADER_COMPUTE:
      thrsz = device->physical_device->info->props.supports_double_threadsize
                 ? thrsz
                 : THREAD128;
      crb.add(A6XX_SP_CS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .threadsize = thrsz,
                                .computerrmodeen = xs->cs.round_robin_mode,
                                .earlypreamble = xs->early_preamble,
                                .mergedregs = xs->mergedregs, ));
      crb.add(A6XX_SP_CS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_CS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_CS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_CS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_CS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_CS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_CS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_CS_VGS_CNTL(A7XX, 0));
      break;

   default:
      UNREACHABLE("bad shader stage");
   }
}
TU_GENX(tu6_emit_xs);

void
tu6_emit_xs_constants(
   struct tu_cs *cs,
   mesa_shader_stage stage, /* xs->type, but xs may be NULL */
   const struct ir3_shader_variant *xs,
   uint64_t binary_iova)
{
   if (!xs)
      return;

   if (cs->device->physical_device->info->chip == A6XX) {
      uint32_t shader_preload_size =
         MIN2(xs->instrlen, cs->device->physical_device->info->props.instr_cache_size);

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 3);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(0) |
                     CP_LOAD_STATE6_0_STATE_TYPE(ST6_SHADER) |
                     CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                     CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                     CP_LOAD_STATE6_0_NUM_UNIT(shader_preload_size));
      tu_cs_emit_qw(cs, binary_iova);
   }

   /* emit immediates */

   const struct ir3_const_state *const_state = ir3_const_state(xs);
   uint32_t base = const_state->allocs.max_const_offset_vec4;
   const struct ir3_imm_const_state *imm_state = &xs->imm_state;
   unsigned immediate_size = tu_xs_get_immediates_packet_size_dwords(xs);

   if (immediate_size > 0) {
      assert(!cs->device->physical_device->info->props.load_shader_consts_via_preamble);
      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 3 + immediate_size);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(base) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                 CP_LOAD_STATE6_0_NUM_UNIT(immediate_size / 4));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));

      tu_cs_emit_array(cs, imm_state->values, immediate_size);
   }

   if (const_state->consts_ubo.idx != -1) {
      uint64_t iova = binary_iova + xs->info.constant_data_offset;
      uint32_t offset = const_state->consts_ubo.idx;

      /* Upload UBO state for the constant data. */
      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 5);
      tu_cs_emit(cs,
                 CP_LOAD_STATE6_0_DST_OFF(offset) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO)|
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                 CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      int size_vec4s = DIV_ROUND_UP(xs->constant_data_size, 16);
      tu_cs_emit_qw(cs,
                    iova |
                    static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32);
   }

   /* emit statically-known FS driver param */
   if (stage == MESA_SHADER_FRAGMENT && const_state->driver_params_ubo.size > 0) {
      uint32_t data[4] = {xs->info.subgroup_size, 0, 0, 0};
      uint32_t size = ARRAY_SIZE(data);

      /* A7XX TODO: Emit data via sub_cs instead of NOP */
      uint64_t iova = tu_cs_emit_data_nop(cs, data, size, 4);
      uint32_t base = const_state->driver_params_ubo.idx;

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 5);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(base) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                 CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      int size_vec4s = DIV_ROUND_UP(size, 4);
      tu_cs_emit_qw(cs, iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32));
   } else if (stage == MESA_SHADER_FRAGMENT && const_state->num_driver_params > 0) {
      uint32_t base =
         const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
      int32_t size = DIV_ROUND_UP(MAX2(const_state->num_driver_params, 4), 4);
      size = MAX2(MIN2(size + base, xs->constlen) - base, 0);

      if (size > 0) {
         tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 3 + 4);
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(base) |
                    CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                    CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                    CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                    CP_LOAD_STATE6_0_NUM_UNIT(size));
         tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
         tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));

         tu_cs_emit(cs, xs->info.subgroup_size);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
      }
   }
}

template <chip CHIP>
static void
tu6_emit_cs_config(struct tu_cs *cs,
                   const struct ir3_shader_variant *v,
                   const struct tu_pvtmem_config *pvtmem,
                   uint64_t binary_iova)
{
   bool shared_consts_enable =
      ir3_const_state(v)->push_consts_type == IR3_PUSH_CONSTS_SHARED;

   with_crb (cs) {
      /* A6XX: SP_UPDATE_CNTL must happen before HLSQ_SHARED_CONSTS(), see tu6_emit_program_config */
      crb.add(SP_UPDATE_CNTL(CHIP, .cs_state = true, .cs_uav = true,
                             .cs_shared_const = CHIP == A6XX));

      tu6_emit_shared_consts_enable<CHIP>(crb, shared_consts_enable);
      tu6_emit_xs_config<CHIP>(crb, { .cs = v });
      tu6_emit_xs<CHIP>(crb, cs->device, MESA_SHADER_COMPUTE, v, pvtmem, binary_iova);
   }
   tu6_emit_xs_constants(cs, MESA_SHADER_COMPUTE, v, binary_iova);

   tu_crb crb = cs->crb(0);

   uint32_t shared_size = MAX2((static_cast<int>(v->shared_size) - 1) / 1024, 1);
   /* (nx2android) the field has 5 bits (up to 32 KiB; 0 enables all of it). A kernel that declares more shared memory than
    * the device has (two of Kirby Air Riders, 45 KiB each) overflowed into CONSTANTRAMMODE beside it in release builds
    * and asserted in debug builds: all 32 KiB instead, the constant RAM mode as computed.
    */
   if (shared_size > 31) {
      mesa_logw("tu: compute shader %s declares %u bytes of shared memory, the device has %u: all of it enabled",
                v->name ? v->name : "?", v->shared_size, cs->device->physical_device->info->cs_shared_mem_size);
      shared_size = 0;
   }
   enum a6xx_const_ram_mode mode =
      v->constlen > 256 ? CONSTLEN_512 :
      (v->constlen > 192 ? CONSTLEN_256 :
      (v->constlen > 128 ? CONSTLEN_192 : CONSTLEN_128));
   crb.add(
      A6XX_SP_CS_CNTL_1(.shared_size = shared_size, .constantrammode = mode));

   if (CHIP == A6XX && cs->device->physical_device->info->props.has_lpac) {
      crb.add(HLSQ_CS_CTRL_REG1(CHIP, .shared_size = shared_size,
                                .constantrammode = mode));
   }

   uint32_t local_invocation_id =
      ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   uint32_t work_group_id =
      ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID);

   /*
    * Devices that do not support double threadsize take the threadsize from
    * A6XX_SP_PS_WAVE_CNTL_THREADSIZE instead of A6XX_SP_CS_WGE_CNTL_THREADSIZE
    * which is always set to THREAD128.
    */
   enum a6xx_threadsize thrsz = v->info.double_threadsize ? THREAD128 : THREAD64;
   enum a6xx_threadsize thrsz_cs = cs->device->physical_device->info->props
      .supports_double_threadsize ? thrsz : THREAD128;
   if (CHIP == A6XX) {
      crb.add(SP_CS_CONST_CONFIG_0(CHIP, .wgidconstid = work_group_id,
                                        .wgsizeconstid = regid(63, 0),
                                        .wgoffsetconstid = regid(63, 0),
                                        .localidregid = local_invocation_id));
      crb.add(SP_CS_WGE_CNTL(CHIP, .linearlocalidregid = regid(63, 0),
                                  .threadsize = thrsz_cs));

      if (!cs->device->physical_device->info->props.supports_double_threadsize) {
         crb.add(SP_PS_WAVE_CNTL(CHIP, .threadsize = thrsz));
      }

      if (cs->device->physical_device->info->props.has_lpac) {
         crb.add(A6XX_SP_CS_WIE_CNTL_0(.wgidconstid = work_group_id,
                                        .wgsizeconstid = regid(63, 0),
                                        .wgoffsetconstid = regid(63, 0),
                                        .localidregid = local_invocation_id));
         crb.add(SP_CS_WIE_CNTL_1(CHIP, .linearlocalidregid = regid(63, 0),
                                  .threadsize = thrsz));
      }
   } else {
      unsigned tile_height = (v->local_size[1] % 8 == 0)   ? 3
                             : (v->local_size[1] % 4 == 0) ? 5
                             : (v->local_size[1] % 2 == 0) ? 9
                                                           : 17;
      crb.add(SP_CS_WGE_CNTL(CHIP, .linearlocalidregid = regid(63, 0),
                             .threadsize = thrsz_cs,
                             .workgrouprastorderzfirsten = true,
                             .wgtilewidth = 4, .wgtileheight = tile_height));

      crb.add(SP_PS_WAVE_CNTL(CHIP, .threadsize = THREAD64));

      crb.add(A6XX_SP_CS_WIE_CNTL_0(.wgidconstid = work_group_id,
                                    .wgsizeconstid = regid(63, 0),
                                    .wgoffsetconstid = regid(63, 0),
                                    .localidregid = local_invocation_id));

      crb.add(SP_CS_WIE_CNTL_1(
         CHIP, .linearlocalidregid = regid(63, 0), .threadsize = thrsz_cs,
         .workitemrastorder = v->cs.force_linear_dispatch
                                 ? WORKITEMRASTORDER_LINEAR
                                 : WORKITEMRASTORDER_TILED));

      crb.add(SP_CS_HYSTERESIS(CHIP, 0)); // Sometimes is 0x08000000
   }
}

#define TU6_EMIT_VFD_DEST_MAX_DWORDS (MAX_VERTEX_ATTRIBS + 2)

template <chip CHIP>
static void
tu6_emit_vfd_dest(struct tu_cs *cs,
                  const struct ir3_shader_variant *vs)
{
   int32_t input_for_attr[MAX_VERTEX_ATTRIBS];

   for (unsigned i = 0; i < MAX_VERTEX_ATTRIBS; i++)
      input_for_attr[i] = -1;

   for (unsigned i = 0; i < vs->inputs_count; i++) {
      if (vs->inputs[i].sysval || vs->inputs[i].regid == regid(63, 0))
         continue;

      assert(vs->inputs[i].slot >= VERT_ATTRIB_GENERIC0);
      unsigned loc = vs->inputs[i].slot - VERT_ATTRIB_GENERIC0;
      input_for_attr[loc] = i;
   }

   /* TU_X_MESH (experiment, the Adreno 830's firmware mesh path: nx2android docs/ADRENO830_MESH.md): the vertex stage decodes the
    * mesh outputs the firmware leaves on chip, so nothing is fetched (Qualcomm's driver: FETCH_CNT 0, PC_VS_INPUT_CNTL.INSTR_CNT 0)
    */
   const bool x_mesh = vs->shader_options.fwmesh_vs || getenv("TU_X_MESH") != NULL;
   tu_cs_emit_regs(cs,
                   A6XX_VFD_CNTL_0(
                     .fetch_cnt = x_mesh ? 0 : vs->attr_in, /* decode_cnt for binning pass ? */
                     .decode_cnt = vs->attr_in));

   if (CHIP >= A8XX) {
      const uint32_t vertexid_regid =
            ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
      const uint32_t instanceid_regid =
            ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);
      const uint32_t viewid_regid =
            ir3_find_sysval_regid(vs, SYSTEM_VALUE_VIEW_INDEX);

      unsigned sideband_count =
         (vertexid_regid != INVALID_REG) +
         (instanceid_regid != INVALID_REG) +
         (viewid_regid != INVALID_REG);

      tu_cs_emit_regs(cs, PC_VS_INPUT_CNTL(CHIP,
         .instr_cnt = x_mesh ? 0 : vs->attr_in,
         .sideband_cnt = sideband_count,
      ));
   }

   if (vs->attr_in)
      tu_cs_emit_pkt4(cs, REG_A6XX_VFD_DEST_CNTL_INSTR(0), vs->attr_in);

   for (unsigned i = 0; i < vs->attr_in; i++) {
      if (input_for_attr[i] >= 0) {
            unsigned input_idx = input_for_attr[i];
            tu_cs_emit(cs, A6XX_VFD_DEST_CNTL_INSTR(0,
                             .writemask = vs->inputs[input_idx].compmask,
                             .regid = vs->inputs[input_idx].regid).value);
      } else {
            tu_cs_emit(cs, A6XX_VFD_DEST_CNTL_INSTR(0,
                             .writemask = 0,
                             .regid = regid(63, 0)).value);
      }
   }
}

static enum a6xx_tex_prefetch_cmd
tu6_tex_opc_to_prefetch_cmd(opc_t tex_opc)
{
   switch (tex_opc) {
   case OPC_SAM:
      return TEX_PREFETCH_SAM;
   default:
      UNREACHABLE("Unknown tex opc for prefeth cmd");
   }
}

template <chip CHIP>
static void
tu6_emit_fs_inputs(struct tu_cs *cs, const struct ir3_shader_variant *fs)
{
   uint32_t face_regid, coord_regid, zwcoord_regid, samp_id_regid;
   uint32_t ij_regid[IJ_COUNT];
   uint32_t smask_in_regid, shading_rate_regid;

   bool sample_shading = fs->sample_shading;
   bool enable_varyings = fs->total_in > 0;

   samp_id_regid   = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_ID);
   smask_in_regid  = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
   face_regid      = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE);
   coord_regid     = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_COORD);
   zwcoord_regid   = VALIDREG(coord_regid) ? coord_regid + 2 : regid(63, 0);
   shading_rate_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_SHADING_RATE);
   for (unsigned i = 0; i < ARRAY_SIZE(ij_regid); i++)
      ij_regid[i] = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + i);

   if (fs->num_sampler_prefetch > 0) {
      /* FS prefetch reads coordinates from r0.x */
      assert(!VALIDREG(ij_regid[fs->prefetch_bary_type]) ||
             ij_regid[fs->prefetch_bary_type] == regid(0, 0));
   }

   tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL, 1 + fs->num_sampler_prefetch);
   tu_cs_emit(cs, A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_COUNT(fs->num_sampler_prefetch) |
                     COND(CHIP >= A7XX, A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_CONSTSLOTID(0x1ff)) |
                     COND(CHIP >= A7XX, A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_CONSTSLOTID4COORD(0x1ff)) |
                     COND(!VALIDREG(ij_regid[IJ_PERSP_PIXEL]),
                          A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_IJ_WRITE_DISABLE) |
                     COND(fs->prefetch_end_of_quad,
                          A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_ENDOFQUAD));
   for (int i = 0; i < fs->num_sampler_prefetch; i++) {
      const struct ir3_sampler_prefetch *prefetch = &fs->sampler_prefetch[i];
      tu_cs_emit(
         cs, SP_PS_INITIAL_TEX_LOAD_CMD(
                CHIP, i, .src = prefetch->src, .samp_id = prefetch->samp_id,
                .tex_id = prefetch->tex_id, .dst = prefetch->dst,
                .wrmask = prefetch->wrmask, .half = prefetch->half_precision,
                .bindless = prefetch->bindless,
                .cmd = tu6_tex_opc_to_prefetch_cmd(prefetch->tex_opc), ).value);
   }

   if (fs->num_sampler_prefetch > 0) {
      tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_INITIAL_TEX_INDEX_CMD(0), fs->num_sampler_prefetch);
      for (int i = 0; i < fs->num_sampler_prefetch; i++) {
         const struct ir3_sampler_prefetch *prefetch = &fs->sampler_prefetch[i];
         tu_cs_emit(cs,
                    A6XX_SP_PS_INITIAL_TEX_INDEX_CMD_SAMP_ID(prefetch->samp_bindless_id) |
                    A6XX_SP_PS_INITIAL_TEX_INDEX_CMD_TEX_ID(prefetch->tex_bindless_id));
      }
   }

   tu_cs_emit_regs(cs,
      SP_LB_PARAM_LIMIT(CHIP,
         .primallocthreshold =
            cs->device->physical_device->info->props.prim_alloc_threshold),
      SP_REG_PROG_ID_0(CHIP, .faceregid = face_regid,
                         .sampleid = samp_id_regid,
                         .samplemask = smask_in_regid,
                         .centerrhw = ij_regid[IJ_PERSP_CENTER_RHW]),
      SP_REG_PROG_ID_1(CHIP, .ij_persp_pixel = ij_regid[IJ_PERSP_PIXEL],
                         .ij_linear_pixel = ij_regid[IJ_LINEAR_PIXEL],
                         .ij_persp_centroid = ij_regid[IJ_PERSP_CENTROID],
                         .ij_linear_centroid = ij_regid[IJ_LINEAR_CENTROID]),
      SP_REG_PROG_ID_2(CHIP, .ij_persp_sample = ij_regid[IJ_PERSP_SAMPLE],
                         .ij_linear_sample = ij_regid[IJ_LINEAR_SAMPLE],
                         .xycoordregid = coord_regid,
                         .zwcoordregid = zwcoord_regid),
      SP_REG_PROG_ID_3(CHIP, .linelengthregid = 0xfc,
                         .foveationqualityregid = shading_rate_regid), );

   if (CHIP >= A8XX) {
      tu_cs_emit_regs(cs, RB_LB_PARAM_LIMIT(CHIP,
         cs->device->physical_device->info->props.prim_alloc_threshold));
   }

   if (CHIP >= A7XX) {
      uint32_t sysval_regs = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(ij_regid); i++) {
         if (VALIDREG(ij_regid[i])) {
            if (i == IJ_PERSP_CENTER_RHW)
               sysval_regs += 1;
            else
               sysval_regs += 2;
         }
      }

      for (uint32_t sysval : { face_regid, samp_id_regid, smask_in_regid,
                               shading_rate_regid }) {
         if (VALIDREG(sysval))
            sysval_regs += 1;
      }

      for (uint32_t sysval : { coord_regid, zwcoord_regid }) {
         if (VALIDREG(sysval))
            sysval_regs += 2;
      }

      tu_cs_emit_regs(cs, SP_PS_CNTL_1(CHIP,
         .sysval_regs_count = sysval_regs,
         .defer_wave_alloc_dis = true,
         .evict_buf_mode = 1,
      ));
   }

   enum a6xx_threadsize thrsz = fs->info.double_threadsize ? THREAD128 : THREAD64;
   tu_cs_emit_regs(cs, SP_PS_WAVE_CNTL(CHIP, .threadsize = thrsz, .varyings = enable_varyings));

   bool need_size = !cs->device->physical_device->info->props.has_implicit_fragface_fragcoord_ij_linear &&
                    (fs->frag_face || fs->fragcoord_compmask != 0);
   bool need_size_persamp = false;
   if (VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW])) {
      if (sample_shading)
         need_size_persamp = true;
      else
         need_size = true;
   }

   tu_cs_emit_regs(cs,
      GRAS_CL_INTERP_CNTL(CHIP,
         .ij_persp_pixel        = VALIDREG(ij_regid[IJ_PERSP_PIXEL]),
         .ij_persp_centroid     = VALIDREG(ij_regid[IJ_PERSP_CENTROID]),
         .ij_persp_sample       = VALIDREG(ij_regid[IJ_PERSP_SAMPLE]),
         .ij_linear_pixel       = VALIDREG(ij_regid[IJ_LINEAR_PIXEL]) || need_size,
         .ij_linear_centroid    = VALIDREG(ij_regid[IJ_LINEAR_CENTROID]),
         .ij_linear_sample      = VALIDREG(ij_regid[IJ_LINEAR_SAMPLE]) || need_size_persamp,
         .coord_mask            = fs->fragcoord_compmask,
         .faceness              = fs->frag_face,
         .centerrhw             = VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW]),
      )
   );

   tu_cs_emit_regs(cs,
      A6XX_RB_INTERP_CNTL(
         .ij_persp_pixel        = VALIDREG(ij_regid[IJ_PERSP_PIXEL]),
         .ij_persp_centroid     = VALIDREG(ij_regid[IJ_PERSP_CENTROID]),
         .ij_persp_sample       = VALIDREG(ij_regid[IJ_PERSP_SAMPLE]),
         .ij_linear_pixel       = VALIDREG(ij_regid[IJ_LINEAR_PIXEL]) || need_size,
         .ij_linear_centroid    = VALIDREG(ij_regid[IJ_LINEAR_CENTROID]),
         .ij_linear_sample      = VALIDREG(ij_regid[IJ_LINEAR_SAMPLE]) || need_size_persamp,
         .coord_mask            = fs->fragcoord_compmask,
         .interp_en             = enable_varyings,
      ),
      A6XX_RB_PS_INPUT_CNTL(
         .samplemask            = VALIDREG(smask_in_regid),
         .postdepthcoverage     = fs->post_depth_coverage,
         .faceness              = fs->frag_face,
         .sampleid              = VALIDREG(samp_id_regid),
         .fragcoordsamplemode   = sample_shading ? FRAGCOORD_SAMPLE : FRAGCOORD_CENTER,
         .centerrhw             = VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW]),
         .foveation             = VALIDREG(shading_rate_regid),
      ),
   );

   tu_cs_emit_regs(cs,
      A6XX_RB_PS_SAMPLEFREQ_CNTL(sample_shading)
   );

   tu_cs_emit_regs(cs,
      GRAS_LRZ_PS_INPUT_CNTL(CHIP,
         .sampleid              = VALIDREG(samp_id_regid),
         .fragcoordsamplemode   = sample_shading ? FRAGCOORD_SAMPLE : FRAGCOORD_CENTER,
      )
   );

   tu_cs_emit_regs(cs,
      A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(sample_shading)
   );

   uint32_t varmask[4] = { 0 };

   for (int i = ir3_next_varying(fs, -1); i < fs->inputs_count;
        i = ir3_next_varying(fs, i)) {
      if (fs->inputs[i].inloc >= fs->total_in)
         continue;

      unsigned loc = fs->inputs[i].inloc;
      for (int j = 0; j < util_last_bit(fs->inputs[i].compmask); j++) {
         uint8_t comploc = loc + j;
         varmask[comploc / 32] |= 1 << (comploc % 32);
      }
   }

   tu_cs_emit_regs(
      cs, VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 0, .dword = ~varmask[0]),
      VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 1, .dword = ~varmask[1]),
      VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 2, .dword = ~varmask[2]),
      VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 3, .dword = ~varmask[3]));

   unsigned primid_loc = ir3_find_input_loc(fs, VARYING_SLOT_PRIMITIVE_ID);
   unsigned viewid_loc = ir3_find_input_loc(fs, VARYING_SLOT_VIEW_INDEX);

   unsigned num_nonpos_var = fs->total_in;
   if (FD_QUIRK(cs->device->physical_device->info, QCTDD08049535_numnonposvar_alignment) &&
       (DIV_ROUND_UP(num_nonpos_var, 4) & 1))
      num_nonpos_var += 4;

   tu_cs_emit_regs(
      cs,
      VPC_PS_CNTL(CHIP, .numnonposvar = num_nonpos_var, .primidloc = primid_loc,
                  .varying = fs && fs->total_in, .viewidloc = viewid_loc));
}

template <chip CHIP>
static void
tu6_emit_fs_outputs(struct tu_cs *cs,
                    const struct ir3_shader_variant *fs)
{
   uint32_t smask_regid, posz_regid, stencilref_regid;

   posz_regid      = ir3_find_output_regid(fs, FRAG_RESULT_DEPTH);
   smask_regid     = ir3_find_output_regid(fs, FRAG_RESULT_SAMPLE_MASK);
   stencilref_regid = ir3_find_output_regid(fs, FRAG_RESULT_STENCIL);

   int output_reg_count = 0;
   uint32_t fragdata_regid[8];
   uint32_t fragdata_aliased_components = 0;

   assert(!fs->color0_mrt);
   for (uint32_t i = 0; i < ARRAY_SIZE(fragdata_regid); i++) {
      int output_idx =
         ir3_find_output(fs, static_cast<gl_varying_slot>(FRAG_RESULT_DATA0 + i));

      if (output_idx < 0) {
         fragdata_regid[i] = INVALID_REG;
         continue;
      }

      const struct ir3_shader_output *fragdata = &fs->outputs[output_idx];
      fragdata_regid[i] = ir3_get_output_regid(fragdata);

      if (VALIDREG(fragdata_regid[i]) || fragdata->aliased_components) {
         /* An invalid reg is only allowed if all components are aliased. */
         assert(VALIDREG(fragdata_regid[i] ||
                         fragdata->aliased_components == 0xf));

         output_reg_count = i + 1;
         fragdata_aliased_components |= fragdata->aliased_components
                                        << (i * 4);
      }
   }

   tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_OUTPUT_CNTL, 1);
   tu_cs_emit(cs, A6XX_SP_PS_OUTPUT_CNTL_DEPTH_REGID(posz_regid) |
                  A6XX_SP_PS_OUTPUT_CNTL_SAMPMASK_REGID(smask_regid) |
                  A6XX_SP_PS_OUTPUT_CNTL_STENCILREF_REGID(stencilref_regid) |
                  COND(fs->dual_src_blend, A6XX_SP_PS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE));

   /* There is no point in having component enabled which is not written
    * by the shader. Per VK spec it is an UB, however a few apps depend on
    * attachment not being changed if FS doesn't have corresponding output.
    */
   uint32_t fs_render_components = 0;

   if (output_reg_count > 0)
      tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_OUTPUT_REG(0), output_reg_count);
   for (uint32_t i = 0; i < output_reg_count; i++) {
      tu_cs_emit(cs, A6XX_SP_PS_OUTPUT_REG_REGID(fragdata_regid[i]) |
                     (COND(fragdata_regid[i] & HALF_REG_ID,
                           A6XX_SP_PS_OUTPUT_REG_HALF_PRECISION)));

      if (VALIDREG(fragdata_regid[i]) ||
                   (fragdata_aliased_components & (0xf << (i * 4)))) {
         fs_render_components |= 0xf << (i * 4);
      }
   }

   tu_cs_emit_regs(cs,
                   A6XX_SP_PS_OUTPUT_MASK(.dword = fs_render_components));

   if (CHIP >= A7XX) {
      tu_cs_emit_regs(
         cs,
         SP_PS_OUTPUT_CONST_CNTL(CHIP,
               .enabled = fragdata_aliased_components != 0),
         SP_PS_OUTPUT_CONST_MASK(CHIP, .dword = fragdata_aliased_components));
   } else {
      assert(fragdata_aliased_components == 0);
   }

   tu_cs_emit_pkt4(cs, REG_A6XX_RB_PS_OUTPUT_CNTL, 1);
   tu_cs_emit(cs, COND(fs->writes_pos, A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_Z) |
                  COND(fs->writes_smask, A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_SAMPMASK) |
                  COND(fs->writes_stencilref, A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_STENCILREF) |
                  COND(fs->dual_src_blend, A6XX_RB_PS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE));

   tu_cs_emit_regs(cs,
                   A6XX_RB_PS_OUTPUT_MASK(.dword = fs_render_components));
}

template <chip CHIP>
void
tu6_emit_vs(struct tu_cs *cs,
            const struct ir3_shader_variant *vs,
            uint32_t view_mask)
{
   bool multi_pos_output = vs->multi_pos_output;

   uint32_t multiview_views = util_logbase2(view_mask) + 1;
   struct fd_reg_pair multiview_cntl = PC_STEREO_RENDERING_CNTL(CHIP,
      .enable = view_mask,
      .disablemultipos = !multi_pos_output,
      .views = multiview_views,
   );

   /* Copy what the blob does here. This will emit an extra 0x3f
    * CP_EVENT_WRITE when multiview is disabled. I'm not exactly sure what
    * this is working around yet.
    */
   if (cs->device->physical_device->info->props.has_cp_reg_write) {
      tu_cs_emit_pkt7(cs, CP_REG_WRITE, 3);
      tu_cs_emit(cs, CP_REG_WRITE_0_TRACKER(UNK_EVENT_WRITE));
      tu_cs_emit(cs, multiview_cntl.reg);
   } else {
      tu_cs_emit_pkt4(cs, multiview_cntl.reg, 1);
   }
   tu_cs_emit(cs, multiview_cntl.value);

   tu_cs_emit_regs(cs, A6XX_VFD_STEREO_RENDERING_CNTL(
      .enable = view_mask,
      .disablemultipos = !multi_pos_output,
      .views = multiview_views,
   ));

   if (view_mask &&
       cs->device->physical_device->info->props.supports_multiview_mask) {
      tu_cs_emit_regs(cs, PC_STEREO_RENDERING_VIEWMASK(CHIP, view_mask));
   }

   if (CHIP >= A7XX) {
      tu_cs_emit_regs(cs, VPC_STEREO_RENDERING_CNTL(CHIP,
         .enable = view_mask,
         .disablemultipos = !multi_pos_output,
         .views = multiview_views,
      ));

      tu_cs_emit_regs(cs, VPC_STEREO_RENDERING_VIEWMASK(CHIP, view_mask));
   }

   tu6_emit_vfd_dest<CHIP>(cs, vs);

   const uint32_t vertexid_regid =
         ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
   const uint32_t instanceid_regid =
         ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);

   /* Note: we currently don't support multiview with tess or GS. If we did,
    * and the HW actually works, then we'd have to somehow share this across
    * stages. Note that the blob doesn't support this either.
    */
   const uint32_t viewid_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_VIEW_INDEX);

   const uint32_t vs_primitiveid_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_PRIMITIVE_ID);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_1, 1);
   tu_cs_emit(cs, A6XX_VFD_CNTL_1_REGID4VTX(vertexid_regid) |
                  A6XX_VFD_CNTL_1_REGID4INST(instanceid_regid) |
                  A6XX_VFD_CNTL_1_REGID4PRIMID(vs_primitiveid_regid) |
                  A6XX_VFD_CNTL_1_REGID4VIEWID(viewid_regid));
}
TU_GENX(tu6_emit_vs);

template <chip CHIP>
void
tu6_emit_hs(struct tu_cs *cs,
            const struct ir3_shader_variant *hs)
{
   const uint32_t hs_rel_patch_regid =
         ir3_find_sysval_regid(hs, SYSTEM_VALUE_REL_PATCH_ID_IR3);
   const uint32_t hs_invocation_regid =
         ir3_find_sysval_regid(hs, SYSTEM_VALUE_TCS_HEADER_IR3);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_2, 1);
   tu_cs_emit(cs, A6XX_VFD_CNTL_2_REGID_HSRELPATCHID(hs_rel_patch_regid) |
                  A6XX_VFD_CNTL_2_REGID_INVOCATIONID(hs_invocation_regid));
}
TU_GENX(tu6_emit_hs);

template <chip CHIP>
void
tu6_emit_ds(struct tu_cs *cs,
            const struct ir3_shader_variant *ds)
{
   const uint32_t ds_rel_patch_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_REL_PATCH_ID_IR3);
   const uint32_t tess_coord_x_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_TESS_COORD);
   const uint32_t tess_coord_y_regid = VALIDREG(tess_coord_x_regid) ?
         tess_coord_x_regid + 1 :
         regid(63, 0);
   const uint32_t ds_primitiveid_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_PRIMITIVE_ID);
   const uint32_t viewid_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_VIEW_INDEX);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_3, 2);
   tu_cs_emit(cs, A6XX_VFD_CNTL_3_REGID_DSRELPATCHID(ds_rel_patch_regid) |
                  A6XX_VFD_CNTL_3_REGID_TESSX(tess_coord_x_regid) |
                  A6XX_VFD_CNTL_3_REGID_TESSY(tess_coord_y_regid) |
                  A6XX_VFD_CNTL_3_REGID_DSPRIMID(ds_primitiveid_regid));
   tu_cs_emit(cs, A6XX_VFD_CNTL_4_REGID_DSVIEWID(viewid_regid)); /* VFD_CNTL_4 */
}
TU_GENX(tu6_emit_ds);

static enum a6xx_tess_output
primitive_to_tess(enum mesa_prim primitive) {
   switch (primitive) {
   case MESA_PRIM_POINTS:
      return TESS_POINTS;
   case MESA_PRIM_LINE_STRIP:
      return TESS_LINES;
   case MESA_PRIM_TRIANGLE_STRIP:
      return TESS_CW_TRIS;
   default:
      UNREACHABLE("");
   }
}

template <chip CHIP>
void
tu6_emit_gs(struct tu_cs *cs,
            const struct ir3_shader_variant *gs)
{
   const uint32_t gsheader_regid =
         ir3_find_sysval_regid(gs, SYSTEM_VALUE_GS_HEADER_IR3);
   const uint32_t viewid_regid =
         ir3_find_sysval_regid(gs, SYSTEM_VALUE_VIEW_INDEX);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_5, 1);
   tu_cs_emit(cs, A6XX_VFD_CNTL_5_REGID_GSHEADER(gsheader_regid) |
                  A6XX_VFD_CNTL_5_REGID_GSVIEWID(viewid_regid));

   if (gs) {
      uint32_t vertices_out, invocations;

      vertices_out = gs->gs.vertices_out - 1;
      enum a6xx_tess_output output = primitive_to_tess(static_cast<enum mesa_prim>(gs->gs.output_primitive));
      invocations = gs->gs.invocations - 1;

      uint32_t primitive_cntl =
         PC_GS_PARAM_0(CHIP, .gs_vertices_out = vertices_out,
                                  .gs_invocations = invocations,
                                  .gs_output = output,).value;

      tu_cs_emit_regs(cs, PC_GS_PARAM_0(CHIP, .dword = primitive_cntl));

      if (CHIP >= A7XX) {
         tu_cs_emit_regs(cs, VPC_GS_PARAM_0(CHIP, .dword = primitive_cntl));
      } else {
         tu_cs_emit_regs(cs, VPC_GS_PARAM(CHIP, .dword = 0xff));
      }
   }
}
TU_GENX(tu6_emit_gs);

template <chip CHIP>
void
tu6_emit_fs(struct tu_cs *cs,
            const struct ir3_shader_variant *fs)
{
   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_6, 1);
   tu_cs_emit(cs, COND(fs && fs->reads_primid, A6XX_VFD_CNTL_6_PRIMID4PSEN));

   tu_cs_emit_regs(cs, PC_PS_CNTL(CHIP, .primitiveiden = fs && fs->reads_primid));

   if (CHIP >= A7XX) {
      tu_cs_emit_regs(cs, GRAS_MODE_CNTL(CHIP, 0x2));
   }

   if (fs) {
      tu6_emit_fs_inputs<CHIP>(cs, fs);
      tu6_emit_fs_outputs<CHIP>(cs, fs);
   } else {
      /* TODO: check if these can be skipped if fs is disabled */
      struct ir3_shader_variant dummy_variant = {};
      tu6_emit_fs_inputs<CHIP>(cs, &dummy_variant);
      tu6_emit_fs_outputs<CHIP>(cs, &dummy_variant);
   }
}
TU_GENX(tu6_emit_fs);

template <chip CHIP>
static void
tu6_emit_variant(struct tu_cs *cs,
                 mesa_shader_stage stage,
                 const struct ir3_shader_variant *xs,
                 struct tu_pvtmem_config *pvtmem_config,
                 uint32_t view_mask,
                 uint64_t binary_iova)
{
   if (stage == MESA_SHADER_COMPUTE) {
      tu6_emit_cs_config<CHIP>(cs, xs, pvtmem_config, binary_iova);
      return;
   }

   with_crb(cs) {
      tu6_emit_xs<CHIP>(crb, cs->device, stage, xs, pvtmem_config, binary_iova);
   }

   switch (stage) {
   case MESA_SHADER_VERTEX:
      tu6_emit_vs<CHIP>(cs, xs, view_mask);
      break;
   case MESA_SHADER_TESS_CTRL:
      tu6_emit_hs<CHIP>(cs, xs);
      break;
   case MESA_SHADER_TESS_EVAL:
      tu6_emit_ds<CHIP>(cs, xs);
      break;
   case MESA_SHADER_GEOMETRY:
      tu6_emit_gs<CHIP>(cs, xs);
      break;
   case MESA_SHADER_FRAGMENT:
      tu6_emit_fs<CHIP>(cs, xs);
      break;
   default:
      UNREACHABLE("unknown shader stage");
   }

   tu6_emit_xs_constants(cs, stage, xs, binary_iova);
}

static VkResult
tu_setup_pvtmem(struct tu_device *dev,
                struct tu_shader *shader,
                struct tu_pvtmem_config *config,
                uint32_t pvtmem_bytes,
                bool per_wave)
{
   if (!pvtmem_bytes) {
      memset(config, 0, sizeof(*config));
      return VK_SUCCESS;
   }

   /* There is a substantial memory footprint from private memory BOs being
    * allocated on a per-pipeline basis and it isn't required as the same
    * BO can be utilized by multiple pipelines as long as they have the
    * private memory layout (sizes and per-wave/per-fiber) to avoid being
    * overwritten by other active pipelines using the same BO with differing
    * private memory layouts resulting memory corruption.
    *
    * To avoid this, we create private memory BOs on a per-device level with
    * an associated private memory layout then dynamically grow them when
    * needed and reuse them across pipelines. Growth is done in terms of
    * powers of two so that we can avoid frequent reallocation of the
    * private memory BOs.
    */

   struct tu_pvtmem_bo *pvtmem_bo =
      per_wave ? &dev->wave_pvtmem_bo : &dev->fiber_pvtmem_bo;
   mtx_lock(&pvtmem_bo->mtx);

   if (pvtmem_bo->per_fiber_size < pvtmem_bytes) {
      if (pvtmem_bo->bo)
         tu_bo_finish(dev, pvtmem_bo->bo);

      pvtmem_bo->per_fiber_size =
         util_next_power_of_two(align(pvtmem_bytes, 512));
      /* A8xx (Adreno 830): room for twice the fibers per SP and twice the SP
       * cores the device table gives. With the table's sizes, spilling compute
       * shaders (Ocarina of Time's world load) wrote past the BO into the
       * read-only command streams after it: write permission faults from SP
       * through UCHE, then a hang. */
      const uint32_t a8_scale = dev->physical_device->info->chip >= A8XX ? 2 : 1;
      pvtmem_bo->per_sp_size =
         align(pvtmem_bo->per_fiber_size *
                  dev->physical_device->info->fibers_per_sp * a8_scale,
               1 << 12);
      uint32_t total_size =
         dev->physical_device->info->num_sp_cores * a8_scale * pvtmem_bo->per_sp_size;

      VkResult result = tu_bo_init_new(dev, NULL, &pvtmem_bo->bo, total_size,
                                       TU_BO_ALLOC_INTERNAL_RESOURCE, "pvtmem");
      if (result != VK_SUCCESS) {
         mtx_unlock(&pvtmem_bo->mtx);
         return result;
      }      mesa_logi("tu pvtmem: %s bo iova 0x%" PRIx64 " size %u (per fiber %u, per sp %u, %u sp cores, %u fibers per sp)",
                per_wave ? "per-wave" : "per-fiber", pvtmem_bo->bo->iova, total_size, pvtmem_bo->per_fiber_size, pvtmem_bo->per_sp_size,
                dev->physical_device->info->num_sp_cores, dev->physical_device->info->fibers_per_sp);
   }

   config->per_wave = per_wave;
   config->per_fiber_size = pvtmem_bo->per_fiber_size;
   config->per_sp_size = pvtmem_bo->per_sp_size;

   shader->pvtmem_bo = tu_bo_get_ref(pvtmem_bo->bo);
   config->iova = shader->pvtmem_bo->iova;

   mtx_unlock(&pvtmem_bo->mtx);

   return VK_SUCCESS;
}

static uint64_t
tu_upload_variant(struct tu_cs *cs,
                  const struct ir3_shader_variant *variant)
{
   struct tu_cs_memory memory;

   if (!variant)
      return 0;

   /* this expects to get enough alignment because shaders are allocated first
    * and total size is always aligned correctly
    * note: an assert in tu6_emit_xs_config validates the alignment
    */
   if (tu_cs_alloc(cs, variant->info.size / 4, 1, &memory) != VK_SUCCESS)
      return 0;

   memcpy(memory.map, variant->bin, variant->info.size);
   return memory.iova;
}

static VkResult
tu_upload_shader(struct tu_device *dev,
                 struct tu_shader *shader)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_shader_variant *binning = v ? v->binning : NULL;
   const struct ir3_shader_variant *safe_const = shader->safe_const_variant;
   const struct ir3_shader_variant *safe_const_binning =
      safe_const && v->type == MESA_SHADER_VERTEX ? safe_const->binning : NULL;

   if (v->type == MESA_SHADER_VERTEX && v->stream_output.num_outputs != 0) {
      binning = v;
      safe_const_binning = safe_const;
   }

   uint32_t size = 0;
   if (v->type == MESA_SHADER_VERTEX)
      size += TU6_EMIT_VFD_DEST_MAX_DWORDS;

   const unsigned xs_size = 128;
   const unsigned vpc_size = 64 + (v->stream_output.num_outputs != 0 ? 256 : 0);

   for (auto& variant : {v, binning, safe_const, safe_const_binning}) {
      if (variant) {
         size += xs_size + tu_xs_get_additional_cs_size_dwords(variant);
         size += variant->info.size / 4;
      }
   }

   /* We emit an empty VPC including streamout state in the binning draw state */
   if (binning || v->type == MESA_SHADER_GEOMETRY) {
      size += vpc_size;
      if (safe_const)
         size += vpc_size;
   }

   pthread_mutex_lock(&dev->pipeline_mutex);
   VkResult result = tu_suballoc_bo_alloc(&shader->bo, &dev->pipeline_suballoc,
                                          size * 4, 128);
   pthread_mutex_unlock(&dev->pipeline_mutex);

   if (result != VK_SUCCESS)
      return result;

   uint32_t pvtmem_size = v->pvtmem_size;
   bool per_wave = v->pvtmem_per_wave;

   /* Shader stages that don't expose private memory are not expected to benefit
    * as much from per-wave layout.
    */
   if ((v->type == MESA_SHADER_COMPUTE) && !per_wave)
      perf_debug(dev, "falling back to per-fiber pvtmem layout");

   if (v->binning) {
      pvtmem_size = MAX2(pvtmem_size, shader->variant->binning->pvtmem_size);
      if (!shader->variant->binning->pvtmem_per_wave)
         per_wave = false;
   }

   if (shader->safe_const_variant) {
      pvtmem_size = MAX2(pvtmem_size, shader->safe_const_variant->pvtmem_size);
      if (!shader->safe_const_variant->pvtmem_per_wave)
         per_wave = false;

      if (shader->safe_const_variant->binning) {
         pvtmem_size = MAX2(pvtmem_size, shader->safe_const_variant->binning->pvtmem_size);
         if (!shader->safe_const_variant->binning->pvtmem_per_wave)
            per_wave = false;
      }
   }

   struct tu_pvtmem_config pvtmem_config;

   result = tu_setup_pvtmem(dev, shader, &pvtmem_config, pvtmem_size, per_wave);
   if (result != VK_SUCCESS) {
      pthread_mutex_lock(&dev->pipeline_mutex);
      tu_suballoc_bo_free(&dev->pipeline_suballoc, &shader->bo);
      pthread_mutex_unlock(&dev->pipeline_mutex);
      return result;
   }

   TU_RMV(cmd_buffer_suballoc_bo_create, dev, &shader->bo);
   tu_cs_init_suballoc(&shader->cs, dev, &shader->bo);

   uint64_t iova = tu_upload_variant(&shader->cs, v);
   uint64_t binning_iova = tu_upload_variant(&shader->cs, binning);
   uint64_t safe_const_iova = tu_upload_variant(&shader->cs, safe_const);
   uint64_t safe_const_binning_iova = tu_upload_variant(&shader->cs, safe_const_binning);

   struct tu_cs sub_cs;
   tu_cs_begin_sub_stream(&shader->cs, xs_size +
                          tu_xs_get_additional_cs_size_dwords(v), &sub_cs);
   /* For SW multiview (no HW multiview), pass view_mask=0 to avoid enabling
    * the HW stereo rendering registers (PC/VFD_STEREO_RENDERING_CNTL).
    */
   uint32_t hw_view_mask =
      dev->physical_device->info->props.has_hw_multiview
         ? shader->view_mask : 0;

   TU_CALLX(dev, tu6_emit_variant)(
      &sub_cs, shader->variant->type, shader->variant, &pvtmem_config,
      hw_view_mask, iova);
   shader->state = tu_cs_end_draw_state(&shader->cs, &sub_cs);

   if (safe_const) {
      tu_cs_begin_sub_stream(&shader->cs, xs_size +
                             tu_xs_get_additional_cs_size_dwords(safe_const), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(
         &sub_cs, v->type, safe_const, &pvtmem_config, hw_view_mask,
         safe_const_iova);
      shader->safe_const_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);
   }

   if (binning) {
      tu_cs_begin_sub_stream(&shader->cs, xs_size + vpc_size +
                             tu_xs_get_additional_cs_size_dwords(binning), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(
         &sub_cs, v->type, binning, &pvtmem_config, hw_view_mask,
         binning_iova);
      /* emit an empty VPC */
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, binning, NULL, NULL, NULL, NULL);
      shader->binning_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);
   }

   if (safe_const_binning) {
      tu_cs_begin_sub_stream(&shader->cs, xs_size + vpc_size +
         tu_xs_get_additional_cs_size_dwords(safe_const_binning), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(
         &sub_cs, v->type, safe_const_binning, &pvtmem_config, hw_view_mask,
         safe_const_binning_iova);
      /* emit an empty VPC */
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, safe_const_binning, NULL, NULL, NULL, NULL);
      shader->safe_const_binning_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);
   }

   /* We don't support binning variants for GS, so the same draw state is used
    * when binning and when drawing, but the VPC draw state is not executed
    * when binning so we still need to generate an appropriate VPC config for
    * binning.
    */
   if (v->type == MESA_SHADER_GEOMETRY) {
      tu_cs_begin_sub_stream(&shader->cs, vpc_size, &sub_cs);
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, NULL, NULL, NULL, v, NULL);
      shader->binning_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);

      if (safe_const) {
         tu_cs_begin_sub_stream(&shader->cs, vpc_size, &sub_cs);
         TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, NULL, NULL, NULL, safe_const, NULL);
         shader->safe_const_binning_state =
            tu_cs_end_draw_state(&shader->cs, &sub_cs);
      }
   }

   return VK_SUCCESS;
}

static bool
tu_shader_serialize(struct vk_pipeline_cache_object *object,
                    struct blob *blob);

/* nx2android: the safe-constlen variant's code and draw states, in a suballocation of their own (the shader's was sized
 * for its other variants), as tu_upload_shader makes them; its private memory configured for it alone
 */
static VkResult
tu_upload_safe_variant(struct tu_device *dev, struct tu_shader *shader,
                       const struct ir3_shader_variant *safe_const)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_shader_variant *safe_const_binning =
      v->type == MESA_SHADER_VERTEX ? safe_const->binning : NULL;
   if (v->type == MESA_SHADER_VERTEX && v->stream_output.num_outputs != 0)
      safe_const_binning = safe_const;

   const unsigned xs_size = 128;
   const unsigned vpc_size = 64 + (v->stream_output.num_outputs != 0 ? 256 : 0);
   uint32_t size = 0;
   for (auto& variant : {safe_const, safe_const_binning}) {
      if (variant)
         size += xs_size + tu_xs_get_additional_cs_size_dwords(variant) + variant->info.size / 4;
   }
   if (safe_const_binning || v->type == MESA_SHADER_GEOMETRY)
      size += vpc_size;

   pthread_mutex_lock(&dev->pipeline_mutex);
   VkResult result = tu_suballoc_bo_alloc(&shader->safe_bo, &dev->pipeline_suballoc, size * 4, 128);
   pthread_mutex_unlock(&dev->pipeline_mutex);
   if (result != VK_SUCCESS)
      return result;

   uint32_t pvtmem_size = safe_const->pvtmem_size;
   bool per_wave = safe_const->pvtmem_per_wave;
   if (safe_const->binning) {
      pvtmem_size = MAX2(pvtmem_size, safe_const->binning->pvtmem_size);
      if (!safe_const->binning->pvtmem_per_wave)
         per_wave = false;
   }
   struct tu_pvtmem_config pvtmem_config;
   struct tu_bo *main_pvtmem = shader->pvtmem_bo;   /* (tu_setup_pvtmem keeps its reference in shader->pvtmem_bo) */
   shader->pvtmem_bo = NULL;
   result = tu_setup_pvtmem(dev, shader, &pvtmem_config, pvtmem_size, per_wave);
   shader->safe_pvtmem_bo = shader->pvtmem_bo;
   shader->pvtmem_bo = main_pvtmem;
   if (result != VK_SUCCESS) {
      pthread_mutex_lock(&dev->pipeline_mutex);
      tu_suballoc_bo_free(&dev->pipeline_suballoc, &shader->safe_bo);
      pthread_mutex_unlock(&dev->pipeline_mutex);
      return result;
   }
   shader->safe_bo_used = true;
   tu_cs_init_suballoc(&shader->safe_cs, dev, &shader->safe_bo);

   uint64_t safe_const_iova = tu_upload_variant(&shader->safe_cs, safe_const);
   uint64_t safe_const_binning_iova = tu_upload_variant(&shader->safe_cs, safe_const_binning);
   uint32_t hw_view_mask = dev->physical_device->info->props.has_hw_multiview ? shader->view_mask : 0;

   struct tu_cs sub_cs;
   tu_cs_begin_sub_stream(&shader->safe_cs, xs_size + tu_xs_get_additional_cs_size_dwords(safe_const), &sub_cs);
   TU_CALLX(dev, tu6_emit_variant)(&sub_cs, v->type, safe_const, &pvtmem_config, hw_view_mask, safe_const_iova);
   shader->safe_const_state = tu_cs_end_draw_state(&shader->safe_cs, &sub_cs);

   if (safe_const_binning) {
      tu_cs_begin_sub_stream(&shader->safe_cs, xs_size + vpc_size +
                             tu_xs_get_additional_cs_size_dwords(safe_const_binning), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(&sub_cs, v->type, safe_const_binning, &pvtmem_config, hw_view_mask,
                                      safe_const_binning_iova);
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, safe_const_binning, NULL, NULL, NULL, NULL);
      shader->safe_const_binning_state = tu_cs_end_draw_state(&shader->safe_cs, &sub_cs);
   }
   if (v->type == MESA_SHADER_GEOMETRY) {
      tu_cs_begin_sub_stream(&shader->safe_cs, vpc_size, &sub_cs);
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, NULL, NULL, NULL, safe_const, NULL);
      shader->safe_const_binning_state = tu_cs_end_draw_state(&shader->safe_cs, &sub_cs);
   }
   return VK_SUCCESS;
}

const struct ir3_shader_variant *
tu_shader_get_safe_variant(struct tu_device *dev, struct tu_shader *shader)
{
   simple_mtx_lock(&shader->safe_lock);
   if (!shader->safe_const_variant && shader->safe_pending) {
      int64_t t0 = os_time_get_nano();
      struct blob_reader r;
      blob_reader_init(&r, shader->safe_nir, shader->safe_nir_size);
      nir_shader *nir = nir_deserialize(NULL, ir3_get_compiler_options(dev->compiler), &r);
      struct ir3_shader *s = nir ? ir3_shader_from_nir(dev->compiler, nir, &shader->safe_options) : NULL;
      struct ir3_shader_key key = shader->variant->key;
      key.safe_constlen = true;
      struct ir3_shader_variant *v = s ? ir3_shader_create_variant(s, &key, false) : NULL;
      if (s)
         ir3_shader_destroy(s);
      if (v && shader->fwmesh_vs)
         v->shader_options.fwmesh_vs = true;
      if (v && tu_upload_safe_variant(dev, shader, v) == VK_SUCCESS) {
         shader->safe_const_variant = v;
         shader->safe_pending = false;
      } else {
         if (v)
            ralloc_free(v);
         mesa_loge("tu: the safe-constlen variant of %.16s could not be made: the link keeps the default variant", shader->variant->blake3_str);
      }
      static uint32_t made;
      uint32_t n = __atomic_add_fetch(&made, 1, __ATOMIC_RELAXED);
      if (n <= 16 || !(n & (n - 1)))
         mesa_logi("tu: safe-constlen variant of %.16s made at its first link in %.1f ms (%u so far)", shader->variant->blake3_str,
                   (os_time_get_nano() - t0) / 1e6, n);
   }
   const struct ir3_shader_variant *r = shader->safe_const_variant;
   simple_mtx_unlock(&shader->safe_lock);
   return r;
}

static struct vk_pipeline_cache_object *
tu_shader_deserialize(struct vk_pipeline_cache *cache,
                      const void *key_data,
                      size_t key_size,
                      struct blob_reader *blob);

static void
tu_shader_pipeline_cache_object_destroy(struct vk_device *vk_device,
                                        struct vk_pipeline_cache_object *object)
{
   struct tu_device *device = container_of(vk_device, struct tu_device, vk);
   struct tu_shader *shader =
      container_of(object, struct tu_shader, base);

   vk_pipeline_cache_object_finish(&shader->base);
   tu_shader_destroy(device, shader);
}

const struct vk_pipeline_cache_object_ops tu_shader_ops = {
   .serialize = tu_shader_serialize,
   .deserialize = tu_shader_deserialize,
   .destroy = tu_shader_pipeline_cache_object_destroy,
};

static struct tu_shader *
tu_shader_init(struct tu_device *dev, const void *key_data, size_t key_size)
{
   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct tu_shader, shader, 1);
   VK_MULTIALLOC_DECL_SIZE(&ma, char, obj_key_data, key_size);

   if (!vk_multialloc_zalloc(&ma, &dev->vk.alloc,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE))
      return NULL;

   if (key_size > 0)
      memcpy(obj_key_data, key_data, key_size);

   vk_pipeline_cache_object_init(&dev->vk, &shader->base,
                                 &tu_shader_ops, obj_key_data, key_size);

   shader->const_state.fdm_ubo.idx = -1;
   shader->const_state.dynamic_offsets_ubo.idx = -1;
   shader->const_state.inline_uniforms_ubo.idx = -1;
   shader->const_state.bindless_base_addrs_ubo.idx = -1;
   simple_mtx_init(&shader->safe_lock, mtx_plain);

   return shader;
}

template <typename IO>
static void
tu_shader_cache_process_blob(IO &io, struct tu_shader *shader)
{
   io.bytes(&shader->const_state, sizeof(shader->const_state));
   io.bytes(shader->dynamic_descriptor_sizes, sizeof(shader->dynamic_descriptor_sizes));
   io.u32(shader->view_mask);
   io.u8(shader->active_desc_sets);
   io.boolean(shader->per_layer_viewport);
   io.boolean(shader->fwmesh_kernel);   /* (nx2android's firmware mesh path: lost from the cache, tu_x_fwmesh_draw refused cached kernels) */
   io.boolean(shader->fwmesh_vs);

   io.variant(shader->variant);

   /* 1: the safe-constlen variant; 2: not compiled yet, its NIR and ir3 options instead (nx2android lazy safe variants) */
   uint8_t has_safe_const;
   if constexpr (IO::is_write())
      has_safe_const = shader->safe_const_variant ? 1 : shader->safe_pending ? 2 : 0;
   io.u8(has_safe_const);
   if (has_safe_const == 1)
      io.variant(shader->safe_const_variant);
   else if (has_safe_const == 2) {
      io.u32(shader->safe_nir_size);
      if constexpr (IO::is_read())
         shader->safe_nir = malloc(shader->safe_nir_size);
      io.bytes(shader->safe_nir, shader->safe_nir_size);
      io.bytes(&shader->safe_options, sizeof(shader->safe_options));
      if constexpr (IO::is_read())
         shader->safe_pending = true;
   }

   switch (shader->variant->type) {
   case MESA_SHADER_TESS_EVAL:
      io.bytes(&shader->tes, sizeof(shader->tes));
      break;
   case MESA_SHADER_FRAGMENT:
      io.bytes(&shader->fs, sizeof(shader->fs));
      break;
   case MESA_SHADER_COMPUTE:
      io.bytes(&shader->mesh, sizeof(shader->mesh));
      break;
   default:
      break;
   }
}

static bool
tu_shader_serialize(struct vk_pipeline_cache_object *object, struct blob *blob)
{
   struct tu_shader *shader = container_of(object, struct tu_shader, base);

   ir3_blob_write writer { blob };
   simple_mtx_lock(&shader->safe_lock);   /* (a link may be making the safe variant meanwhile) */
   tu_shader_cache_process_blob(writer, shader);
   simple_mtx_unlock(&shader->safe_lock);

   return true;
}

static struct vk_pipeline_cache_object *
tu_shader_deserialize(struct vk_pipeline_cache *cache,
                      const void *key_data,
                      size_t key_size,
                      struct blob_reader *blob)
{
   struct tu_device *dev =
      container_of(cache->base.device, struct tu_device, vk);
   struct tu_shader *shader =
      tu_shader_init(dev, key_data, key_size);

   if (!shader)
      return NULL;

   ir3_blob_read reader { blob, dev->compiler };
   tu_shader_cache_process_blob(reader, shader);
   if (shader->fwmesh_vs) {   /* the variants' copy of the flag tu6_emit_vfd_dest reads (shader_options are not in the cached variant) */
      ((struct ir3_shader_variant *) shader->variant)->shader_options.fwmesh_vs = true;
      if (shader->safe_const_variant)
         ((struct ir3_shader_variant *) shader->safe_const_variant)->shader_options.fwmesh_vs = true;
   }

   VkResult result = tu_upload_shader(dev, shader);
   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, shader);
      return NULL;
   }

   {   /* TU_X_FORCE_SAFE=1 (a test): as in tu_shader_create, for a shader taken from the pipeline cache */
      static int force = -1;
      if (force < 0) { const char *e = getenv("TU_X_FORCE_SAFE"); force = e && *e == '1'; }
      if (force && shader->safe_pending)
         tu_shader_get_safe_variant(dev, shader);
   }

   return &shader->base;
}

void
tu_lower_nir(struct tu_device *dev,
             nir_shader *nir,
             const struct tu_shader_key *key,
             const struct ir3_shader_key *ir3_key,
             struct tu_shader_info *info)
{
   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   bool has_hw_multiview =
      dev->physical_device->info->props.has_hw_multiview;

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const nir_input_attachment_options att_options = {
         .use_ia_coord_intrin = true,
      };
      NIR_PASS(_, nir, nir_lower_input_attachments, &att_options);

      const nir_lower_sysvals_to_varyings_options sysval_options = {
         .point_coord = true,
         .layer_id = true,
         /* The view index varying relies on the fixed-function view-id
          * injection at VPC_PS_CNTL::VIEWIDLOC, which only works on devices
          * with HW multiview.  On devices without it, don't convert
          * load_view_index to a varying here: with a nonzero view mask
          * tu_nir_lower_multiview_sw_fs replaces it with a gl_Layer read,
          * and with a zero view mask tu_nir_lower_view_to_zero folds it to
          * the spec-mandated constant zero (reading the unwritten varying
          * would return garbage, at least on a702).
          */
         .view_index = has_hw_multiview,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysval_options);
   }

   const struct lower_fdm_options fdm_options = {
      .num_views = MAX2(key->multiview_mask ?
                        util_last_bit(key->multiview_mask) :
                        key->max_fdm_layers, 1),
      .adjust_fragcoord = key->fragment_density_map,
      .use_layer = !key->multiview_mask || !has_hw_multiview,
      .adjust_gmem_fragcoord = key->fragment_density_map && key->custom_resolve,
      .gmem_depth_stencil =
         key->dynamic_renderpass && !(key->read_only_input_attachments & 1),
      .gmem_input_attachment =
         key->dynamic_renderpass ?
         ~(key->read_only_input_attachments >> 1) :
         key->unscaled_input_fragcoord,
   };
   NIR_PASS(_, nir, tu_nir_lower_fdm, &fdm_options);

   if (nir->info.stage != MESA_SHADER_FRAGMENT &&
       nir->info.stage != MESA_SHADER_COMPUTE &&
       !key->multiview_mask &&
       key->fdm_per_layer) {
      NIR_PASS(_, nir, tu_nir_lower_layered_fdm, &info->per_layer_viewport);
   }

   /* Note that nir_opt_barrier_modes here breaks tests such as
    * dEQP-VK.memory_model.message_passing.ext.u32.coherent.fence_atomic.atomicwrite.device.payload_local.image.guard_local.buffer.vert
    */

   NIR_PASS(_, nir, nir_opt_acquire_release_barriers, SCOPE_QUEUE_FAMILY);

   /* This needs to happen before multiview lowering which rewrites store
    * instructions of the position variable, so that we can just rewrite one
    * store at the end instead of having to rewrite every store specified by
    * the user.
    */
   ir3_nir_lower_io_vars_to_temporaries(nir);

   bool is_last_stage =
    (nir->info.stage == MESA_SHADER_VERTEX && !ir3_key->has_gs && !ir3_key->tessellation);

   if (nir->info.stage == MESA_SHADER_VERTEX && key->multiview_mask) {
      if (has_hw_multiview) {
         tu_nir_lower_multiview(nir, key->multiview_mask, dev, is_last_stage);
      } else if (is_last_stage) {
         /* SW multiview: the view index is passed as a driver param and
          * each draw is duplicated per-view on the CPU side.  Add a
          * gl_Layer output so the rasterizer targets the right layer.
          */
         tu_nir_lower_multiview_sw_vs(nir);
      }
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT && key->multiview_mask &&
       !has_hw_multiview) {
      /* SW multiview FS: read the view index from gl_Layer instead of
       * from the HW-provided view index sysval.
       */
      tu_nir_lower_multiview_sw_fs(nir);
   }

   if (nir->info.stage == MESA_SHADER_GEOMETRY)
      nir->info.view_mask = key->multiview_mask;

   if (!key->multiview_mask)
      tu_nir_lower_view_to_zero(nir);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && key->force_sample_interp) {
      nir->info.fs.uses_sample_shading = true;
      nir_foreach_shader_in_variable(var, nir) {
         if (!var->data.centroid)
            var->data.sample = true;
      }
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_vec2_index_32bit_offset);

   NIR_PASS(_, nir, nir_convert_address_format, nir_var_mem_global,
            nir_address_format_64bit_global,
            nir_address_format_64bit_global_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global_32bit_offset);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
               nir_var_mem_shared, shared_type_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);

      if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
         const unsigned chunk_size = 16; /* max single store size */
         /* Shared memory is allocated in 1024b chunks in HW, but the zero-init
          * extension only requires us to initialize the memory that the shader
          * is allocated at the API level, and it's up to the user to ensure
          * that accesses are limited to those bounds.
          */
         const unsigned shared_size = align(nir->info.shared_size, chunk_size);
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory, shared_size,
                  chunk_size);
      }

      const struct nir_lower_compute_system_values_options compute_sysval_options = {
         .has_base_workgroup_id = true,
      };
      NIR_PASS(_, nir, nir_lower_compute_system_values,
               &compute_sysval_options);
   }

   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);

  /* Gather information for transform feedback. This should be called after:
    * - nir_split_per_member_structs.
    * - nir_remove_dead_variables with varyings, so that we could align
    *   stream outputs correctly.
    * - nir_assign_io_var_locations - to have valid driver_location
    */
   if (nir->info.stage == MESA_SHADER_VERTEX ||
         nir->info.stage == MESA_SHADER_TESS_EVAL ||
         nir->info.stage == MESA_SHADER_GEOMETRY)
      nir_shader_gather_xfb_info(nir);

   {
      /* Lower 64b push constants before lowering IO. */
      nir_lower_mem_access_bit_sizes_options options = {
         .callback = ir3_mem_access_size_align,
         .modes = nir_var_mem_push_const,
      };

      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &options);
   }

   ir3_nir_lower_io(nir);

   if (key->emulate_alpha_to_coverage)
      lower_alpha_to_coverage(nir);
}

VkResult
tu_shader_create(struct tu_device *dev,
                 struct tu_shader **shader_out,
                 nir_shader *nir,
                 const struct tu_shader_key *key,
                 const struct tu_shader_info *info,
                 const struct ir3_shader_key *ir3_key,
                 const void *key_data,
                 size_t key_size,
                 struct tu_pipeline_layout *layout,
                 bool executable_info)
{
   struct tu_shader *shader = tu_shader_init(dev, key_data, key_size);

   if (!shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   shader->per_layer_viewport = info->per_layer_viewport;
   if (nir->info.stage == MESA_SHADER_COMPUTE)
      shader->mesh = info->mesh;

   /* nx2android: the Adreno 830's firmware mesh path (docs/ADRENO830_MESH.md in nx2android). A compute shader whose entry point is
    * dm_fwmesh is a firmware mesh or task kernel: its push constants are the firmware's constants c0-c3, so they come first in the
    * constant file (per stage, from dword 0: tu_lower_io), and it has no preamble (which would read them once, before the firmware
    * sets them for each chunk). A vertex shader named dm_fwmesh_vs is the pass-through stage of a firmware mesh draw: its inputs are
    * decoded from the mesh outputs on chip and nothing is fetched (tu6_emit_vfd_dest)
    */
   {
      const char *ep = nir_shader_get_entrypoint(nir)->function->name;
      shader->fwmesh_kernel = nir->info.stage == MESA_SHADER_COMPUTE && ep && !strcmp(ep, "dm_fwmesh");
      shader->fwmesh_vs = nir->info.stage == MESA_SHADER_VERTEX && ep && !strcmp(ep, "dm_fwmesh_vs");
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       key->fdm_per_layer) {
      shader->fs.max_fdm_layers = key->max_fdm_layers;
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       key->read_only_input_attachments)
      shader->fs.read_only_input_attachments = true;

   for (unsigned i = 0; i < layout->num_sets; i++) {
      if (layout->set[i].layout) {
         shader->dynamic_descriptor_sizes[i] =
            layout->set[i].layout->dynamic_offset_size;
      } else {
         shader->dynamic_descriptor_sizes[i] = -1;
      }
   }
   if (tu_x_dyn_slots()) {
      /* fixed slots: every set, named by this layout or not, has a known size */
      for (unsigned i = 0; i < MAX_SETS; i++)
         shader->dynamic_descriptor_sizes[i] = tu_x_dyn_slots();
   }

   shader->x_drawid_in_base = -1;
   if (tu_x_drawid_desc())
      tu_x_drawid_out(nir, shader);

   struct ir3_const_allocations const_allocs = {};
   NIR_PASS(_, nir, tu_lower_io, dev, shader, ir3_key, layout,
            key->read_only_input_attachments, key->dynamic_renderpass,
            &const_allocs);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct ir3_shader_nir_options nir_options;
   init_ir3_nir_options(&nir_options, key);

   /* nx2android IR3_X_HALFSPILL=1: a compute shader keeps its NIR as it is now for the no-CSE retry below */
   static int x_tiers = -1;
   if (x_tiers < 0) { const char *e = getenv("IR3_X_HALFSPILL"); x_tiers = e && atoi(e) > 0; }
   static int x_wave_opt = -1;
   if (x_wave_opt < 0) { const char *e = getenv("IR3_X_WAVE_OPT"); x_wave_opt = e ? atoi(e) : 0; }
   bool want_nocse_clone = (x_tiers && nir->info.stage == MESA_SHADER_COMPUTE) ||
                           (x_wave_opt >= 2 && (nir->info.stage == MESA_SHADER_COMPUTE ||
                                                nir->info.stage == MESA_SHADER_FRAGMENT));
   nir_shader *x_nocse_nir = want_nocse_clone ? nir_shader_clone(NULL, nir) : NULL;

   ir3_finalize_nir(dev->compiler, &nir_options, nir);

   {
      static int x_cubemap_fuse = -1;
      if (x_cubemap_fuse < 0) { const char *e = getenv("IR3_X_CUBEMAP_FUSE"); x_cubemap_fuse = e ? atoi(e) : 1; }
      if (x_cubemap_fuse > 0)
         NIR_PASS(_, nir, tu_nir_opt_cubemap_loop, dev->compiler);
   }

   /* This has to happen after finalizing, so that we know the final bitsize
    * after vectorizing.
    */
   NIR_PASS(_, nir, tu_nir_lower_ssbo_descriptor, dev);

   if (dev->physical_device->compiler_options.enable_ssbo_emulation) {
      nir_lower_ssbo_options options = {
         .native_offset = true,
         .min_ssbo_size = dev->compiler->info->props.max_storage_buffer_range_bytes,
         .bounds_check = true,
      };

      NIR_PASS(_, nir, nir_lower_ssbo, &options);

      struct lower_ssbo_address_size_state lower_ssbo_state = {
         .dev = dev,
         .shader = shader,
      };
      NIR_PASS(_, nir, tu_nir_lower_ssbo_address_size, &lower_ssbo_state);
   }

   /* nx2android (tu_device.cc tu_x_gfx_no_preamble): graphics stages without a preamble where
    * constants are loaded through it; the firmware mesh kernel has none either way
    */
   const bool x_gfx_nopre = tu_x_gfx_no_preamble() && nir->info.stage <= MESA_SHADER_FRAGMENT &&
                            dev->compiler->info->props.load_shader_consts_via_preamble;
   const struct ir3_shader_options options = {
      .api_wavesize = key->api_wavesize,
      .real_wavesize = key->real_wavesize,
      .push_consts_type = shader->const_state.push_consts.type,
      .push_consts_base = shader->const_state.push_consts.lo_dwords,
      .push_consts_dwords = shader->const_state.push_consts.dwords,
      .const_allocs = const_allocs,
      .nir_options = nir_options,
      .no_preamble = shader->fwmesh_kernel || (x_gfx_nopre && !tu_x_gfx_auto_preamble()),
      .fwmesh_vs = shader->fwmesh_vs,
      .no_imm_const = x_gfx_nopre && !tu_x_gfx_auto_preamble(),
      .x_auto_preamble = x_gfx_nopre && tu_x_gfx_auto_preamble(),
   };

   struct ir3_shader *ir3_shader =
      ir3_shader_from_nir(dev->compiler, nir, &options);

   shader->variant =
      ir3_shader_create_variant(ir3_shader, ir3_key, executable_info);

   if (ir3_exceeds_safe_constlen(shader->variant)) {
      /* nx2android TU_X_LAZY_SAFE (on unless =0): the safe variant is compiled at the first link that needs it
       * (tu_shader_get_safe_variant), from this NIR, instead of now for every shader over the safe constlen.
       * Breath of the Wild, Tears of the Kingdom and Super Mario Odyssey picked none in 160 s of play
       * (2026-11-24), while compiling them took 23-47 % of their graphics compile time
       */
      bool lazy = tu_x_lazy_safe();
      if (lazy) {
         struct blob b;
         blob_init(&b);
         nir_serialize(&b, ir3_shader->nir, false);
         if (!b.out_of_memory) {
            size_t sz;
            blob_finish_get_buffer(&b, &shader->safe_nir, &sz);
            shader->safe_nir_size = (uint32_t) sz;
            shader->safe_options = options;
            shader->safe_pending = true;
         } else {
            blob_finish(&b);
            lazy = false;
         }
      }
      if (!lazy) {
         struct ir3_shader_key safe_constlen_key = *ir3_key;
         safe_constlen_key.safe_constlen = true;
         shader->safe_const_variant =
            ir3_shader_create_variant(ir3_shader, &safe_constlen_key,
                                      executable_info);
      }
   }

   ir3_shader_destroy(ir3_shader);

   /* nx2android IR3_X_HALFSPILL=1: a compute kernel that still spills (half bank tried) is compiled again from its NIR before finalizing, without
    * CSE; the variant with fewer spill instructions is kept */
   if (x_nocse_nir) {
      bool retry_spill = shader->variant && shader->variant->x_hs_left > 0;
      bool retry_wave = false;
      if (!retry_spill && x_wave_opt >= 2 && shader->variant &&
          shader->variant->info.stp_count == 0 && shader->variant->info.max_waves <= 6 &&
          (shader->variant->type == MESA_SHADER_FRAGMENT ||
           ir3_shader_compute(shader->variant))) {
         retry_wave = true;
      }
      if ((retry_spill || retry_wave) && !shader->safe_const_variant && !shader->safe_pending) {
         ir3_x_nocse_set(true);
         ir3_finalize_nir(dev->compiler, &nir_options, x_nocse_nir);
         {
            static int x_cubemap_fuse = -1;
            if (x_cubemap_fuse < 0) { const char *e = getenv("IR3_X_CUBEMAP_FUSE"); x_cubemap_fuse = e ? atoi(e) : 1; }
            if (x_cubemap_fuse > 0)
               NIR_PASS(_, x_nocse_nir, tu_nir_opt_cubemap_loop, dev->compiler);
         }
         NIR_PASS(_, x_nocse_nir, tu_nir_lower_ssbo_descriptor, dev);
         if (dev->physical_device->compiler_options.enable_ssbo_emulation) {
            nir_lower_ssbo_options so = {
               .native_offset = true,
               .min_ssbo_size = dev->compiler->info->props.max_storage_buffer_range_bytes,
               .bounds_check = true,
            };
            NIR_PASS(_, x_nocse_nir, nir_lower_ssbo, &so);
            struct lower_ssbo_address_size_state st = { .dev = dev, .shader = shader };
            NIR_PASS(_, x_nocse_nir, tu_nir_lower_ssbo_address_size, &st);
         }
         struct ir3_shader *s2 = ir3_shader_from_nir(dev->compiler, x_nocse_nir, &options);
         struct ir3_shader_variant *v2 = ir3_shader_create_variant(s2, ir3_key, executable_info);
         ir3_x_nocse_set(false);
         bool keep = false;
         if (v2 && !ir3_exceeds_safe_constlen(v2)) {
            if (retry_spill && v2->x_hs_left == 0)
               keep = true;
            else if (retry_wave && v2->info.stp_count == 0 && v2->info.ldp_count == 0 &&
                     v2->info.max_waves > shader->variant->info.max_waves &&
                     v2->info.instrs_count * 10 <= shader->variant->info.instrs_count * 12)
               keep = true;
         }
         if (keep) {
            if (getenv("IR3_X_HALFSPILL_LOG"))
               mesa_logi("ir3 no-CSE retry: %s: waves %u -> %u, spills %u -> %u", v2->name,
                         shader->variant->info.max_waves, v2->info.max_waves,
                         shader->variant->x_hs_left, v2->x_hs_left);
            ralloc_free(const_cast<struct ir3_shader_variant *>(shader->variant));
            shader->variant = v2;
         } else if (v2) {
            ralloc_free(v2);
         }
         ir3_shader_destroy(s2);   /* frees x_nocse_nir */
      } else {
         ralloc_free(x_nocse_nir);
      }
   }

   shader->view_mask = key->multiview_mask;

   switch (shader->variant->type) {
   case MESA_SHADER_TESS_EVAL: {
      const struct ir3_shader_variant *tes = shader->variant;
      if (tes->tess.point_mode) {
         shader->tes.tess_output_lower_left =
            shader->tes.tess_output_upper_left = TESS_POINTS;
      } else if (tes->tess.primitive_mode == TESS_PRIMITIVE_ISOLINES) {
         shader->tes.tess_output_lower_left =
            shader->tes.tess_output_upper_left = TESS_LINES;
      } else if (tes->tess.ccw) {
         /* Tessellation orientation in HW is specified with a lower-left
          * origin, we need to swap them if the origin is upper-left.
          */
         shader->tes.tess_output_lower_left = TESS_CCW_TRIS;
         shader->tes.tess_output_upper_left = TESS_CW_TRIS;
      } else {
         shader->tes.tess_output_lower_left = TESS_CW_TRIS;
         shader->tes.tess_output_upper_left = TESS_CCW_TRIS;
      }

      switch (tes->tess.spacing) {
      case TESS_SPACING_EQUAL:
         shader->tes.tess_spacing = TESS_EQUAL;
         break;
      case TESS_SPACING_FRACTIONAL_ODD:
         shader->tes.tess_spacing = TESS_FRACTIONAL_ODD;
         break;
      case TESS_SPACING_FRACTIONAL_EVEN:
         shader->tes.tess_spacing = TESS_FRACTIONAL_EVEN;
         break;
      case TESS_SPACING_UNSPECIFIED:
      default:
         UNREACHABLE("invalid tess spacing");
      }

      break;
   }
   case MESA_SHADER_FRAGMENT: {
      const struct ir3_shader_variant *fs = shader->variant;
      shader->fs.sample_shading = fs->sample_shading;
      shader->fs.has_fdm = key->fragment_density_map;
      if (fs->has_kill || fs->writes_smask)
         shader->fs.lrz.status |= TU_LRZ_FORCE_DISABLE_WRITE;
      if (fs->no_earlyz)
         shader->fs.lrz.status = TU_LRZ_FORCE_DISABLE_LRZ;
      /* FDM isn't compatible with LRZ, because the LRZ image uses the original
       * resolution and we would need to use the low resolution.
       *
       * TODO: Use a patchpoint to only disable LRZ for scaled bins. On a7xx
       * we use GRAS_SC_BIN_CNTL::FORCE_LRZ_DIS instead.
       */
      if (key->fragment_density_map && dev->physical_device->info->chip < 7)
         shader->fs.lrz.status = TU_LRZ_FORCE_DISABLE_LRZ;
      if (!fs->fs.early_fragment_tests &&
          (fs->no_earlyz || fs->writes_stencilref)) {
         shader->fs.lrz.force_late_z = true;
      }
      break;
   }
   default:
      break;
   }

   VkResult result = tu_upload_shader(dev, shader);
   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, shader);
      return result;
   }

   /* TU_X_FORCE_SAFE=1 (a test): a pending safe variant is made right away, through the same path as at a link */
   {
      static int force = -1;
      if (force < 0) { const char *e = getenv("TU_X_FORCE_SAFE"); force = e && *e == '1'; }
      if (force && shader->safe_pending)
         tu_shader_get_safe_variant(dev, shader);
   }

   *shader_out = shader;
   return VK_SUCCESS;
}

static void
link_opts(nir_shader *shader, void *data)
{
   struct ir3_compiler *compiler = static_cast<struct ir3_compiler *>(data);

   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(compiler, &optimize_options, shader);
}

static void
tu_link_shaders(struct tu_device *dev,
                nir_shader **shaders,
                unsigned shaders_count)
{
   nir_shader *link_shaders[MESA_SHADER_STAGES] = {};
   assert(shaders_count <= ARRAY_SIZE(link_shaders));

   unsigned link_shaders_count = 0;

   for (unsigned i = 0; i < shaders_count; i++) {
      if (shaders[i]) {
         link_shaders[link_shaders_count++] = shaders[i];
      }
   }

   nir_opt_varyings_bulk(link_shaders, link_shaders_count, true, UINT32_MAX,
                         UINT32_MAX, link_opts, dev->compiler);

   /* We have to make sure nir_recompute_io_bases is called at least once so
    * that num_inputs/num_outputs is correctly set for all shaders.
    * nir_opt_varyings_bulk will do this for us when linking multiple shaders
    * but not when there is only a single shader. Call it manually in that
    * case.
    */
   if (link_shaders_count == 1) {
      NIR_PASS(_, link_shaders[0], nir_recompute_io_bases,
               nir_var_shader_in | nir_var_shader_out);
   }
}

static uint32_t
tu6_get_tessmode(const struct nir_shader *shader)
{
   enum tess_primitive_mode primitive_mode = shader->info.tess._primitive_mode;
   switch (primitive_mode) {
   case TESS_PRIMITIVE_ISOLINES:
      return IR3_TESS_ISOLINES;
   case TESS_PRIMITIVE_TRIANGLES:
      return IR3_TESS_TRIANGLES;
   case TESS_PRIMITIVE_QUADS:
      return IR3_TESS_QUADS;
   case TESS_PRIMITIVE_UNSPECIFIED:
      return IR3_TESS_NONE;
   default:
      UNREACHABLE("bad tessmode");
   }
}

/* Replaces the task and mesh shaders with compute shaders feeding a
 * generated vertex shader.
 */
static void
tu_lower_mesh_pipeline(struct tu_device *dev, nir_shader **nir,
                       struct tu_shader_info *info, void *mem_ctx)
{
   nir_shader *ms = nir[MESA_SHADER_MESH];
   struct tu_mesh_io io;
   tu_mesh_gather_io(ms, &io);

   nir[MESA_SHADER_VERTEX] =
      tu_mesh_build_vs(ms, &io, ir3_get_compiler_options(dev->compiler));
   ralloc_steal(mem_ctx, nir[MESA_SHADER_VERTEX]);

   unsigned payload_stride = 0;
   if (nir[MESA_SHADER_TASK]) {
      payload_stride = tu_mesh_lower_ts(nir[MESA_SHADER_TASK]);
      info[MESA_SHADER_TASK].mesh = (struct tu_mesh_state) {
         .chunk_workgroups = tu_mesh_task_chunk(payload_stride),
         .task_payload_stride = payload_stride,
      };
   }

   VkPrimitiveTopology topology =
      io.verts_per_prim == 1 ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST :
      io.verts_per_prim == 2 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST :
                               VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

   tu_mesh_lower_ms(ms, &io, payload_stride);
   info[MESA_SHADER_MESH].mesh = (struct tu_mesh_state) {
      .stride = io.stride,
      .chunk_workgroups = io.chunk_workgroups,
      .task_payload_stride = payload_stride,
      .max_primitives = (uint16_t) io.max_primitives,
      .verts_per_prim = (uint8_t) io.verts_per_prim,
      .topology = (uint8_t) topology,
   };

   if (nir[MESA_SHADER_FRAGMENT])
      tu_mesh_lower_fs_inputs(nir[MESA_SHADER_FRAGMENT],
                              io.writes_primitive_id);
}

VkResult
tu_compile_shaders(struct tu_device *device,
                   VkPipelineCreateFlags2KHR pipeline_flags,
                   const VkPipelineShaderStageCreateInfo **stage_infos,
                   nir_shader **nir,
                   const struct tu_shader_key *keys,
                   struct tu_pipeline_layout *layout,
                   const unsigned char *pipeline_blake3,
                   struct tu_shader **shaders,
                   char **nir_initial_disasm,
                   void *nir_initial_disasm_mem_ctx,
                   nir_shader **nir_out,
                   VkPipelineCreationFeedback *stage_feedbacks)
{
   struct ir3_shader_key ir3_key = {};
   struct tu_shader_info info[MESA_SHADER_MESH_STAGES] = {};
   nir_shader *mesh_nir[2] = {};
   VkResult result = VK_SUCCESS;
   void *mem_ctx = ralloc_context(NULL);

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
        stage < MESA_SHADER_MESH_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      const VkPipelineShaderStageCreateInfo *stage_info = stage_infos[stage];
      if (!stage_info)
         continue;

      int64_t stage_start = os_time_get_nano();

      nir[stage] = tu_spirv_to_nir(device, mem_ctx, pipeline_flags,
                                   stage_info, &keys[stage], stage);
      if (!nir[stage]) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail;
      }

      stage_feedbacks[stage].flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
      stage_feedbacks[stage].duration += os_time_get_nano() - stage_start;
   }

   if (nir[MESA_SHADER_GEOMETRY])
      ir3_key.has_gs = true;

   /* On devices without HW multiview support, multiview is emulated by
    * duplicating draws on the CPU and passing the view index as a VS driver
    * param.  Flag the ir3 key so the compiler makes load_view_index read that
    * driver param instead of the HW SYSTEM_VALUE_VIEW_INDEX sysval.
    */
   if (!device->physical_device->info->props.has_hw_multiview) {
      for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
           stage < MESA_SHADER_STAGES;
           stage = static_cast<mesa_shader_stage>(stage + 1)) {
         if (keys[stage].multiview_mask) {
            ir3_key.sw_multiview = true;
            break;
         }
      }
   }

   if (nir_initial_disasm) {
      for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
           stage < MESA_SHADER_MESH_STAGES;
           stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage])
         continue;

      nir_initial_disasm[stage] =
         nir_shader_as_str(nir[stage], nir_initial_disasm_mem_ctx);
      }
   }

   if (nir[MESA_SHADER_MESH] &&
       nir[MESA_SHADER_MESH]->info.stage == MESA_SHADER_MESH) {
      if (nir_out) {
         mesh_nir[0] = nir_shader_clone(NULL, nir[MESA_SHADER_MESH]);
         if (nir[MESA_SHADER_TASK])
            mesh_nir[1] = nir_shader_clone(NULL, nir[MESA_SHADER_TASK]);
      }
      tu_lower_mesh_pipeline(device, nir, info, mem_ctx);
   } else if (nir[MESA_SHADER_FRAGMENT]) {
      tu_mesh_lower_fs_inputs(nir[MESA_SHADER_FRAGMENT], false);
   }

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
        stage < MESA_SHADER_MESH_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage])
         continue;

      int64_t stage_start = os_time_get_nano();

      tu_lower_nir(device, nir[stage], &keys[stage], &ir3_key, &info[stage]);

      stage_feedbacks[stage].duration += os_time_get_nano() - stage_start;
   }

   tu_link_shaders(device, nir, MESA_SHADER_FRAGMENT + 1);

   if (nir_out) {
      for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
           stage <= MESA_SHADER_FRAGMENT; stage = static_cast<mesa_shader_stage>(stage + 1)) {
         if (!nir[stage] || (stage == MESA_SHADER_VERTEX && nir[MESA_SHADER_MESH]))
            continue;

         nir_out[stage] = nir_shader_clone(NULL, nir[stage]);
      }
      nir_out[MESA_SHADER_MESH] = mesh_nir[0];
      nir_out[MESA_SHADER_TASK] = mesh_nir[1];
   }

   /* With pipelines, tessellation modes can be set on either shader, for
    * compatibility with HLSL and GLSL, and the driver is supposed to merge
    * them. Shader objects requires modes to be set on at least the TES except
    * for OutputVertices which has to be set at least on the TCS. Make sure
    * all modes are set on the TES when compiling together multiple shaders,
    * and then from this point on we will use the modes in the TES (and output
    * vertices on the TCS).
    */
   if (nir[MESA_SHADER_TESS_EVAL]) {
      nir_shader *tcs = nir[MESA_SHADER_TESS_CTRL];
      nir_shader *tes = nir[MESA_SHADER_TESS_EVAL];

      if (tes->info.tess._primitive_mode == TESS_PRIMITIVE_UNSPECIFIED)
         tes->info.tess._primitive_mode = tcs->info.tess._primitive_mode;

      tes->info.tess.point_mode |= tcs->info.tess.point_mode;
      tes->info.tess.ccw |= tcs->info.tess.ccw;

      if (tes->info.tess.spacing == TESS_SPACING_UNSPECIFIED) {
         tes->info.tess.spacing = tcs->info.tess.spacing;
      }

      if (tcs->info.tess.tcs_vertices_out == 0)
         tcs->info.tess.tcs_vertices_out = tes->info.tess.tcs_vertices_out;

      ir3_key.tessellation = tu6_get_tessmode(tes);
   }

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage])
         continue;

      if (stage > MESA_SHADER_TESS_CTRL) {
         if (stage == MESA_SHADER_FRAGMENT) {
            ir3_key.tcs_store_primid = ir3_key.tcs_store_primid ||
               (nir[stage]->info.inputs_read & VARYING_BIT_PRIMITIVE_ID);
         } else {
            ir3_key.tcs_store_primid = ir3_key.tcs_store_primid ||
               BITSET_TEST(nir[stage]->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
         }
      }
   }

   /* In the the tess-but-not-FS case we don't know whether the FS will read
    * PrimID so we need to unconditionally store it.
    */
   if (nir[MESA_SHADER_TESS_CTRL] && !nir[MESA_SHADER_FRAGMENT])
      ir3_key.tcs_store_primid = true;

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
        stage < MESA_SHADER_MESH_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage] || shaders[stage])
         continue;

      int64_t stage_start = os_time_get_nano();

      unsigned char shader_blake3[BLAKE3_KEY_LEN + 1];
      memcpy(shader_blake3, pipeline_blake3, BLAKE3_KEY_LEN);
      shader_blake3[BLAKE3_KEY_LEN] = static_cast<unsigned char>(stage);

      result = tu_shader_create(device,
                                &shaders[stage], nir[stage], &keys[stage],
                                &info[stage],
                                &ir3_key, shader_blake3, sizeof(shader_blake3),
                                layout, !!nir_initial_disasm);
      if (result != VK_SUCCESS) {
         goto fail;
      }

      stage_feedbacks[stage].duration += os_time_get_nano() - stage_start;
   }

   ralloc_free(mem_ctx);

   return VK_SUCCESS;

fail:
   ralloc_free(mem_ctx);

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
        stage < MESA_SHADER_MESH_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (shaders[stage]) {
         tu_shader_destroy(device, shaders[stage]);
      }
      if (nir_out && nir_out[stage]) {
         ralloc_free(nir_out[stage]);
      }
   }

   return result;
}

void
tu_shader_key_subgroup_size(struct tu_shader_key *key,
                            bool allow_varying_subgroup_size,
                            bool require_full_subgroups,
                            const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup_info,
                            struct tu_device *dev)
{
   enum ir3_wavesize_option api_wavesize, real_wavesize;
   if (subgroup_info &&
       subgroup_info->requiredSubgroupSize < dev->compiler->info->threadsize_base) {
      api_wavesize = IR3_HALF_ONLY;
      real_wavesize = IR3_SINGLE_ONLY;
   } else if (!dev->physical_device->expose_double_threadsize) {
      api_wavesize = IR3_SINGLE_ONLY;
      real_wavesize = IR3_SINGLE_ONLY;
   } else {
      if (allow_varying_subgroup_size) {
         api_wavesize = real_wavesize = IR3_SINGLE_OR_DOUBLE;
      } else {
         if (subgroup_info) {
            if (subgroup_info->requiredSubgroupSize == dev->compiler->info->threadsize_base) {
               api_wavesize = IR3_SINGLE_ONLY;
            } else {
               assert(subgroup_info->requiredSubgroupSize == dev->compiler->info->threadsize_base * 2);
               api_wavesize = IR3_DOUBLE_ONLY;
            }
         } else {
            /* Match the exposed subgroupSize. */
            api_wavesize = IR3_DOUBLE_ONLY;
         }

         if (require_full_subgroups)
            real_wavesize = api_wavesize;
         else if (api_wavesize == IR3_SINGLE_ONLY)
            real_wavesize = IR3_SINGLE_ONLY;
         else
            real_wavesize = IR3_SINGLE_OR_DOUBLE;
      }
   }

   key->api_wavesize = api_wavesize;
   key->real_wavesize = real_wavesize;
}

void
tu_shader_key_robustness(struct tu_shader_key *key,
                         const struct vk_pipeline_robustness_state *rs)
{
   key->robust_storage_access2 =
      (rs->storage_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT);
   key->robust_uniform_access2 =
      (rs->uniform_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT);
}

static VkResult
tu_empty_shader_create(struct tu_device *dev,
                       struct tu_shader **shader_out,
                       mesa_shader_stage stage)
{
   struct tu_shader *shader = tu_shader_init(dev, NULL, 0);

   if (!shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   pthread_mutex_lock(&dev->pipeline_mutex);
   VkResult result = tu_suballoc_bo_alloc(&shader->bo, &dev->pipeline_suballoc,
                                          32 * 4, 128);
   pthread_mutex_unlock(&dev->pipeline_mutex);

   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, shader);
      return result;
   }

   TU_RMV(cmd_buffer_suballoc_bo_create, dev, &shader->bo);
   tu_cs_init_suballoc(&shader->cs, dev, &shader->bo);

   struct tu_pvtmem_config pvtmem_config = { };

   struct tu_cs sub_cs;
   tu_cs_begin_sub_stream(&shader->cs, 32, &sub_cs);
   TU_CALLX(dev, tu6_emit_variant)(&sub_cs, stage, NULL, &pvtmem_config, 0, 0);
   shader->state = tu_cs_end_draw_state(&shader->cs, &sub_cs);

   *shader_out = shader;
   return VK_SUCCESS;
}

static VkResult
tu_empty_fs_create(struct tu_device *dev, struct tu_shader **shader,
                   bool fragment_density_map)
{
   struct ir3_shader_key key = {};
   const struct ir3_shader_options options = {};
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);
   nir_builder fs_b;

   fs_b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, nir_options,
                                         "noop_fs");

   *shader = tu_shader_init(dev, NULL, 0);
   if (!*shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   (*shader)->fs.has_fdm = fragment_density_map;
   if (fragment_density_map && dev->physical_device->info->chip < 7)
      (*shader)->fs.lrz.status = TU_LRZ_FORCE_DISABLE_LRZ;

   for (unsigned i = 0; i < MAX_SETS; i++)
      (*shader)->dynamic_descriptor_sizes[i] = -1;

   struct ir3_shader *ir3_shader =
      ir3_shader_from_nir(dev->compiler, fs_b.shader, &options);
   (*shader)->variant = ir3_shader_create_variant(ir3_shader, &key, false);
   ir3_shader_destroy(ir3_shader);

   return tu_upload_shader(dev, *shader);
}

VkResult
tu_init_empty_shaders(struct tu_device *dev)
{
   VkResult result;

   result = tu_empty_shader_create(dev, &dev->empty_tcs, MESA_SHADER_TESS_CTRL);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_shader_create(dev, &dev->empty_tes, MESA_SHADER_TESS_EVAL);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_shader_create(dev, &dev->empty_gs, MESA_SHADER_GEOMETRY);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_fs_create(dev, &dev->empty_fs, false);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_fs_create(dev, &dev->empty_fs_fdm, true);
   if (result != VK_SUCCESS)
      goto out;

   return VK_SUCCESS;

out:
   if (dev->empty_tcs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tcs->base);
   if (dev->empty_tes)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tes->base);
   if (dev->empty_gs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_gs->base);
   if (dev->empty_fs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs->base);
   if (dev->empty_fs_fdm)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs_fdm->base);
   return result;
}

void
tu_destroy_empty_shaders(struct tu_device *dev)
{
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tcs->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tes->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_gs->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs_fdm->base);
}

static VkResult
tu_mesh_setup_create(struct tu_device *dev, struct tu_shader **shader)
{
   nir_shader *nir =
      tu_mesh_build_setup_cs(ir3_get_compiler_options(dev->compiler));

   struct tu_shader_key key = {};
   tu_shader_key_subgroup_size(&key, true, false, NULL, dev);
   struct ir3_shader_key ir3_key = {};
   struct tu_shader_info info = {};
   struct tu_pipeline_layout layout = {};

   tu_lower_nir(dev, nir, &key, &ir3_key, &info);
   return tu_shader_create(dev, shader, nir, &key, &info, &ir3_key, NULL, 0,
                           &layout, false);
}

VkResult
tu_init_mesh_shading(struct tu_device *dev)
{
   if (p_atomic_read(&dev->mesh_setup))
      return VK_SUCCESS;

   VkResult result = VK_SUCCESS;
   mtx_lock(&dev->mutex);
   if (!dev->mesh_ring) {
      result = tu_bo_init_new(dev, NULL, &dev->mesh_ring, TU_MESH_RING_SIZE,
                              TU_BO_ALLOC_INTERNAL_RESOURCE, "mesh ring");
   }
   if (result == VK_SUCCESS && !dev->mesh_setup) {
      struct tu_shader *setup;
      result = tu_mesh_setup_create(dev, &setup);
      if (result == VK_SUCCESS)
         p_atomic_set(&dev->mesh_setup, setup);
   }
   mtx_unlock(&dev->mutex);
   return result;
}

void
tu_shader_destroy(struct tu_device *dev,
                  struct tu_shader *shader)
{
   tu_cs_finish(&shader->cs);
   TU_RMV(resource_destroy, dev, &shader->bo);

   pthread_mutex_lock(&dev->pipeline_mutex);
   tu_suballoc_bo_free(&dev->pipeline_suballoc, &shader->bo);
   pthread_mutex_unlock(&dev->pipeline_mutex);

   if (shader->pvtmem_bo)
      tu_bo_finish(dev, shader->pvtmem_bo);

   if (shader->variant)
      ralloc_free(const_cast<struct ir3_shader_variant *>(shader->variant));
   if (shader->safe_const_variant)
      ralloc_free(const_cast<struct ir3_shader_variant *>(shader->safe_const_variant));

   if (shader->safe_bo_used) {
      tu_cs_finish(&shader->safe_cs);
      pthread_mutex_lock(&dev->pipeline_mutex);
      tu_suballoc_bo_free(&dev->pipeline_suballoc, &shader->safe_bo);
      pthread_mutex_unlock(&dev->pipeline_mutex);
   }
   if (shader->safe_pvtmem_bo)
      tu_bo_finish(dev, shader->safe_pvtmem_bo);
   free(shader->safe_nir);
   simple_mtx_destroy(&shader->safe_lock);

   vk_free(&dev->vk.alloc, shader);
}
