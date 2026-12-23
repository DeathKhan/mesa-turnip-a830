/*
 * Copyright © 2015 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include "ir3_compiler.h"
#include "ir3_nir.h"

static bool ir3_nir_opt_ubo_align(nir_shader *s);
#include "ir3_ra.h"
#include "ir3_shader.h"

#include "nir_builtin_builder.h"
#include "ir3_nir_ssbo_byte_offset.h"

/* For use by binning_pass shaders, where const_state is const, but expected
 * to be already set up when we compiled the corresponding non-binning variant
 */
nir_def *
ir3_get_shared_driver_ubo(nir_builder *b, const struct ir3_driver_ubo *ubo)
{
   assert(ubo->idx > 0);

   /* Binning shader shared ir3_driver_ubo definitions but not shader info */
   b->shader->info.num_ubos = MAX2(b->shader->info.num_ubos, ubo->idx + 1);
   return nir_imm_int(b, ubo->idx);
}

nir_def *
ir3_get_driver_ubo(nir_builder *b, struct ir3_driver_ubo *ubo)
{
   /* Pick a UBO index to use as our constant data.  Skip UBO 0 since that's
    * reserved for gallium's cb0.
    */
   if (ubo->idx == -1) {
      if (b->shader->info.num_ubos == 0)
         b->shader->info.num_ubos++;
      ubo->idx = b->shader->info.num_ubos++;
      return nir_imm_int(b, ubo->idx);
   }

   return ir3_get_shared_driver_ubo(b, ubo);
}

nir_def *
ir3_get_driver_consts_ubo(nir_builder *b, struct ir3_shader_variant *v)
{
   if (v->binning_pass)
      return ir3_get_shared_driver_ubo(b, &ir3_const_state(v)->consts_ubo);
   return ir3_get_driver_ubo(b, &ir3_const_state_mut(v)->consts_ubo);
}

static const struct glsl_type *
get_driver_ubo_type(const struct ir3_driver_ubo *ubo)
{
   return glsl_array_type(glsl_uint_type(), ubo->size, 0);
}

/* Create or update the size of a driver-ubo: */
void
ir3_update_driver_ubo(nir_shader *nir, const struct ir3_driver_ubo *ubo, const char *name)
{
   if (ubo->idx < 0)
      return;


   nir_foreach_variable_in_shader(var, nir) {
      if (var->data.mode != nir_var_mem_ubo)
         continue;
      if (var->data.binding != ubo->idx)
         continue;

      /* UBO already exists, make sure it is big enough: */
      if (glsl_array_size(var->type) < ubo->size)
         var->type = get_driver_ubo_type(ubo);
   }

   /* UBO variable does not exist yet, so create it: */
   nir_variable *var =
      nir_variable_create(nir, nir_var_mem_ubo, get_driver_ubo_type(ubo), name);
   var->data.driver_location = ubo->idx;
}

static nir_def *
load_driver_ubo(nir_builder *b, unsigned components, nir_def *ubo, unsigned offset)
{
   return nir_load_ubo(b, components, 32, ubo,
                       nir_imm_int(b, offset * sizeof(uint32_t)),
                       .access = ACCESS_CAN_SPECULATE,
                       .align_mul = 16,
                       .align_offset = (offset % 4) * sizeof(uint32_t),
                       .range_base = offset * sizeof(uint32_t),
                       .range = components * sizeof(uint32_t));
}

/* For use by binning_pass shaders, where const_state is const, but expected
 * to be already set up when we compiled the corresponding non-binning variant
 */
nir_def *
ir3_load_shared_driver_ubo(nir_builder *b, unsigned components,
                           const struct ir3_driver_ubo *ubo,
                           unsigned offset)
{
   assert(ubo->size >= MAX2(ubo->size, offset + components));

   return load_driver_ubo(b, components, ir3_get_shared_driver_ubo(b, ubo), offset);
}

nir_def *
ir3_load_driver_ubo(nir_builder *b, unsigned components,
                    struct ir3_driver_ubo *ubo,
                    unsigned offset)
{
   ubo->size = MAX2(ubo->size, offset + components);

   return load_driver_ubo(b, components, ir3_get_driver_ubo(b, ubo), offset);
}

nir_def *
ir3_load_driver_ubo_indirect(nir_builder *b, unsigned components,
                             struct ir3_driver_ubo *ubo,
                             unsigned base, nir_def *offset,
                             unsigned range)
{
   assert(range > 0);
   ubo->size = MAX2(ubo->size, base + components + (range - 1) * 4);

   return nir_load_ubo(b, components, 32, ir3_get_driver_ubo(b, ubo),
                       nir_iadd(b, nir_imul24(b, offset, nir_imm_int(b, 16)),
                                nir_imm_int(b, base * sizeof(uint32_t))),
                       .align_mul = 16,
                       .align_offset = (base % 4) * sizeof(uint32_t),
                       .range_base = base * sizeof(uint32_t),
                       .range = components * sizeof(uint32_t) +
                        (range - 1) * 16);
}

static bool
ir3_nir_should_scalarize_mem(const nir_intrinsic_instr *intrin, const void *data)
{
   const struct ir3_compiler *compiler = data;

   /* Scalarize load_ssbo's that we could otherwise lower to isam,
    * as the tex cache benefit outweighs the benefit of vectorizing
    * Don't do this if (vectorized) isam.v is supported.
    */
   if ((intrin->intrinsic == nir_intrinsic_load_ssbo) &&
       (nir_intrinsic_access(intrin) & ACCESS_CAN_REORDER) &&
       compiler->has_isam_ssbo && !compiler->info->props.has_isam_v) {
      return true;
   }

   if ((intrin->intrinsic == nir_intrinsic_load_ssbo &&
        intrin->def.bit_size == 8) ||
       (intrin->intrinsic == nir_intrinsic_store_ssbo &&
        intrin->src[0].ssa->bit_size == 8)) {
      return true;
   }

   return false;
}

static bool
ir3_nir_should_vectorize_mem(unsigned align_mul, unsigned align_offset,
                             unsigned bit_size, unsigned num_components,
                             int64_t hole_size, nir_intrinsic_instr *low,
                             nir_intrinsic_instr *high, void *data)
{
   if (hole_size > 0 || !nir_num_components_valid(num_components))
      return false;

   struct ir3_compiler *compiler = data;
   unsigned byte_size = bit_size / 8;

   if (low->intrinsic == nir_intrinsic_load_const_ir3)
      return bit_size <= 32 && num_components <= 4;

   if (low->intrinsic == nir_intrinsic_store_const_ir3)
      return bit_size == 32 && num_components <= 4;

   /* Don't vectorize load_ssbo's that we could otherwise lower to isam,
    * as the tex cache benefit outweighs the benefit of vectorizing. If we
    * support isam.v, we can vectorize this though.
    */
   if ((low->intrinsic == nir_intrinsic_load_ssbo) &&
       (nir_intrinsic_access(low) & ACCESS_CAN_REORDER) &&
       compiler->has_isam_ssbo && !compiler->info->props.has_isam_v) {
      return false;
   }

   if ((low->intrinsic == nir_intrinsic_load_ssbo && low->def.bit_size == 8) ||
       (low->intrinsic == nir_intrinsic_store_ssbo &&
        low->src[0].ssa->bit_size == 8)) {
      return false;
   }

   if (low->intrinsic != nir_intrinsic_load_ubo) {
      return bit_size <= 32 && align_mul >= byte_size &&
         align_offset % byte_size == 0 &&
         num_components <= 4;
   }

   int size = num_components * byte_size;

   if ((low->intrinsic == nir_intrinsic_load_scratch) ||
       (low->intrinsic == nir_intrinsic_store_scratch)) {
      /* limit max size/alignment to 32b */
      return size <= 32 && align_mul >= byte_size &&
         align_offset % byte_size == 0 &&
         num_components <= 4;
   }

   assert(bit_size >= 8);
   if (bit_size != 32)
      return false;

   /* Don't care about alignment past vec4. */
   assert(util_is_power_of_two_nonzero(align_mul));
   align_mul = MIN2(align_mul, 16);
   align_offset &= 15;

   /* Our offset alignment should aways be at least 4 bytes */
   if (align_mul < 4)
      return false;

   unsigned worst_start_offset = 16 - align_mul + align_offset;
   if (worst_start_offset + size > 16)
      return false;

   return true;
}

/* Selected only for the opt-in fragment experiment. All other stages use
 * the original callback, so compute/task/mesh vector widths stay unchanged.
 */
static bool
ir3_nir_should_vectorize_material_mem(unsigned align_mul, unsigned align_offset,
                                     unsigned bit_size, unsigned num_components,
                                     int64_t hole_size, nir_intrinsic_instr *low,
                                     nir_intrinsic_instr *high, void *data)
{
   if (low->intrinsic == nir_intrinsic_load_ssbo && num_components > 3)
      return false;
   return ir3_nir_should_vectorize_mem(align_mul, align_offset, bit_size,
                                      num_components, hole_size, low, high, data);
}

static unsigned
ir3_lower_bit_size(const nir_instr *instr, UNUSED void *data)
{
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
      switch (intrinsic->intrinsic) {
      case nir_intrinsic_exclusive_scan:
      case nir_intrinsic_inclusive_scan:
      case nir_intrinsic_quad_broadcast:
      case nir_intrinsic_quad_swap_diagonal:
      case nir_intrinsic_quad_swap_horizontal:
      case nir_intrinsic_quad_swap_vertical:
      case nir_intrinsic_reduce:
         return intrinsic->def.bit_size == 8 ? 16 : 0;
      default:
         break;
      }
   }

   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_iabs:
      case nir_op_iadd_sat:
      case nir_op_imax:
      case nir_op_imin:
      case nir_op_ineg:
      case nir_op_ishl:
      case nir_op_ishr:
      case nir_op_isub_sat:
      case nir_op_uadd_sat:
      case nir_op_usub_sat:
      case nir_op_umax:
      case nir_op_umin:
      case nir_op_ushr:
         return alu->def.bit_size == 8 ? 16 : 0;
      case nir_op_bitfield_reverse:
         return alu->def.bit_size < 32 ? 32 : 0;
      case nir_op_ieq:
      case nir_op_ige:
      case nir_op_ilt:
      case nir_op_ine:
      case nir_op_uge:
      case nir_op_ult:
      case nir_op_bit_count:
      case nir_op_bitz:
      case nir_op_bitnz:
         return nir_src_bit_size(alu->src[0].src) == 8 ? 16 : 0;
      default:
         break;
      }
   }

   return 0;
}

#define OPT(nir, pass, ...)                                                    \
   ({                                                                          \
      bool this_progress = false;                                              \
      NIR_PASS(this_progress, nir, pass, ##__VA_ARGS__);                       \
      this_progress;                                                           \
   })

/* nx2android IR3_X_HALFSPILL: no CSE for the no-CSE retry (tu_shader_create) */
static _Thread_local bool ir3_x_nocse;
void ir3_x_nocse_set(bool on) { ir3_x_nocse = on; }

bool
ir3_optimize_loop(struct ir3_compiler *compiler,
                  struct ir3_optimize_options *options, nir_shader *s)
{
   MESA_TRACE_FUNC();

   bool progress;
   bool did_progress = false;
   unsigned lower_flrp = (s->options->lower_flrp16 ? 16 : 0) |
                         (s->options->lower_flrp32 ? 32 : 0) |
                         (s->options->lower_flrp64 ? 64 : 0);

   do {
      progress = false;

      OPT(s, nir_lower_vars_to_ssa);
      progress |= OPT(s, nir_lower_alu_to_scalar, NULL, NULL);
      progress |= OPT(s, nir_lower_phis_to_scalar, NULL, NULL);

      progress |= OPT(s, nir_opt_copy_prop);
      progress |= OPT(s, nir_opt_deref);
      progress |= OPT(s, nir_opt_dce);
      if (!ir3_x_nocse) progress |= OPT(s, nir_opt_cse);

      progress |= OPT(s, nir_opt_find_array_copies);
      progress |= OPT(s, nir_opt_copy_prop_vars);
      progress |= OPT(s, nir_opt_dead_write_vars);
      progress |= OPT(s, nir_split_struct_vars, nir_var_function_temp);
      progress |= OPT(s, nir_opt_shrink_stores, true);
      progress |= OPT(s, nir_shrink_vec_array_vars, nir_var_function_temp | nir_var_mem_shared);

      static int gcm = -1;
      if (gcm == -1)
         gcm = debug_get_num_option("GCM", 0);
      if (gcm == 1)
         progress |= OPT(s, nir_opt_gcm, true);
      else if (gcm == 2)
         progress |= OPT(s, nir_opt_gcm, false);
      nir_opt_peephole_select_options peephole_select_options = {
         .limit = 16,
         .indirect_load_ok = true,
         .expensive_alu_ok = true,
      };
      progress |= OPT(s, nir_opt_peephole_select, &peephole_select_options);
      progress |= OPT(s, nir_opt_intrinsics);
      /* NOTE: GS lowering inserts an output var with varying slot that
       * is larger than VARYING_SLOT_MAX (ie. GS_VERTEX_FLAGS_IR3),
       * which triggers asserts in nir_shader_gather_info().  To work
       * around that skip lowering phi precision for GS.
       *
       * Calling nir_shader_gather_info() late also seems to cause
       * problems for tess lowering, for now since we only enable
       * fp16/int16 for frag and compute, skip phi precision lowering
       * for other stages.
       */
      if (is_compute_or_frag(s->info.stage)) {
         progress |= OPT(s, nir_opt_phi_precision);
      }
      progress |= OPT(s, nir_opt_fp_math_ctrl);
      progress |= OPT(s, nir_opt_algebraic);
      progress |= OPT(s, nir_lower_alu);
      progress |= OPT(s, nir_lower_pack);
      progress |= OPT(s, nir_lower_bit_size, ir3_lower_bit_size, NULL);
      progress |= OPT(s, nir_opt_constant_folding);
      progress |= OPT(s, nir_opt_uub, &options->opt_uub_options);

      const nir_opt_offsets_options offset_options = {
         /* How large an offset we can encode in the instr's immediate field.
          */
         .uniform_max = (1 << 9) - 1,

         /* STL/LDL have 13b for offset with MSB being a sign bit, but this opt
          * doesn't deal with negative offsets.
          */
         .shared_max = (1 << 12) - 1,

         .buffer_max = 0,
         .max_offset_cb = ir3_nir_max_imm_offset,
         .cb_data = compiler,
         .allow_offset_wrap_cb = ir3_nir_allow_base_offset_wrap,
      };
      progress |= OPT(s, nir_opt_offsets, &offset_options);

      if (lower_flrp != 0) {
         OPT(s, nir_lower_flrp, lower_flrp, false /* always_precise */);

         /* Nothing should rematerialize any flrps, so we only
          * need to do this lowering once.
          */
         lower_flrp = 0;
      }

      progress |= OPT(s, nir_opt_dead_cf);
      if (OPT(s, nir_opt_loop)) {
         progress |= true;
         /* If nir_opt_loop makes progress, then we need to clean
          * things up if we want any hope of nir_opt_if or nir_opt_loop_unroll
          * to make progress.
          */
         OPT(s, nir_opt_copy_prop);
         OPT(s, nir_opt_dce);
      }
      progress |= OPT(s, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      progress |= OPT(s, nir_opt_loop_unroll);
      progress |= OPT(s, nir_opt_phi_to_bool);
      progress |= OPT(s, nir_opt_remove_phis);
      progress |= OPT(s, nir_opt_undef);
      did_progress |= progress;
   } while (progress);

   OPT(s, nir_lower_var_copies);
   return did_progress;
}

static bool
ir3_nir_lower_ssbo_size_filter(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_get_ssbo_size;
}

static nir_def *
ir3_nir_lower_ssbo_size_instr(nir_builder *b, nir_instr *instr, void *data)
{
   uint8_t ssbo_size_to_bytes_shift = *(uint8_t *) data;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return nir_ishl_imm(b, &intr->def, ssbo_size_to_bytes_shift);
}

static bool
ir3_nir_lower_ssbo_size(nir_shader *s, uint8_t ssbo_size_to_bytes_shift)
{
   return nir_shader_lower_instructions(s, ir3_nir_lower_ssbo_size_filter,
                                        ir3_nir_lower_ssbo_size_instr,
                                        &ssbo_size_to_bytes_shift);
}

void
ir3_nir_lower_io_vars_to_temporaries(nir_shader *s)
{
   /* Outputs consumed by the VPC, VS inputs, and FS outputs are all handled
    * by the hardware pre-loading registers at the beginning and then reading
    * them at the end, so we can't access them indirectly except through
    * normal register-indirect accesses, and therefore ir3 doesn't support
    * indirect accesses on those. Other i/o is lowered in ir3_nir_lower_tess,
    * and indirects work just fine for those. GS outputs may be consumed by
    * VPC, but have their own lowering in ir3_nir_lower_gs() which does
    * something similar to nir_lower_io_vars_to_temporaries so we shouldn't need
    * to lower them.
    *
    * Note: this might be a little inefficient for VS or TES outputs which are
    * when the next stage isn't an FS, but it probably don't make sense to
    * depend on the next stage before variant creation.
    *
    * TODO: for gallium, mesa/st also does some redundant lowering, including
    * running this pass for GS inputs/outputs which we don't want but not
    * including TES outputs or FS inputs which we do need. We should probably
    * stop doing that once we're sure all drivers are doing their own
    * indirect i/o lowering.
    */
   nir_variable_mode lower_modes = 0;

   if (s->info.stage == MESA_SHADER_VERTEX ||
       s->info.stage == MESA_SHADER_FRAGMENT)
      lower_modes |= nir_var_shader_in;

   if (s->info.stage != MESA_SHADER_TESS_CTRL)
      lower_modes |= nir_var_shader_out;

   if (lower_modes) {
      NIR_PASS(_, s, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(s),
               lower_modes);

      /* nir_lower_io_vars_to_temporaries() creates global variables and copy
       * instructions which need to be cleaned up.
       */
      NIR_PASS(_, s, nir_split_var_copies);
      NIR_PASS(_, s, nir_lower_var_copies);
      NIR_PASS(_, s, nir_lower_global_vars_to_local);
   }

   /* Regardless of the above, we need to lower indirect references to
    * compact variables such as clip/cull distances because due to how
    * TCS<->TES IO works we cannot handle indirect accesses that "straddle"
    * vec4 components. nir_lower_indirect_derefs_to_if_else_trees has a special
    * case for compact variables, so it will actually lower them even though we
    * pass in 0 modes.
    *
    * Using temporaries would be slightly better but
    * nir_lower_io_vars_to_temporaries currently doesn't support TCS i/o.
    */
   NIR_PASS(_, s, nir_lower_indirect_derefs_to_if_else_trees, 0, UINT32_MAX);
}

/**
 * Inserts an add of 0.5 to floating point array index values in texture coordinates.
 */
static bool
ir3_nir_lower_array_sampler_cb(struct nir_builder *b, nir_instr *instr, void *_data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (!tex->is_array || tex->op == nir_texop_lod)
      return false;

   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx == -1 ||
       nir_tex_instr_src_type(tex, coord_idx) != nir_type_float)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   unsigned ncomp = tex->coord_components;
   nir_def *src = tex->src[coord_idx].src.ssa;

   assume(ncomp >= 1);
   nir_def *ai = nir_channel(b, src, ncomp - 1);
   ai = nir_fadd_imm(b, ai, 0.5);
   nir_src_rewrite(&tex->src[coord_idx].src,
                   nir_vector_insert_imm(b, src, ai, ncomp - 1));
   return true;
}

static bool
ir3_nir_lower_array_sampler(nir_shader *shader)
{
   return nir_shader_instructions_pass(
      shader, ir3_nir_lower_array_sampler_cb,
      nir_metadata_control_flow, NULL);
}

/* pack_uvec2_to_uint does clamping that we don't need to do. */
static nir_def *
pack_16_16(nir_builder *b, nir_def *x)
{
   return nir_ior(b, nir_channel(b, x, 0), nir_ishl_imm(b, nir_channel(b, x, 1), 16));
}

static bool
ir3_nir_lower_image_processing_instr(struct nir_builder *b, nir_instr *instr,
                                     void *_data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   b->cursor = nir_before_instr(&tex->instr);

   if (tex->op == nir_texop_box_filter_qcom) {
      /* The hardware's box filter arg is preprocessed, but still a vec2.  We do
       * the preprocessing in NIR so it's more legible, and can be constant
       * folded.
       */
      int box_size_src = nir_tex_instr_src_index(tex, nir_tex_src_box_size);
      assert(box_size_src >= 0);

      nir_def *box_size = tex->src[box_size_src].src.ssa;
      nir_def *area =
         nir_fmul(b, nir_channel(b, box_size, 0), nir_channel(b, box_size, 1));
      box_size =
         nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, box_size, 64.0)));
      nir_def *inv_area = nir_u2u32(b, nir_f2f16(b, nir_frcp(b, area)));

      nir_src_rewrite(&tex->src[box_size_src].src, nir_vec2(b, pack_16_16(b, box_size), inv_area));

      return true;
   } else if (tex->op == nir_texop_block_match_sad_qcom ||
              tex->op == nir_texop_block_match_ssd_qcom) {
      /* Convert the src coords to integer, and pack the ref coord and block
       * into u32s each.
       */
      int coord_src = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      assert(coord_src >= 0);
      nir_src_rewrite(&tex->src[coord_src].src, nir_i2f32(b, tex->src[coord_src].src.ssa));

      int ref_coord_src = nir_tex_instr_src_index(tex, nir_tex_src_ref_coord);
      assert(ref_coord_src >= 0);
      nir_src_rewrite(&tex->src[ref_coord_src].src,
                      pack_16_16(b, tex->src[ref_coord_src].src.ssa));

      int block_size_src = nir_tex_instr_src_index(tex, nir_tex_src_block_size);
      assert(block_size_src >= 0);
      nir_src_rewrite(&tex->src[block_size_src].src,
                      pack_16_16(b, tex->src[block_size_src].src.ssa));

      return true;
   } else {
      return false;
   }
}

static bool
ir3_nir_lower_image_processing(nir_shader *shader)
{
   return nir_shader_instructions_pass(shader, ir3_nir_lower_image_processing_instr,
                                       nir_metadata_control_flow, NULL);
}

static bool
lower_fb_read_offset(struct nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txf_ms_fb)
      return false;

   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   b->cursor = nir_before_instr(instr);

   nir_def *coord = tex->src[coord_idx].src.ssa;
   nir_def *offset = nir_load_frag_offset_ir3(b, nir_imm_int(b, 0), .range = 1);
   nir_def *xy = nir_isub(b, nir_trim_vector(b, coord, 2), offset);
   nir_def *comps[3] = { nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                         nir_channel(b, coord, 2) };
   nir_src_rewrite(&tex->src[coord_idx].src,
                   nir_vec(b, comps, coord->num_components));
   return true;
}

bool
ir3_nir_lower_fb_read_offset(nir_shader *shader)
{
   return nir_shader_instructions_pass(shader, lower_fb_read_offset,
                                       nir_metadata_control_flow, NULL);
}

static bool
lower_shader_clock(struct nir_builder *b, nir_intrinsic_instr *instr, void *data)
{
   if (instr->intrinsic != nir_intrinsic_shader_clock)
      return false;

   struct ir3_compiler *compiler = data;
   uint64_t uche_trap_base = compiler->options.uche_trap_base;

   b->cursor = nir_before_instr(&instr->instr);
   nir_def *clock, *undef;

   nir_push_if(b, nir_elect(b, 1));
   {
      /* ALWAYSON counter is mapped to this address. */
      nir_def *base_addr = nir_imm_int64(b, uche_trap_base);

      nir_io_offset offset_lo =
         ir3_nir_get_global_offset(b, compiler, nir_imm_int(b, 0), 2);
      nir_io_offset offset_hi =
         ir3_nir_get_global_offset(b, compiler, nir_imm_int(b, 1), 2);

      /* Reading _LO first presumably latches _HI making the read atomic. Note
       * that we mark the accesses volatile to prevent vectorization and
       * reordering.
       */
      nir_def *clock_lo = nir_load_global_offset(
         b, 1, 32, base_addr, offset_lo.def, .offset_shift = offset_lo.shift,
         .access = ACCESS_VOLATILE);
      nir_def *clock_hi = nir_load_global_offset(
         b, 1, 32, base_addr, offset_hi.def, .offset_shift = offset_hi.shift,
         .access = ACCESS_VOLATILE);
      clock = nir_vec2(b, clock_lo, clock_hi);
   }
   nir_push_else(b, NULL);
   {
      undef = nir_undef(b, 2, 32);
   }
   nir_pop_if(b, NULL);

   clock = nir_read_first_invocation(b, nir_if_phi(b, clock, undef));
   nir_def_replace(&instr->def, clock);
   return true;
}

static bool
ir3_nir_lower_shader_clock(nir_shader *shader, struct ir3_compiler *compiler)
{
   return nir_shader_intrinsics_pass(shader, lower_shader_clock,
                                     nir_metadata_none, compiler);
}

static bool
ir3_nir_lower_sparse_residency_cb(nir_builder *b, nir_intrinsic_instr *instr,
                                  void *data)
{
   b->cursor = nir_before_instr(&instr->instr);

   nir_def *def;
   switch (instr->intrinsic) {
   case nir_intrinsic_is_sparse_texels_resident:
      def = nir_ieq_imm(b, instr->src[0].ssa, 0);
      break;
   case nir_intrinsic_sparse_residency_code_and:
      def = nir_ior(b, instr->src[0].ssa, instr->src[1].ssa);
      break;
   default:
      return false;
   }

   nir_def_rewrite_uses(&instr->def, def);
   return true;
}

static bool
ir3_nir_lower_sparse_residency(nir_shader *shader)
{
   return nir_shader_intrinsics_pass(
      shader, ir3_nir_lower_sparse_residency_cb,
      nir_metadata_control_flow, NULL);
}

/* The hardware implementiation of min LOD clamp is broken when the given LOD
 * clamp value (min_lod) is greater than levelCount - 1 (that is, when it would
 * be clamped by the hardware to avoid accessing an out-of-bounds level).
 * Instead of clamping the clamped LOD afterwards, it just returns zero. Because
 * the LOD would always be clamped to levelCount - 1 in this case, we can just
 * clamp min_lod to levelCount - 1 and get the same result while avoiding the
 * hardware bug.
 */
static bool
ir3_nir_min_lod_workaround_cb(struct nir_builder *b, nir_tex_instr *tex, void *_data)
{
   int src_idx = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
   if (src_idx < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   nir_def *level_count = nir_build_texture_query(b, tex,
                                                  nir_texop_query_levels, 1,
                                                  nir_type_uint32,
                                                  false, false);

   nir_def *src = tex->src[src_idx].src.ssa;
   src = nir_fmin(b, src, nir_i2fN(b, nir_iadd_imm(b, level_count, -1),
                                   src->bit_size));
   nir_src_rewrite(&tex->src[src_idx].src, src);

   return true;
}

static bool
ir3_nir_min_lod_workaround(nir_shader *shader)
{
   return nir_shader_tex_pass(
      shader, ir3_nir_min_lod_workaround_cb,
      nir_metadata_control_flow, NULL);
}

/* Sampling a cube map with a direction that has no defined face projection
 * (a NaN component, the zero vector, or more than one infinite component)
 * can hang the GPU. Such directions give undefined results, so replace NaN
 * with zero, clamp to finite values and turn the zero vector into +Z.
 */
static bool
ir3_nir_lower_cube_coord_cb(struct nir_builder *b, nir_tex_instr *tex,
                            void *_data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
      return false;

   int src_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (src_idx < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   nir_def *coord = tex->src[src_idx].src.ssa;
   unsigned bit_size = coord->bit_size;
   nir_def *dir = nir_trim_vector(b, coord, 3);
   nir_def *max = nir_imm_floatN_t(b, bit_size == 16 ? 65504.0 : FLT_MAX,
                                   bit_size);

   dir = nir_bcsel(b, nir_fisnan(b, dir), nir_imm_zero(b, 3, bit_size), dir);
   dir = nir_fclamp(b, dir, nir_fneg(b, max), max);

   nir_def *abs = nir_fabs(b, dir);
   nir_def *major = nir_fmax(b, nir_fmax(b, nir_channel(b, abs, 0),
                                         nir_channel(b, abs, 1)),
                             nir_channel(b, abs, 2));
   nir_def *z = nir_bcsel(b, nir_feq_imm(b, major, 0.0),
                          nir_imm_floatN_t(b, 1.0, bit_size),
                          nir_channel(b, dir, 2));

   nir_def *comps[4] = {
      nir_channel(b, dir, 0),
      nir_channel(b, dir, 1),
      z,
   };
   if (coord->num_components > 3)
      comps[3] = nir_channel(b, coord, 3);

   nir_src_rewrite(&tex->src[src_idx].src,
                   nir_vec(b, comps, coord->num_components));
   return true;
}

static bool
ir3_nir_lower_cube_coord(nir_shader *shader)
{
   return nir_shader_tex_pass(shader, ir3_nir_lower_cube_coord_cb,
                              nir_metadata_control_flow, NULL);
}


/* IR3_X_PRIVATE_LDS=1/2: promote provably thread-private zero-barrier shared memory
 * (every load/store uses the exact same injective local_invocation_index * stride
 * with constant aligned offsets inside [0, stride)) into SSA local variables and
 * set shared_size = 0. Frees 18 KB LDS on #2 live CS 9ed48d10 (unlocking 2x WG/SP).
 */
static bool
ir3_plds_collect_linear_terms(nir_def *def, unsigned comp, uint32_t coeffs[3],
                              bool *saw_idx, int depth)
{
   if (depth > 8 || def->bit_size != 32)
      return false;
   nir_instr *in = nir_def_instr(def);
   if (in->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(in);
      if (intr->intrinsic == nir_intrinsic_load_local_invocation_index) {
         *saw_idx = true;
         return true;
      }
      if (intr->intrinsic == nir_intrinsic_load_local_invocation_id && comp < 3) {
         if (coeffs[comp] != 0)
            return false;
         coeffs[comp] = 1;
         return true;
      }
      return false;
   }
   if (in->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(in);
   switch (a->op) {
   case nir_op_mov:
      return ir3_plds_collect_linear_terms(a->src[0].src.ssa, a->src[0].swizzle[comp],
                                           coeffs, saw_idx, depth + 1);
   case nir_op_vec2: case nir_op_vec3: case nir_op_vec4:
      return ir3_plds_collect_linear_terms(a->src[comp].src.ssa, a->src[comp].swizzle[0],
                                           coeffs, saw_idx, depth + 1);
   case nir_op_iadd:
      return ir3_plds_collect_linear_terms(a->src[0].src.ssa, a->src[0].swizzle[comp],
                                           coeffs, saw_idx, depth + 1) &&
             ir3_plds_collect_linear_terms(a->src[1].src.ssa, a->src[1].swizzle[comp],
                                           coeffs, saw_idx, depth + 1);
   case nir_op_iadd3:
      return ir3_plds_collect_linear_terms(a->src[0].src.ssa, a->src[0].swizzle[comp],
                                           coeffs, saw_idx, depth + 1) &&
             ir3_plds_collect_linear_terms(a->src[1].src.ssa, a->src[1].swizzle[comp],
                                           coeffs, saw_idx, depth + 1) &&
             ir3_plds_collect_linear_terms(a->src[2].src.ssa, a->src[2].swizzle[comp],
                                           coeffs, saw_idx, depth + 1);
   case nir_op_ishl: {
      if (!nir_src_is_const(a->src[1].src))
         return false;
      uint32_t sh = nir_src_comp_as_uint(a->src[1].src, a->src[1].swizzle[comp]);
      if (sh >= 24)
         return false;
      uint32_t sub[3] = {0, 0, 0};
      bool sub_idx = false;
      if (!ir3_plds_collect_linear_terms(a->src[0].src.ssa, a->src[0].swizzle[comp],
                                         sub, &sub_idx, depth + 1) || sub_idx)
         return false;
      for (int i = 0; i < 3; i++) {
         if (sub[i]) {
            if (coeffs[i]) return false;
            coeffs[i] = sub[i] << sh;
         }
      }
      return true;
   }
   case nir_op_imul:
   case nir_op_umul_16x16: {
      int ci = -1;
      if (nir_src_is_const(a->src[1].src)) ci = 1;
      else if (nir_src_is_const(a->src[0].src)) ci = 0;
      if (ci < 0)
         return false;
      uint32_t mul = nir_src_comp_as_uint(a->src[ci].src, a->src[ci].swizzle[comp]);
      if (mul == 0 || mul > 65536)
         return false;
      uint32_t sub[3] = {0, 0, 0};
      bool sub_idx = false;
      if (!ir3_plds_collect_linear_terms(a->src[1 - ci].src.ssa, a->src[1 - ci].swizzle[comp],
                                         sub, &sub_idx, depth + 1) || sub_idx)
         return false;
      for (int i = 0; i < 3; i++) {
         if (sub[i]) {
            if (coeffs[i]) return false;
            coeffs[i] = sub[i] * mul;
         }
      }
      return true;
   }
   default:
      return false;
   }
}

static bool
ir3_plds_match_thread_addr(nir_shader *s, nir_def *addr, uint32_t *out_stride)
{
   if (addr->bit_size != 32 || addr->num_components != 1)
      return false;
   if (s->info.workgroup_size_variable)
      return false;
   uint32_t wx = s->info.workgroup_size[0];
   uint32_t wy = s->info.workgroup_size[1];
   uint32_t wz = s->info.workgroup_size[2];
   if (wx == 0 || wy == 0 || wz == 0)
      return false;

   /* Unwrap top-level stride factor: addr = idx * S (or idx << k) */
   nir_instr *in = nir_def_instr(addr);
   if (in->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(in);
   nir_def *idx_def = NULL;
   unsigned idx_comp = 0;
   uint32_t stride = 0;
   if (a->op == nir_op_imul || a->op == nir_op_umul_16x16) {
      if (nir_src_is_const(a->src[1].src)) {
         stride = nir_src_comp_as_uint(a->src[1].src, a->src[1].swizzle[0]);
         idx_def = a->src[0].src.ssa;
         idx_comp = a->src[0].swizzle[0];
      } else if (nir_src_is_const(a->src[0].src)) {
         stride = nir_src_comp_as_uint(a->src[0].src, a->src[0].swizzle[0]);
         idx_def = a->src[1].src.ssa;
         idx_comp = a->src[1].swizzle[0];
      }
   } else if (a->op == nir_op_ishl && nir_src_is_const(a->src[1].src)) {
      uint32_t sh = nir_src_comp_as_uint(a->src[1].src, a->src[1].swizzle[0]);
      if (sh >= 2 && sh <= 12) {
         stride = 1u << sh;
         idx_def = a->src[0].src.ssa;
         idx_comp = a->src[0].swizzle[0];
      }
   }
   if (!idx_def || stride == 0 || (stride & 3u) != 0 || stride > 512)
      return false;

   uint32_t coeffs[3] = {0, 0, 0};
   bool saw_idx = false;
   if (!ir3_plds_collect_linear_terms(idx_def, idx_comp, coeffs, &saw_idx, 0))
      return false;

   if (saw_idx) {
      if (coeffs[0] || coeffs[1] || coeffs[2])
         return false;
      *out_stride = stride;
      return true;
   }

   /* Verify standard injective linearization for all axes with dim > 1.
    * Check all 6 permutations? Or check standard mixed-radix injectivity:
    * sort active axes by coeff ascending; axis 0 must have coeff >= 1,
    * axis k must have coeff >= prod(dim[0..k-1]) * coeff_0 (no overlap!).
    */
   uint32_t dims[3] = { wx, wy, wz };
   uint32_t act_c[3], act_d[3];
   int nact = 0;
   for (int i = 0; i < 3; i++) {
      if (dims[i] > 1) {
         if (coeffs[i] == 0)
            return false; /* two threads with different coord i map to same slot! */
         act_c[nact] = coeffs[i];
         act_d[nact] = dims[i];
         nact++;
      }
   }
   /* Sort active axes by coeff ascending */
   for (int i = 0; i < nact; i++) {
      for (int j = i + 1; j < nact; j++) {
         if (act_c[j] < act_c[i]) {
            uint32_t tc = act_c[i]; act_c[i] = act_c[j]; act_c[j] = tc;
            uint32_t td = act_d[i]; act_d[i] = act_d[j]; act_d[j] = td;
         }
      }
   }
   uint64_t span = 1;
   for (int i = 0; i < nact; i++) {
      if ((uint64_t)act_c[i] < span)
         return false;
      span = (uint64_t)act_c[i] * act_d[i];
   }
   if (span * stride > 0x100000000ull)
      return false;

   *out_stride = stride;
   return true;
}

static bool
ir3_nir_opt_private_lds(nir_shader *s, int mode)
{
   if (s->info.stage != MESA_SHADER_COMPUTE || s->info.shared_size == 0)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_def *common_addr = NULL;
   uint32_t max_end = 0;
   uint64_t read_mask = 0;
   unsigned n_loads = 0, n_stores = 0;

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_deref) {
            if (nir_deref_mode_may_be(nir_instr_as_deref(instr), nir_var_mem_shared))
               return false;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_barrier:
            /* Any execution or shared memory barrier could synchronize across threads */
            if (nir_intrinsic_execution_scope(intr) != SCOPE_NONE ||
                (nir_intrinsic_memory_modes(intr) & nir_var_mem_shared))
               return false;
            break;
         case nir_intrinsic_shared_atomic:
         case nir_intrinsic_shared_atomic_swap:
            return false;
         case nir_intrinsic_load_shared: {
            if (intr->def.bit_size != 32)
               return false;
            uint32_t base = nir_intrinsic_base(intr);
            if ((base & 3u) != 0)
               return false;
            uint32_t end = base + intr->def.num_components * 4u;
            if (end > 256u) /* max 64 dwords per thread */
               return false;
            nir_def *addr = intr->src[0].ssa;
            if (!common_addr) common_addr = addr;
            else if (common_addr != addr) return false;
            if (end > max_end) max_end = end;
            for (unsigned c = 0; c < intr->def.num_components; c++)
               read_mask |= 1ull << ((base >> 2) + c);
            n_loads++;
            break;
         }
         case nir_intrinsic_store_shared: {
            if (intr->src[0].ssa->bit_size != 32)
               return false;
            uint32_t base = nir_intrinsic_base(intr);
            if ((base & 3u) != 0)
               return false;
            uint32_t wrmask = nir_intrinsic_write_mask(intr);
            uint32_t end = base + util_last_bit(wrmask) * 4u;
            if (end > 256u)
               return false;
            nir_def *addr = intr->src[1].ssa;
            if (!common_addr) common_addr = addr;
            else if (common_addr != addr) return false;
            if (end > max_end) max_end = end;
            n_stores++;
            break;
         }
         default:
            break;
         }
      }
   }

   if (!common_addr || (n_loads == 0 && n_stores == 0))
      return false;

   uint32_t stride = 0;
   if (!ir3_plds_match_thread_addr(s, common_addr, &stride))
      return false;
   if (max_end > stride)
      return false;

   unsigned n_live_words = util_bitcount64(read_mask);
   unsigned max_words = (mode >= 2) ? 24u : 10u;
   if (n_live_words > max_words)
      return false;

   nir_variable *slot_vars[64] = { NULL };
   for (unsigned w = 0; w < 64; w++) {
      if (read_mask & (1ull << w))
         slot_vars[w] = nir_local_variable_create(impl, glsl_uint_type(), "priv_lds");
   }

   nir_builder b = nir_builder_create(impl);
   nir_foreach_block (block, impl) {
      nir_foreach_instr_safe (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_shared) {
            uint32_t base_w = nir_intrinsic_base(intr) >> 2;
            uint32_t wrmask = nir_intrinsic_write_mask(intr);
            nir_def *val = intr->src[0].ssa;
            b.cursor = nir_before_instr(instr);
            u_foreach_bit (c, wrmask) {
               if (slot_vars[base_w + c]) {
                  nir_def *comp = (val->num_components == 1) ? val : nir_channel(&b, val, c);
                  nir_store_var(&b, slot_vars[base_w + c], comp, 1);
               }
            }
            nir_instr_remove(instr);
         } else if (intr->intrinsic == nir_intrinsic_load_shared) {
            uint32_t base_w = nir_intrinsic_base(intr) >> 2;
            unsigned nc = intr->def.num_components;
            nir_def *comps[4];
            b.cursor = nir_before_instr(instr);
            for (unsigned c = 0; c < nc; c++)
               comps[c] = nir_load_var(&b, slot_vars[base_w + c]);
            nir_def *res = (nc == 1) ? comps[0] : nir_vec(&b, comps, nc);
            nir_def_rewrite_uses(&intr->def, res);
            nir_instr_remove(instr);
         }
      }
   }

   nir_foreach_variable_with_modes_safe (var, s, nir_var_mem_shared)
      exec_node_remove(&var->node);
   s->info.shared_size = 0;
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

/* =====================================================================
 * PONS v134 TARGET 1 (TU_V134_TILE, default 0 = off, bitmask):
 *   Bit 1  (1): Subgroup compaction for shared_atomic(iadd, const_off, 1)
 *   Bit 2  (2): Delete provably-redundant WORKGROUP shared-only barriers
 *   Bit 4  (4): Fold provably-dead workgroup-ID/local-ID range comparisons
 *   Bit 8  (8): Hoist loop-invariant in-bounds const-offset load_shared
 *   Bit 16(16): Clean up redundant phi/bcsel loop increments + dominated load_shared CSE
 * ===================================================================== */
static unsigned
ir3_x_tile_opt_bits(void)
{
   const int s_v134_tile = 31;
   return (unsigned)(s_v134_tile > 0 ? s_v134_tile : 0);
}

struct pons_u32_range {
   uint32_t lo[4];
   uint32_t hi[4];
};

static void
pons_v134_compute_u32_ranges(nir_shader *s, nir_function_impl *impl,
                             struct pons_u32_range *rng, unsigned n_defs)
{
   for (unsigned i = 0; i < n_defs; i++) {
      for (unsigned c = 0; c < 4; c++) {
         rng[i].lo[c] = 0;
         rng[i].hi[c] = UINT32_MAX;
      }
   }

   bool fixed_wg = !s->info.workgroup_size_variable &&
                   s->info.workgroup_size[0] > 0 &&
                   s->info.workgroup_size[1] > 0 &&
                   s->info.workgroup_size[2] > 0;
   uint32_t wg[3] = {
      s->info.workgroup_size[0],
      s->info.workgroup_size[1],
      s->info.workgroup_size[2],
   };

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            unsigned id = lc->def.index;
            if (id < n_defs && lc->def.bit_size == 32 && lc->def.num_components <= 4) {
               for (unsigned c = 0; c < lc->def.num_components; c++)
                  rng[id].lo[c] = rng[id].hi[c] = lc->value[c].u32;
            }
         } else if (instr->type == nir_instr_type_intrinsic && fixed_wg) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_infos[intr->intrinsic].has_dest)
               continue;
            unsigned id = intr->def.index;
            if (id >= n_defs || intr->def.bit_size != 32)
               continue;
            if (intr->intrinsic == nir_intrinsic_load_local_invocation_id) {
               for (unsigned c = 0; c < MIN2(intr->def.num_components, 3u); c++) {
                  rng[id].lo[c] = 0;
                  rng[id].hi[c] = wg[c] - 1u;
               }
            } else if (intr->intrinsic == nir_intrinsic_load_local_invocation_index) {
               uint64_t tot = (uint64_t)wg[0] * wg[1] * wg[2];
               if (tot > 0 && tot <= UINT32_MAX) {
                  rng[id].lo[0] = 0;
                  rng[id].hi[0] = (uint32_t)(tot - 1u);
               }
            }
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            unsigned id = alu->def.index;
            if (id >= n_defs || alu->def.bit_size != 32 || alu->def.num_components > 4)
               continue;
            unsigned nc = alu->def.num_components;
            switch (alu->op) {
            case nir_op_mov: {
               unsigned s0 = alu->src[0].src.ssa->index;
               if (s0 < n_defs && alu->src[0].src.ssa->bit_size == 32) {
                  for (unsigned c = 0; c < nc; c++) {
                     uint8_t sw = alu->src[0].swizzle[c];
                     if (sw < 4) {
                        rng[id].lo[c] = rng[s0].lo[sw];
                        rng[id].hi[c] = rng[s0].hi[sw];
                     }
                  }
               }
               break;
            }
            case nir_op_ishl: {
               unsigned s0 = alu->src[0].src.ssa->index;
               if (s0 < n_defs && alu->src[0].src.ssa->bit_size == 32 &&
                   nir_src_is_const(alu->src[1].src)) {
                  for (unsigned c = 0; c < nc; c++) {
                     uint8_t sw0 = alu->src[0].swizzle[c];
                     uint8_t sw1 = alu->src[1].swizzle[c];
                     uint32_t k = nir_src_comp_as_uint(alu->src[1].src, sw1) & 31u;
                     if (sw0 < 4 && rng[s0].hi[sw0] <= (UINT32_MAX >> k)) {
                        rng[id].lo[c] = rng[s0].lo[sw0] << k;
                        rng[id].hi[c] = rng[s0].hi[sw0] << k;
                     }
                  }
               }
               break;
            }
            case nir_op_ushr: {
               unsigned s0 = alu->src[0].src.ssa->index;
               if (s0 < n_defs && alu->src[0].src.ssa->bit_size == 32 &&
                   nir_src_is_const(alu->src[1].src)) {
                  for (unsigned c = 0; c < nc; c++) {
                     uint8_t sw0 = alu->src[0].swizzle[c];
                     uint8_t sw1 = alu->src[1].swizzle[c];
                     uint32_t k = nir_src_comp_as_uint(alu->src[1].src, sw1) & 31u;
                     if (sw0 < 4) {
                        rng[id].lo[c] = rng[s0].lo[sw0] >> k;
                        rng[id].hi[c] = rng[s0].hi[sw0] >> k;
                     }
                  }
               }
               break;
            }
            case nir_op_iadd: {
               unsigned s0 = alu->src[0].src.ssa->index;
               unsigned s1 = alu->src[1].src.ssa->index;
               if (s0 < n_defs && s1 < n_defs &&
                   alu->src[0].src.ssa->bit_size == 32 &&
                   alu->src[1].src.ssa->bit_size == 32) {
                  for (unsigned c = 0; c < nc; c++) {
                     uint8_t sw0 = alu->src[0].swizzle[c];
                     uint8_t sw1 = alu->src[1].swizzle[c];
                     if (sw0 < 4 && sw1 < 4 &&
                         (uint64_t)rng[s0].hi[sw0] + (uint64_t)rng[s1].hi[sw1] <= UINT32_MAX) {
                        rng[id].lo[c] = rng[s0].lo[sw0] + rng[s1].lo[sw1];
                        rng[id].hi[c] = rng[s0].hi[sw0] + rng[s1].hi[sw1];
                     }
                  }
               }
               break;
            }
            case nir_op_umin: {
               unsigned s0 = alu->src[0].src.ssa->index;
               unsigned s1 = alu->src[1].src.ssa->index;
               if (s0 < n_defs && s1 < n_defs &&
                   alu->src[0].src.ssa->bit_size == 32 &&
                   alu->src[1].src.ssa->bit_size == 32) {
                  for (unsigned c = 0; c < nc; c++) {
                     uint8_t sw0 = alu->src[0].swizzle[c];
                     uint8_t sw1 = alu->src[1].swizzle[c];
                     if (sw0 < 4 && sw1 < 4) {
                        rng[id].lo[c] = MIN2(rng[s0].lo[sw0], rng[s1].lo[sw1]);
                        rng[id].hi[c] = MIN2(rng[s0].hi[sw0], rng[s1].hi[sw1]);
                     }
                  }
               }
               break;
            }
            case nir_op_umax: {
               unsigned s0 = alu->src[0].src.ssa->index;
               unsigned s1 = alu->src[1].src.ssa->index;
               if (s0 < n_defs && s1 < n_defs &&
                   alu->src[0].src.ssa->bit_size == 32 &&
                   alu->src[1].src.ssa->bit_size == 32) {
                  for (unsigned c = 0; c < nc; c++) {
                     uint8_t sw0 = alu->src[0].swizzle[c];
                     uint8_t sw1 = alu->src[1].swizzle[c];
                     if (sw0 < 4 && sw1 < 4) {
                        rng[id].lo[c] = MAX2(rng[s0].lo[sw0], rng[s1].lo[sw1]);
                        rng[id].hi[c] = MAX2(rng[s0].hi[sw0], rng[s1].hi[sw1]);
                     }
                  }
               }
               break;
            }
            case nir_op_iand: {
               unsigned s0 = alu->src[0].src.ssa->index;
               unsigned s1 = alu->src[1].src.ssa->index;
               if (s0 < n_defs && s1 < n_defs &&
                   alu->src[0].src.ssa->bit_size == 32 &&
                   alu->src[1].src.ssa->bit_size == 32) {
                  for (unsigned c = 0; c < nc; c++) {
                     uint8_t sw0 = alu->src[0].swizzle[c];
                     uint8_t sw1 = alu->src[1].swizzle[c];
                     if (sw0 < 4 && sw1 < 4) {
                        rng[id].lo[c] = 0;
                        rng[id].hi[c] = MIN2(rng[s0].hi[sw0], rng[s1].hi[sw1]);
                     }
                  }
               }
               break;
            }
            default:
               break;
            }
         }
      }
   }
}

/* Bit 4: Exact range-based folding of ult/uge on fixed-workgroup-size CS */
static bool
ir3_nir_opt_v134_tile_dead_range(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_COMPUTE || s->info.workgroup_size_variable)
      return false;

   bool any_prog = false;
   nir_foreach_function_impl(impl, s) {
      unsigned n_defs = impl->ssa_alloc;
      struct pons_u32_range *rng = malloc(n_defs * sizeof(*rng));
      if (!rng)
         continue;
      pons_v134_compute_u32_ranges(s, impl, rng, n_defs);

      nir_builder b = nir_builder_create(impl);
      bool impl_prog = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if ((alu->op != nir_op_ult && alu->op != nir_op_uge) ||
                alu->def.bit_size != 1 || alu->def.num_components != 1)
               continue;
            nir_def *d0 = alu->src[0].src.ssa;
            nir_def *d1 = alu->src[1].src.ssa;
            if (d0->bit_size != 32 || d1->bit_size != 32 ||
                d0->index >= n_defs || d1->index >= n_defs)
               continue;
            uint8_t sw0 = alu->src[0].swizzle[0];
            uint8_t sw1 = alu->src[1].swizzle[0];
            if (sw0 >= 4 || sw1 >= 4)
               continue;
            uint32_t lo0 = rng[d0->index].lo[sw0];
            uint32_t hi0 = rng[d0->index].hi[sw0];
            uint32_t lo1 = rng[d1->index].lo[sw1];
            uint32_t hi1 = rng[d1->index].hi[sw1];

            int fold = -1;
            if (alu->op == nir_op_ult) {
               if (lo0 >= hi1)
                  fold = 0;
               else if (hi0 < lo1)
                  fold = 1;
            } else { /* uge */
               if (lo0 >= hi1)
                  fold = 1;
               else if (hi0 < lo1)
                  fold = 0;
            }
            if (fold >= 0) {
               b.cursor = nir_before_instr(instr);
               nir_def *c = nir_imm_bool(&b, fold != 0);
               nir_def_replace(&alu->def, c);
               impl_prog = true;
            }
         }
      }
      free(rng);
      if (impl_prog) {
         nir_progress(true, impl, nir_metadata_control_flow);
         any_prog = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }
   return any_prog;
}

static bool
pons_v134_is_pure_wg_shared_barrier(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(intr) == SCOPE_WORKGROUP &&
          nir_intrinsic_memory_scope(intr) == SCOPE_WORKGROUP &&
          nir_intrinsic_memory_modes(intr) == nir_var_mem_shared &&
          (nir_intrinsic_memory_semantics(intr) &
           (NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE)) ==
             (NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE);
}

static bool
pons_v134_is_shared_write(const nir_intrinsic_instr *intr, uint32_t *out_lo)
{
   unsigned base = 0;
   nir_src off_src;
   switch (intr->intrinsic) {
   case nir_intrinsic_store_shared:
      base = nir_intrinsic_base(intr);
      off_src = intr->src[1];
      break;
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      base = nir_intrinsic_base(intr);
      off_src = intr->src[0];
      break;
   default:
      return false;
   }
   uint64_t lo = base;
   if (nir_src_is_const(off_src))
      lo += nir_src_as_uint(off_src);
   *out_lo = (lo <= UINT32_MAX) ? (uint32_t)lo : UINT32_MAX;
   return true;
}

/* Compute exact conservative upper byte bound of a load_shared, using enclosing
 * if(ult(idx, lim)) guards when off = ishl(idx, k). */
static uint32_t
pons_v134_load_shared_end(const nir_intrinsic_instr *intr,
                          const struct pons_u32_range *rng, unsigned n_defs)
{
   uint64_t base = nir_intrinsic_base(intr);
   uint64_t sz = (uint64_t)intr->def.num_components * (intr->def.bit_size / 8u);
   if (nir_src_is_const(intr->src[0])) {
      uint64_t end = base + nir_src_as_uint(intr->src[0]) + sz;
      return (end <= UINT32_MAX) ? (uint32_t)end : UINT32_MAX;
   }

   /* Check if offset is ishl(idx, const k) or idx itself, guarded by an enclosing
    * then-branch if(ult(idx, lim)) with known rng[lim].hi. */
   nir_def *off_def = intr->src[0].ssa;
   nir_def *idx_def = off_def;
   uint32_t shift = 0;
   nir_instr *oi = nir_def_instr(off_def);
   if (oi->type == nir_instr_type_alu) {
      nir_alu_instr *oa = nir_instr_as_alu(oi);
      if (oa->op == nir_op_ishl && oa->def.num_components == 1 &&
          nir_src_is_const(oa->src[1].src)) {
         idx_def = oa->src[0].src.ssa;
         shift = nir_src_as_uint(oa->src[1].src) & 31u;
         if (shift > 4)
            return UINT32_MAX;
      }
   }

   uint32_t max_idx = UINT32_MAX;
   if (idx_def->index < n_defs && idx_def->num_components == 1)
      max_idx = rng[idx_def->index].hi[0];

   /* Walk enclosing CF nodes to see if we are in the then-list of if(ult(idx_def, lim)). */
   nir_cf_node *node = &intr->instr.block->cf_node;
   while (node && node->parent) {
      nir_cf_node *parent = node->parent;
      if (parent->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(parent);
         bool in_then = false;
         foreach_list_typed(nir_cf_node, cn, node, &nif->then_list) {
            if (cn == node) {
               in_then = true;
               break;
            }
         }
         if (in_then) {
            nir_instr *ci = nir_def_instr(nif->condition.ssa);
            if (ci->type == nir_instr_type_alu) {
               nir_alu_instr *ca = nir_instr_as_alu(ci);
               if (ca->op == nir_op_ult && ca->src[0].src.ssa == idx_def &&
                   ca->src[1].src.ssa->index < n_defs) {
                  uint8_t sw1 = ca->src[1].swizzle[0];
                  if (sw1 < 4) {
                     uint32_t lim_hi = rng[ca->src[1].src.ssa->index].hi[sw1];
                     if (lim_hi > 0 && lim_hi - 1u < max_idx)
                        max_idx = lim_hi - 1u;
                  }
               }
            }
         }
      }
      node = parent;
   }

   if (max_idx < (1u << 24)) {
      uint64_t end = base + (((uint64_t)max_idx) << shift) + sz;
      if (end <= UINT32_MAX)
         return (uint32_t)end;
   }
   return UINT32_MAX;
}

/* Bit 2: Provably-redundant WORKGROUP shared-only barrier elimination.
 * Sound for RAW, WAW, and WAR hazards via exact forward/backward CFG dataflow. */
static bool
ir3_nir_opt_v134_tile_barrier(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_COMPUTE || s->info.shared_size == 0)
      return false;

   bool any_prog = false;
   nir_foreach_function_impl(impl, s) {
      bool impl_prog = false;
      bool changed = true;
      while (changed) {
         changed = false;
         nir_metadata_require(impl, nir_metadata_block_index);
         unsigned nb = impl->num_blocks;
         unsigned n_defs = impl->ssa_alloc;
         struct pons_u32_range *rng = malloc(n_defs * sizeof(*rng));
         bool *dirty_in = calloc(nb, sizeof(bool));
         bool *dirty_out = calloc(nb, sizeof(bool));
         uint32_t *rhi_in = calloc(nb, sizeof(uint32_t));
         uint32_t *rhi_out = calloc(nb, sizeof(uint32_t));
         uint32_t *wlo_in = malloc(nb * sizeof(uint32_t));
         uint32_t *wlo_out = malloc(nb * sizeof(uint32_t));
         if (!rng || !dirty_in || !dirty_out || !rhi_in || !rhi_out || !wlo_in || !wlo_out) {
            free(rng); free(dirty_in); free(dirty_out);
            free(rhi_in); free(rhi_out); free(wlo_in); free(wlo_out);
            break;
         }
         pons_v134_compute_u32_ranges(s, impl, rng, n_defs);
         for (unsigned i = 0; i < nb; i++) {
            wlo_in[i] = UINT32_MAX;
            wlo_out[i] = UINT32_MAX;
         }

         /* Forward dataflow: dirty_write & read_max_end */
         bool fp = true;
         while (fp) {
            fp = false;
            nir_foreach_block(block, impl) {
               unsigned bi = block->index;
               bool din = false;
               uint32_t rin = 0;
               util_dynarray_foreach(&block->predecessors, nir_block *, predp) {
                  nir_block *pred = *predp;
                  if (dirty_out[pred->index])
                     din = true;
                  if (rhi_out[pred->index] > rin)
                     rin = rhi_out[pred->index];
               }
               dirty_in[bi] = din;
               rhi_in[bi] = rin;
               bool d = din;
               uint32_t r = rin;
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_call) {
                     d = true;
                     r = UINT32_MAX;
                     continue;
                  }
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  uint32_t wlo_dummy;
                  if (pons_v134_is_pure_wg_shared_barrier(intr)) {
                     d = false;
                     r = 0;
                  } else if (intr->intrinsic == nir_intrinsic_barrier) {
                     d = true;
                     r = UINT32_MAX;
                  } else if (pons_v134_is_shared_write(intr, &wlo_dummy)) {
                     d = true;
                  } else if (intr->intrinsic == nir_intrinsic_load_shared) {
                     uint32_t end = pons_v134_load_shared_end(intr, rng, n_defs);
                     if (end > r)
                        r = end;
                  }
               }
               if (d != dirty_out[bi] || r != rhi_out[bi]) {
                  dirty_out[bi] = d;
                  rhi_out[bi] = r;
                  fp = true;
               }
            }
         }

         /* Backward dataflow: write_min_start */
         fp = true;
         while (fp) {
            fp = false;
            nir_foreach_block_reverse(block, impl) {
               unsigned bi = block->index;
               uint32_t wout = UINT32_MAX;
               for (unsigned si = 0; si < 2; si++) {
                  if (block->successors[si]) {
                     unsigned sbi = block->successors[si]->index;
                     if (sbi < nb && wlo_in[sbi] < wout)
                        wout = wlo_in[sbi];
                  }
               }
               wlo_out[bi] = wout;
               uint32_t w = wout;
               nir_foreach_instr_reverse(instr, block) {
                  if (instr->type == nir_instr_type_call) {
                     w = 0;
                     continue;
                  }
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  uint32_t wl = 0;
                  if (pons_v134_is_pure_wg_shared_barrier(intr)) {
                     w = UINT32_MAX;
                  } else if (intr->intrinsic == nir_intrinsic_barrier) {
                     w = 0;
                  } else if (pons_v134_is_shared_write(intr, &wl)) {
                     if (wl < w)
                        w = wl;
                  }
               }
               if (w != wlo_in[bi]) {
                  wlo_in[bi] = w;
                  fp = true;
               }
            }
         }

         /* Find one redundant pure WG shared barrier and remove it */
         nir_intrinsic_instr *to_rm = NULL;
         nir_foreach_block(block, impl) {
            unsigned bi = block->index;
            bool d = dirty_in[bi];
            uint32_t r = rhi_in[bi];
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_call) {
                  d = true;
                  r = UINT32_MAX;
                  continue;
               }
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               uint32_t wlo_dummy;
               if (pons_v134_is_pure_wg_shared_barrier(intr)) {
                  if (!d) {
                     /* Compute wlo strictly AFTER this barrier in this block */
                     uint32_t after_wlo = wlo_out[bi];
                     nir_foreach_instr_reverse(i2, block) {
                        if (i2 == instr)
                           break;
                        if (i2->type == nir_instr_type_call) {
                           after_wlo = 0;
                           continue;
                        }
                        if (i2->type != nir_instr_type_intrinsic)
                           continue;
                        nir_intrinsic_instr *in2 = nir_instr_as_intrinsic(i2);
                        uint32_t wl2 = 0;
                        if (pons_v134_is_pure_wg_shared_barrier(in2))
                           after_wlo = UINT32_MAX;
                        else if (in2->intrinsic == nir_intrinsic_barrier)
                           after_wlo = 0;
                        else if (pons_v134_is_shared_write(in2, &wl2))
                           if (wl2 < after_wlo)
                              after_wlo = wl2;
                     }
                     if (r <= after_wlo) {
                        to_rm = intr;
                        break;
                     }
                  }
                  d = false;
                  r = 0;
               } else if (intr->intrinsic == nir_intrinsic_barrier) {
                  d = true;
                  r = UINT32_MAX;
               } else if (pons_v134_is_shared_write(intr, &wlo_dummy)) {
                  d = true;
               } else if (intr->intrinsic == nir_intrinsic_load_shared) {
                  uint32_t end = pons_v134_load_shared_end(intr, rng, n_defs);
                  if (end > r)
                     r = end;
               }
            }
            if (to_rm)
               break;
         }

         free(rng); free(dirty_in); free(dirty_out);
         free(rhi_in); free(rhi_out); free(wlo_in); free(wlo_out);

         if (to_rm) {
            nir_instr_remove(&to_rm->instr);
            impl_prog = true;
            changed = true;
         }
      }

      if (impl_prog) {
         nir_progress(true, impl, nir_metadata_control_flow);
         any_prog = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }
   return any_prog;
}

struct pons_mem_interval {
   uint32_t lo;
   uint32_t hi;
};

static void
pons_v134_collect_loop_writes(struct exec_list *cf_list,
                              const struct pons_mem_interval *svars, unsigned n_svars,
                              struct pons_mem_interval *writes, unsigned *n_writes,
                              unsigned max_writes, bool *abort_loop)
{
   foreach_list_typed(nir_cf_node, cf, node, cf_list) {
      if (*abort_loop)
         return;
      switch (cf->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(cf);
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_call) {
               *abort_loop = true;
               return;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_barrier) {
               *abort_loop = true;
               return;
            }
            unsigned base = 0, sz = 4;
            nir_src off_src;
            bool is_w = false;
            if (intr->intrinsic == nir_intrinsic_store_shared) {
               base = nir_intrinsic_base(intr);
               off_src = intr->src[1];
               sz = intr->src[0].ssa->num_components * (intr->src[0].ssa->bit_size / 8u);
               is_w = true;
            } else if (intr->intrinsic == nir_intrinsic_shared_atomic ||
                       intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
               base = nir_intrinsic_base(intr);
               off_src = intr->src[0];
               sz = intr->def.bit_size / 8u;
               is_w = true;
            }
            if (!is_w)
               continue;
            if (*n_writes >= max_writes) {
               *abort_loop = true;
               return;
            }
            if (nir_src_is_const(off_src)) {
               uint64_t lo = (uint64_t)base + nir_src_as_uint(off_src);
               uint64_t hi = lo + sz;
               writes[*n_writes].lo = (lo <= UINT32_MAX) ? (uint32_t)lo : UINT32_MAX;
               writes[*n_writes].hi = (hi <= UINT32_MAX) ? (uint32_t)hi : UINT32_MAX;
               (*n_writes)++;
            } else {
               bool matched = false;
               for (unsigned i = 0; i < n_svars; i++) {
                  if (base >= svars[i].lo && base < svars[i].hi) {
                     writes[*n_writes] = svars[i];
                     (*n_writes)++;
                     matched = true;
                     break;
                  }
               }
               if (!matched) {
                  writes[*n_writes].lo = 0;
                  writes[*n_writes].hi = UINT32_MAX;
                  (*n_writes)++;
               }
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(cf);
         pons_v134_collect_loop_writes(&nif->then_list, svars, n_svars, writes, n_writes, max_writes, abort_loop);
         pons_v134_collect_loop_writes(&nif->else_list, svars, n_svars, writes, n_writes, max_writes, abort_loop);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *nl = nir_cf_node_as_loop(cf);
         pons_v134_collect_loop_writes(&nl->body, svars, n_svars, writes, n_writes, max_writes, abort_loop);
         break;
      }
      default:
         break;
      }
   }
}

static void
pons_v134_collect_loop_loads(struct exec_list *cf_list, nir_intrinsic_instr **loads,
                             unsigned *n_loads, unsigned max_loads)
{
   foreach_list_typed(nir_cf_node, cf, node, cf_list) {
      switch (cf->type) {
      case nir_cf_node_block: {
         nir_block *blk = nir_cf_node_as_block(cf);
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_shared &&
                intr->def.bit_size == 32 &&
                nir_src_is_const(intr->src[0]) &&
                *n_loads < max_loads) {
               loads[(*n_loads)++] = intr;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(cf);
         pons_v134_collect_loop_loads(&nif->then_list, loads, n_loads, max_loads);
         pons_v134_collect_loop_loads(&nif->else_list, loads, n_loads, max_loads);
         break;
      }
      case nir_cf_node_loop:
         /* Don't hoist across nested loops directly; inner loop visits itself */
         break;
      default:
         break;
      }
   }
}

static bool
pons_v134_hoist_lds_in_list(nir_shader *s, nir_builder *b, struct exec_list *cf_list,
                            const struct pons_mem_interval *svars, unsigned n_svars)
{
   bool prog = false;
   foreach_list_typed(nir_cf_node, cf, node, cf_list) {
      if (cf->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(cf);
         prog |= pons_v134_hoist_lds_in_list(s, b, &nif->then_list, svars, n_svars);
         prog |= pons_v134_hoist_lds_in_list(s, b, &nif->else_list, svars, n_svars);
      } else if (cf->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(cf);
         prog |= pons_v134_hoist_lds_in_list(s, b, &loop->body, svars, n_svars);

         struct pons_mem_interval writes[64];
         unsigned n_writes = 0;
         bool abort_loop = false;
         pons_v134_collect_loop_writes(&loop->body, svars, n_svars, writes, &n_writes, 64, &abort_loop);
         if (abort_loop)
            continue;

         nir_intrinsic_instr *loads[32];
         unsigned n_loads = 0;
         pons_v134_collect_loop_loads(&loop->body, loads, &n_loads, 32);

         unsigned hoisted_comps = 0;
         nir_block *hoist_blk = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
         for (unsigned i = 0; i < n_loads; i++) {
            nir_intrinsic_instr *ld = loads[i];
            uint64_t lo = (uint64_t)nir_intrinsic_base(ld) + nir_src_as_uint(ld->src[0]);
            uint64_t hi = lo + (uint64_t)ld->def.num_components * 4u;
            if (hi > s->info.shared_size)
               continue;
            if (hoisted_comps + ld->def.num_components > 8u)
               continue;
            bool aliases = false;
            for (unsigned w = 0; w < n_writes; w++) {
               if (!(writes[w].hi <= lo || writes[w].lo >= hi)) {
                  aliases = true;
                  break;
               }
            }
            if (aliases)
               continue;

            b->cursor = nir_after_block_before_jump(hoist_blk);
            nir_def *off = nir_imm_int(b, nir_src_as_uint(ld->src[0]));
            nir_def *new_ld = nir_load_shared(
               b, ld->def.num_components, ld->def.bit_size, off,
               .base = nir_intrinsic_base(ld),
               .align_mul = nir_intrinsic_align_mul(ld),
               .align_offset = nir_intrinsic_align_offset(ld),
               .access = nir_intrinsic_access(ld));
            nir_def_replace(&ld->def, new_ld);
            hoisted_comps += ld->def.num_components;
            prog = true;
         }
      }
   }
   return prog;
}

/* Bit 8: Hoist loop-invariant in-bounds const-offset load_shared out of barrier-free CS loops */
static bool
ir3_nir_opt_v134_tile_hoist_lds(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_COMPUTE || s->info.shared_size == 0)
      return false;

   struct pons_mem_interval svars[64];
   unsigned n_svars = 0;
   nir_foreach_variable_with_modes(var, s, nir_var_mem_shared) {
      if (n_svars >= 64)
         break;
      unsigned sz = glsl_get_explicit_size(var->type, false);
      if (sz > 0) {
         svars[n_svars].lo = var->data.driver_location;
         svars[n_svars].hi = var->data.driver_location + sz;
         n_svars++;
      }
   }
   if (n_svars == 0)
      return false;

   bool any_prog = false;
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      bool prog = pons_v134_hoist_lds_in_list(s, &b, &impl->body, svars, n_svars);
      if (prog) {
         nir_progress(true, impl, nir_metadata_control_flow);
         any_prog = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }
   return any_prog;
}

static bool
pons_v134_scalar_alu_equiv(nir_def *a, nir_def *b)
{
   if (a == b)
      return true;
   if (a->bit_size != b->bit_size || a->num_components != 1 || b->num_components != 1)
      return false;
   nir_instr *ia = nir_def_instr(a);
   nir_instr *ib = nir_def_instr(b);
   if (ia->type != ib->type)
      return false;
   if (ia->type == nir_instr_type_load_const) {
      nir_load_const_instr *la = nir_instr_as_load_const(ia);
      nir_load_const_instr *lb = nir_instr_as_load_const(ib);
      return la->value[0].u64 == lb->value[0].u64;
   }
   if (ia->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *aa = nir_instr_as_alu(ia);
   nir_alu_instr *ab = nir_instr_as_alu(ib);
   if (aa->op != ab->op || aa->fp_math_ctrl != ab->fp_math_ctrl)
      return false;
   unsigned nsrc = nir_op_infos[aa->op].num_inputs;
   if (nsrc == 2 && (aa->op == nir_op_iadd || aa->op == nir_op_imul)) {
      bool direct = pons_v134_scalar_alu_equiv(aa->src[0].src.ssa, ab->src[0].src.ssa) &&
                    aa->src[0].swizzle[0] == ab->src[0].swizzle[0] &&
                    pons_v134_scalar_alu_equiv(aa->src[1].src.ssa, ab->src[1].src.ssa) &&
                    aa->src[1].swizzle[0] == ab->src[1].swizzle[0];
      if (direct)
         return true;
      return pons_v134_scalar_alu_equiv(aa->src[0].src.ssa, ab->src[1].src.ssa) &&
             aa->src[0].swizzle[0] == ab->src[1].swizzle[0] &&
             pons_v134_scalar_alu_equiv(aa->src[1].src.ssa, ab->src[0].src.ssa) &&
             aa->src[1].swizzle[0] == ab->src[0].swizzle[0];
   }
   for (unsigned i = 0; i < nsrc; i++) {
      if (aa->src[i].swizzle[0] != ab->src[i].swizzle[0] ||
          !pons_v134_scalar_alu_equiv(aa->src[i].src.ssa, ab->src[i].src.ssa))
         return false;
   }
   return true;
}

/* Bit 16: Fold redundant bcsel(cond_phi, val_phi, fallback) -> fallback
 * and CSE dominated const-offset load_shared across write-free regions. */
static bool
ir3_nir_opt_v134_tile_cleanup(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_COMPUTE || s->info.shared_size == 0)
      return false;

   bool any_prog = false;
   nir_foreach_function_impl(impl, s) {
      nir_metadata_require(impl, nir_metadata_dominance | nir_metadata_block_index);
      bool impl_prog = false;
      nir_builder b = nir_builder_create(impl);

      /* 16a: Fold redundant bcsel(cond_phi, val_phi, fallback) -> fallback */
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_bcsel || alu->def.num_components != 1 ||
                alu->def.bit_size != 32)
               continue;
            nir_instr *ci = nir_def_instr(alu->src[0].src.ssa);
            nir_instr *vi = nir_def_instr(alu->src[1].src.ssa);
            nir_def *fb = alu->src[2].src.ssa;
            if (ci->type != nir_instr_type_phi || vi->type != nir_instr_type_phi ||
                ci->block != block || vi->block != block || fb->num_components != 1)
               continue;
            nir_phi_instr *cphi = nir_instr_as_phi(ci);
            nir_phi_instr *vphi = nir_instr_as_phi(vi);
            bool all_match = true;
            nir_foreach_phi_src(cs, cphi) {
               nir_def *cval = cs->src.ssa;
               nir_def *vval = NULL;
               nir_foreach_phi_src(vs, vphi) {
                  if (vs->pred == cs->pred) {
                     vval = vs->src.ssa;
                     break;
                  }
               }
               if (!vval) {
                  all_match = false;
                  break;
               }
               if (nir_src_is_const(cs->src)) {
                  if (!nir_src_as_bool(cs->src))
                     continue; /* false -> picks fallback */
                  if (pons_v134_scalar_alu_equiv(vval, fb))
                     continue;
                  all_match = false;
                  break;
               }
               /* Check if vval is a phi in cs->pred right after if(cval) whose then-arm == fb */
               nir_instr *vvi = nir_def_instr(vval);
               if (vvi->type == nir_instr_type_phi && vvi->block == cs->pred) {
                  nir_cf_node *prev = nir_cf_node_prev(&cs->pred->cf_node);
                  if (prev && prev->type == nir_cf_node_if) {
                     nir_if *pif = nir_cf_node_as_if(prev);
                     if (pif->condition.ssa == cval) {
                        nir_block *then_last = nir_if_last_then_block(pif);
                        nir_phi_instr *vp2 = nir_instr_as_phi(vvi);
                        bool matched_then = false;
                        nir_foreach_phi_src(vs2, vp2) {
                           if (vs2->pred == then_last &&
                               pons_v134_scalar_alu_equiv(vs2->src.ssa, fb)) {
                              matched_then = true;
                              break;
                           }
                        }
                        if (matched_then)
                           continue;
                     }
                  }
               }
               all_match = false;
               break;
            }
            if (all_match) {
               nir_def_replace(&alu->def, fb);
               impl_prog = true;
            }
         }
      }

      /* 16b: CSE dominated const-offset load_shared when no shared write aliases it
       * on any path between the dominating load and the redundant load. */
      struct pons_mem_interval svars[64];
      unsigned n_svars = 0;
      nir_foreach_variable_with_modes(var, s, nir_var_mem_shared) {
         if (n_svars >= 64)
            break;
         unsigned sz = glsl_get_explicit_size(var->type, false);
         if (sz > 0) {
            svars[n_svars].lo = var->data.driver_location;
            svars[n_svars].hi = var->data.driver_location + sz;
            n_svars++;
         }
      }

      nir_intrinsic_instr *all_lds[64];
      unsigned n_all_lds = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_shared &&
                   intr->def.bit_size == 32 &&
                   nir_src_is_const(intr->src[0]) &&
                   n_all_lds < 64) {
                  all_lds[n_all_lds++] = intr;
               }
            }
         }
      }

      unsigned nb = impl->num_blocks;
      bool *vis = calloc(nb, sizeof(bool));
      nir_block **stk = malloc(nb * sizeof(*stk));
      if (vis && stk) {
         for (unsigned i = 0; i < n_all_lds; i++) {
            nir_intrinsic_instr *ld2 = all_lds[i];
            if (ld2->def.num_components != 1)
               continue;
            uint32_t lo2 = nir_intrinsic_base(ld2) + nir_src_as_uint(ld2->src[0]);
            uint32_t hi2 = lo2 + 4u;
            for (unsigned j = 0; j < n_all_lds; j++) {
               if (i == j)
                  continue;
               nir_intrinsic_instr *ld1 = all_lds[j];
               if (ld1->instr.block == ld2->instr.block)
                  continue;
               if (!nir_block_dominates(ld1->instr.block, ld2->instr.block))
                  continue;
               uint32_t lo1 = nir_intrinsic_base(ld1) + nir_src_as_uint(ld1->src[0]);
               uint32_t hi1 = lo1 + ld1->def.num_components * 4u;
               if (lo2 < lo1 || hi2 > hi1 || ((lo2 - lo1) & 3u) != 0)
                  continue;
               /* Verify NO aliasing shared write exists on any path ld1->block .. ld2->block */
               memset(vis, 0, nb * sizeof(bool));
               unsigned top = 0;
               vis[ld2->instr.block->index] = true;
               stk[top++] = ld2->instr.block;
               bool clobbered = false;
               while (top > 0 && !clobbered) {
                  nir_block *cur = stk[--top];
                  bool past_ld1 = (cur != ld1->instr.block);
                  nir_foreach_instr(ins, cur) {
                     if (ins == &ld1->instr) {
                        past_ld1 = true;
                        continue;
                     }
                     if (ins == &ld2->instr)
                        break;
                     if (!past_ld1)
                        continue;
                     if (ins->type == nir_instr_type_call) {
                        clobbered = true;
                        break;
                     }
                     if (ins->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *in = nir_instr_as_intrinsic(ins);
                     unsigned wb = 0, wsz = 4;
                     nir_src woff;
                     bool is_w = false;
                     if (in->intrinsic == nir_intrinsic_store_shared) {
                        wb = nir_intrinsic_base(in); woff = in->src[1];
                        wsz = in->src[0].ssa->num_components * (in->src[0].ssa->bit_size / 8u);
                        is_w = true;
                     } else if (in->intrinsic == nir_intrinsic_shared_atomic ||
                                in->intrinsic == nir_intrinsic_shared_atomic_swap) {
                        wb = nir_intrinsic_base(in); woff = in->src[0];
                        wsz = in->def.bit_size / 8u;
                        is_w = true;
                     }
                     if (!is_w)
                        continue;
                     uint32_t wlo = 0, whi = UINT32_MAX;
                     if (nir_src_is_const(woff)) {
                        wlo = wb + nir_src_as_uint(woff);
                        whi = wlo + wsz;
                     } else {
                        for (unsigned sv = 0; sv < n_svars; sv++) {
                           if (wb >= svars[sv].lo && wb < svars[sv].hi) {
                              wlo = svars[sv].lo;
                              whi = svars[sv].hi;
                              break;
                           }
                        }
                     }
                     if (!(whi <= lo2 || wlo >= hi2)) {
                        clobbered = true;
                        break;
                     }
                  }
                  if (cur == ld1->instr.block)
                     continue;
                  util_dynarray_foreach(&cur->predecessors, nir_block *, predp) {
                     nir_block *pred = *predp;
                     if (!vis[pred->index]) {
                        vis[pred->index] = true;
                        stk[top++] = pred;
                     }
                  }
               }
               if (!clobbered) {
                  b.cursor = nir_before_instr(&ld2->instr);
                  unsigned comp = (lo2 - lo1) / 4u;
                  nir_def *rep = (ld1->def.num_components == 1)
                                    ? &ld1->def
                                    : nir_channel(&b, &ld1->def, comp);
                  nir_def_replace(&ld2->def, rep);
                  impl_prog = true;
                  break;
               }
            }
         }
      }
      free(vis);
      free(stk);

      if (impl_prog) {
         nir_progress(true, impl, nir_metadata_control_flow);
         any_prog = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }
   return any_prog;
}

/* Bit 1: Subgroup compaction for shared_atomic(iadd, const_addr, 1).
 * Replaces per-lane LDS atomicAdd(off, 1) with ballot + bitcount + single elected
 * leader atomicAdd(off, wave_cnt) + read_first_invocation + exclusive prefix offset. */
static bool
ir3_nir_opt_v134_tile_atomic(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_COMPUTE || s->info.shared_size == 0)
      return false;

   bool any_prog = false;
   nir_foreach_function_impl(impl, s) {
      bool impl_prog = false;
      nir_builder b = nir_builder_create(impl);
      bool changed = true;
      while (changed) {
         changed = false;
         nir_foreach_block(block, impl) {
            nir_intrinsic_instr *target = NULL;
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_shared_atomic ||
                   nir_intrinsic_atomic_op(intr) != nir_atomic_op_iadd ||
                   intr->def.bit_size != 32 ||
                   !nir_src_is_const(intr->src[0]) ||
                   !nir_src_is_const(intr->src[1]) ||
                   nir_src_as_uint(intr->src[1]) != 1u)
                  continue;
               /* Skip if already inside if (elect) */
               nir_cf_node *parent = block->cf_node.parent;
               if (parent && parent->type == nir_cf_node_if) {
                  nir_if *pif = nir_cf_node_as_if(parent);
                  nir_instr *ci = nir_def_instr(pif->condition.ssa);
                  if (ci->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(ci)->intrinsic == nir_intrinsic_elect)
                     continue;
               }
               target = intr;
               break;
            }
            if (!target)
               continue;

            bool used = !nir_def_is_unused(&target->def);
            nir_def *addr = target->src[0].ssa;
            unsigned base = nir_intrinsic_base(target);
            enum gl_access_qualifier access = nir_intrinsic_access(target);

            b.cursor = nir_before_instr(&target->instr);
            nir_def *ballot = nir_ballot(&b, 4, 32, nir_imm_true(&b));
            nir_def *wave_cnt = nir_ballot_bit_count_reduce(&b, ballot);
            nir_def *lane_off = used ? nir_ballot_bit_count_exclusive(&b, ballot) : NULL;
            nir_def *elected = nir_elect(&b, 1);

            nir_if *nif = nir_push_if(&b, elected);
            nir_def *base_idx = nir_shared_atomic(
               &b, 32, addr, wave_cnt,
               .base = base,
               .atomic_op = nir_atomic_op_iadd,
               .access = access);
            nir_pop_if(&b, nif);

            if (used) {
               nir_def *base_phi = nir_if_phi(&b, base_idx, nir_undef(&b, 1, 32));
               nir_def *wave_base = nir_read_first_invocation(&b, base_phi);
               nir_def *new_idx = nir_iadd(&b, wave_base, lane_off);
               nir_def_replace(&target->def, new_idx);
            } else {
               nir_instr_remove(&target->instr);
            }

            impl_prog = true;
            changed = true;
            break;
         }
      }
      if (impl_prog) {
         nir_progress(true, impl, nir_metadata_none);
         any_prog = true;
      } else {
         nir_progress(false, impl, nir_metadata_all);
      }
   }
   return any_prog;
}

/* OOT-fix19 (IR3_X_ATOMIC_ZEROSKIP=1, default 0): exact zero-skip guard on
 * unused-return global ssbo_atomic(iadd, dst, val) fed by load_shared in
 * compute histogram/reduction shaders. atomicAdd(dst, 0) is a strict no-op. */
static int
ir3_x_atomic_zeroskip_mode(void)
{
   const int s = 1;
   return s;
}

static bool
ir3_nir_opt_cs_atomic_zeroskip(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_COMPUTE || s->info.shared_size == 0)
      return false;

   bool has_shared_atomic = false;
   nir_intrinsic_instr *ssbo_adds[16];
   unsigned n_adds = 0;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(in, blk) {
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
            if (ii->intrinsic == nir_intrinsic_shared_atomic &&
                nir_intrinsic_atomic_op(ii) == nir_atomic_op_iadd) {
               has_shared_atomic = true;
            } else if (ii->intrinsic == nir_intrinsic_ssbo_atomic &&
                       nir_intrinsic_atomic_op(ii) == nir_atomic_op_iadd &&
                       nir_def_is_unused(&ii->def) &&
                       !nir_src_is_const(ii->src[2])) {
               nir_instr *si = nir_def_instr(ii->src[2].ssa);
               if (si->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(si)->intrinsic == nir_intrinsic_load_shared &&
                   n_adds < ARRAY_SIZE(ssbo_adds)) {
                  ssbo_adds[n_adds++] = ii;
               }
            }
         }
      }
   }

   if (!has_shared_atomic || n_adds == 0)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   for (unsigned i = 0; i < n_adds; i++) {
      nir_intrinsic_instr *ii = ssbo_adds[i];
      nir_builder b = nir_builder_at(nir_before_instr(&ii->instr));
      nir_def *nz = nir_ine_imm(&b, ii->src[2].ssa, 0);
      nir_if *nif = nir_push_if(&b, nz);
      nir_pop_if(&b, nif);
      nir_instr_move(nir_before_block(nir_if_first_then_block(nif)), &ii->instr);
   }
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

void
ir3_finalize_nir(struct ir3_compiler *compiler,
                 const struct ir3_shader_nir_options *options,
                 nir_shader *s)
{
   MESA_TRACE_FUNC();

   struct nir_lower_tex_options tex_options = {
      .lower_rect = 0,
      .lower_tg4_offsets = true,
      .lower_invalid_implicit_lod = true,
      .lower_index_to_offset = true,
   };

   if (compiler->gen >= 4) {
      /* a4xx seems to have *no* sam.p */
      tex_options.lower_txp = ~0; /* lower all txp */
   } else {
      /* a3xx just needs to avoid sam.p for 3d tex */
      tex_options.lower_txp = (1 << GLSL_SAMPLER_DIM_3D);
   }

   if (ir3_shader_debug & IR3_DBG_DISASM) {
      mesa_logi("----------------------");
      nir_log_shaderi(s);
      mesa_logi("----------------------");
   }

   /* For vertex inputs, we expect them to all be at the top. FS inputs are also
    * more optimal at the top.
    */
   if (s->info.stage == MESA_SHADER_VERTEX ||
       s->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, s, nir_opt_move_to_top,
               nir_move_to_top_input_loads_simple |
               nir_move_to_top_input_loads_complex_baryc);
   }

   if (s->info.stage == MESA_SHADER_GEOMETRY) {
      /* nir_unlower_io_to_vars expects constant indirect offsets to be folded
       * in.
       */
      NIR_PASS(_, s, nir_opt_constant_folding);
      NIR_PASS(_, s, nir_opt_dce);

      /* GS lowering works most easily with variables, so temporarily switch
       * inputs/outputs to variables and then switch back after the lowering is
       * done.
       */
      NIR_PASS(_, s, nir_unlower_io_to_vars, false);
      /* nir_lower_io doesn't work with compact variables and non-constant
       * indices, so clean up output of unlower_io_to_vars.
       */
      NIR_PASS(_, s, nir_opt_constant_folding);
      NIR_PASS(_, s, nir_opt_dce);

      NIR_PASS(_, s, ir3_nir_lower_gs);

      ir3_nir_lower_io(s);
   }

   NIR_PASS(_, s, nir_lower_frexp);
   NIR_PASS(_, s, nir_lower_amul, ir3_glsl_type_size);

   OPT(s, nir_lower_tex, &tex_options);
   OPT(s, nir_lower_load_const_to_scalar);

   NIR_PASS(_, s, ir3_nir_lower_sparse_residency);
   NIR_PASS(_, s, ir3_nir_min_lod_workaround);

   if (compiler->info->props.cube_coord_hang_quirk)
      NIR_PASS(_, s, ir3_nir_lower_cube_coord);

   /* for opencl kernels, TPL1_MODE_CNTL should be configured for
    * isammode=CL and .arraycoordroundmode = ROUND_NEAREST_EVEN,
    * as opposed to gl/vk compute shaders which follow GL rules:
    */
   if (compiler->array_index_add_half && (s->info.stage != MESA_SHADER_KERNEL))
      OPT(s, ir3_nir_lower_array_sampler);

   OPT(s, ir3_nir_lower_image_processing);

   if (compiler->gen >= 6) {
      OPT(s, ir3_nir_lower_shader_clock, compiler);
   }

   OPT(s, nir_lower_is_helper_invocation);
   OPT(s, nir_opt_combine_barriers, NULL, NULL);

   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(compiler, &optimize_options, s);

   /* do idiv lowering after first opt loop to get a chance to propagate
    * constants for divide by immed power-of-two:
    */
   nir_lower_idiv_options idiv_options = {
      .allow_fp16 = true,
      /* a8xx umul_high is 5 instructions (mull.u + 3x mad32.u16 +
       * shb).  rcp was +1 ulp on a690, x2-90 and a830.
       */
      .fp32_udiv_correction = true,
   };
   bool progress = OPT(s, nir_opt_idiv_const, 8);
   progress |= OPT(s, nir_lower_idiv, &idiv_options);

   /* Remove unused components from IO loads. */
   progress |= OPT(s, nir_opt_shrink_vectors, true);

   if (OPT(s, ir3_nir_reassoc_isub)) {
      OPT(s, nir_opt_constant_folding);
      OPT(s, nir_opt_algebraic);
      OPT(s, nir_opt_cse);
      progress = true;
   }

   /* Keep the exact address rewrite and its width policy in one option.
    * The option's canonical startup value also participates in cache keys.
    */
   const bool material_vectorize = s->info.stage == MESA_SHADER_FRAGMENT &&
      ir3_x_material_vectorize_enabled();
   if (material_vectorize && OPT(s, ir3_nir_ssbo_byte_offset)) {
      bool p;
      do {
         p = OPT(s, nir_opt_algebraic);
         p |= OPT(s, nir_opt_constant_folding);
         p |= OPT(s, nir_opt_cse);
         p |= OPT(s, nir_opt_dce);
      } while (p);
      progress = true;
   }

   /* Do load/store vectorization after the first opt loop to give us a chance
    * to optimize lowered SSBO pointers. Without the first opt loop every
    * SSBO load/store with a different pointer looks like it has a different
    * descriptor, even when it doesn't.
    */
   {
      const int x_ubo_align_pre = 2;
      if (x_ubo_align_pre > 0 && OPT(s, ir3_nir_opt_ubo_align)) {
         OPT(s, nir_opt_algebraic);
         OPT(s, nir_opt_constant_folding);
         OPT(s, nir_opt_cse);
         progress = true;
      }
   }

   {
      const int x_private_lds = 1;
      if (x_private_lds > 0 && OPT(s, ir3_nir_opt_private_lds, x_private_lds)) {
         OPT(s, nir_lower_vars_to_ssa);
         OPT(s, nir_opt_copy_prop);
         OPT(s, nir_opt_dce);
         progress = true;
      }
   }

   nir_load_store_vectorize_options vectorize_opts = {
      .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_shared |
               nir_var_uniform | nir_var_mem_global | nir_var_shader_temp,
      .callback = material_vectorize ? ir3_nir_should_vectorize_material_mem
                                     : ir3_nir_should_vectorize_mem,
      .robust_modes = options->robust_modes,
      .cb_data = compiler,
   };
   progress |= OPT(s, nir_opt_load_store_vectorize, &vectorize_opts);

   if (progress)
      ir3_optimize_loop(compiler, &optimize_options, s);

   OPT(s, nir_remove_dead_variables, nir_var_function_temp, NULL);

   if (ir3_shader_debug & IR3_DBG_DISASM) {
      mesa_logi("----------------------");
      nir_log_shaderi(s);
      mesa_logi("----------------------");
   }

   /* st_program.c's parameter list optimization requires that future nir
    * variants don't reallocate the uniform storage, so we have to remove
    * uniforms that occupy storage.  But we don't want to remove samplers,
    * because they're needed for YUV variant lowering.
    */
   nir_foreach_uniform_variable_safe (var, s) {
      if (var->data.mode == nir_var_uniform &&
          (glsl_type_get_image_count(var->type) ||
           glsl_type_get_sampler_count(var->type)))
         continue;

      exec_node_remove(&var->node);
   }
   nir_validate_shader(s, "after uniform var removal");

   nir_sweep(s);
}

static bool
lower_subgroup_id_filter(const nir_instr *instr, const void *unused)
{
   (void)unused;

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_load_subgroup_invocation ||
          intr->intrinsic == nir_intrinsic_load_subgroup_id ||
          intr->intrinsic == nir_intrinsic_load_num_subgroups;
}

static nir_def *
lower_subgroup_id(nir_builder *b, nir_instr *instr, void *_shader)
{
   struct ir3_shader *shader = _shader;

   /* Vulkan allows implementations to tile workgroup invocations even when
    * subgroup operations are involved, which is implied by this Note:
    *
    *    "There is no direct relationship between SubgroupLocalInvocationId and
    *    LocalInvocationId or LocalInvocationIndex."
    *
    * However there is no way to get SubgroupId directly, so we have to use
    * LocalInvocationIndex here. This means that whenever we do this lowering we
    * have to force linear dispatch to make sure that the relation between
    * SubgroupId/SubgroupLocalInvocationId and LocalInvocationIndex is what we
    * expect, unless the shader forces us to do the quad layout in which case we
    * have to use the tiled layout.
    */
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_subgroup_id &&
       shader->nir->info.derivative_group == DERIVATIVE_GROUP_QUADS) {
      /* We have to manually figure out which subgroup we're in using the
       * tiling. The tiling is 4x4, unless one of the dimensions is not a
       * multiple of 4 in which case it drops to 2.
       */
      nir_def *local_size = nir_load_workgroup_size(b);
      nir_def *local_size_x = nir_channel(b, local_size, 0);
      nir_def *local_size_y = nir_channel(b, local_size, 1);
      /* Calculate the shift from invocation to tile index for x and y */
      nir_def *x_shift = nir_bcsel(b,
                                   nir_ieq_imm(b,
                                               nir_iand_imm(b, local_size_x, 3),
                                               0),
                                   nir_imm_int(b, 2), nir_imm_int(b, 1));
      nir_def *y_shift = nir_bcsel(b,
                                   nir_ieq_imm(b,
                                               nir_iand_imm(b, local_size_y, 3),
                                               0),
                                   nir_imm_int(b, 2), nir_imm_int(b, 1));
      nir_def *id = nir_load_local_invocation_id(b);
      nir_def *id_x = nir_channel(b, id, 0);
      nir_def *id_y = nir_channel(b, id, 1);
      /* Calculate which tile we're in */
      nir_def *tile_id =
         nir_iadd(b, nir_imul24(b, nir_ishr(b, id_y, y_shift),
                                nir_ishr(b, local_size_x, x_shift)),
                  nir_ishr(b, id_x, x_shift));
      /* Finally calculate the subgroup id */
      return nir_ishr(b, tile_id, nir_isub(b,
                                           nir_load_subgroup_id_shift_ir3(b),
                                           nir_iadd(b, x_shift, y_shift)));
   }

   /* Just use getfiberid if we have to use tiling */
   if (intr->intrinsic == nir_intrinsic_load_subgroup_invocation &&
       shader->nir->info.derivative_group == DERIVATIVE_GROUP_QUADS) {
      return NULL;
   }


   if (intr->intrinsic == nir_intrinsic_load_subgroup_invocation) {
      shader->cs.force_linear_dispatch = true;
      return nir_iand(
         b, nir_load_local_invocation_index(b),
         nir_iadd_imm(b, nir_load_subgroup_size(b), -1));
   } else if (intr->intrinsic == nir_intrinsic_load_subgroup_id) {
      shader->cs.force_linear_dispatch = true;
      return nir_ishr(b, nir_load_local_invocation_index(b),
                      nir_load_subgroup_id_shift_ir3(b));
   } else {
      assert(intr->intrinsic == nir_intrinsic_load_num_subgroups);
      /* If the workgroup size is constant,
       * nir_lower_compute_system_values() will replace local_size with a
       * constant so this can mostly be constant folded away.
       */
      nir_def *local_size = nir_load_workgroup_size(b);
      nir_def *size =
         nir_imul24(b, nir_channel(b, local_size, 0),
                    nir_imul24(b, nir_channel(b, local_size, 1),
                               nir_channel(b, local_size, 2)));
      nir_def *one = nir_imm_int(b, 1);
      return nir_iadd(b, one,
                      nir_ishr(b, nir_isub(b, size, one),
                               nir_load_subgroup_id_shift_ir3(b)));
   }
}

static bool
ir3_nir_lower_subgroup_id_cs(nir_shader *nir, struct ir3_shader *shader)
{
   return nir_shader_lower_instructions(nir, lower_subgroup_id_filter,
                                        lower_subgroup_id, shader);
}

/**
 * Call nir_lower_io with the appropriate arguments.
 */
void
ir3_nir_lower_io(nir_shader *s)
{
   NIR_PASS(_, s, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            ir3_glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);
   NIR_PASS(_, s, nir_opt_dce);
   NIR_PASS(_, s, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out,
            &(nir_remove_dead_variables_options) {});

   if (s->xfb_info) {
      NIR_PASS(_, s, nir_opt_constant_folding);
      NIR_PASS(_, s, nir_io_add_intrinsic_xfb_info);
   }

   s->info.io_lowered = true;
}

/**
 * Late passes that need to be done after pscreen->finalize_nir()
 */

static bool
is_iand_same_base(nir_def *cand, nir_def *base, uint32_t *out_mask)
{
   if (nir_def_instr(cand)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(nir_def_instr(cand));
   if (a->op != nir_op_iand || a->def.bit_size != 32)
      return false;
   for (int i = 0; i < 2; i++) {
      if (a->src[i].src.ssa == base && nir_src_is_const(a->src[1 - i].src)) {
         *out_mask = nir_src_as_uint(a->src[1 - i].src);
         return true;
      }
   }
   return false;
}

static nir_def *
peel_ineg(nir_def *v)
{
   if (nir_def_instr(v)->type != nir_instr_type_alu)
      return NULL;
   nir_alu_instr *a = nir_instr_as_alu(nir_def_instr(v));
   if (a->op == nir_op_ineg && a->def.bit_size == 32 && a->def.num_components == 1)
      return a->src[0].src.ssa;
   return NULL;
}

static bool
known_small_u32(nir_def *v, uint32_t *max_val)
{
   if (nir_def_instr(v)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(nir_def_instr(v));
   if (a->op == nir_op_iand && a->def.bit_size == 32) {
      for (int i = 0; i < 2; i++) {
         if (nir_src_is_const(a->src[i].src)) {
            *max_val = nir_src_as_uint(a->src[i].src);
            return true;
         }
      }
   }
   return false;
}

static bool
reassoc_isub_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   b->cursor = nir_before_instr(instr);

   /* Convert ishr(x, sh) -> ushr(x, sh) when x is provably non-negative (bit 31 == 0) */
   if (alu->op == nir_op_ishr && nir_src_is_const(alu->src[1].src)) {
      nir_def *v = alu->src[0].src.ssa;
      uint32_t max_v = 0;
      if (known_small_u32(v, &max_v) && max_v <= 0x7fffffffu) {
         nir_def *res = nir_ushr(b, v, alu->src[1].src.ssa);
         nir_def_replace(&alu->def, res);
         return true;
      }
      if (nir_def_instr(v)->type == nir_instr_type_alu) {
         nir_alu_instr *va = nir_instr_as_alu(nir_def_instr(v));
         if (va->op == nir_op_iadd && va->def.num_components == 1) {
            for (int i = 0; i < 2; i++) {
               if (nir_src_is_const(va->src[i].src)) {
                  uint32_t k = nir_src_as_uint(va->src[i].src);
                  uint32_t max_o = 0;
                  if (known_small_u32(va->src[1 - i].src.ssa, &max_o) &&
                      (uint64_t)max_o + (uint64_t)k <= 0x7fffffffull) {
                     nir_def *res = nir_ushr(b, v, alu->src[1].src.ssa);
                     nir_def_replace(&alu->def, res);
                     return true;
                  }
               }
            }
         }
      }
   }

   /* Fold ushr(iadd(small_x, K), sh) -> iadd(ushr(small_x, sh), K >> sh)
    * when (K & ((1<<sh)-1)) == 0 and small_x + K cannot wrap 32 bits. */
   if (alu->op == nir_op_ushr && nir_src_is_const(alu->src[1].src)) {
      uint32_t sh = nir_src_as_uint(alu->src[1].src) & 31u;
      nir_def *v = alu->src[0].src.ssa;
      if (sh > 0 && nir_def_instr(v)->type == nir_instr_type_alu) {
         nir_alu_instr *va = nir_instr_as_alu(nir_def_instr(v));
         if (va->op == nir_op_iadd && va->def.num_components == 1) {
            for (int i = 0; i < 2; i++) {
               if (nir_src_is_const(va->src[i].src)) {
                  uint32_t k = nir_src_as_uint(va->src[i].src);
                  nir_def *other = va->src[1 - i].src.ssa;
                  uint32_t max_o = 0;
                  if ((k & ((1u << sh) - 1u)) == 0 &&
                      known_small_u32(other, &max_o) &&
                      (uint64_t)max_o + (uint64_t)k <= 0xffffffffull) {
                     nir_def *res = nir_iadd_imm(b, nir_ushr_imm(b, other, sh), k >> sh);
                     nir_def_replace(&alu->def, res);
                     return true;
                  }
               }
            }
         }
      }
      return false;
   }

   /* Handle both isub(lhs, rhs) and iadd(lhs, ineg(rhs)) */
   nir_def *lhs = NULL, *rhs = NULL;
   if (alu->op == nir_op_isub) {
      lhs = alu->src[0].src.ssa;
      rhs = alu->src[1].src.ssa;
   } else if (alu->op == nir_op_iadd) {
      nir_def *n1 = peel_ineg(alu->src[1].src.ssa);
      nir_def *n0 = peel_ineg(alu->src[0].src.ssa);
      if (n1) {
         lhs = alu->src[0].src.ssa;
         rhs = n1;
      } else if (n0) {
         lhs = alu->src[1].src.ssa;
         rhs = n0;
      } else {
         return false;
      }
   } else {
      return false;
   }

   if (lhs->num_components != 1 || rhs->num_components != 1)
      return false;

   /* 1. a - (a & mask) == a & ~mask */
   uint32_t mask = 0;
   if (is_iand_same_base(rhs, lhs, &mask)) {
      /* UBO byte offsets retain their sub-vec4 component bits. */
      uint32_t keep = ~mask;
      nir_def *res = nir_iand_imm(b, lhs, keep);
      nir_def_replace(&alu->def, res);
      return true;
   }

   if (nir_def_instr(lhs)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *la = nir_instr_as_alu(nir_def_instr(lhs));

   /* 2. (a + c) - (a & mask) == (a & ~mask) + c */
   if (la->op == nir_op_iadd && la->def.num_components == 1) {
      nir_def *a = la->src[0].src.ssa;
      nir_def *c = la->src[1].src.ssa;
      if (a->num_components == 1 && c->num_components == 1) {
         if (is_iand_same_base(rhs, a, &mask)) {
            uint32_t keep = ~mask;
            nir_def *res = nir_iadd(b, nir_iand_imm(b, a, keep), c);
            nir_def_replace(&alu->def, res);
            return true;
         }
         if (is_iand_same_base(rhs, c, &mask)) {
            uint32_t keep = ~mask;
            nir_def *res = nir_iadd(b, nir_iand_imm(b, c, keep), a);
            nir_def_replace(&alu->def, res);
            return true;
         }
         if (nir_src_is_const(la->src[1].src)) {
            nir_def *res = nir_iadd(b, nir_isub(b, a, rhs), c);
            nir_def_replace(&alu->def, res);
            return true;
         }
         if (nir_src_is_const(la->src[0].src)) {
            nir_def *res = nir_iadd(b, nir_isub(b, c, rhs), a);
            nir_def_replace(&alu->def, res);
            return true;
         }
      }
   }

   /* 3. (K + x + y) - rhs -> ((x + y) - rhs) + K */
   if (la->op == nir_op_iadd3 && la->def.num_components == 1) {
      for (int i = 0; i < 3; i++) {
         if (nir_src_is_const(la->src[i].src)) {
            nir_def *k = la->src[i].src.ssa;
            nir_def *x = la->src[(i + 1) % 3].src.ssa;
            nir_def *y = la->src[(i + 2) % 3].src.ssa;
            if (x->num_components == 1 && y->num_components == 1) {
               nir_def *res = nir_iadd(b, nir_isub(b, nir_iadd(b, x, y), rhs), k);
               nir_def_replace(&alu->def, res);
               return true;
            }
         }
      }
   }

   return false;
}

bool
ir3_nir_reassoc_isub(nir_shader *s)
{
   const int en = 1;
   if (!en)
      return false;
   bool p = false;
   while (nir_shader_instructions_pass(s, reassoc_isub_instr,
                                       nir_metadata_control_flow, NULL))
      p = true;
   return p;
}


void
ir3_nir_post_finalize(struct ir3_shader *shader)
{
   struct nir_shader *s = shader->nir;
   struct ir3_compiler *compiler = shader->compiler;

   MESA_TRACE_FUNC();

   if (s->info.stage == MESA_SHADER_FRAGMENT) {
      /* NOTE: nir_opt_barycentric comes first, since it
       * produces load_barycentric_at_offset:
       */
      NIR_PASS(_, s, nir_opt_barycentric, true);
      NIR_PASS(_, s, ir3_nir_lower_load_sample_pos);
      NIR_PASS(_, s, ir3_nir_lower_load_barycentric_at_offset);
      NIR_PASS(_, s, nir_lower_fb_read);
      if (compiler->gen == 5)
         NIR_PASS(_, s, ir3_nir_lower_fb_read_offset);
      NIR_PASS(_, s, ir3_nir_lower_layer_id);
      if (!compiler->info->props.shading_rate_matches_vk)
         NIR_PASS(_, s, ir3_nir_lower_frag_shading_rate);
   }

   if (s->info.stage == MESA_SHADER_VERTEX || s->info.stage == MESA_SHADER_GEOMETRY) {
      if (!compiler->info->props.shading_rate_matches_vk)
         NIR_PASS(_, s, ir3_nir_lower_primitive_shading_rate);
   }

   if (compiler->gen >= 6 && s->info.stage == MESA_SHADER_FRAGMENT &&
       !(ir3_shader_debug & IR3_DBG_NOFP16)) {
      /* Lower FS mediump inputs to 16-bit. If you declared it mediump, you
       * probably want 16-bit instructions (and have set
       * mediump/RelaxedPrecision on most of the rest of the shader's
       * instructions).  If we don't lower it in NIR, then comparisons of the
       * results of mediump ALU ops with the mediump input will happen in highp,
       * causing extra conversions (and, incidentally, causing
       * dEQP-GLES2.functional.shaders.algorithm.rgb_to_hsl_fragment on ANGLE to
       * fail)
       *
       * However, we can't do flat inputs because flat.b doesn't have the
       * destination type for how to downconvert the
       * 32-bit-in-the-varyings-interpolator value. (also, even if it did, watch
       * out for how gl_nir_lower_packed_varyings packs all flat-interpolated
       * things together as ivec4s, so when we lower a formerly-float input
       * you'd end up with an incorrect f2f16(i2i32(load_input())) instead of
       * load_input).
       */
      uint64_t mediump_varyings = s->info.linear_varyings |
         s->info.perspective_varyings;

      if (mediump_varyings) {
         NIR_PASS(_, s, nir_lower_mediump_io, nir_var_shader_in,
                  mediump_varyings, false);
      }

      /* This should come after input lowering, to opportunistically lower non-mediump outputs. */
      NIR_PASS(_, s, nir_lower_mediump_io, nir_var_shader_out, 0, false);
   }

   {
      /* If the API-facing subgroup size is forced to a particular value, lower
       * it here. Beyond this point nir_intrinsic_load_subgroup_size will return
       * the "real" subgroup size.
       */
      if (shader->options.api_wavesize == IR3_HALF_ONLY)
         OPT(s, ir3_nir_lower_half_subgroups);

      unsigned subgroup_size = 0, max_subgroup_size = 0;
      ir3_shader_get_subgroup_size(compiler, &shader->options, s->info.stage,
                                   &subgroup_size, &max_subgroup_size);

      nir_lower_subgroups_options options = {
            .subgroup_size = subgroup_size,
            .ballot_bit_size = 32,
            .ballot_components = MAX2(1, max_subgroup_size / 32),
            .lower_to_scalar = true,
            .lower_vote_feq = true,
            .lower_vote_ieq = true,
            .lower_vote_bool_eq = true,
            .lower_subgroup_masks = true,
            .lower_read_invocation_to_cond = true,
            .lower_shuffle = !compiler->has_shfl,
            .lower_relative_shuffle = !compiler->has_shfl,
            .lower_rotate_to_shuffle = !compiler->has_shfl,
            .lower_rotate_clustered_to_shuffle = true,
            .lower_inverse_ballot = true,
            .lower_quad_vote = true,
            .lower_reduce = true,
            .filter = ir3_nir_lower_subgroups_filter,
            .filter_data = compiler,
      };

      if (!(mesa_shader_stage_is_compute(s->info.stage) ||
            compiler->info->props.has_getfiberid)) {
         options.subgroup_size = 1;
         options.lower_vote_trivial = true;
      }

      if (s->info.stage == MESA_SHADER_COMPUTE) {
         unsigned tile_bits = ir3_x_tile_opt_bits();
         if (tile_bits) {
            if (tile_bits & 4u) {
               if (OPT(s, ir3_nir_opt_v134_tile_dead_range)) {
                  OPT(s, nir_opt_if, 0);
                  OPT(s, nir_opt_dead_cf);
                  OPT(s, nir_opt_dce);
               }
            }
            if (tile_bits & 2u)
               OPT(s, ir3_nir_opt_v134_tile_barrier);
            if (tile_bits & 8u)
               OPT(s, ir3_nir_opt_v134_tile_hoist_lds);
            if (tile_bits & 16u) {
               if (OPT(s, ir3_nir_opt_v134_tile_cleanup))
                  OPT(s, nir_opt_dce);
            }
            if ((tile_bits & 1u) && options.subgroup_size != 1)
               OPT(s, ir3_nir_opt_v134_tile_atomic);
         }
         if (ir3_x_atomic_zeroskip_mode())
            OPT(s, ir3_nir_opt_cs_atomic_zeroskip);
      }

      OPT(s, nir_opt_uniform_subgroup, &options);
      OPT(s, nir_lower_subgroups, &options);
      OPT(s, ir3_nir_lower_shuffle, shader);
   }

   if (mesa_shader_stage_is_compute(s->info.stage)) {
      bool progress = false;
      NIR_PASS(progress, s, ir3_nir_lower_subgroup_id_cs, shader);

      if (s->info.derivative_group == DERIVATIVE_GROUP_LINEAR)
         shader->cs.force_linear_dispatch = true;

      /* ir3_nir_lower_subgroup_id_cs creates extra compute intrinsics which
       * we need to lower again.
       */
      if (progress)
         NIR_PASS(_, s, nir_lower_compute_system_values, NULL);
   }

   /* we cannot ensure that ir3_finalize_nir() is only called once, so
    * we also need to do any run-once workarounds here:
    */
   OPT(s, ir3_nir_apply_trig_workarounds);

   const nir_lower_image_options lower_image_opts = {
      /* resinfo returns a cube (array)'s layer count, not its cube count. */
      .lower_cube_size = true,
      .lower_image_samples_to_one = true
   };
   NIR_PASS(_, s, nir_lower_image, &lower_image_opts);

   const nir_lower_idiv_options lower_idiv_options = {
      .allow_fp16 = true,
      .fp32_udiv_correction = true,
   };
   NIR_PASS(_, s, nir_lower_idiv,
            &lower_idiv_options); /* idiv generated by cube lowering */

   /* The resinfo opcode returns the size in dwords on a4xx and a5xx, which is
    * what the SSBO descriptor's size is (and what loads and stores are
    * bounds-checked against).
    */
   if (compiler->gen < 6)
      OPT(s, ir3_nir_lower_ssbo_size, 2);

   /* The resinfo opcode we have for getting the SSBO size on a6xx returns a
    * byte length divided by UAV_0_FMT, while the NIR intrinsic coming in is a
    * number of bytes. Switch things so the NIR intrinsic in our backend means
    * dwords.
    */
   if (compiler->gen >= 6)
      OPT(s, ir3_nir_lower_ssbo_size, compiler->options.storage_16bit ? 1 : 2);

   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(compiler, &optimize_options, s);
}

static bool
lower_ucp_vs(struct ir3_shader_variant *so)
{
   if (!so->key.ucp_enables)
      return false;

   mesa_shader_stage last_geom_stage;

   if (so->key.has_gs) {
      last_geom_stage = MESA_SHADER_GEOMETRY;
   } else if (so->key.tessellation) {
      last_geom_stage = MESA_SHADER_TESS_EVAL;
   } else {
      last_geom_stage = MESA_SHADER_VERTEX;
   }

   return so->type == last_geom_stage;
}

static bool
output_slot_used_for_binning(gl_varying_slot slot)
{
   return slot == VARYING_SLOT_POS || slot == VARYING_SLOT_PSIZ ||
          slot == VARYING_SLOT_CLIP_DIST0 || slot == VARYING_SLOT_CLIP_DIST1 ||
          slot == VARYING_SLOT_VIEWPORT || slot == VARYING_SLOT_LAYER;
}

static bool
remove_nonbinning_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output &&
       intr->intrinsic != nir_intrinsic_store_per_view_output)
      return false;

   nir_io_semantics io = nir_intrinsic_io_semantics(intr);

   if (output_slot_used_for_binning(io.location))
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_binning(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, remove_nonbinning_output,
                                     nir_metadata_control_flow, NULL);
}

nir_mem_access_size_align
ir3_mem_access_size_align(nir_intrinsic_op intrin, uint8_t bytes,
                 uint8_t bit_size, uint32_t align,
                 uint32_t align_offset, bool offset_is_const,
                 enum gl_access_qualifier access, const void *cb_data)
{
   align = nir_combined_align(align, align_offset);
   assert(util_is_power_of_two_nonzero(align));

   /* But if we're only aligned to 1 byte, use 8-bit loads. If we're only
    * aligned to 2 bytes, use 16-bit loads, unless we needed 8-bit loads due to
    * the size.
    */
   if ((bytes & 1) || (align == 1))
      bit_size = 8;
   else if ((bytes & 2) || (align == 2))
      bit_size = 16;
   else if (bit_size >= 32)
      bit_size = 32;

   if (intrin == nir_intrinsic_load_ubo)
      bit_size = 32;

   return (nir_mem_access_size_align){
      .num_components = MAX2(1, MIN2(bytes / (bit_size / 8), 4)),
      .bit_size = bit_size,
      .align = bit_size / 8,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static bool
atomic_supported(const nir_instr * instr, const void * data)
{
   /* No atomic 64b arithmetic is supported in A7XX so far */
   return nir_instr_as_intrinsic(instr)->def.bit_size != 64;
}

/**
 * Like glsl_get_natural_size_align_bytes, but for ir3 RA, where all <32-bit
 * components are stored in half regs.
 */
static void
ir3_get_ra_size_align_bytes(const glsl_type *type, unsigned *size, unsigned *align)
{
   switch (type->base_type) {
   case GLSL_TYPE_BOOL:
   case GLSL_TYPE_UINT8:
   case GLSL_TYPE_INT8:
   case GLSL_TYPE_UINT16:
   case GLSL_TYPE_INT16:
   case GLSL_TYPE_FLOAT16:
   case GLSL_TYPE_BFLOAT16:
      *size = 2 * glsl_get_components(type);
      *align = 2;
      break;

   case GLSL_TYPE_FLOAT_E4M3FN:
   case GLSL_TYPE_FLOAT_E5M2:
   case GLSL_TYPE_UINT:
   case GLSL_TYPE_INT:
   case GLSL_TYPE_FLOAT:
   case GLSL_TYPE_YUV_CSC_STANDARD_EXT:
   case GLSL_TYPE_DOUBLE:
   case GLSL_TYPE_UINT64:
   case GLSL_TYPE_INT64: {
      unsigned N = glsl_get_bit_size(type) / 8;
      *size = N * glsl_get_components(type);
      *align = N;
      break;
   }

   case GLSL_TYPE_ARRAY:
   case GLSL_TYPE_INTERFACE:
   case GLSL_TYPE_STRUCT:
      glsl_size_align_handle_array_and_structs(type,
                                               ir3_get_ra_size_align_bytes,
                                               size, align);
      break;

   case GLSL_TYPE_SAMPLER:
   case GLSL_TYPE_TEXTURE:
   case GLSL_TYPE_IMAGE:
      /* Bindless samplers and images. */
      *size = 8;
      *align = 8;
      break;

   case GLSL_TYPE_COOPERATIVE_MATRIX:
   case GLSL_TYPE_ATOMIC_UINT:
   case GLSL_TYPE_SUBROUTINE:
   case GLSL_TYPE_VOID:
   case GLSL_TYPE_ERROR:
      UNREACHABLE("type does not have a natural size");
   }
}

static int
variable_size_sort(const void *a, const void *b)
{
   const nir_variable *var_a = *(const nir_variable **)a;
   const nir_variable *var_b = *(const nir_variable **)b;

   uint32_t size_a, align_a;
   ir3_get_ra_size_align_bytes(var_a->type, &size_a, &align_a);

   uint32_t size_b, align_b;
   ir3_get_ra_size_align_bytes(var_b->type, &size_b, &align_b);

   if (size_a != size_b) {
      return size_a - size_b;
   }

   /* Use the unique index as a tiebreaker to ensure a stable sort for
    * determinism.
    */
   return var_a->index - var_b->index;
}

/* Filters out variables from the set that might go to ir3 RA, in order to avoid
 * exceeding the limit of register pressure in a single instruction.
 *
 * A single instruction could require up to 4 array vars to be fully loaded in
 * GPR space: 1 destination and 3 src operands (since we reload full arrays when
 * unspilling)
 */
static void
ir3_filter_vars_to_scratch_single_instr_limit(struct util_dynarray *vars,
                                              uint32_t limit,
                                              bool limit_for_half)
{
   struct util_dynarray candidate_nonspilled;
   util_dynarray_init(&candidate_nonspilled, NULL);

   /* Create an array of vars to potentially not spill sorted by increasing
    * size.
    */
   util_dynarray_foreach (vars, nir_variable *, var_ptr) {
      const nir_variable *var = *var_ptr;

      if (var->data.pass_flags) {
         continue;
      }

      /* If it's definitely a 32/64-bit array that will be stored in full regs,
       * then don't consider it while we're limiting for half-reg accesses. This
       * is conservative when we can't figure out the array type, but thanks to
       * struct splitting we always successfully determine it on fossils db.
       */
      if (glsl_type_is_array_or_matrix(var->type)) {
         const struct glsl_type *elem_type = glsl_without_array_or_matrix(var->type);
         if (limit_for_half && glsl_type_is_vector_or_scalar(elem_type) &&
             glsl_get_bit_size(elem_type) > 16) {
            continue;
         }
      }
      util_dynarray_append(&candidate_nonspilled, var);
   }

   if (util_dynarray_num_elements(&candidate_nonspilled, const nir_variable *) == 0) {
      util_dynarray_fini(&candidate_nonspilled);
      return;
   }

   qsort(
      util_dynarray_begin(&candidate_nonspilled),
      util_dynarray_num_elements(&candidate_nonspilled, const nir_variable *),
      sizeof(nir_variable *), variable_size_sort);

   /* Loop removing variables from the set of variables to not spill, until the
    * worst case set of variables remaining fit under the limit.
    */
   for (;;) {
      int last =
         util_dynarray_num_elements(&candidate_nonspilled, nir_variable *) - 1;

      uint32_t total_size = 0;
      for (int i = last; i >= MAX2(last - 3, 0); i--) {
         nir_variable *var =
            *util_dynarray_element(&candidate_nonspilled, nir_variable *, i);
         uint32_t size, align;
         ir3_get_ra_size_align_bytes(var->type, &size, &align);
         total_size += size;
      }

      if (total_size <= limit)
         break;

      nir_variable *var =
         util_dynarray_pop(&candidate_nonspilled, nir_variable *);
      var->data.pass_flags = true;
   }

   util_dynarray_fini(&candidate_nonspilled);
}

static void
ir3_vars_to_scratch_cb(struct util_dynarray *vars, void *data)
{
   struct ir3_pressure *limit_pressure = data;

   struct util_dynarray nonspilled;
   util_dynarray_init(&nonspilled, NULL);

   util_dynarray_foreach(vars, nir_variable *, var_ptr) {
      nir_variable *var = *var_ptr;

      if (var->data.pass_flags) {
         util_dynarray_append(&nonspilled, var);
         var->data.pass_flags = false;
      }
   }

   /* Filter for the half vars first, which may let the full limit (which
    * considers all vars) succeed on vars it wouldn't otherwise.
    *
    * We decrement the limit for the array's sizes by a vec4's size, because an
    * instruction will likely have non-array sources that also need to be
    * present, so we can't have the whole register file taken up by an array.
    */
   ir3_filter_vars_to_scratch_single_instr_limit(
      &nonspilled, (limit_pressure->half * 2) - 16, true);
   ir3_filter_vars_to_scratch_single_instr_limit(
      &nonspilled, (limit_pressure->full * 2) - 16, false);

   util_dynarray_fini(&nonspilled);
}

/**
 * Filters the real_wavesize that was set based on API requirements, to an
 * appopriate value given hardware limits and the NIR shader we get.
 *
 * The final wavesize in the SINGLE_OR_DOUBLE case will be determined later
 * based on register allocation.
 */
static void
ir3_nir_set_threadsize(struct ir3_shader_variant *v, const nir_shader *s)
{
   if (v->shader_options.real_wavesize != IR3_SINGLE_OR_DOUBLE)
      return;

   if (mesa_shader_stage_is_compute(v->type)) {
      struct ir3_compiler *compiler = v->compiler;
      const shader_info *info = &s->info;
      unsigned threads_per_wg = info->workgroup_size[0] *
                                info->workgroup_size[1] *
                                info->workgroup_size[2];

      /* If the workgroups fit in the base threadsize, then doubling would just
       * leave us with an unused second half of each wave for no gain (the HW
       * can't pack multiple workgroups into a wave, because the workgroups
       * might make different barrier choices).
       */
      if (!info->workgroup_size_variable) {
         if (threads_per_wg <= compiler->info->threadsize_base)
            v->shader_options.real_wavesize = IR3_SINGLE_ONLY;
      }

      /* For a5xx, if the workgroup size is greater than the maximum number
       * of threads per core with 32 threads per wave (512) then we have to
       * use the doubled threadsize because otherwise the workgroup wouldn't
       * fit. For smaller workgroup sizes, we follow the blob and use the
       * smaller threadsize.
       *
       * For a6xx, because threadsize_base is bumped to 64, we don't have to
       * worry about the workgroup fitting.
       */
      if (compiler->gen < 6 &&
          (info->workgroup_size_variable ||
           threads_per_wg > compiler->info->threadsize_base * compiler->info->max_waves)) {
         v->shader_options.real_wavesize = IR3_DOUBLE_ONLY;
      };
   }
}

static bool
lower_draw_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_draw_id)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def_rewrite_uses_after(&intr->def,
                        nir_iadd(b, &intr->def, nir_load_draw_id_offset_ir3(b)));
   return true;
}

static bool
ir3_nir_lower_draw_id(nir_shader *shader)
{
   return nir_shader_intrinsics_pass(shader, lower_draw_id,
                                     nir_metadata_control_flow, NULL);
}


/* IR3_X_UBO_ALIGN=1: infer exact low-bit alignment on load_ubo byte offsets
 * (e.g. idx * 416 + 0x620 where 416 % 16 == 0) before nir_lower_ubo_vec4 so
 * Turnip emits direct aligned ldc loads instead of dual-load dynamic swizzles,
 * and simplify non-overflowing (idx * C1 + C2) >> 4 offsets on load_ubo_vec4.
 */
struct ir3_known_bits {
   uint32_t mask; /* 1 = bit value is known */
   uint32_t val;  /* value of known bits (0 where mask == 0) */
};

static inline uint32_t
ir3_ctz32(uint32_t x)
{
   return x ? (uint32_t)__builtin_ctz(x) : 32u;
}

static inline uint32_t
ir3_low_mask(uint32_t k)
{
   return k >= 32u ? ~0u : ((1u << k) - 1u);
}

static struct ir3_known_bits
ir3_eval_known_bits(nir_def *def, unsigned comp, unsigned depth)
{
   struct ir3_known_bits unk = { 0u, 0u };
   if (!def || def->bit_size != 32 || depth > 16)
      return unk;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      uint32_t v = lc->value[comp].u32;
      return (struct ir3_known_bits){ ~0u, v };
   }
   if (instr->type == nir_instr_type_phi && comp == 0) {
      const int x_ubo_coal_kb = 1;
      if (x_ubo_coal_kb > 0) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         uint32_t common_mask = ~0u, common_val = 0u;
         bool first = true;
         nir_foreach_phi_src(psrc, phi) {
            nir_def *sdef = psrc->src.ssa;
            if (sdef == def) continue;
            /* Check self-referencing affine step: iadd(phi, step) */
            if (nir_def_instr(sdef)->type == nir_instr_type_alu) {
               nir_alu_instr *pa = nir_instr_as_alu(nir_def_instr(sdef));
               if (pa->op == nir_op_iadd &&
                   ((pa->src[0].src.ssa == def && pa->src[0].swizzle[0] == 0) ||
                    (pa->src[1].src.ssa == def && pa->src[1].swizzle[0] == 0))) {
                  int oi = (pa->src[0].src.ssa == def) ? 1 : 0;
                  struct ir3_known_bits skb = ir3_eval_known_bits(pa->src[oi].src.ssa, pa->src[oi].swizzle[0], depth + 2);
                  uint32_t tz = ir3_ctz32(~(skb.mask & ~skb.val));
                  uint32_t lm = ir3_low_mask(tz);
                  common_mask &= lm;
                  continue;
               }
            }
            struct ir3_known_bits kb = ir3_eval_known_bits(sdef, 0, depth + 2);
            if (first) {
               common_mask &= kb.mask;
               common_val = kb.val;
               first = false;
            } else {
               common_mask &= kb.mask & ~(common_val ^ kb.val);
            }
         }
         if (!first && common_mask)
            return (struct ir3_known_bits){ common_mask, common_val & common_mask };
      }
      return unk;
   }
   if (instr->type != nir_instr_type_alu)
      return unk;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
      return ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      return ir3_eval_known_bits(alu->src[comp].src.ssa, alu->src[comp].swizzle[0], depth + 1);
   case nir_op_iand: {
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      struct ir3_known_bits b = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      uint32_t z = (a.mask & ~a.val) | (b.mask & ~b.val);
      uint32_t o = (a.mask & a.val) & (b.mask & b.val);
      return (struct ir3_known_bits){ z | o, o };
   }
   case nir_op_ior: {
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      struct ir3_known_bits b = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      uint32_t o = (a.mask & a.val) | (b.mask & b.val);
      uint32_t z = (a.mask & ~a.val) & (b.mask & ~b.val);
      return (struct ir3_known_bits){ z | o, o };
   }
   case nir_op_ixor: {
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      struct ir3_known_bits b = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      uint32_t m = a.mask & b.mask;
      return (struct ir3_known_bits){ m, (a.val ^ b.val) & m };
   }
   case nir_op_ishl: {
      struct ir3_known_bits sh = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      if (sh.mask != ~0u)
         return unk;
      uint32_t k = sh.val & 31u;
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      uint32_t m = (a.mask << k) | ir3_low_mask(k);
      return (struct ir3_known_bits){ m, (a.val << k) & m };
   }
   case nir_op_ushr: {
      struct ir3_known_bits sh = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      if (sh.mask != ~0u)
         return unk;
      uint32_t k = sh.val & 31u;
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      uint32_t hi = k ? (~0u << (32u - k)) : 0u;
      uint32_t m = (a.mask >> k) | hi;
      return (struct ir3_known_bits){ m, (a.val >> k) & ~hi };
   }
   case nir_op_ishr: {
      struct ir3_known_bits sh = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      if (sh.mask != ~0u)
         return unk;
      uint32_t k = sh.val & 31u;
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      uint32_t m = a.mask >> k;
      return (struct ir3_known_bits){ m, (a.val >> k) & m };
   }
   case nir_op_ubitfield_extract: {
      struct ir3_known_bits off = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      struct ir3_known_bits bits = ir3_eval_known_bits(alu->src[2].src.ssa, alu->src[2].swizzle[comp], depth + 1);
      if (off.mask != ~0u || bits.mask != ~0u || off.val >= 32u || bits.val > 32u)
         return unk;
      if (bits.val == 0u)
         return (struct ir3_known_bits){ ~0u, 0u };
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      uint32_t bmask = ir3_low_mask(bits.val);
      uint32_t m = ((a.mask >> off.val) & bmask) | ~bmask;
      uint32_t v = ((a.val >> off.val) & bmask) & m;
      return (struct ir3_known_bits){ m, v };
   }
   case nir_op_iadd:
   case nir_op_isub: {
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      struct ir3_known_bits b = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      uint32_t k = ir3_ctz32(~(a.mask & b.mask));
      uint32_t m = ir3_low_mask(k);
      uint32_t v = (alu->op == nir_op_iadd) ? (a.val + b.val) : (a.val - b.val);
      if (alu->op == nir_op_iadd) {
         /* Also preserve upper-bound zero bits if max(a) + max(b) cannot reach them */
         uint64_t ma = (uint64_t)(~a.mask | a.val);
         uint64_t mb = (uint64_t)(~b.mask | b.val);
         if (ma + mb <= 0xffffffffULL) {
            uint32_t sum_max = (uint32_t)(ma + mb);
            uint32_t hi_z = sum_max ? (~0u << (32u - (uint32_t)__builtin_clz(sum_max))) : ~0u;
            if (sum_max == 0u) hi_z = ~0u;
            else if (__builtin_clz(sum_max) == 0) hi_z = 0u;
            m |= hi_z;
         }
      }
      return (struct ir3_known_bits){ m, v & m };
   }
   case nir_op_imul: {
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      struct ir3_known_bits b = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      uint32_t za = ir3_ctz32(~(a.mask & ~a.val));
      uint32_t zb = ir3_ctz32(~(b.mask & ~b.val));
      uint32_t tz = MIN2(32u, za + zb);
      uint32_t ke = MIN2(ir3_ctz32(~a.mask), ir3_ctz32(~b.mask));
      uint32_t k = MAX2(tz, ke);
      uint32_t m = ir3_low_mask(k);
      uint32_t v = (tz >= ke) ? 0u : ((a.val * b.val) & m);
      uint64_t ma = (uint64_t)(~a.mask | a.val);
      uint64_t mb = (uint64_t)(~b.mask | b.val);
      if (ma * mb <= 0xffffffffULL) {
         uint32_t pmax = (uint32_t)(ma * mb);
         uint32_t hi_z = pmax ? (__builtin_clz(pmax) ? (~0u << (32u - (uint32_t)__builtin_clz(pmax))) : 0u) : ~0u;
         m |= hi_z;
      }
      return (struct ir3_known_bits){ m, v & m };
   }
   case nir_op_bcsel: {
      struct ir3_known_bits a = ir3_eval_known_bits(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1);
      struct ir3_known_bits b = ir3_eval_known_bits(alu->src[2].src.ssa, alu->src[2].swizzle[comp], depth + 1);
      uint32_t m = a.mask & b.mask & ~(a.val ^ b.val);
      return (struct ir3_known_bits){ m, a.val & m };
   }
   default:
      return unk;
   }
}

static bool
ir3_nir_opt_ubo_align(nir_shader *s)
{
   const int x_ubo_align_mode = 2;
   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (x_ubo_align_mode >= 2 && instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->def.num_components == 1 && alu->def.bit_size == 32 &&
                   (alu->op == nir_op_iand || alu->op == nir_op_ubfe ||
                    alu->op == nir_op_ushr || alu->op == nir_op_ishl ||
                    alu->op == nir_op_ior  || alu->op == nir_op_ixor)) {
                  struct ir3_known_bits kb = ir3_eval_known_bits(&alu->def, 0, 0);
                  if (kb.mask == ~0u) {
                     b.cursor = nir_before_instr(instr);
                     nir_def_replace(&alu->def, nir_imm_int(&b, kb.val));
                     impl_progress = true;
                     continue;
                  }
               }
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ubo)
               continue;

            /* Normalize word-indexed UBO byte offsets:
             *   ishl(iadd(ushr(x, 2), C), 2) -> iadd(x, C << 2)
             *   ishl(ushr(x, 2), 2) -> x
             * Bit-exact mod 2^32 whenever (x & 3) == 0.
             */
            nir_def *off = intr->src[1].ssa;
            if (off->bit_size == 32 && nir_def_instr(off)->type == nir_instr_type_alu) {
               nir_alu_instr *shl = nir_instr_as_alu(nir_def_instr(off));
               if (shl->op == nir_op_ishl && nir_src_is_const(shl->src[1].src) &&
                   nir_src_comp_as_uint(shl->src[1].src, shl->src[1].swizzle[0]) == 2) {
                  nir_def *in = shl->src[0].src.ssa;
                  if (nir_def_instr(in)->type == nir_instr_type_alu) {
                     nir_alu_instr *ina = nir_instr_as_alu(nir_def_instr(in));
                     nir_def *shr_def = NULL;
                     uint32_t add_c = 0;
                     if (ina->op == nir_op_iadd) {
                        if (nir_src_is_const(ina->src[1].src)) {
                           shr_def = ina->src[0].src.ssa;
                           add_c = nir_src_comp_as_uint(ina->src[1].src, ina->src[1].swizzle[0]);
                        } else if (nir_src_is_const(ina->src[0].src)) {
                           shr_def = ina->src[1].src.ssa;
                           add_c = nir_src_comp_as_uint(ina->src[0].src, ina->src[0].swizzle[0]);
                        }
                     } else if (ina->op == nir_op_ushr) {
                        shr_def = in;
                     }
                     if (shr_def && nir_def_instr(shr_def)->type == nir_instr_type_alu) {
                        nir_alu_instr *shr = nir_instr_as_alu(nir_def_instr(shr_def));
                        if (shr->op == nir_op_ushr && nir_src_is_const(shr->src[1].src) &&
                            nir_src_comp_as_uint(shr->src[1].src, shr->src[1].swizzle[0]) == 2) {
                           nir_def *x = shr->src[0].src.ssa;
                           struct ir3_known_bits xkb = ir3_eval_known_bits(x, 0, 0);
                           if ((xkb.mask & 3u) == 3u && (xkb.val & 3u) == 0u) {
                              b.cursor = nir_before_instr(instr);
                              nir_def *rep = add_c ? nir_iadd_imm(&b, x, add_c << 2) : x;
                              nir_src_rewrite(&intr->src[1], rep);
                              off = rep;
                              impl_progress = true;
                           }
                        }
                     }
                  }
               }
            }

            unsigned cur_mul = nir_intrinsic_align_mul(intr);
            if (cur_mul < 16) {
               struct ir3_known_bits kb = ir3_eval_known_bits(off, 0, 0);
               uint32_t k = MIN2(4u, ir3_ctz32(~kb.mask));
               unsigned new_mul = 1u << k;
               unsigned new_off = kb.val & (new_mul - 1u);
               unsigned chan_bytes = intr->def.bit_size / 8u;
               if (new_mul > cur_mul && chan_bytes > 0 && (new_off % chan_bytes) == 0) {
                  nir_intrinsic_set_align(intr, new_mul, new_off);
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

static bool
ir3_nir_opt_ubo_vec4_offset(nir_shader *s)
{
   /* Simplify load_ubo_vec4 offset = ushr(iadd(imul(x, C1), C2), 4) -> iadd(imul(x, C1>>4), C2>>4)
    * when C1 % 16 == 0 and max(x) * C1 + C2 <= 0xffffffff (no 32-bit overflow).
    */
   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ubo_vec4)
               continue;
            nir_def *off = intr->src[1].ssa;
            if (off->bit_size != 32 || nir_def_instr(off)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *shr = nir_instr_as_alu(nir_def_instr(off));
            if (shr->op != nir_op_ushr || !nir_src_is_const(shr->src[1].src) ||
                nir_src_comp_as_uint(shr->src[1].src, shr->src[1].swizzle[0]) != 4)
               continue;
            nir_def *inner = shr->src[0].src.ssa;
            if (nir_def_instr(inner)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *add = nir_instr_as_alu(nir_def_instr(inner));
            nir_def *mul_def = NULL;
            uint32_t c2 = 0;
            if (add->op == nir_op_iadd) {
               if (nir_src_is_const(add->src[1].src)) {
                  mul_def = add->src[0].src.ssa;
                  c2 = nir_src_comp_as_uint(add->src[1].src, add->src[1].swizzle[0]);
               } else if (nir_src_is_const(add->src[0].src)) {
                  mul_def = add->src[1].src.ssa;
                  c2 = nir_src_comp_as_uint(add->src[0].src, add->src[0].swizzle[0]);
               }
            } else if (add->op == nir_op_imul) {
               mul_def = inner;
               c2 = 0;
            }
            if (!mul_def || nir_def_instr(mul_def)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *mul = nir_instr_as_alu(nir_def_instr(mul_def));
            if (mul->op != nir_op_imul)
               continue;
            nir_def *x = NULL;
            uint32_t c1 = 0;
            if (nir_src_is_const(mul->src[1].src)) {
               x = mul->src[0].src.ssa;
               c1 = nir_src_comp_as_uint(mul->src[1].src, mul->src[1].swizzle[0]);
            } else if (nir_src_is_const(mul->src[0].src)) {
               x = mul->src[1].src.ssa;
               c1 = nir_src_comp_as_uint(mul->src[0].src, mul->src[0].swizzle[0]);
            }
            if (!x || c1 == 0 || (c1 & 15u) != 0)
               continue;
            struct ir3_known_bits kb = ir3_eval_known_bits(x, 0, 0);
            uint64_t xmax = (uint64_t)(~kb.mask | kb.val);
            if (xmax * (uint64_t)c1 + (uint64_t)c2 > 0xffffffffULL)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *new_off = nir_imul_imm(&b, x, c1 >> 4);
            if (c2 >> 4)
               new_off = nir_iadd_imm(&b, new_off, c2 >> 4);
            nir_src_rewrite(&intr->src[1], new_off);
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

/* IR3_X_UBO_COALESCE=1: merge multiple same-block 32-bit load_ubo_vec4 loads
 * sharing identical (block_idx, vec4_offset, base) into a single wider
 * load_ubo_vec4 spanning [min_comp .. max_comp].
 * 100% bit-exact: UBOs are read-only and operands dominate the earliest load.
 */
static void
ir3_unwrap_scalar(nir_def **defp, unsigned *compp)
{
   for (int st = 0; st < 8; st++) {
      nir_instr *in = nir_def_instr(*defp);
      if (in->type != nir_instr_type_alu)
         break;
      nir_alu_instr *a = nir_instr_as_alu(in);
      if (a->op == nir_op_mov) {
         *compp = a->src[0].swizzle[*compp];
         *defp = a->src[0].src.ssa;
      } else if (nir_op_is_vec(a->op)) {
         *defp = a->src[*compp].src.ssa;
         *compp = a->src[*compp].swizzle[0];
      } else {
         break;
      }
   }
}

static bool
ir3_nir_coalesce_ubo_vec4(nir_shader *s, int mode)
{
   (void)mode;
   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      /* First normalize load_ubo_vec4 offsets of the form:
       *   ushr(iadd(ushr(iadd(base, A), 2), C), 2) -> ushr(iadd(base, A & ~15u), 4)
       * Bit-exact for all 32-bit base whenever (base & 15) == 0 and ((A >> 2) & 3) + C <= 3.
       * Also normalize ushr(iadd(base, A), 4) -> ushr(iadd(base, A & ~15u), 4) when (base & 15) == 0
       * so loads at +0, +4, +8, +12 share the exact same vec4 offset SSA value!
       */
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ubo_vec4)
               continue;
            nir_def *off = intr->src[1].ssa;
            if (off->bit_size != 32 || nir_def_instr(off)->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *shr = nir_instr_as_alu(nir_def_instr(off));
            /* Unwrap scalar mov from vectorized ushr/shrm_ir3 */
            unsigned off_comp = 0;
            while (shr->op == nir_op_mov) {
               off_comp = shr->src[0].swizzle[off_comp];
               off = shr->src[0].src.ssa;
               if (nir_def_instr(off)->type != nir_instr_type_alu) { shr = NULL; break; }
               shr = nir_instr_as_alu(nir_def_instr(off));
            }
            if (!shr)
               continue;

            /* Case A: ushr/shrm_ir3(iadd(ushr(iadd(base, A), 2), C), 2) */
            bool is_shr2 = false;
            if (shr->op == nir_op_ushr && nir_src_is_const(shr->src[1].src) &&
                nir_src_comp_as_uint(shr->src[1].src, shr->src[1].swizzle[off_comp]) == 2u) {
               is_shr2 = true;
            } else if (shr->op == nir_op_shrm_ir3 &&
                       nir_src_is_const(shr->src[1].src) &&
                       nir_src_is_const(shr->src[2].src) &&
                       nir_src_comp_as_uint(shr->src[1].src, shr->src[1].swizzle[off_comp]) == 2u &&
                       nir_src_comp_as_uint(shr->src[2].src, shr->src[2].swizzle[off_comp]) == 0x0fffffffu) {
               is_shr2 = true;
            }
            if (is_shr2) {
               nir_def *mid = shr->src[0].src.ssa;
               unsigned mid_comp = shr->src[0].swizzle[off_comp];
               ir3_unwrap_scalar(&mid, &mid_comp);
               if (nir_def_instr(mid)->type == nir_instr_type_alu) {
                  nir_alu_instr *add1 = nir_instr_as_alu(nir_def_instr(mid));
                  nir_def *inner_shr_def = NULL;
                  unsigned inner_comp = 0;
                  uint32_t C = 0;
                  if (add1->op == nir_op_iadd) {
                     if (nir_src_is_const(add1->src[1].src)) {
                        inner_shr_def = add1->src[0].src.ssa;
                        inner_comp = add1->src[0].swizzle[mid_comp];
                        C = nir_src_comp_as_uint(add1->src[1].src, add1->src[1].swizzle[mid_comp]);
                     } else if (nir_src_is_const(add1->src[0].src)) {
                        inner_shr_def = add1->src[1].src.ssa;
                        inner_comp = add1->src[1].swizzle[mid_comp];
                        C = nir_src_comp_as_uint(add1->src[0].src, add1->src[0].swizzle[mid_comp]);
                     }
                  }
                  if (inner_shr_def) ir3_unwrap_scalar(&inner_shr_def, &inner_comp);
                  if (inner_shr_def && C <= 3u && nir_def_instr(inner_shr_def)->type == nir_instr_type_alu) {
                     nir_alu_instr *shr0 = nir_instr_as_alu(nir_def_instr(inner_shr_def));
                     if (shr0->op == nir_op_ushr && nir_src_is_const(shr0->src[1].src) &&
                         nir_src_comp_as_uint(shr0->src[1].src, shr0->src[1].swizzle[inner_comp]) == 2u) {
                        nir_def *y = shr0->src[0].src.ssa;
                        unsigned y_comp = shr0->src[0].swizzle[inner_comp];
                        ir3_unwrap_scalar(&y, &y_comp);
                        if (nir_def_instr(y)->type == nir_instr_type_alu) {
                           nir_alu_instr *add0 = nir_instr_as_alu(nir_def_instr(y));
                           nir_def *base = NULL;
                           unsigned b_comp = 0;
                           uint32_t A = 0;
                           if (add0->op == nir_op_iadd) {
                              if (nir_src_is_const(add0->src[1].src)) {
                                 base = add0->src[0].src.ssa;
                                 b_comp = add0->src[0].swizzle[y_comp];
                                 A = nir_src_comp_as_uint(add0->src[1].src, add0->src[1].swizzle[y_comp]);
                              } else if (nir_src_is_const(add0->src[0].src)) {
                                 base = add0->src[1].src.ssa;
                                 b_comp = add0->src[1].swizzle[y_comp];
                                 A = nir_src_comp_as_uint(add0->src[0].src, add0->src[0].swizzle[y_comp]);
                              }
                           }
                           if (base && (((A >> 2) & 3u) + C <= 3u)) {
                              struct ir3_known_bits bkb = ir3_eval_known_bits(base, b_comp, 0);
                              if ((bkb.mask & 15u) == 15u && (bkb.val & 15u) == 0u) {
                                 uint32_t A16 = A & ~15u;
                                 b.cursor = nir_before_instr(instr);
                                 nir_def *bs = base->num_components == 1 ? base : nir_channel(&b, base, b_comp);
                                 nir_def *nb = A16 ? nir_iadd_imm(&b, bs, A16) : bs;
                                 nir_def *no = nir_ushr_imm(&b, nb, 4);
                                 nir_src_rewrite(&intr->src[1], no);
                                 impl_progress = true;
                                 continue;
                              }
                           }
                        }
                     }
                  }
               }
            }
            /* Case B: ushr(iadd(base, A), 4) where (base & 15) == 0 and (A & 15) != 0 */
            if (shr->op == nir_op_ushr && nir_src_is_const(shr->src[1].src) &&
                nir_src_comp_as_uint(shr->src[1].src, shr->src[1].swizzle[0]) == 4u) {
               nir_def *y = shr->src[0].src.ssa;
               if (nir_def_instr(y)->type == nir_instr_type_alu) {
                  nir_alu_instr *add0 = nir_instr_as_alu(nir_def_instr(y));
                  nir_def *base = NULL;
                  uint32_t A = 0;
                  if (add0->op == nir_op_iadd) {
                     if (nir_src_is_const(add0->src[1].src)) {
                        base = add0->src[0].src.ssa;
                        A = nir_src_comp_as_uint(add0->src[1].src, add0->src[1].swizzle[0]);
                     } else if (nir_src_is_const(add0->src[0].src)) {
                        base = add0->src[1].src.ssa;
                        A = nir_src_comp_as_uint(add0->src[0].src, add0->src[0].swizzle[0]);
                     }
                  }
                  if (base && (A & 15u) != 0u) {
                     struct ir3_known_bits bkb = ir3_eval_known_bits(base, 0, 0);
                     if ((bkb.mask & 15u) == 15u && (bkb.val & 15u) == 0u) {
                        uint32_t A16 = A & ~15u;
                        b.cursor = nir_before_instr(instr);
                        nir_def *nb = A16 ? nir_iadd_imm(&b, base, A16) : base;
                        nir_def *no = nir_ushr_imm(&b, nb, 4);
                        nir_src_rewrite(&intr->src[1], no);
                        impl_progress = true;
                        continue;
                     }
                  }
               }
            }
         }
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
         /* Run CSE via caller loop before coalescing newly matched offsets */
         continue;
      }

      nir_foreach_block(block, impl) {
         nir_intrinsic_instr *loads[256];
         bool consumed[256];
         unsigned n = 0;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ubo_vec4)
               continue;
            if (intr->def.bit_size != 32)
               continue;
            if (n < ARRAY_SIZE(loads)) {
               loads[n] = intr;
               consumed[n] = false;
               n++;
            }
         }
         for (unsigned i = 0; i < n; i++) {
            if (consumed[i])
               continue;
            nir_intrinsic_instr *first = loads[i];
            nir_def *blk_def = first->src[0].ssa;
            nir_def *off_def = first->src[1].ssa;
            int base = nir_intrinsic_base(first);
            unsigned c0 = nir_intrinsic_component(first);
            unsigned min_c = c0;
            unsigned max_c = c0 + first->num_components - 1;
            unsigned group[32];
            unsigned ng = 0;
            group[ng++] = i;
            for (unsigned j = i + 1; j < n; j++) {
               if (consumed[j])
                  continue;
               nir_intrinsic_instr *other = loads[j];
               if (other->src[0].ssa == blk_def &&
                   other->src[1].ssa == off_def &&
                   nir_intrinsic_base(other) == base) {
                  unsigned oc = nir_intrinsic_component(other);
                  unsigned omax = oc + other->num_components - 1;
                  if (oc < min_c) min_c = oc;
                  if (omax > max_c) max_c = omax;
                  if (ng < ARRAY_SIZE(group))
                     group[ng++] = j;
               }
            }
            if (ng < 2)
               continue;
            unsigned new_nc = max_c - min_c + 1;
            if (new_nc > 4)
               continue;

            b.cursor = nir_before_instr(&first->instr);
            unsigned access = nir_intrinsic_access(first);
            for (unsigned g = 1; g < ng; g++)
               access &= nir_intrinsic_access(loads[group[g]]);
            nir_def *merged = nir_load_ubo_vec4(&b, new_nc, 32, blk_def, off_def,
                                                .base = base,
                                                .component = min_c,
                                                .access = (enum gl_access_qualifier)access);
            for (unsigned g = 0; g < ng; g++) {
               nir_intrinsic_instr *ld = loads[group[g]];
               unsigned lc = nir_intrinsic_component(ld);
               unsigned lnc = ld->num_components;
               nir_def *ext;
               if (lc == min_c && lnc == new_nc) {
                  ext = merged;
               } else {
                  unsigned mask = nir_component_mask(lnc) << (lc - min_c);
                  b.cursor = nir_before_instr(&ld->instr);
                  ext = nir_channels(&b, merged, mask);
               }
               nir_def_replace(&ld->def, ext);
               consumed[group[g]] = true;
            }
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


/* IR3_X_FTZ_ELIDE=1/2: Adreno 830 hardware always flushes FP32 denorms to zero
 * when DenormPreserve(32) is not set (tu_device.cc:1210). Elide software FTZ
 * guards emitted by Maxwell->SPIR-V translation for FSETP.FTZ / FMNMX.FTZ.
 * Placed after x_auto_preamble so graphics shaders never drop off the
 * IR3_X_PREAMBLE_MIN cliff due to preamble shrinking.
 */
static nir_def *
ir3_ftz_strip_mov(nir_def *d, unsigned *comp)
{
   for (int depth = 0; depth < 8 && d; depth++) {
      nir_instr *in = nir_def_instr(d);
      if (in->type != nir_instr_type_alu)
         break;
      nir_alu_instr *a = nir_instr_as_alu(in);
      if (a->op == nir_op_mov) {
         *comp = a->src[0].swizzle[*comp];
         d = a->src[0].src.ssa;
      } else if (nir_op_is_vec(a->op) && *comp < nir_op_infos[a->op].num_inputs) {
         unsigned c = *comp;
         *comp = a->src[c].swizzle[0];
         d = a->src[c].src.ssa;
      } else {
         break;
      }
   }
   return d;
}

static bool
ir3_is_f32_const_bits(nir_alu_src *s, unsigned comp, uint32_t expect_bits)
{
   if (!nir_src_is_const(s->src) || nir_src_bit_size(s->src) != 32)
      return false;
   return nir_src_comp_as_uint(s->src, s->swizzle[comp]) == expect_bits;
}

static bool
ir3_is_f32_zero(nir_alu_src *s, unsigned comp)
{
   if (!nir_src_is_const(s->src) || nir_src_bit_size(s->src) != 32)
      return false;
   return (nir_src_comp_as_uint(s->src, s->swizzle[comp]) & 0x7fffffffu) == 0u;
}

static bool
ir3_match_ftz_cmp(nir_def *cond, unsigned cc,
                  nir_def **abs_def_out, unsigned *abs_c_out,
                  nir_def **inner_def_out, unsigned *inner_c_out,
                  bool *is_ge_out)
{
   cond = ir3_ftz_strip_mov(cond, &cc);
   if (!cond || cond->bit_size != 1 || nir_def_instr(cond)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *cmp = nir_instr_as_alu(nir_def_instr(cond));
   bool is_ge = false;
   if (cmp->op == nir_op_flt)
      is_ge = false;
   else if (cmp->op == nir_op_fge)
      is_ge = true;
   else
      return false;

   if (!ir3_is_f32_const_bits(&cmp->src[1], cc, 0x00800000u))
      return false;

   unsigned lc = cmp->src[0].swizzle[cc];
   nir_def *lhs = ir3_ftz_strip_mov(cmp->src[0].src.ssa, &lc);
   if (!lhs || lhs->bit_size != 32 || nir_def_instr(lhs)->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *la = nir_instr_as_alu(nir_def_instr(lhs));
   if (la->op != nir_op_fabs)
      return false;
   unsigned ic = la->src[0].swizzle[lc];
   nir_def *inner = ir3_ftz_strip_mov(la->src[0].src.ssa, &ic);
   if (!inner)
      return false;

   *abs_def_out = lhs;
   *abs_c_out = lc;
   *inner_def_out = inner;
   *inner_c_out = ic;
   *is_ge_out = is_ge;
   return true;
}

static bool
ir3_ftz_uses_safe(nir_def *def, bool nonneg_src, int mode, int depth)
{
   if (depth > 4)
      return false;
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *u = nir_src_use_instr(src);
      if (u->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *ua = nir_instr_as_alu(u);
      switch (ua->op) {
      case nir_op_flt:
      case nir_op_fge:
      case nir_op_feq:
      case nir_op_fneu:
      case nir_op_fabs:
      case nir_op_fsat:
      case nir_op_f2i32:
      case nir_op_f2u32:
         break;
      case nir_op_fmin:
      case nir_op_fmax:
         if (nonneg_src || mode >= 2)
            break;
         if (!ir3_ftz_uses_safe(&ua->def, false, mode, depth + 1))
            return false;
         break;
      case nir_op_mov:
      case nir_op_fneg:
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_ffma:
         if (mode >= 2)
            break;
         if (!ir3_ftz_uses_safe(&ua->def, false, mode, depth + 1))
            return false;
         break;
      default:
         return false;
      }
   }
   return true;
}

static bool
ir3_match_zero_cmp(nir_def *d, unsigned c, nir_def *expect_x, unsigned expect_xc,
                   nir_op *op_out, bool *zero_on_lhs_out)
{
   d = ir3_ftz_strip_mov(d, &c);
   if (!d || d->bit_size != 1 || nir_def_instr(d)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(nir_def_instr(d));
   if (a->op != nir_op_flt && a->op != nir_op_fge &&
       a->op != nir_op_feq && a->op != nir_op_fneu)
      return false;
   unsigned c0 = a->src[0].swizzle[c], c1 = a->src[1].swizzle[c];
   nir_def *s0 = ir3_ftz_strip_mov(a->src[0].src.ssa, &c0);
   nir_def *s1 = ir3_ftz_strip_mov(a->src[1].src.ssa, &c1);
   if (s0 == expect_x && c0 == expect_xc && ir3_is_f32_zero(&a->src[1], c)) {
      *op_out = a->op;
      *zero_on_lhs_out = false;
      return true;
   }
   if (s1 == expect_x && c1 == expect_xc && ir3_is_f32_zero(&a->src[0], c)) {
      *op_out = a->op;
      *zero_on_lhs_out = true;
      return true;
   }
   return false;
}

/* IR3_X_BYTE_REPACK=1: 100% bit-exact 32-bit byte-provenance & u2u16 collapse for
 * Maxwell PRMT byte-by-byte reassembly chains (f8965bff -272i & 12w->14w, 50d3050c -49i).
 */
enum ir3_bp_kind {
   IR3_BP_UNKNOWN = 0,
   IR3_BP_CONST = 1,
   IR3_BP_SRC = 2,
};

struct ir3_bp_lane {
   enum ir3_bp_kind kind;
   uint8_t val;
   uint8_t comp;
   nir_def *def;
};

struct ir3_bp_word {
   struct ir3_bp_lane b[4];
   unsigned ops;
};

static inline bool
ir3_bp_lane_eq(struct ir3_bp_lane a, struct ir3_bp_lane c)
{
   if (a.kind != c.kind) return false;
   if (a.kind == IR3_BP_CONST) return a.val == c.val;
   if (a.kind == IR3_BP_SRC) return a.def == c.def && a.comp == c.comp && a.val == c.val;
   return false;
}

static inline struct ir3_bp_lane ir3_bp_const_lane(uint8_t v) { return (struct ir3_bp_lane){ IR3_BP_CONST, v, 0, NULL }; }
static inline struct ir3_bp_lane ir3_bp_src_lane(nir_def *def, uint8_t comp, uint8_t bi) { return (struct ir3_bp_lane){ IR3_BP_SRC, bi, comp, def }; }

static struct ir3_bp_word
ir3_bp_opaque(nir_def *def, uint8_t comp)
{
   struct ir3_bp_word w;
   for (unsigned i = 0; i < 4; i++) w.b[i] = ir3_bp_src_lane(def, comp, i);
   w.ops = 0;
   return w;
}

static bool
ir3_bp_def_upper16_zero(nir_def *def, uint8_t comp)
{
   nir_instr *in = nir_def_instr(def);
   if (in->type == nir_instr_type_alu) {
      nir_alu_instr *a = nir_instr_as_alu(in);
      if (a->op == nir_op_u2u32 && a->src[0].src.ssa->bit_size <= 16) return true;
      if (a->op == nir_op_iand) {
         for (int k = 0; k < 2; k++)
            if (nir_src_is_const(a->src[k].src) &&
                (nir_src_comp_as_uint(a->src[k].src, a->src[k].swizzle[comp]) & 0xffff0000u) == 0)
               return true;
      }
      if (a->op == nir_op_ushr && nir_src_is_const(a->src[1].src)) {
         uint32_t sh = nir_src_comp_as_uint(a->src[1].src, a->src[1].swizzle[comp]);
         if (sh >= 16 && sh < 32) return true;
      }
   }
   return false;
}

static struct ir3_bp_word
ir3_bp_eval(nir_def *def, uint8_t comp, int depth)
{
   if (def->bit_size != 32 || depth > 14) return ir3_bp_opaque(def, comp);
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const) {
      uint32_t v = nir_instr_as_load_const(instr)->value[comp].u32;
      struct ir3_bp_word w;
      for (unsigned i = 0; i < 4; i++) w.b[i] = ir3_bp_const_lane((v >> (8 * i)) & 0xffu);
      w.ops = 0;
      return w;
   }
   if (instr->type != nir_instr_type_alu) return ir3_bp_opaque(def, comp);
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
      return ir3_bp_eval(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
   case nir_op_vec2: case nir_op_vec3: case nir_op_vec4:
      return ir3_bp_eval(alu->src[comp].src.ssa, alu->src[comp].swizzle[0], depth + 1);
   case nir_op_u2u32: {
      struct ir3_bp_word w = ir3_bp_opaque(def, comp);
      unsigned bs = alu->src[0].src.ssa->bit_size;
      if (bs == 16) { w.b[2] = ir3_bp_const_lane(0); w.b[3] = ir3_bp_const_lane(0); }
      else if (bs == 8) { w.b[1] = ir3_bp_const_lane(0); w.b[2] = ir3_bp_const_lane(0); w.b[3] = ir3_bp_const_lane(0); }
      return w;
   }
   case nir_op_ishl: {
      if (!nir_src_is_const(alu->src[1].src)) return ir3_bp_opaque(def, comp);
      uint32_t sh = nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[comp]) & 31u;
      if (sh & 7u) return ir3_bp_opaque(def, comp);
      unsigned sb = sh >> 3;
      struct ir3_bp_word a = ir3_bp_eval(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1), w;
      for (unsigned i = 0; i < 4; i++) w.b[i] = (i < sb) ? ir3_bp_const_lane(0) : a.b[i - sb];
      w.ops = a.ops + 1;
      return w;
   }
   case nir_op_ushr: {
      if (!nir_src_is_const(alu->src[1].src)) return ir3_bp_opaque(def, comp);
      uint32_t sh = nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[comp]) & 31u;
      if (sh & 7u) return ir3_bp_opaque(def, comp);
      unsigned sb = sh >> 3;
      struct ir3_bp_word a = ir3_bp_eval(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1), w;
      for (unsigned i = 0; i < 4; i++) w.b[i] = (i + sb >= 4) ? ir3_bp_const_lane(0) : a.b[i + sb];
      w.ops = a.ops + 1;
      return w;
   }
   case nir_op_iand: {
      int ci = nir_src_is_const(alu->src[1].src) ? 1 : (nir_src_is_const(alu->src[0].src) ? 0 : -1);
      if (ci < 0) return ir3_bp_opaque(def, comp);
      uint32_t mask = nir_src_comp_as_uint(alu->src[ci].src, alu->src[ci].swizzle[comp]);
      struct ir3_bp_word a = ir3_bp_eval(alu->src[1 - ci].src.ssa, alu->src[1 - ci].swizzle[comp], depth + 1), w;
      for (unsigned i = 0; i < 4; i++) {
         uint8_t mb = (mask >> (8 * i)) & 0xffu;
         if (mb == 0x00u) w.b[i] = ir3_bp_const_lane(0);
         else if (mb == 0xffu) w.b[i] = a.b[i];
         else if (a.b[i].kind == IR3_BP_CONST) w.b[i] = ir3_bp_const_lane(a.b[i].val & mb);
         else w.b[i] = ir3_bp_src_lane(def, comp, i);
      }
      w.ops = a.ops + 1;
      return w;
   }
   case nir_op_ior: {
      struct ir3_bp_word a = ir3_bp_eval(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1);
      struct ir3_bp_word c = ir3_bp_eval(alu->src[1].src.ssa, alu->src[1].swizzle[comp], depth + 1), w;
      for (unsigned i = 0; i < 4; i++) {
         if (a.b[i].kind == IR3_BP_CONST && a.b[i].val == 0) w.b[i] = c.b[i];
         else if (c.b[i].kind == IR3_BP_CONST && c.b[i].val == 0) w.b[i] = a.b[i];
         else if (ir3_bp_lane_eq(a.b[i], c.b[i])) w.b[i] = a.b[i];
         else if (a.b[i].kind == IR3_BP_CONST && c.b[i].kind == IR3_BP_CONST) w.b[i] = ir3_bp_const_lane(a.b[i].val | c.b[i].val);
         else w.b[i] = ir3_bp_src_lane(def, comp, i);
      }
      w.ops = a.ops + c.ops + 1;
      return w;
   }
   case nir_op_ubfe: {
      if (!nir_src_is_const(alu->src[1].src) || !nir_src_is_const(alu->src[2].src)) return ir3_bp_opaque(def, comp);
      uint32_t off = nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[comp]);
      uint32_t bits = nir_src_comp_as_uint(alu->src[2].src, alu->src[2].swizzle[comp]);
      if ((off & 7u) || (bits & 7u) || off + bits > 32) return ir3_bp_opaque(def, comp);
      unsigned sb = off >> 3, nb = bits >> 3;
      struct ir3_bp_word a = ir3_bp_eval(alu->src[0].src.ssa, alu->src[0].swizzle[comp], depth + 1), w;
      for (unsigned i = 0; i < 4; i++) w.b[i] = (i < nb) ? a.b[i + sb] : ir3_bp_const_lane(0);
      w.ops = a.ops + 1;
      return w;
   }
   default: return ir3_bp_opaque(def, comp);
   }
}

static inline nir_def *ir3_bp_get_scalar(nir_builder *b, nir_def *def, uint8_t comp)
{
   return (def->num_components == 1) ? def : nir_channel(b, def, comp);
}

static bool
ir3_bp_can_build_lo16(struct ir3_bp_lane b0, struct ir3_bp_lane b1,
                      unsigned *oc, int *om, nir_def **od, uint8_t *ocomp, uint32_t *oimm)
{
   if (b0.kind == IR3_BP_CONST && b1.kind == IR3_BP_CONST) {
      *oimm = (uint32_t)b0.val | ((uint32_t)b1.val << 8); *om = 0; *oc = 0; return true;
   }
   if (b0.kind == IR3_BP_SRC && b1.kind == IR3_BP_SRC && b0.def == b1.def && b0.comp == b1.comp) {
      if (b0.val == 0 && b1.val == 1) {
         *od = b0.def; *ocomp = b0.comp;
         if (ir3_bp_def_upper16_zero(b0.def, b0.comp)) { *om = 1; *oc = 0; }
         else { *om = 2; *oc = 1; }
         return true;
      }
      if (b0.val == 2 && b1.val == 3) { *od = b0.def; *ocomp = b0.comp; *om = 3; *oc = 1; return true; }
   }
   return false;
}

static bool
ir3_bp_can_build_hi16(struct ir3_bp_lane b2, struct ir3_bp_lane b3,
                      unsigned *oc, int *om, nir_def **od, uint8_t *ocomp, uint32_t *oimm)
{
   if (b2.kind == IR3_BP_CONST && b3.kind == IR3_BP_CONST) {
      *oimm = ((uint32_t)b2.val << 16) | ((uint32_t)b3.val << 24); *om = 0; *oc = 0; return true;
   }
   if (b2.kind == IR3_BP_SRC && b3.kind == IR3_BP_SRC && b2.def == b3.def && b2.comp == b3.comp) {
      if (b2.val == 0 && b3.val == 1) { *od = b2.def; *ocomp = b2.comp; *om = 1; *oc = 1; return true; }
      if (b2.val == 2 && b3.val == 3) { *od = b2.def; *ocomp = b2.comp; *om = 2; *oc = 1; return true; }
   }
   return false;
}


static bool
ir3_nir_fs_fp16_promote(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   unsigned f32_alu = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_alu &&
             nir_instr_as_alu(instr)->def.bit_size == 32)
            f32_alu++;
      }
   }
   /* Only target heavy fragment shaders where register pressure caps occupancy. */
   if (f32_alu < 1800)
      return false;

   /* Mark SSA defs that feed sensitive ops (tex coords, depth, global/ssbo, int/cmp). */
   BITSET_WORD *sensitive = rzalloc_array(NULL, BITSET_WORD, BITSET_WORDS(impl->ssa_alloc));
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            for (unsigned i = 0; i < tex->num_srcs; i++)
               BITSET_SET(sensitive, tex->src[i].src.ssa->index);
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool is_color_out = false;
            if (intr->intrinsic == nir_intrinsic_store_output ||
                intr->intrinsic == nir_intrinsic_store_deref) {
               if (intr->intrinsic == nir_intrinsic_store_output) {
                  int loc = nir_intrinsic_io_semantics(intr).location;
                  if (loc >= FRAG_RESULT_DATA0 && loc <= FRAG_RESULT_DATA7)
                     is_color_out = true;
               }
            }
            if (!is_color_out) {
               unsigned nsrc = nir_intrinsic_infos[intr->intrinsic].num_srcs;
               for (unsigned i = 0; i < nsrc; i++)
                  BITSET_SET(sensitive, intr->src[i].ssa->index);
            }
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            switch (alu->op) {
            case nir_op_fadd: case nir_op_fmul: case nir_op_ffma:
            case nir_op_fmin: case nir_op_fmax: case nir_op_fsat:
            case nir_op_flrp: case nir_op_fneg: case nir_op_fabs:
            case nir_op_fsub: case nir_op_fdot2: case nir_op_fdot3:
            case nir_op_fdot4: case nir_op_fcsel:
            case nir_op_mov: case nir_op_vec2: case nir_op_vec3: case nir_op_vec4:
               break;
            default:
               for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
                  BITSET_SET(sensitive, alu->src[i].src.ssa->index);
               break;
            }
         }
      }
   }

   /* Propagate sensitivity backward 4 hops so tex-coord / address math stays fp32. */
   for (int iter = 0; iter < 4; iter++) {
      nir_foreach_block_reverse(block, impl) {
         nir_foreach_instr_reverse(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!BITSET_TEST(sensitive, alu->def.index))
               continue;
            for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
               BITSET_SET(sensitive, alu->src[i].src.ssa->index);
         }
      }
   }

   bool progress = false;
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.bit_size != 32 || BITSET_TEST(sensitive, alu->def.index))
            continue;
         switch (alu->op) {
         case nir_op_fadd: case nir_op_fmul: case nir_op_ffma:
         case nir_op_fmin: case nir_op_fmax: case nir_op_fsat:
         case nir_op_flrp: case nir_op_fneg: case nir_op_fabs:
         case nir_op_fsub:
            break;
         default:
            continue;
         }
         b.cursor = nir_before_instr(instr);
         unsigned nsrc = nir_op_infos[alu->op].num_inputs;
         nir_def *srcs[4];
         for (unsigned i = 0; i < nsrc; i++) {
            nir_def *v = nir_ssa_for_alu_src(&b, alu, i);
            srcs[i] = nir_f2f16(&b, v);
         }
         nir_def *res16 = nir_build_alu_src_arr(&b, alu->op, srcs);
         nir_def *res32 = nir_f2f32(&b, res16);
         nir_def_rewrite_uses(&alu->def, res32);
         nir_instr_remove(instr);
         progress = true;
      }
   }
   ralloc_free(sensitive);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
ir3_nir_opt_byte_repack(nir_shader *s)
{
   bool progress = false;
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu) continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.num_components != 1) continue;

            if (alu->op == nir_op_u2u16 && alu->def.bit_size == 16 &&
                alu->src[0].src.ssa->bit_size == 32) {
               struct ir3_bp_word w = ir3_bp_eval(alu->src[0].src.ssa, alu->src[0].swizzle[0], 0);
               if (w.ops >= 1) {
                  b.cursor = nir_before_instr(instr);
                  if (w.b[0].kind == IR3_BP_CONST && w.b[1].kind == IR3_BP_CONST) {
                     uint16_t cv = (uint16_t)w.b[0].val | ((uint16_t)w.b[1].val << 8);
                     nir_def_replace(&alu->def, nir_imm_intN_t(&b, cv, 16));
                     impl_progress = true; continue;
                  }
                  if (w.b[0].kind == IR3_BP_SRC && w.b[1].kind == IR3_BP_SRC &&
                      w.b[0].def == w.b[1].def && w.b[0].comp == w.b[1].comp) {
                     if (w.b[0].val == 0 && w.b[1].val == 1) {
                        nir_instr *sin = nir_def_instr(w.b[0].def);
                        if (sin->type == nir_instr_type_alu) {
                           nir_alu_instr *sa = nir_instr_as_alu(sin);
                           if (sa->op == nir_op_u2u32 && sa->src[0].src.ssa->bit_size == 16) {
                              nir_def_replace(&alu->def, ir3_bp_get_scalar(&b, sa->src[0].src.ssa, sa->src[0].swizzle[w.b[0].comp]));
                              impl_progress = true; continue;
                           }
                        }
                        if (w.b[0].def != alu->src[0].src.ssa) {
                           nir_def_replace(&alu->def, nir_u2u16(&b, ir3_bp_get_scalar(&b, w.b[0].def, w.b[0].comp)));
                           impl_progress = true; continue;
                        }
                     } else if (w.b[0].val == 2 && w.b[1].val == 3 && w.ops >= 2) {
                        nir_def_replace(&alu->def, nir_u2u16(&b, nir_ushr_imm(&b, ir3_bp_get_scalar(&b, w.b[0].def, w.b[0].comp), 16)));
                        impl_progress = true; continue;
                     }
                  }
               }
               continue;
            }

            if (alu->def.bit_size != 32) continue;
            if (alu->op != nir_op_ior && alu->op != nir_op_iand &&
                alu->op != nir_op_ishl && alu->op != nir_op_ushr) continue;

            struct ir3_bp_word w = ir3_bp_eval(&alu->def, 0, 0);
            if (w.ops < 3) continue;
            if (w.b[0].kind == IR3_BP_SRC && w.b[0].def == &alu->def &&
                w.b[1].kind == IR3_BP_SRC && w.b[1].def == &alu->def &&
                w.b[2].kind == IR3_BP_SRC && w.b[2].def == &alu->def &&
                w.b[3].kind == IR3_BP_SRC && w.b[3].def == &alu->def) continue;

            b.cursor = nir_before_instr(instr);
            if (w.b[0].kind == IR3_BP_CONST && w.b[1].kind == IR3_BP_CONST &&
                w.b[2].kind == IR3_BP_CONST && w.b[3].kind == IR3_BP_CONST) {
               uint32_t cv = (uint32_t)w.b[0].val | ((uint32_t)w.b[1].val << 8) |
                             ((uint32_t)w.b[2].val << 16) | ((uint32_t)w.b[3].val << 24);
               nir_def_replace(&alu->def, nir_imm_int(&b, cv));
               impl_progress = true; continue;
            }
            if (w.b[0].kind == IR3_BP_SRC && w.b[0].def != &alu->def && w.b[0].val == 0 &&
                w.b[1].kind == IR3_BP_SRC && w.b[1].def == w.b[0].def && w.b[1].comp == w.b[0].comp && w.b[1].val == 1 &&
                w.b[2].kind == IR3_BP_SRC && w.b[2].def == w.b[0].def && w.b[2].comp == w.b[0].comp && w.b[2].val == 2 &&
                w.b[3].kind == IR3_BP_SRC && w.b[3].def == w.b[0].def && w.b[3].comp == w.b[0].comp && w.b[3].val == 3) {
               nir_def_replace(&alu->def, ir3_bp_get_scalar(&b, w.b[0].def, w.b[0].comp));
               impl_progress = true; continue;
            }

            unsigned lo_cost = 0, hi_cost = 0; int lo_mode = 0, hi_mode = 0;
            nir_def *lo_def = NULL, *hi_def = NULL; uint8_t lo_comp = 0, hi_comp = 0;
            uint32_t lo_imm = 0, hi_imm = 0;
            if (!ir3_bp_can_build_lo16(w.b[0], w.b[1], &lo_cost, &lo_mode, &lo_def, &lo_comp, &lo_imm)) continue;
            if (!ir3_bp_can_build_hi16(w.b[2], w.b[3], &hi_cost, &hi_mode, &hi_def, &hi_comp, &hi_imm)) continue;
            if (lo_def == &alu->def || hi_def == &alu->def) continue;

            bool has_lo = !(lo_mode == 0 && lo_imm == 0);
            bool has_hi = !(hi_mode == 0 && hi_imm == 0);
            unsigned new_ops = lo_cost + hi_cost + ((has_lo && has_hi) ? 1 : 0);
            if (new_ops >= w.ops) continue;

            nir_def *lo_val = NULL, *hi_val = NULL;
            if (has_lo) {
               if (lo_mode == 0) lo_val = nir_imm_int(&b, lo_imm);
               else if (lo_mode == 1) lo_val = ir3_bp_get_scalar(&b, lo_def, lo_comp);
               else if (lo_mode == 2) lo_val = nir_iand_imm(&b, ir3_bp_get_scalar(&b, lo_def, lo_comp), 0xffffu);
               else if (lo_mode == 3) lo_val = nir_ushr_imm(&b, ir3_bp_get_scalar(&b, lo_def, lo_comp), 16);
            }
            if (has_hi) {
               if (hi_mode == 0) hi_val = nir_imm_int(&b, hi_imm);
               else if (hi_mode == 1) hi_val = nir_ishl_imm(&b, ir3_bp_get_scalar(&b, hi_def, hi_comp), 16);
               else if (hi_mode == 2) hi_val = nir_iand_imm(&b, ir3_bp_get_scalar(&b, hi_def, hi_comp), 0xffff0000u);
            }
            nir_def *res = (has_lo && has_hi) ? nir_ior(&b, hi_val, lo_val)
                         : (has_lo ? lo_val : (has_hi ? hi_val : nir_imm_int(&b, 0)));
            nir_def_replace(&alu->def, res);
            impl_progress = true;
         }
      }
      if (impl_progress) { nir_progress(true, impl, nir_metadata_control_flow); progress = true; }
   }
   return progress;
}



/* IR3_X_SQRT_FROM_RSQ=1/2: within the same basic block, when both frsq(x) and fsqrt(x)
 * are computed on the exact same 32-bit float scalar x (73 sites in top 15 material FS,
 * 96 sites in top live CS!), eliminate the slow 1/4-rate cat4 fsqrt SFU:
 *   - If x is proven strictly positive (> 0): fsqrt(x) -> fmul(x, rsq)
 *   - If x is proven non-negative (>= +0.0, e.g. sum of squares) and mode == 1:
 *       fsqrt(x) -> fmul(x, fmin(rsq, FLT_MAX))   [+0.0 * FLT_MAX == +0.0, NaN-free!]
 *   - Otherwise (general x, or mode == 2):
 *       fsqrt(x) -> bcsel(feq(x, 0.0), 0.0, fmul(x, rsq))
 */
static bool
ir3_sfr_is_nonneg(nir_def *def, unsigned comp, int depth)
{
   if (depth > 6 || def->bit_size != 32)
      return false;
   nir_instr *in = nir_def_instr(def);
   if (in->type == nir_instr_type_load_const) {
      float v = nir_instr_as_load_const(in)->value[comp].f32;
      return v >= 0.0f && !signbit(v);
   }
   if (in->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(in);
   switch (a->op) {
   case nir_op_mov:
      return ir3_sfr_is_nonneg(a->src[0].src.ssa, a->src[0].swizzle[comp], depth + 1);
   case nir_op_vec2: case nir_op_vec3: case nir_op_vec4:
      return ir3_sfr_is_nonneg(a->src[comp].src.ssa, a->src[comp].swizzle[0], depth + 1);
   case nir_op_fabs:
   case nir_op_fsat:
   case nir_op_fexp2:
      return true;
   case nir_op_fmul:
      return a->src[0].src.ssa == a->src[1].src.ssa &&
             a->src[0].swizzle[comp] == a->src[1].swizzle[comp];
   case nir_op_fadd:
      return ir3_sfr_is_nonneg(a->src[0].src.ssa, a->src[0].swizzle[comp], depth + 1) &&
             ir3_sfr_is_nonneg(a->src[1].src.ssa, a->src[1].swizzle[comp], depth + 1);
   case nir_op_ffma:
   case nir_op_fmad:
      return a->src[0].src.ssa == a->src[1].src.ssa &&
             a->src[0].swizzle[comp] == a->src[1].swizzle[comp] &&
             ir3_sfr_is_nonneg(a->src[2].src.ssa, a->src[2].swizzle[comp], depth + 1);
   case nir_op_fmax:
      return ir3_sfr_is_nonneg(a->src[0].src.ssa, a->src[0].swizzle[comp], depth + 1) ||
             ir3_sfr_is_nonneg(a->src[1].src.ssa, a->src[1].swizzle[comp], depth + 1);
   default:
      return false;
   }
}

static bool
ir3_sfr_is_strictly_pos(nir_def *def, unsigned comp, int depth)
{
   if (depth > 4 || def->bit_size != 32)
      return false;
   nir_instr *in = nir_def_instr(def);
   if (in->type == nir_instr_type_load_const) {
      float v = nir_instr_as_load_const(in)->value[comp].f32;
      return isfinite(v) && v > 0.0f;
   }
   if (in->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(in);
   switch (a->op) {
   case nir_op_mov:
      return ir3_sfr_is_strictly_pos(a->src[0].src.ssa, a->src[0].swizzle[comp], depth + 1);
   case nir_op_fmax:
      return ir3_sfr_is_strictly_pos(a->src[0].src.ssa, a->src[0].swizzle[comp], depth + 1) ||
             ir3_sfr_is_strictly_pos(a->src[1].src.ssa, a->src[1].swizzle[comp], depth + 1);
   case nir_op_fadd:
      return (ir3_sfr_is_strictly_pos(a->src[0].src.ssa, a->src[0].swizzle[comp], depth + 1) &&
              ir3_sfr_is_nonneg(a->src[1].src.ssa, a->src[1].swizzle[comp], depth + 1)) ||
             (ir3_sfr_is_strictly_pos(a->src[1].src.ssa, a->src[1].swizzle[comp], depth + 1) &&
              ir3_sfr_is_nonneg(a->src[0].src.ssa, a->src[0].swizzle[comp], depth + 1));
   case nir_op_ffma:
   case nir_op_fmad:
      return a->src[0].src.ssa == a->src[1].src.ssa &&
             a->src[0].swizzle[comp] == a->src[1].swizzle[comp] &&
             ir3_sfr_is_strictly_pos(a->src[2].src.ssa, a->src[2].swizzle[comp], depth + 1);
   default:
      return false;
   }
}

static bool
ir3_nir_opt_sqrt_from_rsq(nir_shader *s, int mode)
{
   bool progress = false;
   nir_foreach_function_impl (impl, s) {
      if (mode >= 2)
         nir_metadata_require(impl, nir_metadata_dominance);
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      /* Collect scalar 32-bit frsq across whole impl when mode >= 2, or per-block for mode == 1 */
      nir_alu_instr *all_rsqs[256];
      nir_block *all_rsq_blks[256];
      unsigned n_all_rsq = 0;
      if (mode >= 2) {
         nir_foreach_block (blk, impl) {
            nir_foreach_instr (instr, blk) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *a = nir_instr_as_alu(instr);
               if (a->op == nir_op_frsq && a->def.bit_size == 32 && a->def.num_components == 1) {
                  if (n_all_rsq < 256) {
                     all_rsqs[n_all_rsq] = a;
                     all_rsq_blks[n_all_rsq] = blk;
                     n_all_rsq++;
                  }
               }
            }
         }
         if (n_all_rsq == 0)
            continue;
      }

      nir_foreach_block (block, impl) {
         nir_alu_instr *rsqs[64];
         unsigned n_rsq = 0;
         if (mode < 2) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *a = nir_instr_as_alu(instr);
               if (a->op == nir_op_frsq && a->def.bit_size == 32 && a->def.num_components == 1) {
                  if (n_rsq < 64)
                     rsqs[n_rsq++] = a;
               }
            }
            if (n_rsq == 0)
               continue;
         }

         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *sq = nir_instr_as_alu(instr);
            if (sq->op != nir_op_fsqrt || sq->def.bit_size != 32 || sq->def.num_components != 1)
               continue;
            nir_def *x = sq->src[0].src.ssa;
            unsigned xcomp = sq->src[0].swizzle[0];

            nir_alu_instr *match = NULL;
            nir_block *match_blk = NULL;
            if (mode < 2) {
               for (unsigned i = 0; i < n_rsq; i++) {
                  if (rsqs[i]->src[0].src.ssa == x && rsqs[i]->src[0].swizzle[0] == xcomp) {
                     match = rsqs[i];
                     match_blk = block;
                     break;
                  }
               }
            } else {
               /* Prefer an frsq that already dominates sq, else an frsq dominated by sq (hoist to sq). */
               for (unsigned i = 0; i < n_all_rsq; i++) {
                  if (all_rsqs[i]->src[0].src.ssa != x || all_rsqs[i]->src[0].swizzle[0] != xcomp)
                     continue;
                  if (nir_block_dominates(all_rsq_blks[i], block)) {
                     match = all_rsqs[i];
                     match_blk = all_rsq_blks[i];
                     break;
                  }
                  if (!match && nir_block_dominates(block, all_rsq_blks[i])) {
                     match = all_rsqs[i];
                     match_blk = all_rsq_blks[i];
                  }
               }
            }
            if (!match)
               continue;

            /* Move match before sq if it is in the same block after sq, OR in a block strictly dominated by sq.
             * Safe because x is sq's operand (so x dominates sq) and sq's block dominates match's block.
             */
            if (match_blk == block) {
               bool rsq_before = false;
               nir_foreach_instr (scan, block) {
                  if (scan == &match->instr) { rsq_before = true; break; }
                  if (scan == instr) break;
               }
               if (!rsq_before)
                  nir_instr_move(nir_before_instr(instr), &match->instr);
            } else if (nir_block_dominates(block, match_blk)) {
               nir_instr_move(nir_before_instr(instr), &match->instr);
               for (unsigned i = 0; i < n_all_rsq; i++) {
                  if (all_rsqs[i] == match) {
                     all_rsq_blks[i] = block;
                     break;
                  }
               }
            }

            b.cursor = nir_before_instr(instr);
            nir_def *xs = (x->num_components == 1) ? x : nir_channel(&b, x, xcomp);
            nir_def *res;
            if (ir3_sfr_is_strictly_pos(x, xcomp, 0)) {
               res = nir_fmul(&b, xs, &match->def);
            } else if (mode >= 1 && ir3_sfr_is_nonneg(x, xcomp, 0)) {
               nir_def *clamped = nir_fmin(&b, &match->def, nir_imm_float(&b, 3.402823466e+38f));
               res = nir_fmul(&b, xs, clamped);
            } else {
               nir_def *prod = nir_fmul(&b, xs, &match->def);
               nir_def *is_zero = nir_feq(&b, xs, nir_imm_float(&b, 0.0f));
               res = nir_bcsel(&b, is_zero, nir_imm_float(&b, 0.0f), prod);
            }
            nir_def_rewrite_uses(&sq->def, res);
            nir_instr_remove(instr);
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
ir3_nir_elide_ftz_guards(nir_shader *nir, int mode)
{
   if (nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 32))
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);

            /* Pattern 1: bcsel(flt(fabs(x), 0x00800000), 0.0, x) (or fabs(x)) */
            if (alu->op == nir_op_bcsel && alu->def.num_components == 1 && alu->def.bit_size == 32) {
               nir_def *abs_def = NULL, *inner_def = NULL;
               unsigned abs_c = 0, inner_c = 0;
               bool is_ge = false;
               if (ir3_match_ftz_cmp(alu->src[0].src.ssa, alu->src[0].swizzle[0],
                                     &abs_def, &abs_c, &inner_def, &inner_c, &is_ge)) {
                  int z_idx = is_ge ? 2 : 1;
                  int x_idx = is_ge ? 1 : 2;
                  if (ir3_is_f32_zero(&alu->src[z_idx], 0)) {
                     unsigned xc = alu->src[x_idx].swizzle[0];
                     nir_def *xdef = ir3_ftz_strip_mov(alu->src[x_idx].src.ssa, &xc);
                     bool match_inner = (xdef == inner_def && xc == inner_c);
                     bool match_abs = (xdef == abs_def && xc == abs_c);
                     if ((match_inner || match_abs) &&
                         ir3_ftz_uses_safe(&alu->def, match_abs, mode, 0)) {
                        b.cursor = nir_before_instr(instr);
                        nir_def *rep = (xdef->num_components == 1) ? xdef : nir_channel(&b, xdef, xc);
                        nir_def_replace(&alu->def, rep);
                        impl_progress = true;
                        continue;
                     }
                  }
               }
            }

            /* Pattern 2a: iand(inot(flt(fabs(x), 0x00800000)) / fge(...), zero_cmp(x, 0)) */
            if (alu->op == nir_op_iand && alu->def.num_components == 1 && alu->def.bit_size == 1) {
               for (int side = 0; side < 2; side++) {
                  unsigned gc = alu->src[side].swizzle[0];
                  nir_def *g = ir3_ftz_strip_mov(alu->src[side].src.ssa, &gc);
                  bool from_inot = false;
                  if (g && nir_def_instr(g)->type == nir_instr_type_alu &&
                      nir_instr_as_alu(nir_def_instr(g))->op == nir_op_inot) {
                     nir_alu_instr *na = nir_instr_as_alu(nir_def_instr(g));
                     gc = na->src[0].swizzle[gc];
                     g = na->src[0].src.ssa;
                     from_inot = true;
                  }
                  nir_def *abs_def = NULL, *inner_def = NULL;
                  unsigned abs_c = 0, inner_c = 0;
                  bool is_ge = false;
                  if (g && ir3_match_ftz_cmp(g, gc, &abs_def, &abs_c, &inner_def, &inner_c, &is_ge)) {
                     if (from_inot == !is_ge) {
                        nir_op zop;
                        bool zlhs = false;
                        nir_def *other = alu->src[1 - side].src.ssa;
                        unsigned oc = alu->src[1 - side].swizzle[0];
                        bool matched = ir3_match_zero_cmp(other, oc, inner_def, inner_c, &zop, &zlhs) ||
                                       ir3_match_zero_cmp(other, oc, abs_def, abs_c, &zop, &zlhs);
                        if (matched && (zop == nir_op_flt || (zop == nir_op_fneu && from_inot))) {
                           b.cursor = nir_before_instr(instr);
                           nir_def *rep = (other->num_components == 1) ? other : nir_channel(&b, other, oc);
                           nir_def_replace(&alu->def, rep);
                           impl_progress = true;
                           break;
                        }
                     }
                  }
               }
            }

            /* Pattern 2b: ior(flt(fabs(x), 0x00800000), feq/fge(x, 0)) -> feq/fge(x, 0) */
            if (alu->op == nir_op_ior && alu->def.num_components == 1 && alu->def.bit_size == 1) {
               bool done = false;
               for (int side = 0; side < 2; side++) {
                  nir_def *abs_def = NULL, *inner_def = NULL;
                  unsigned abs_c = 0, inner_c = 0;
                  bool is_ge = false;
                  if (ir3_match_ftz_cmp(alu->src[side].src.ssa, alu->src[side].swizzle[0],
                                        &abs_def, &abs_c, &inner_def, &inner_c, &is_ge) && !is_ge) {
                     nir_op zop;
                     bool zlhs = false;
                     nir_def *other = alu->src[1 - side].src.ssa;
                     unsigned oc = alu->src[1 - side].swizzle[0];
                     bool matched = ir3_match_zero_cmp(other, oc, inner_def, inner_c, &zop, &zlhs) ||
                                    ir3_match_zero_cmp(other, oc, abs_def, abs_c, &zop, &zlhs);
                     if (matched && (zop == nir_op_feq || zop == nir_op_fge)) {
                        b.cursor = nir_before_instr(instr);
                        nir_def *rep = (other->num_components == 1) ? other : nir_channel(&b, other, oc);
                        nir_def_replace(&alu->def, rep);
                        impl_progress = true;
                        done = true;
                        break;
                     }
                  }
               }
               if (done)
                  continue;

               /* Pattern 3: ior(fneu(a, b), fneu(a, a)) -> fneu(a, b) */
               for (int side = 0; side < 2; side++) {
                  unsigned nc = alu->src[side].swizzle[0];
                  nir_def *nd = ir3_ftz_strip_mov(alu->src[side].src.ssa, &nc);
                  if (!nd || nir_def_instr(nd)->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *na = nir_instr_as_alu(nir_def_instr(nd));
                  if (na->op != nir_op_fneu)
                     continue;
                  unsigned a0c = na->src[0].swizzle[nc], a1c = na->src[1].swizzle[nc];
                  nir_def *a0 = ir3_ftz_strip_mov(na->src[0].src.ssa, &a0c);
                  nir_def *a1 = ir3_ftz_strip_mov(na->src[1].src.ssa, &a1c);
                  if (a0 != a1 || a0c != a1c)
                     continue;

                  unsigned oc = alu->src[1 - side].swizzle[0];
                  nir_def *od = ir3_ftz_strip_mov(alu->src[1 - side].src.ssa, &oc);
                  if (!od || nir_def_instr(od)->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *oa = nir_instr_as_alu(nir_def_instr(od));
                  if (oa->op == nir_op_fneu) {
                     unsigned b0c = oa->src[0].swizzle[oc], b1c = oa->src[1].swizzle[oc];
                     nir_def *b0 = ir3_ftz_strip_mov(oa->src[0].src.ssa, &b0c);
                     nir_def *b1 = ir3_ftz_strip_mov(oa->src[1].src.ssa, &b1c);
                     if ((b0 == a0 && b0c == a0c) || (b1 == a0 && b1c == a0c)) {
                        b.cursor = nir_before_instr(instr);
                        nir_def *rep = (od->num_components == 1) ? od : nir_channel(&b, od, oc);
                        nir_def_replace(&alu->def, rep);
                        impl_progress = true;
                        break;
                     }
                  }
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

/* Same-block CSE for shuffle_{xor,up,down}_uniform_ir3.
 * Within a single basic block, the active execution mask is identical across all
 * instructions, so identical (op, val, delta) shuffles return identical values.
 */
static bool
ir3_nir_cse_shfl_uniform(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_intrinsic_instr *seen[64];
         unsigned nseen = 0;
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
            if (ii->intrinsic != nir_intrinsic_shuffle_xor_uniform_ir3 &&
                ii->intrinsic != nir_intrinsic_shuffle_up_uniform_ir3 &&
                ii->intrinsic != nir_intrinsic_shuffle_down_uniform_ir3)
               continue;
            bool replaced = false;
            bool c1_const = nir_src_is_const(ii->src[1]);
            uint32_t c1_val = c1_const ? nir_src_as_uint(ii->src[1]) : 0;
            for (unsigned i = 0; i < nseen; i++) {
               nir_intrinsic_instr *prev = seen[i];
               if (prev->intrinsic != ii->intrinsic)
                  continue;
               if (prev->src[0].ssa != ii->src[0].ssa)
                  continue;
               bool same_idx = (prev->src[1].ssa == ii->src[1].ssa) ||
                               (c1_const && nir_src_is_const(prev->src[1]) &&
                                nir_src_as_uint(prev->src[1]) == c1_val);
               if (same_idx) {
                  nir_def_replace(&ii->def, &prev->def);
                  impl_progress = true;
                  replaced = true;
                  break;
               }
            }
            if (!replaced && nseen < 64)
               seen[nseen++] = ii;
         }
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}

void
ir3_nir_lower_variant(struct ir3_shader_variant *so,
                      const struct ir3_shader_nir_options *options,
                      nir_shader *s)
{
   MESA_TRACE_FUNC();

   if (ir3_shader_debug & IR3_DBG_DISASM) {
      mesa_logi("----------------------");
      nir_log_shaderi(s);
      mesa_logi("----------------------");
   }

   ir3_nir_set_threadsize(so, s);

   bool progress = false;

   progress |= OPT(s, nir_lower_io_to_scalar, nir_var_mem_ssbo,
                   ir3_nir_should_scalarize_mem, so->compiler);

   if (so->key.has_gs || so->key.tessellation) {
      switch (so->type) {
      case MESA_SHADER_VERTEX:
         NIR_PASS(_, s, ir3_nir_lower_to_explicit_output, so,
                  so->key.tessellation);
         progress = true;
         break;
      case MESA_SHADER_TESS_CTRL:
         NIR_PASS(_, s, nir_lower_io_to_scalar,
                  nir_var_shader_in | nir_var_shader_out, NULL, NULL);
         NIR_PASS(_, s, ir3_nir_lower_tess_ctrl, so, so->key.tessellation);
         NIR_PASS(_, s, ir3_nir_lower_to_explicit_input, so);
         progress = true;
         break;
      case MESA_SHADER_TESS_EVAL:
         NIR_PASS(_, s, ir3_nir_lower_tess_eval, so, so->key.tessellation);
         if (so->key.has_gs)
            NIR_PASS(_, s, ir3_nir_lower_to_explicit_output, so,
                     so->key.tessellation);
         progress = true;
         break;
      case MESA_SHADER_GEOMETRY:
         NIR_PASS(_, s, ir3_nir_lower_to_explicit_input, so);
         progress = true;
         break;
      default:
         break;
      }
   }

   /* Note that it is intentional to use the VS lowering pass for GS, since we
    * lower GS into something that looks more like a VS in ir3_nir_lower_gs():
    */
   if (lower_ucp_vs(so)) {
      progress |= OPT(s, nir_lower_clip_vs, so->key.ucp_enables, false, true, NULL);
   } else if (s->info.stage == MESA_SHADER_FRAGMENT) {
      if (so->key.ucp_enables && !so->compiler->has_clip_cull)
         progress |= OPT(s, nir_lower_clip_fs, so->key.ucp_enables, true, true);
   }

   if (so->binning_pass) {
      if (OPT(s, lower_binning)) {
         progress = true;

         /* outputs_written has changed. */
         nir_shader_gather_info(s, nir_shader_get_entrypoint(s));
      }
   }

   const enum nir_lower_non_uniform_access_type non_uniform_access_types =
      nir_lower_non_uniform_ubo_access | nir_lower_non_uniform_ssbo_access |
      nir_lower_non_uniform_get_ssbo_size |
      nir_lower_non_uniform_texture_access |
      nir_lower_non_uniform_texture_query | nir_lower_non_uniform_image_access |
      nir_lower_non_uniform_image_query;

   if (nir_has_non_uniform_access(s, non_uniform_access_types))
      progress |= OPT(s, nir_opt_non_uniform_access);

   /* Move large constant variables to the constants attached to the NIR
    * shader, which we will upload in the immediates range.  This generates
    * amuls, so we need to clean those up after.
    *
    * Passing no size_align, we would get packed values, which if we end up
    * having to load with LDC would result in extra reads to unpack from
    * straddling loads.  Align everything to vec4 to avoid that, though we
    * could theoretically do better.
    */
   progress |= OPT(s, nir_opt_large_constants, glsl_get_vec4_size_align_bytes,
                   32 /* bytes */);
   progress |= OPT(s, ir3_nir_lower_load_constant, so);

   /* Lower large temporaries to scratch, which in Qualcomm terms is private
    * memory, to avoid excess register pressure. This should happen after
    * nir_opt_large_constants, because loading from a UBO is much, much less
    * expensive.
    */
   if (so->compiler->has_pvtmem) {
      struct ir3_pressure limit_pressure = ir3_ra_get_reg_file_limits(so);
      progress |=
         OPT(s, nir_lower_vars_to_scratch_global,
             glsl_get_natural_size_align_bytes, ir3_vars_to_scratch_cb, &limit_pressure);
   }

   /* Lower scratch writemasks */
   progress |= OPT(s, nir_lower_atomics, atomic_supported);

   if (OPT(s, nir_lower_locals_to_regs, 1)) {
      progress = true;

      /* Split 64b registers into two 32b ones. */
      OPT(s, ir3_nir_lower_64b_regs);
   }

   nir_lower_mem_access_bit_sizes_options mem_bit_size_options = {
      .modes = nir_var_mem_constant | nir_var_mem_ubo |
               nir_var_mem_global | nir_var_mem_shared |
               nir_var_function_temp | nir_var_mem_ssbo | nir_var_mem_global,
      .callback = ir3_mem_access_size_align,
   };

   progress |= OPT(s, nir_lower_mem_access_bit_sizes, &mem_bit_size_options);
   progress |= OPT(s, ir3_nir_lower_64b_undef);
   progress |= OPT(s, ir3_nir_lower_64b_image);
   progress |= OPT(s, nir_lower_int64);
   progress |= OPT(s, nir_lower_64bit_phis);

   progress |= OPT(s, ir3_nir_opt_subgroups, so);

   if (so->compiler->options.lower_draw_id)
      progress |= OPT(s, ir3_nir_lower_draw_id);

   if (so->compiler->info->props.load_shader_consts_via_preamble)
      progress |= OPT(s, ir3_nir_lower_driver_params_to_ubo, so);

   if (!so->binning_pass) {
      ir3_setup_const_state(s, so, ir3_const_state_mut(so));
   }

   /* At this point nir_opt_load_store_vectorize has run so it's safe to
    * optimize imul to umul_16x16. Also call nir_opt_uub manually once to give
    * it a chance to optimize imul, even if the previous passes didn't make any
    * progress.
    */
   struct ir3_optimize_options optimize_options = {
      .opt_uub_options = {
         .opt_imul = true,
      },
   };

   progress |= OPT(s, nir_opt_uub, &optimize_options.opt_uub_options);

   /* Cleanup code leftover from lowering passes before opt_preamble */
   if (progress) {
      ir3_optimize_loop(so->compiler, &optimize_options, s);

      /* No need to run the optimize loop again if there's no progress after
       * this point.
       */
      progress = false;
   }

   /* Do the preamble before analysing UBO ranges, because it's usually
    * higher-value and because it can result in eliminating some indirect UBO
    * accesses where otherwise we'd have to push the whole range. However we
    * have to lower the preamble after UBO lowering so that UBO lowering can
    * insert instructions in the preamble to push UBOs.
    */
   /* nx2android x_auto_preamble (ir3_shader.h): a graphics preamble runs again for every draw whose state changed; it is kept
    * only where it hoists enough work. The binning variant follows its main variant, whose constant layout it shares.
    */
   const int x_ubo_const_keep = 1;
   static int x_gfx_nopre_pre = -1;
   if (x_gfx_nopre_pre < 0) { const char *e = getenv("IR3_X_GFX_NOPREAMBLE"); x_gfx_nopre_pre = e ? atoi(e) : 0; }
   const bool x_keep_ubo_const = x_ubo_const_keep > 0 &&
      ((x_gfx_nopre_pre == 1 && so->type != MESA_SHADER_COMPUTE) ||
       (x_gfx_nopre_pre == 2 && so->type == MESA_SHADER_FRAGMENT));

   if (so->shader_options.x_auto_preamble && !x_keep_ubo_const && so->compiler->has_preamble &&
       !(ir3_shader_debug & IR3_DBG_NOPREAMBLE) && !so->shader_options.no_preamble) {
      bool drop;
      if (so->binning_pass)
         drop = so->nonbinning->shader_options.no_preamble;
      else {
         /* small in itself and small next to the shader: what each invocation does again without it */
         unsigned pre = ir3_x_preamble_trial(s, so);
         drop = pre < ir3_x_preamble_min() && pre * 100 <= ir3_x_preamble_pct() * ir3_x_shader_work(s);
      }
      if (drop) {
         so->shader_options.no_preamble = true;
         so->shader_options.no_imm_const = true;
      }
   }

   const int x_ftz_elide = 1;
   if (x_ftz_elide > 0 && OPT(s, ir3_nir_elide_ftz_guards, x_ftz_elide))
      ir3_optimize_loop(so->compiler, &optimize_options, s);

   if (so->compiler->gen >= 6 && !(ir3_shader_debug & IR3_DBG_NOFP16) &&
       OPT(s, ir3_nir_fs_fp16_promote))
      ir3_optimize_loop(so->compiler, &optimize_options, s);

   const int x_byte_repack = 1;
   if (x_byte_repack > 0 && OPT(s, ir3_nir_opt_byte_repack))
      ir3_optimize_loop(so->compiler, &optimize_options, s);

   const int x_sqrt_from_rsq = 2;
   if (x_sqrt_from_rsq > 0 && OPT(s, ir3_nir_opt_sqrt_from_rsq, x_sqrt_from_rsq))
      ir3_optimize_loop(so->compiler, &optimize_options, s);

   const int x_shfl_cse = 1;
   if (x_shfl_cse > 0) {
      for (int it = 0; it < 2; it++) {
         if (!OPT(s, ir3_nir_cse_shfl_uniform))
            break;
         ir3_optimize_loop(so->compiler, &optimize_options, s);
      }
   }

   static int x_gfx_nopre = -1;
   if (x_gfx_nopre < 0) { const char *e = getenv("IR3_X_GFX_NOPREAMBLE"); x_gfx_nopre = e ? atoi(e) : 0; }
   const bool x_skip_pre = (x_gfx_nopre == 1 && so->type != MESA_SHADER_COMPUTE) ||
                           (x_gfx_nopre == 2 && so->type == MESA_SHADER_FRAGMENT);
   static int x_ep_fs_run = -1;
   if (x_ep_fs_run < 0) { const char *e = getenv("IR3_X_EARLY_PREAMBLE_FS"); x_ep_fs_run = e ? atoi(e) : 0; }
   if (so->compiler->has_preamble &&
       !(ir3_shader_debug & IR3_DBG_NOPREAMBLE) && !so->shader_options.no_preamble &&
       (!x_skip_pre || (x_ep_fs_run > 0 && so->type == MESA_SHADER_FRAGMENT && !so->x_no_ep_fs)))
      progress |= OPT(s, ir3_nir_opt_preamble, so);

   if (so->compiler->info->props.load_shader_consts_via_preamble)
      progress |= OPT(s, ir3_nir_lower_driver_params_to_ubo, so);

   /* Do matrix reassociate after preamble, because we want uniform matrix
    * multiplies to get hoisted to preamble, which would get scattered with
    * non-uniform calculations post reassociation.
    */
   progress |= OPT(s, nir_opt_reassociate_matrix_mul);

   /* TODO: ldg.k might also work on a6xx */
   if (so->compiler->gen >= 7)
      progress |= OPT(s, ir3_nir_lower_const_global_loads, so);

   if (!so->binning_pass)
      ir3_nir_analyze_ubo_ranges(s, so);

   progress |= OPT(s, ir3_nir_lower_ubo_loads, so);

   if (so->compiler->gen >= 7 &&
       !(ir3_shader_debug & (IR3_DBG_NOPREAMBLE | IR3_DBG_NODESCPREFETCH)) && !so->shader_options.no_preamble &&
       (!x_skip_pre || (x_ubo_const_keep >= 2 && so->type == MESA_SHADER_FRAGMENT)))
      progress |= OPT(s, ir3_nir_opt_prefetch_descriptors, so);

   if (so->shader_options.push_consts_type == IR3_PUSH_CONSTS_SHARED_PREAMBLE)
      progress |= OPT(s, ir3_nir_lower_push_consts_to_preamble, so);

   progress |= OPT(s, ir3_nir_lower_preamble, so);

   progress |= OPT(s, nir_lower_amul, ir3_glsl_type_size);

   /* UBO offset lowering has to come after we've decided what will
    * be left as load_ubo
    */
   const int x_ubo_align = 2;
   if (x_ubo_align > 0)
      progress |= OPT(s, ir3_nir_opt_ubo_align);
   if (so->compiler->gen >= 6)
      progress |= OPT(s, nir_lower_ubo_vec4);
   if (x_ubo_align > 0)
      progress |= OPT(s, ir3_nir_opt_ubo_vec4_offset);

   progress |= OPT(s, ir3_nir_lower_io_offsets, so->compiler);

   if (!so->binning_pass) {
      ir3_const_alloc_all_reserved_space(&ir3_const_state_mut(so)->allocs);
   }

   if (progress)
      ir3_optimize_loop(so->compiler, &optimize_options, s);

   const int x_ubo_coal = 1;
   if (x_ubo_coal > 0) {
      for (int it = 0; it < 2; it++) {
         if (!OPT(s, ir3_nir_coalesce_ubo_vec4, x_ubo_coal))
            break;
         ir3_optimize_loop(so->compiler, &optimize_options, s);
      }
   }

   /* verify that progress is always set */
   assert(!ir3_optimize_loop(so->compiler, &optimize_options, s));

   /* Fixup indirect load_const_ir3's which end up with a const base offset
    * which is too large to encode.  Do this late(ish) so we actually
    * can differentiate indirect vs non-indirect.
    */
   if (OPT(s, ir3_nir_fixup_load_const_ir3))
      ir3_optimize_loop(so->compiler, &optimize_options, s);

   /* Do late algebraic optimization to turn add(a, neg(b)) back into
    * subs, then the mandatory cleanup after algebraic.  Note that it may
    * produce fnegs, and if so then we need to keep running to squash
    * fneg(fneg(a)).
    */
   bool more_late_algebraic = true;
   while (more_late_algebraic) {
      more_late_algebraic = OPT(s, nir_opt_algebraic_late);
      if (!more_late_algebraic && so->compiler->gen >= 5) {
         /* Lowers texture operations that have only f2f16 or u2u16 called on
          * them to have a 16-bit destination.  Also, lower 16-bit texture
          * coordinates that had been upconverted to 32-bits just for the
          * sampler to just be 16-bit texture sources.
          */
         struct nir_opt_tex_srcs_options opt_srcs_options = {
            .sampler_dims = ~0,
            .src_types = (1 << nir_tex_src_coord) |
                         (1 << nir_tex_src_lod) |
                         (1 << nir_tex_src_bias) |
                         (1 << nir_tex_src_offset) |
                         (1 << nir_tex_src_comparator) |
                         (1 << nir_tex_src_min_lod) |
                         (1 << nir_tex_src_ms_index) |
                         (1 << nir_tex_src_ddx) |
                         (1 << nir_tex_src_ddy),
         };
         struct nir_opt_16bit_tex_image_options opt_16bit_options = {
            .rounding_mode = nir_rounding_mode_rtz,
            .opt_tex_dest_types = nir_type_float,
            /* blob dumps have no half regs on pixel 2's ldib or stib, so only enable for a6xx+. */
            .opt_image_dest_types = so->compiler->gen >= 6 ?
                                        nir_type_float | nir_type_uint | nir_type_int : 0,
            .opt_image_store_data = so->compiler->gen >= 6,
            .opt_srcs_options_count = 1,
            .opt_srcs_options = &opt_srcs_options,
         };
         OPT(s, nir_opt_16bit_tex_image, &opt_16bit_options);
      }
      OPT(s, nir_opt_algebraic_distribute_src_mods);
      OPT(s, nir_opt_constant_folding);
      OPT(s, nir_opt_copy_prop);
      OPT(s, nir_opt_dce);
      if (!ir3_x_nocse) OPT(s, nir_opt_cse);
   }

   OPT(s, nir_opt_sink, nir_move_const_undef);

   if (ir3_shader_debug & IR3_DBG_DISASM) {
      mesa_logi("----------------------");
      nir_log_shaderi(s);
      mesa_logi("----------------------");
   }

   nir_sweep(s);
}

bool
ir3_get_driver_param_info(const nir_shader *shader,
                          const struct ir3_shader_key *key,
                          nir_intrinsic_instr *intr,
                          struct driver_param_info *param_info)
{
   param_info->extra_size = 0;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_base_workgroup_id:
      param_info->offset = IR3_DP_CS(base_group_x);
      break;
   case nir_intrinsic_load_num_workgroups:
      param_info->offset = IR3_DP_CS(num_work_groups_x);
      break;
   case nir_intrinsic_load_workgroup_size:
      param_info->offset = IR3_DP_CS(local_group_size_x);
      break;
   case nir_intrinsic_load_subgroup_size:
      if (mesa_shader_stage_is_compute(shader->info.stage)) {
         param_info->offset = IR3_DP_CS(subgroup_size);
      } else if (shader->info.stage == MESA_SHADER_FRAGMENT) {
         param_info->offset = IR3_DP_FS(subgroup_size);
      } else {
         return false;
      }
      break;
   case nir_intrinsic_load_subgroup_id_shift_ir3:
      param_info->offset = IR3_DP_CS(subgroup_id_shift);
      break;
   case nir_intrinsic_load_work_dim:
      param_info->offset = IR3_DP_CS(work_dim);
      break;
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
      param_info->offset = IR3_DP_VS(vtxid_base);
      break;
   case nir_intrinsic_load_is_indexed_draw:
      param_info->offset = IR3_DP_VS(is_indexed_draw);
      break;
   case nir_intrinsic_load_draw_id:
      param_info->offset = IR3_DP_VS(draw_id);
      break;
   case nir_intrinsic_load_draw_id_offset_ir3:
      param_info->offset = IR3_DP_VS(draw_id_offset);
      break;
   case nir_intrinsic_load_base_instance:
      param_info->offset = IR3_DP_VS(instid_base);
      break;
   case nir_intrinsic_load_user_clip_plane: {
      uint32_t idx = nir_intrinsic_ucp_id(intr);
      param_info->offset = IR3_DP_VS(ucp[0].x) + 4 * idx;
      break;
   }
   case nir_intrinsic_load_tess_level_outer_default:
      param_info->offset = IR3_DP_TCS(default_outer_level_x);
      break;
   case nir_intrinsic_load_tess_level_inner_default:
      param_info->offset = IR3_DP_TCS(default_inner_level_x);
      break;
   case nir_intrinsic_load_frag_size_ir3:
      param_info->offset = IR3_DP_FS(frag_size);
      param_info->extra_size = 8 * (nir_intrinsic_range(intr) - 1);
      break;
   case nir_intrinsic_load_frag_offset_ir3:
      param_info->offset = IR3_DP_FS(frag_offset);
      param_info->extra_size = 8 * (nir_intrinsic_range(intr) - 1);
      break;
   case nir_intrinsic_load_gmem_frag_scale_ir3:
      param_info->offset = IR3_DP_FS(gmem_frag_scale);
      param_info->extra_size = 8 * (nir_intrinsic_range(intr) - 1);
      break;
   case nir_intrinsic_load_gmem_frag_offset_ir3:
      param_info->offset = IR3_DP_FS(gmem_frag_offset);
      param_info->extra_size = 8 * (nir_intrinsic_range(intr) - 1);
      break;
   case nir_intrinsic_load_frag_invocation_count:
      param_info->offset = IR3_DP_FS(frag_invocation_count);
      break;
   case nir_intrinsic_load_alpha_to_coverage_enable_ir3:
      param_info->offset = IR3_DP_FS(alpha_to_coverage_enable);
      break;
   case nir_intrinsic_load_view_index:
      /* Report the driver-param offset for the software-multiview path
       * (devices without HW multiview), where the view index is supplied as
       * a VS driver param.
       * Placed at dword 5 (view_index) to avoid being overwritten by
       * CP_DRAW_INDIRECT_MULTI which zeroes dwords 0-3 at DST_OFF.
       */
      if (key && key->sw_multiview &&
          (shader->info.stage == MESA_SHADER_VERTEX ||
           shader->info.stage == MESA_SHADER_TESS_EVAL)) {
         param_info->offset = IR3_DP_VS(view_index);
         break;
      }
      return false;
   default:
      return false;
   }

   return true;
}

uint32_t
ir3_nir_scan_driver_consts(struct ir3_compiler *compiler, nir_shader *shader,
                           const struct ir3_shader_key *key,
                           struct ir3_const_image_dims *image_dims)
{
   uint32_t num_driver_params = 0;
   nir_foreach_function (function, shader) {
      if (!function->impl)
         continue;

      nir_foreach_block (block, function->impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            unsigned idx;

            if (image_dims) {
               switch (intr->intrinsic) {
               case nir_intrinsic_image_atomic:
               case nir_intrinsic_image_atomic_swap:
               case nir_intrinsic_image_load:
               case nir_intrinsic_image_store:
                  /* a4xx gets these supplied by the hw directly (maybe CP?).
                   *
                   * Every image intrinsic still present here is emitted with
                   * ldib/stib, which needs the dimensions to compute its byte
                   * offset: an image_load that could have used the texture
                   * path was turned into a tex instruction by
                   * nir_lower_readonly_images_to_tex long before this runs.
                   * (image_size is a resinfo, which needs no dimensions.)
                   */
                  if (compiler->gen == 5) {
                     idx = nir_src_as_uint(intr->src[0]);
                     if (image_dims->mask & (1 << idx))
                        break;
                     image_dims->mask |= (1 << idx);
                     image_dims->off[idx] = image_dims->count;
                     image_dims->count += 3; /* three const per */
                  }
                  break;
               default:
                  break;
               }
            }

            struct driver_param_info param_info;
            if (ir3_get_driver_param_info(shader, key, intr, &param_info)) {
               num_driver_params =
                  MAX2(num_driver_params,
                       param_info.offset + param_info.extra_size +
                       nir_intrinsic_dest_components(intr));
            }
         }
      }
   }

   /* TODO: Provide a spot somewhere to safely upload unwanted values, and a way
    * to determine if they're wanted or not. For now we always make the whole
    * driver param range available, since the driver will always instruct the
    * hardware to upload these.
    */
   if (!compiler->has_shared_regfile &&
       mesa_shader_stage_is_compute(shader->info.stage)) {
      num_driver_params =
         MAX2(num_driver_params, IR3_DP_CS(workgroup_id_z) + 1);
   }

   return num_driver_params;
}

void
ir3_const_alloc(struct ir3_const_allocations *const_alloc,
                enum ir3_const_alloc_type type, uint32_t size_vec4,
                uint32_t align_vec4)
{
   struct ir3_const_allocation *alloc = &const_alloc->consts[type];
   assert(alloc->size_vec4 == 0);

   const_alloc->max_const_offset_vec4 =
      align(const_alloc->max_const_offset_vec4, align_vec4);
   alloc->size_vec4 = size_vec4;
   alloc->offset_vec4 = const_alloc->max_const_offset_vec4;
   const_alloc->max_const_offset_vec4 += size_vec4;
}

void
ir3_const_reserve_space(struct ir3_const_allocations *const_alloc,
                        enum ir3_const_alloc_type type, uint32_t size_vec4,
                        uint32_t align_vec4)
{
   struct ir3_const_allocation *alloc = &const_alloc->consts[type];
   assert(alloc->size_vec4 == 0 && alloc->reserved_size_vec4 == 0);

   alloc->reserved_size_vec4 = size_vec4;
   alloc->reserved_align_vec4 = align_vec4;
   /* Be pessimistic here and assume the worst case alignment is needed */
   const_alloc->reserved_vec4 += size_vec4 + align_vec4 - 1;
}

void
ir3_const_free_reserved_space(struct ir3_const_allocations *const_alloc,
                              enum ir3_const_alloc_type type)
{
   struct ir3_const_allocation *alloc = &const_alloc->consts[type];
   assert(const_alloc->reserved_vec4 >= alloc->reserved_size_vec4);

   const_alloc->reserved_vec4 -=
      alloc->reserved_size_vec4 + alloc->reserved_align_vec4 - 1;
   alloc->reserved_size_vec4 = 0;
}

void
ir3_const_alloc_all_reserved_space(struct ir3_const_allocations *const_alloc)
{
   for (int i = 0; i < IR3_CONST_ALLOC_MAX; i++) {
      if (const_alloc->consts[i].reserved_size_vec4 > 0) {
         ir3_const_alloc(const_alloc, i,
                         const_alloc->consts[i].reserved_size_vec4,
                         const_alloc->consts[i].reserved_align_vec4);
         const_alloc->consts[i].reserved_size_vec4 = 0;
      }
   }
   const_alloc->reserved_vec4 = 0;
}

void
ir3_alloc_driver_params(struct ir3_const_allocations *const_alloc,
                        uint32_t *num_driver_params,
                        struct ir3_compiler *compiler,
                        mesa_shader_stage shader_stage)
{
   if (*num_driver_params == 0)
      return;

   /* num_driver_params in dwords.  we only need to align to vec4s for the
    * common case of immediate constant uploads, but for indirect dispatch
    * the constants may also be indirect and so we have to align the area in
    * const space to that requirement.
    */
   *num_driver_params = align(*num_driver_params, 4);
   unsigned upload_unit = 1;
   if (mesa_shader_stage_is_compute(shader_stage) ||
       (*num_driver_params >= IR3_DP_VS(vtxid_base))) {
      upload_unit = compiler->const_upload_unit;
   }

   /* offset cannot be 0 for vs params loaded by CP_DRAW_INDIRECT_MULTI */
   if (shader_stage == MESA_SHADER_VERTEX && compiler->gen >= 6)
      const_alloc->max_const_offset_vec4 =
         MAX2(const_alloc->max_const_offset_vec4, 1);

   uint32_t driver_params_size_vec4 =
      align(*num_driver_params / 4, upload_unit);
   ir3_const_alloc(const_alloc, IR3_CONST_ALLOC_DRIVER_PARAMS,
                   driver_params_size_vec4, upload_unit);
}

/* Sets up the variant-dependent constant state for the ir3_shader.
 * The consts allocation flow is as follows:
 * 1) Turnip/Freedreno allocates consts required by corresponding API,
 *    e.g. push const, inline uniforms, etc. Then passes ir3_const_allocations
 *    into IR3.
 * 2) ir3_setup_const_state pre-allocates consts with non-negotiable size.
 * 3) IR3 lowerings afterwards allocate from the free space left.
 * 4) Allocate offsets for consts from step 2)
 */
void
ir3_setup_const_state(nir_shader *nir, struct ir3_shader_variant *v,
                      struct ir3_const_state *const_state)
{
   struct ir3_compiler *compiler = v->compiler;
   unsigned ptrsz = ir3_pointer_size(compiler);

   const_state->num_driver_params =
      ir3_nir_scan_driver_consts(compiler, nir, &v->key,
                                 &const_state->image_dims);

   if ((compiler->gen < 5) && (v->stream_output.num_outputs > 0)) {
      const_state->num_driver_params =
         MAX2(const_state->num_driver_params, IR3_DP_VS(vtxcnt_max) + 1);
   }

   const_state->num_ubos = nir->info.num_ubos;

   assert((const_state->ubo_state.size % 16) == 0);

   /* IR3_CONST_ALLOC_DRIVER_PARAMS could have been allocated earlier. */
   if (const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].size_vec4 == 0) {
      ir3_alloc_driver_params(&const_state->allocs,
                              &const_state->num_driver_params, compiler,
                              v->type);
   }

   if (const_state->image_dims.count > 0) {
      ir3_const_reserve_space(&const_state->allocs, IR3_CONST_ALLOC_IMAGE_DIMS,
                              align(const_state->image_dims.count, 4) / 4, 1);
   }

   if ((v->type == MESA_SHADER_VERTEX) && (compiler->gen < 5) &&
       v->stream_output.num_outputs > 0) {
      ir3_const_reserve_space(&const_state->allocs, IR3_CONST_ALLOC_TFBO,
                              align(IR3_MAX_SO_BUFFERS * ptrsz, 4) / 4, 1);
   }

   if (!compiler->info->props.load_shader_consts_via_preamble) {
      switch (v->type) {
      case MESA_SHADER_TESS_CTRL:
      case MESA_SHADER_TESS_EVAL:
         ir3_const_reserve_space(&const_state->allocs,
                                 IR3_CONST_ALLOC_PRIMITIVE_PARAM, 2, 1);
         break;
      case MESA_SHADER_VERTEX:
      case MESA_SHADER_GEOMETRY:
         ir3_const_reserve_space(&const_state->allocs,
                                 IR3_CONST_ALLOC_PRIMITIVE_PARAM, 1, 1);
         break;
      default:
         break;
      }

      switch (v->type) {
      case MESA_SHADER_TESS_CTRL:
      case MESA_SHADER_TESS_EVAL:
      case MESA_SHADER_GEOMETRY:
         ir3_const_reserve_space(&const_state->allocs,
                                 IR3_CONST_ALLOC_PRIMITIVE_MAP,
                                 DIV_ROUND_UP(v->input_size, 4), 1);
         break;
      default:
         break;
      }
   }

   assert(const_state->allocs.max_const_offset_vec4 <= ir3_max_const(v));
}

uint32_t
ir3_const_state_get_free_space(const struct ir3_shader_variant *v,
                               const struct ir3_const_state *const_state,
                               uint32_t align_vec4)
{
   uint32_t aligned_offset_vec4 =
      align(const_state->allocs.max_const_offset_vec4, align_vec4);
   uint32_t free_space_vec4 = ir3_max_const(v) - aligned_offset_vec4 -
                              const_state->allocs.reserved_vec4;
   free_space_vec4 = ROUND_DOWN_TO(free_space_vec4, align_vec4);
   return free_space_vec4;
}

gl_system_value
ir3_nir_intrinsic_barycentric_sysval(nir_intrinsic_instr *intr)
{
   enum glsl_interp_mode interp_mode =
      (enum glsl_interp_mode)nir_intrinsic_interp_mode(intr);
   gl_system_value sysval;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_pixel:
      if (interp_mode == INTERP_MODE_NOPERSPECTIVE)
         sysval = SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL;
      else
         sysval = SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL;
      break;
   case nir_intrinsic_load_barycentric_centroid:
      if (interp_mode == INTERP_MODE_NOPERSPECTIVE)
         sysval = SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID;
      else
         sysval = SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID;
      break;
   case nir_intrinsic_load_barycentric_sample:
      if (interp_mode == INTERP_MODE_NOPERSPECTIVE)
         sysval = SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE;
      else
         sysval = SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE;
      break;
   default:
      UNREACHABLE("invalid barycentric intrinsic");
   }

   return sysval;
}

nir_io_offset
ir3_nir_get_global_offset(nir_builder *b, struct ir3_compiler *compiler,
                          nir_def *offset, unsigned offset_shift)
{
   if (compiler->gen >= 7) {
      return (nir_io_offset){
         .def = nir_ishl_imm(b, offset, offset_shift),
         .shift = 0,
      };
   }

   return (nir_io_offset){
      .def = offset,
      .shift = offset_shift,
   };
}

/* Early preamble may execute even if no shader invocations are dynamically
 * executed. In order for this to be safe, every instruction must be
 * speculatable, i.e. it cannot cause faults no matter what data the user throws
 * at it. Generally this means descriptors are in-bounds and (if loading from
 * descriptors) they contain valid data.
 */

bool
ir3_nir_is_preamble_speculatable(nir_shader *s)
{
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(s);

   bool in_preamble = false;
   nir_foreach_block (block, entrypoint) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);

         if (intrin->intrinsic == nir_intrinsic_preamble_start_ir3) {
            in_preamble = true;
            continue;
         }

         /* We've reached the end of the preamble without finding a
          * non-speculatable instruction.
          */
         if (intrin->intrinsic == nir_intrinsic_preamble_end_ir3)
            return true;

         /* As a special case, copy_push_const_to_uniform isn't marked
          * can_reorder but it's speculatable anyway. We don't currently have
          * a way to mark always-speculatable-but-not-reorderable intrinsics.
          * Ignore elect_any_ir3 as it can only be part of the scaffolding we
          * emit for the preamble.
          */
         if (intrin->intrinsic == nir_intrinsic_copy_push_const_to_uniform_ir3 ||
             intrin->intrinsic == nir_intrinsic_elect_any_ir3)
            continue;

         /* Ignore anything outside the preamble. */
         if (!in_preamble)
            continue;

         if (nir_intrinsic_has_access(intrin) &&
             !(nir_intrinsic_access(intrin) & ACCESS_CAN_SPECULATE))
            return false;
      }
   }

   return true;
}
