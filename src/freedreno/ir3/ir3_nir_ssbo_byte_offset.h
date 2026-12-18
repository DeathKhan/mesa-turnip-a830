/* Exact scalar SSBO address normalization for the opt-in fragment experiment. */
#ifndef IR3_NIR_SSBO_BYTE_OFFSET_H
#define IR3_NIR_SSBO_BYTE_OFFSET_H
#include "nir_builder.h"

static bool
ir3_nir_ssbo_byte_offset_instr(nir_builder *b, nir_intrinsic_instr *intrin,
                               void *data)
{
   if (intrin->intrinsic != nir_intrinsic_load_ssbo)
      return false;
   unsigned shift = nir_intrinsic_offset_shift(intrin);
   nir_def *offset = intrin->src[1].ssa;
   if (!shift || shift >= 32 || offset->bit_size != 32 ||
       offset->num_components != 1 ||
       nir_def_instr(offset)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(offset));
   if (alu->op != nir_op_ushr)
      return false;
   nir_scalar amount = nir_scalar_chase_alu_src(nir_get_scalar(offset, 0), 1);
   if (!nir_scalar_is_const(amount) ||
       (nir_scalar_as_uint(amount) & 31) != shift)
      return false;

   /* ushr(x, shift) has at most 32-shift significant bits, so its
    * effective byte offset (offset << shift) fits in 32 bits exactly.
    * This preserves every scalar address, including wrapped x. It neither
    * assumes alignment of x nor moves/combines memory operations.
    * Subsequent vectorization must keep its normal access/alias/robustness
    * checks: scalar address equivalence alone does not justify widening.
    */
   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *bytes = nir_ishl_imm(b, offset, shift);
   nir_src_rewrite(&intrin->src[1], bytes);
   nir_intrinsic_set_offset_shift(intrin, 0);
   return true;
}

static bool
ir3_nir_ssbo_byte_offset(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, ir3_nir_ssbo_byte_offset_instr,
                                     nir_metadata_control_flow, NULL);
}
#endif
