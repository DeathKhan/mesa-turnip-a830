/* SPDX-License-Identifier: MIT */
#include "ir3_nir.h"
#include "nir_builder.h"
#include "util/u_math.h"

/* A conservative SSA proof of the number of zero low bits, independent of
 * guest address alignment or signed-overflow assumptions. */
static unsigned
zero_low(nir_scalar s, unsigned *budget)
{
   if (!*budget)
      return 0;
   --*budget;
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32)
      return 0;
   if (nir_scalar_is_const(s)) {
      uint32_t x = nir_scalar_as_uint(s);
      return x ? u_bit_scan(&x) : 32;
   }
   if (nir_def_instr_type(s.def) != nir_instr_type_alu)
      return 0;
   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_ishl && op != nir_op_iand && op != nir_op_ior &&
       op != nir_op_ixor && op != nir_op_iadd && op != nir_op_isub)
      return 0;
   nir_scalar a = nir_scalar_chase_alu_src(s, 0);
   nir_scalar c = nir_scalar_chase_alu_src(s, 1);
   unsigned za = zero_low(a, budget);
   if (op == nir_op_ishl) {
      if (!nir_scalar_is_const(c))
         return 0;
      unsigned shift = nir_scalar_as_uint(c) & 31;
      return MIN2(32, za + shift);
   }
   unsigned zc = zero_low(c, budget);
   return op == nir_op_iand ? MAX2(za, zc) : MIN2(za, zc);
}

static bool
lowbit_add(nir_builder *b, nir_alu_instr *alu, void *unused)
{
   (void)unused;
   if (alu->op != nir_op_iand || alu->def.bit_size != 32 ||
       alu->def.num_components != 1)
      return false;
   nir_scalar x = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar mask = nir_scalar_resolved(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   if (!nir_scalar_is_const(mask)) {
      nir_scalar tmp = x; x = mask; mask = tmp;
   }
   if (!nir_scalar_is_const(mask))
      return false;
   uint32_t m = nir_scalar_as_uint(mask);
   if (!m)
      return false;
   unsigned shift = 0;
   if (nir_def_instr_type(x.def) == nir_instr_type_alu &&
       nir_scalar_alu_op(x) == nir_op_ushr) {
      nir_scalar s = nir_scalar_chase_alu_src(x, 1);
      if (!nir_scalar_is_const(s))
         return false;
      shift = nir_scalar_as_uint(s) & 31;
      x = nir_scalar_chase_alu_src(x, 0);
   }
   if (nir_def_instr_type(x.def) != nir_instr_type_alu ||
       nir_scalar_alu_op(x) != nir_op_iadd)
      return false;
   unsigned needed = shift + util_last_bit(m);
   if (needed > 32)
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(x, 0);
   nir_scalar c = nir_scalar_chase_alu_src(x, 1);
   nir_scalar kept;
   unsigned budget_a = 64, budget_c = 64;
   if (zero_low(a, &budget_a) >= needed)
      kept = c;
   else if (zero_low(c, &budget_c) >= needed)
      kept = a;
   else
      return false;

   /* ((a + c) >> s) & m depends only on the low s+last_bit(m) bits.
    * Adding a multiple of 2^that never changes those bits, including wrap. */
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *v = nir_channel(b, kept.def, kept.comp);
   if (shift)
      v = nir_ushr_imm(b, v, shift);
   v = nir_iand_imm(b, v, m);
   nir_def_rewrite_uses(&alu->def, v);
   nir_instr_remove(&alu->instr);
   return true;
}

bool
ir3_nir_opt_lowbit_add(nir_shader *shader)
{
   return nir_shader_alu_pass(shader, lowbit_add, nir_metadata_control_flow, NULL);
}
