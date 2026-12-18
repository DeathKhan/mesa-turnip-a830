/* SPDX-License-Identifier: MIT */
#include "ir3_nir.h"

static bool
shared_cmpxchg(nir_instr *instr)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_shared_atomic_swap &&
          nir_intrinsic_atomic_op(nir_instr_as_intrinsic(instr)) == nir_atomic_op_cmpxchg;
}

static bool
cas_integer_filter(nir_instr *instr, nir_loop *loop, bool dominates_exit)
{
   /* Only the always-executed retry header.  Keep every memory operation,
    * atomic, branch and observed-value-dependent expression in the loop. */
   if (!dominates_exit || instr->block != nir_loop_first_block(loop) ||
       instr->type != nir_instr_type_alu)
      return false;
   bool cas = false;
   unsigned scanned = 0;
   /* Generated shaders may have arbitrarily large headers.  This local
    * optimization can simply decline once its scan budget is exhausted. */
   nir_foreach_instr(i, instr->block) {
      if (scanned++ == 64)
         break;
      if (shared_cmpxchg(i)) {
         cas = true;
         break;
      }
   }
   if (!cas)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;
   switch (alu->op) {
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
   case nir_op_ishl:
   case nir_op_ushr:
      return true;
   default:
      return false;
   }
}

bool
ir3_nir_opt_cas_licm(nir_shader *shader)
{
   bool cas = false;
   nir_foreach_function_impl(impl, shader)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            cas |= shared_cmpxchg(instr);
   /* nir_opt_licm also moves constants without consulting the filter.  Avoid
    * changing unrelated shaders at all when there is no shared CAS. */
   return cas && nir_opt_licm(shader, cas_integer_filter);
}
