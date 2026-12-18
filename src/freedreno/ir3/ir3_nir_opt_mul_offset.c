/* SPDX-License-Identifier: MIT */
#include "ir3_nir.h"
#include "nir_builder.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

/* A 32-bit multiply costs three partial multiplies on IR3.  Unrolled gathers
 * often calculate (row + 0/1/2/3) * stride independently.  Reuse an earlier
 * product from the same block, adding a cheap constant multiple of stride.
 *
 * This identity is exact in Z/(2^32), including signed/high-bit operands and
 * overflow in either the addition or multiplication.  Restrict the delta to
 * zero or a signed power of two so the replacement costs at most two ALUs.
 * No cross-block reuse or speculative motion is performed.
 */
struct mul_anchor {
   nir_scalar base, stride;
   uint32_t offset;
   unsigned depth;
   nir_def *value;
};

static struct mul_anchor
product(nir_alu_instr *alu, unsigned side)
{
   nir_scalar input = nir_scalar_resolved(alu->src[side].src.ssa,
                                          alu->src[side].swizzle[0]);
   struct mul_anchor p = {
      .base = input,
      .stride = nir_scalar_resolved(alu->src[1 - side].src.ssa,
                                    alu->src[1 - side].swizzle[0]),
      .value = &alu->def,
   };
   if (nir_def_instr_type(input.def) == nir_instr_type_alu &&
       nir_scalar_alu_op(input) == nir_op_iadd) {
      nir_scalar a = nir_scalar_chase_alu_src(input, 0);
      nir_scalar b = nir_scalar_chase_alu_src(input, 1);
      if (nir_scalar_is_const(b)) {
         p.base = a;
         p.offset = nir_scalar_as_uint(b);
      } else if (nir_scalar_is_const(a)) {
         p.base = b;
         p.offset = nir_scalar_as_uint(a);
      }
   }
   return p;
}

bool
ir3_nir_opt_mul_offset(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         struct util_dynarray anchors;
         util_dynarray_init(&anchors, NULL);
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_imul || alu->def.bit_size != 32 ||
                alu->def.num_components != 1)
               continue;

            struct mul_anchor p[2] = {product(alu, 0), product(alu, 1)};
            struct mul_anchor *best = NULL;
            unsigned best_side = 0, best_score = ~0u;
            uint32_t best_delta = 0;
            /* Bound compile work even for generated blocks with many products:
             * two orientations for each of the most recent 128 products. */
            unsigned count = util_dynarray_num_elements(&anchors, struct mul_anchor);
            unsigned first = count > 256 ? count - 256 : 0;
            for (unsigned side = 0; side < 2; side++) {
               for (unsigned i = count; i > first; i--) {
                  struct mul_anchor *a =
                     util_dynarray_element(&anchors, struct mul_anchor, i - 1);
                  if (!nir_scalar_equal(a->base, p[side].base) ||
                      !nir_scalar_equal(a->stride, p[side].stride))
                     continue;
                  uint32_t delta = p[side].offset - a->offset;
                  uint32_t mag = delta & 0x80000000u ? 0u - delta : delta;
                  if (mag && (mag & (mag - 1)))
                     continue;
                  unsigned cost = mag == 0 ? 0 : mag == 1 ? 1 : 2;
                  unsigned score = cost + 2 * a->depth;
                  if (score < best_score) {
                     best = a;
                     best_side = side;
                     best_delta = delta;
                     best_score = score;
                  }
               }
            }

            nir_def *value = &alu->def;
            if (best) {
               b.cursor = nir_before_instr(instr);
               value = best->value;
               if (best_delta) {
                  nir_scalar stride = p[best_side].stride;
                  nir_def *step = nir_channel(&b, stride.def, stride.comp);
                  uint32_t mag = best_delta & 0x80000000u ? 0u - best_delta : best_delta;
                  if (mag != 1)
                     step = nir_ishl_imm(&b, step, u_bit_scan(&mag));
                  value = best_delta & 0x80000000u ?
                             nir_isub(&b, value, step) : nir_iadd(&b, value, step);
               }
               nir_def_rewrite_uses(&alu->def, value);
               nir_instr_remove(instr);
               impl_progress = true;
            }
            /* The old inputs still describe this exact product after reuse. */
            p[0].value = p[1].value = value;
            p[0].depth = p[1].depth = best ? best->depth + 1 : 0;
            util_dynarray_append(&anchors, p[0]);
            util_dynarray_append(&anchors, p[1]);
         }
         util_dynarray_fini(&anchors);
      }
      nir_progress(impl_progress, impl, nir_metadata_control_flow);
      progress |= impl_progress;
   }
   return progress;
}
