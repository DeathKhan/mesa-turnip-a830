/* SPDX-License-Identifier: MIT */
#include <stdio.h>
#include "ir3_nir.h"

#define CHECK(cond) do { if (!(cond)) { \
   fprintf(stderr, "line %d: %s\n", __LINE__, #cond); return 1; \
} } while (0)

enum pattern { SIMPLE, SEED_USED, RESULT_USED, SUBGROUP, EXTRA_STORE, IF_USED, BARRIER, ALL };

static int
check_update(enum pattern pattern)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, &opts,
                                                   "atomic update");
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *seed = nir_ssbo_atomic(&b, 32, zero, zero, zero,
                                   .atomic_op = nir_atomic_op_ior);
   nir_loop *loop = nir_push_loop(&b);
   nir_phi_instr *phi = nir_phi_instr_create(b.shader);
   nir_def_init(&phi->instr, &phi->def, 1, 32);
   nir_phi_instr_add_src(phi, nir_def_block(seed), seed);
   nir_def *value = nir_iadd_imm(&b, &phi->def, 1);
   if (pattern == SUBGROUP)
      value = nir_read_first_invocation(&b, value);
   if (pattern == BARRIER)
      nir_barrier(&b, .memory_scope = SCOPE_DEVICE,
                  .memory_semantics = NIR_MEMORY_ACQUIRE | NIR_MEMORY_RELEASE,
                  .memory_modes = nir_var_mem_ssbo);
   if (pattern == EXTRA_STORE)
      nir_store_ssbo(&b, value, zero, nir_imm_int(&b, 8), .align_mul = 4);
   nir_def *result = nir_ssbo_atomic_swap(&b, 32, zero, zero, &phi->def, value,
                                          .atomic_op = nir_atomic_op_cmpxchg);
   nir_def *done = nir_ieq(&b, result, &phi->def);
   nir_break_if(&b, done);
   nir_phi_instr_add_src(phi, nir_loop_last_block(loop), result);
   b.cursor = nir_before_block(nir_loop_first_block(loop));
   nir_builder_instr_insert(&b, &phi->instr);
   nir_pop_loop(&b, loop);
   if (pattern == IF_USED) {
      nir_push_if(&b, done);
      nir_store_ssbo(&b, zero, zero, zero, .align_mul = 4);
      nir_pop_if(&b, NULL);
   }
   if (pattern == SEED_USED || pattern == RESULT_USED)
      nir_store_ssbo(&b, pattern == SEED_USED ? seed : result, zero,
                     nir_imm_int(&b, 4), .align_mul = 4);

   nir_validate_shader(b.shader, "before lowering");
   CHECK(ir3_nir_lower_gs(b.shader));
   nir_validate_shader(b.shader, "after lowering");
   nir_validate_ssa_dominance(b.shader, "after lowering");
   nir_cf_node *parent = loop->cf_node.parent;
   if (pattern == SIMPLE) {
      CHECK(parent->type == nir_cf_node_if);
      CHECK(nir_def_block(seed) == nir_loop_predecessor_block(loop));
      CHECK(nir_def_block(result) == nir_loop_first_block(loop));
   } else {
      CHECK(parent->type == nir_cf_node_function);
      CHECK((nir_def_block(result) == nir_loop_first_block(loop)) == (pattern == ALL));
      CHECK((nir_def_block(seed) == nir_loop_predecessor_block(loop)) == (pattern == ALL));
   }
   ralloc_free(b.shader);
   return 0;
}

int
main(int argc, char **argv)
{
   CHECK(argc == 2);
   glsl_type_singleton_init_or_ref();
   if (atoi(argv[1])) {
      CHECK(!check_update(ALL));
   } else {
      for (unsigned i = SIMPLE; i < ALL; i++)
         CHECK(!check_update(i));
   }
   glsl_type_singleton_decref();
   return 0;
}
