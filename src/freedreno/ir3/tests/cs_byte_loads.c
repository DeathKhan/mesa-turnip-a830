/* SPDX-License-Identifier: MIT */
#include <stdio.h>
#include "../ir3_nir_ssbo_byte_offset.h"

#define CHECK(cond) do { if (!(cond)) { \
   fprintf(stderr, "line %d: %s\n", __LINE__, #cond); return 1; \
} } while (0)

static nir_intrinsic_instr *
load(nir_builder *b, uint32_t addr, unsigned shift, unsigned count,
     enum gl_access_qualifier access)
{
   nir_def *off = nir_ushr_imm(b, nir_imm_int(b, addr), shift);
   nir_def *value = nir_load_ssbo(b, count, 32, nir_imm_int(b, 0), off,
                                  .align_mul = 4, .offset_shift = 2,
                                  .access = access);
   return nir_instr_as_intrinsic(nir_def_instr(value));
}

int
main(void)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &opts,
                                                   "cs_byte_loads");
   nir_intrinsic_instr *wrong = load(&b, 7, 1, 1, 0);
   nir_intrinsic_instr *wide = load(&b, 8, 2, 2, 0);
   nir_intrinsic_instr *vol = load(&b, 12, 2, 1, ACCESS_VOLATILE);
   nir_intrinsic_instr *words[16];
   for (unsigned i = 0; i < 16; i++) {
      CHECK(!ir3_cs_load_cluster(b.shader));
      words[i] = load(&b, 0xfffffff8u + i, 2, 1, ACCESS_NON_WRITEABLE);
   }
   CHECK(ir3_cs_load_cluster(b.shader));
   CHECK(ir3_nir_ssbo_byte_offset(b.shader));
   CHECK(!ir3_nir_ssbo_byte_offset(b.shader));
   CHECK(nir_intrinsic_offset_shift(wrong) == 2);
   CHECK(nir_intrinsic_offset_shift(wide) == 2);
   CHECK(nir_intrinsic_offset_shift(vol) == 2);
   nir_opt_constant_folding(b.shader);
   for (unsigned i = 0; i < 16; i++) {
      CHECK(nir_intrinsic_offset_shift(words[i]) == 0);
      CHECK(nir_intrinsic_access(words[i]) == ACCESS_NON_WRITEABLE);
      CHECK(nir_src_is_const(words[i]->src[1]));
      CHECK(nir_src_as_uint(words[i]->src[1]) == ((0xfffffff8u + i) & ~3u));
   }
   ralloc_free(b.shader);
   return 0;
}
