/* SPDX-License-Identifier: MIT */
#include <stdio.h>
#include "ir3_nir.h"
#include "ir3_compiler.h"

#define CHECK(cond) do { if (!(cond)) { \
   fprintf(stderr, "line %d: %s\n", __LINE__, #cond); return 1; \
} } while (0)

static int
check_load(mesa_shader_stage stage, bool isam_v, uint32_t mask, bool reverse,
           unsigned width, bool bypass)
{
   const nir_shader_compiler_options opts = {0};
   nir_builder b = nir_builder_init_simple_shader(stage, &opts, "word_index");
   const struct fd_dev_info info = { .props.has_isam_v = isam_v };
   struct ir3_compiler compiler = { .gen = 8, .info = &info };
   nir_def *addr = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                          .range = 4);
   nir_def *bits = nir_imm_int(&b, mask);
   nir_def *bytes = reverse ? nir_iand(&b, bits, addr) : nir_iand(&b, addr, bits);
   nir_load_ssbo(&b, 1, width, nir_imm_int(&b, 0), bytes,
                 .align_mul = 4, .access = ACCESS_CAN_REORDER);
   CHECK(ir3_nir_lower_io_offsets(b.shader, &compiler));
   unsigned seen = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic != nir_intrinsic_load_ssbo_ir3)
            continue;
         CHECK(load->src[1].ssa == bytes);
         CHECK(nir_intrinsic_access(load) == ACCESS_CAN_REORDER);
         CHECK(nir_intrinsic_offset_shift(load) == (width == 32 ? 2 : 1));
         nir_instr *index = nir_def_instr(load->src[2].ssa);
         CHECK(index->type == nir_instr_type_alu);
         nir_alu_instr *shr = nir_instr_as_alu(index);
         CHECK(shr->op == nir_op_ushr);
         CHECK(shr->src[0].src.ssa == (bypass ? addr : bytes));
         seen++;
      }
   }
   CHECK(seen == 1);
   ralloc_free(b.shader);
   return 0;
}

int
main(int argc, char **argv)
{
   CHECK(argc == 2);
   bool on = atoi(argv[1]) != 0;
   CHECK(ir3_x_word_index_enabled() == on);
   CHECK(!check_load(MESA_SHADER_FRAGMENT, true, ~3u, false, 32, on));
   CHECK(!check_load(MESA_SHADER_FRAGMENT, true, ~3u, true, 32, on));
   CHECK(!check_load(MESA_SHADER_FRAGMENT, true, ~7u, false, 32, false));
   CHECK(!check_load(MESA_SHADER_FRAGMENT, true, ~3u, false, 16, false));
   CHECK(!check_load(MESA_SHADER_FRAGMENT, false, ~3u, false, 32, false));
   CHECK(!check_load(MESA_SHADER_COMPUTE, true, ~3u, false, 32, false));
   return 0;
}
