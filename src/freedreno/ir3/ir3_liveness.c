/*
 * Copyright © 2021 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "ir3_ra.h"
#include "ir3_shader.h"
#include "util/ralloc.h"
#include "util/hash_table.h"

/* A note on how phi node uses are handled:
 *
 * - Phi node sources are considered to happen after the end of the
 *   predecessor block, so the live_out for that block contains phi sources.
 * - On the other hand, phi destinations are considered to happen at the start
 *   of the block, so that live_in does *not* contain phi destinations. This
 *   is mainly because phi destinations and live-through values have to be
 *   treated very differently by RA at the beginning of a block.
 */

static bool
compute_block_liveness(struct ir3_liveness *live, struct ir3_block *block,
                       BITSET_WORD *tmp_live, unsigned bitset_words,
                       reg_filter_cb filter_src, reg_filter_cb filter_dst)
{
   __bitset_copy(tmp_live, live->live_out[block->index], bitset_words);

   /* Process instructions */
   foreach_instr_rev (instr, &block->instr_list) {
      foreach_dst_if (dst, instr, filter_dst) {
         if (BITSET_TEST(tmp_live, dst->name))
            dst->flags &= ~IR3_REG_UNUSED;
         else
            dst->flags |= IR3_REG_UNUSED;
         BITSET_CLEAR(tmp_live, dst->name);
      }

      /* Phi node uses occur after the predecessor block */
      if (instr->opc != OPC_META_PHI) {
         foreach_src_if (src, instr, filter_src) {
            if (BITSET_TEST(tmp_live, src->def->name))
               src->flags &= ~IR3_REG_KILL;
            else
               src->flags |= IR3_REG_KILL;
         }

         foreach_src_if (src, instr, filter_src) {
            if (BITSET_TEST(tmp_live, src->def->name))
               src->flags &= ~IR3_REG_FIRST_KILL;
            else
               src->flags |= IR3_REG_FIRST_KILL;
            assert(src->def->name != 0);
            BITSET_SET(tmp_live, src->def->name);
         }
      }
   }

   __bitset_copy(live->live_in[block->index], tmp_live, bitset_words);

   bool progress = false;
   for (unsigned i = 0; i < block->predecessors_count; i++) {
      const struct ir3_block *pred = block->predecessors[i];
      for (unsigned j = 0; j < bitset_words; j++) {
         if (tmp_live[j] & ~live->live_out[pred->index][j])
            progress = true;
         live->live_out[pred->index][j] |= tmp_live[j];
      }

      /* Process phi sources. */
      foreach_instr (phi, &block->instr_list) {
         if (phi->opc != OPC_META_PHI)
            break;
         if (!phi->srcs[i]->def)
            continue;
         if (!filter_dst(phi->srcs[i]))
            continue;
         unsigned name = phi->srcs[i]->def->name;
         if (!BITSET_TEST(live->live_out[pred->index], name)) {
            progress = true;
            BITSET_SET(live->live_out[pred->index], name);
         }
      }
   }

   for (unsigned i = 0; i < block->physical_predecessors_count; i++) {
      const struct ir3_block *pred = block->physical_predecessors[i];
      unsigned name;
      BITSET_FOREACH_SET (name, tmp_live, live->definitions_count) {
         struct ir3_register *reg = live->definitions[name];
         if (!(reg->flags & IR3_REG_SHARED))
            continue;
         if (!BITSET_TEST(live->live_out[pred->index], name)) {
            progress = true;
            BITSET_SET(live->live_out[pred->index], name);
         }
      }
   }

   return progress;
}

struct ir3_liveness *
ir3_calc_liveness_for(void *mem_ctx, struct ir3 *ir, reg_filter_cb filter_src,
                      reg_filter_cb filter_dst)
{
   struct ir3_liveness *live = rzalloc(mem_ctx, struct ir3_liveness);

   /* Reserve name 0 to mean "doesn't have a name yet" to make the debug
    * output nicer.
    */
   array_insert(live, live->definitions, NULL);

   /* Build definition <-> name mapping */
   unsigned block_count = 0;
   foreach_block (block, &ir->block_list) {
      block->index = block_count++;
      foreach_instr (instr, &block->instr_list) {
         foreach_dst_if (dst, instr, filter_dst) {
            dst->name = live->definitions_count;
            array_insert(live, live->definitions, dst);
         }
      }
   }

   live->block_count = block_count;

   unsigned bitset_words = BITSET_WORDS(live->definitions_count);
   BITSET_WORD *tmp_live = ralloc_array(live, BITSET_WORD, bitset_words);
   live->live_in = ralloc_array(live, BITSET_WORD *, block_count);
   live->live_out = ralloc_array(live, BITSET_WORD *, block_count);
   unsigned i = 0;
   foreach_block (block, &ir->block_list) {
      block->index = i++;
      live->live_in[block->index] =
         rzalloc_array(live, BITSET_WORD, bitset_words);
      live->live_out[block->index] =
         rzalloc_array(live, BITSET_WORD, bitset_words);
   }

   bool progress = true;
   while (progress) {
      progress = false;
      foreach_block_rev (block, &ir->block_list) {
         progress |= compute_block_liveness(live, block, tmp_live, bitset_words,
                                            filter_src, filter_dst);
      }
   }

   live->last_use = rzalloc_array(live, struct ir3_last_use_table *, block_count);
   live->last_use_state = rzalloc_array(live, uint8_t, block_count);

   return live;
}

/* Return true if "def" is live after "instr". It's assumed that "def"
 * dominates "instr".
 */
bool
ir3_def_live_after(struct ir3_liveness *live, struct ir3_register *def,
                   struct ir3_instruction *instr)
{
   /* If it's live out then it's definitely live at the instruction. */
   if (BITSET_TEST(live->live_out[instr->block->index], def->name))
      return true;

   /* If it's not live in and not defined in the same block then the live
    * range can't extend to the instruction.
    */
   if (def->instr->block != instr->block &&
       !BITSET_TEST(live->live_in[instr->block->index], def->name))
      return false;

   /* Ok, now comes the tricky case, where "def" is killed somewhere in
    * "instr"'s block and we have to check if it's before or after.
    *
    * Walking the rest of the block for every query made ir3_merge_regs
    * quadratic in the block's length: one compute shader of Tomodachi Life
    * (45k words of SPIR-V, one long block) spent 20 s here on a desktop CPU,
    * long enough on an Adreno 830 phone for the host to retire the pipeline
    * cache it was compiling into. The last use of each name in the block,
    * found once, answers the same question: a name shared by two
    * definitions can only make the answer "live" more often, which merges
    * less and is still correct.
    */
   unsigned b = instr->block->index;
   /* IR3_X_LASTUSE=0: the walk below for every query, as before the table (a check of the table against it) */
   static int x_lastuse = -1;
   if (x_lastuse < 0) { const char *e = getenv("IR3_X_LASTUSE"); x_lastuse = !(e && *e == '0'); }
   if (x_lastuse && def->name && live->last_use_state && b < live->block_count) {
      if (live->last_use_state[b] == 0) {
         /* a flat open-addressing table (name -> last ip + 1), sized to at
          * least twice the block's source count; 0 marks an empty slot (names
          * start at 1). Same contents as the u64 hash table it replaces, which
          * cost a quarter of the merge on huge shaders.
          */
         bool increasing = true;
         uint32_t prev = 0, nsrc = 0;
         bool first = true;
         foreach_instr (test_instr, &instr->block->instr_list) {
            if (!first && test_instr->ip <= prev)
               increasing = false;
            first = false;
            prev = test_instr->ip;
            nsrc += test_instr->srcs_count;
         }
         uint32_t cap = 16;
         while (cap < 2 * nsrc + 2)
            cap *= 2;
         struct ir3_last_use_table *t = (struct ir3_last_use_table *)
            ralloc_size(live, sizeof(*t) + cap * 2 * sizeof(uint32_t));
         t->mask = cap - 1;
         memset(t->slots, 0, cap * 2 * sizeof(uint32_t));
         foreach_instr (test_instr, &instr->block->instr_list) {
            for (unsigned i = 0; i < test_instr->srcs_count; i++) {
               struct ir3_register *d = test_instr->srcs[i]->def;
               /* a source whose def is not one of this liveness's definitions (a register file it does not
                * cover) keeps a name from an earlier numbering, which may be another definition's name here:
                * counted, it made that definition look live after its real last use (extra moves; found
                * while preparing the change for upstream, where it changed 3,683 of Tomodachi Life's shaders)
                */
               if (!d || !d->name || d->name >= live->definitions_count ||
                   live->definitions[d->name] != d)
                  continue;
               uint32_t h = (d->name * 0x9e3779b1u) & t->mask;
               while (t->slots[2 * h] && t->slots[2 * h] != d->name)
                  h = (h + 1) & t->mask;
               t->slots[2 * h] = d->name;
               if (test_instr->ip + 1 > t->slots[2 * h + 1])
                  t->slots[2 * h + 1] = test_instr->ip + 1;
            }
         }
         live->last_use[b] = t;
         live->last_use_state[b] = increasing ? 1 : 2;
      }
      if (live->last_use_state[b] == 1) {
         const struct ir3_last_use_table *t = live->last_use[b];
         uint32_t h = (def->name * 0x9e3779b1u) & t->mask, last = 0;
         while (t->slots[2 * h]) {
            if (t->slots[2 * h] == def->name) {
               last = t->slots[2 * h + 1];
               break;
            }
            h = (h + 1) & t->mask;
         }
         return last > instr->ip + 1;
      }
   }

   foreach_instr_rev (test_instr, &instr->block->instr_list) {
      if (test_instr == instr)
         break;

      for (unsigned i = 0; i < test_instr->srcs_count; i++) {
         if (test_instr->srcs[i]->def == def)
            return true;
      }
   }

   return false;
}
