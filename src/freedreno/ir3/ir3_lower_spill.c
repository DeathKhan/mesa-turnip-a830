/*
 * Copyright © 2021 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "ir3_ra.h"

/* The spilling pass leaves out a few details required to successfully operate
 * ldp/stp:
 *
 * 1. ldp/stp can only load/store 4 components at a time, but spilling ignores
 *    that and just spills/restores entire values, including arrays and values
 *    created for texture setup which can be more than 4 components.
 * 2. The immediate offset only has 13 bits and is signed, so if we spill a lot
 *    or have very large arrays before spilling then we could run out.
 * 3. The spiller doesn't add barrier dependencies needed for post-RA
 *    scheduling.
 *
 * The first one, in particular, is much easier to handle after RA because
 * arrays and normal values can be treated the same way. Therefore this pass
 * runs after RA, and handles all three issues. This keeps the complexity out of
 * the spiller.
 */

static unsigned
component_bytes(struct ir3_register *src)
{
   return (src->flags & IR3_REG_HALF) ? 2 : 4;
}

/* Note: this won't work if the base register is anything other than 0!
 * Dynamic bases, which we'll need for "real" function call support, will
 * probably be a lot harder to handle and may require reserving another
 * register.
 */
static void
set_base_reg(struct ir3_instruction *mem, unsigned val)
{
   struct ir3_instruction *mov =
      ir3_instr_create_at(ir3_before_instr(mem), OPC_MOV, 1, 1);
   ir3_dst_create(mov, mem->srcs[0]->num, mem->srcs[0]->flags);
   ir3_src_create(mov, INVALID_REG, IR3_REG_IMMED)->uim_val = val;
   mov->cat1.dst_type = mov->cat1.src_type = TYPE_U32;
}

static void
reset_base_reg(struct ir3_instruction *mem)
{
   /* If the base register is killed, then we don't need to clobber it and it
    * may be reused as a destination so we can't always clobber it after the
    * instruction anyway.
    */
   struct ir3_register *base = mem->srcs[0];
   if (base->flags & IR3_REG_KILL)
      return;

   struct ir3_instruction *mov =
      ir3_instr_create_at(ir3_after_instr(mem), OPC_MOV, 1, 1);
   ir3_dst_create(mov, base->num, base->flags);
   ir3_src_create(mov, INVALID_REG, IR3_REG_IMMED)->uim_val = 0;
   mov->cat1.dst_type = mov->cat1.src_type = TYPE_U32;
}

/* There are 13 bits, but 1 << 12 will be sign-extended into a negative offset
 * so it can't be used directly. Therefore only offsets under 1 << 12 can be
 * used without any adjustments.
 */
#define MAX_CAT6_SIZE (1u << 12)

static void
handle_oob_offset_spill(struct ir3_instruction *spill)
{
   unsigned components = spill->srcs[2]->uim_val;

   if (spill->cat6.dst_offset + components * component_bytes(spill->srcs[1]) < MAX_CAT6_SIZE)
      return;

   set_base_reg(spill, spill->cat6.dst_offset);
   reset_base_reg(spill);
   spill->cat6.dst_offset = 0;
}

static void
handle_oob_offset_reload(struct ir3_instruction *reload)
{
   unsigned components = reload->srcs[2]->uim_val;
   unsigned offset = reload->srcs[1]->uim_val;
   if (offset + components * component_bytes(reload->dsts[0]) < MAX_CAT6_SIZE)
      return;

   set_base_reg(reload, offset);
   reset_base_reg(reload);
   reload->srcs[1]->uim_val = 0;
}

static void
split_spill(struct ir3_instruction *spill)
{
   unsigned orig_components = spill->srcs[2]->uim_val;

   /* We don't handle splitting dependencies. */
   assert(spill->deps_count == 0);

   if (orig_components <= 4) {
      if (spill->srcs[1]->flags & IR3_REG_ARRAY) {
         spill->srcs[1]->wrmask = MASK(orig_components);
         spill->srcs[1]->num = spill->srcs[1]->array.base;
         spill->srcs[1]->flags &= ~IR3_REG_ARRAY;
      }
      return;
   }

   for (unsigned comp = 0; comp < orig_components; comp += 4) {
      unsigned components = MIN2(orig_components - comp, 4);
      struct ir3_instruction *clone = ir3_instr_clone(spill);
      ir3_instr_move_before(clone, spill);

      clone->srcs[1]->wrmask = MASK(components);
      if (clone->srcs[1]->flags & IR3_REG_ARRAY) {
         clone->srcs[1]->num = clone->srcs[1]->array.base + comp;
         clone->srcs[1]->flags &= ~IR3_REG_ARRAY;
      } else {
         clone->srcs[1]->num += comp;
      }

      clone->srcs[2]->uim_val = components;
      clone->cat6.dst_offset += comp * component_bytes(spill->srcs[1]);
   }

   list_delinit(&spill->node);
}

static void
split_reload(struct ir3_instruction *reload)
{
   unsigned orig_components = reload->srcs[2]->uim_val;

   assert(reload->deps_count == 0);

   if (orig_components <= 4) {
      if (reload->dsts[0]->flags & IR3_REG_ARRAY) {
         reload->dsts[0]->wrmask = MASK(orig_components);
         reload->dsts[0]->num = reload->dsts[0]->array.base;
         reload->dsts[0]->flags &= ~IR3_REG_ARRAY;
      }
      return;
   }

   for (unsigned comp = 0; comp < orig_components; comp += 4) {
      unsigned components = MIN2(orig_components - comp, 4);
      struct ir3_instruction *clone = ir3_instr_clone(reload);
      ir3_instr_move_before(clone, reload);

      clone->dsts[0]->wrmask = MASK(components);
      if (clone->dsts[0]->flags & IR3_REG_ARRAY) {
         clone->dsts[0]->num = clone->dsts[0]->array.base + comp;
         clone->dsts[0]->flags &= ~IR3_REG_ARRAY;
      } else {
         clone->dsts[0]->num += comp;
      }

      clone->srcs[2]->uim_val = components;
      clone->srcs[1]->uim_val += comp * component_bytes(reload->dsts[0]);
   }

   list_delinit(&reload->node);
}

/* nx2android IR3_X_HALFSPILL: pack the spill slots by live range (before RA). Returns the packed size in bytes past off0; rewrites the offsets */
struct x_slot { unsigned lo, hi, first, last, at; };
static int x_slot_cmp_lo(const void *a, const void *b) { const struct x_slot *x = a, *y = b; return x->lo < y->lo ? -1 : x->lo > y->lo; }
static int x_slot_cmp_first(const void *a, const void *b) { const struct x_slot *x = *(struct x_slot *const *)a, *y = *(struct x_slot *const *)b; return x->first < y->first ? -1 : x->first > y->first; }

unsigned
ir3_x_hs_pack_slots(struct ir3 *ir, unsigned off0)
{
   unsigned nm = 0, nb = 0, pos = 0;
   foreach_block (block, &ir->block_list) {
      nb++;
      foreach_instr (instr, &block->instr_list)
         if (instr->opc == OPC_SPILL_MACRO || instr->opc == OPC_RELOAD_MACRO) nm++;
   }
   if (!nm) return 0;
   struct x_slot *m = calloc(nm, sizeof(*m)); unsigned *bstart = calloc(nb, sizeof(unsigned)), *bend = calloc(nb, sizeof(unsigned)), *bsave = calloc(nb, sizeof(unsigned)); unsigned k = 0, bi = 0;
   foreach_block (block, &ir->block_list) {
      bsave[bi] = block->index; block->index = bi; bstart[bi] = pos;   /* restored below (liveness owns block->index) */
      foreach_instr (instr, &block->instr_list) {
         pos++;
         bool sp = instr->opc == OPC_SPILL_MACRO;
         if (!sp && instr->opc != OPC_RELOAD_MACRO) continue;
         struct ir3_register *r = sp ? instr->srcs[1] : instr->dsts[0];
         unsigned off = sp ? instr->cat6.dst_offset : instr->srcs[1]->uim_val, n = instr->srcs[2]->uim_val;
         if (r->flags & IR3_REG_ARRAY) n = MAX2(n, r->size);
         m[k++] = (struct x_slot){ off, off + n * ((r->flags & IR3_REG_HALF) ? 2 : 4), pos, pos, 0 };
      }
      bend[bi++] = pos;
   }
   /* groups: overlapping byte ranges merged */
   qsort(m, nm, sizeof(*m), x_slot_cmp_lo);
   struct x_slot *g = calloc(nm, sizeof(*g)); unsigned ng = 0;
   for (unsigned i = 0; i < nm; i++) {
      if (ng && m[i].lo < g[ng - 1].hi) {
         struct x_slot *c = &g[ng - 1]; c->hi = MAX2(c->hi, m[i].hi); c->first = MIN2(c->first, m[i].first); c->last = MAX2(c->last, m[i].last);
      } else g[ng++] = m[i];
   }
   /* loops: a back edge (a successor not after its block) makes [its start, the block's end] one loop; a group touching it lives through all of it */
   bool more = true;
   while (more) {
      more = false;
      foreach_block (block, &ir->block_list) {
         for (unsigned s = 0; s < 2; s++) {
            struct ir3_block *t = block->successors[s];
            if (!t || t->index > block->index) continue;
            unsigned a = bstart[t->index], b = bend[block->index];
            for (unsigned i = 0; i < ng; i++)
               if (g[i].first <= b && g[i].last >= a && (g[i].first > a || g[i].last < b)) {
                  g[i].first = MIN2(g[i].first, a); g[i].last = MAX2(g[i].last, b); more = true;
               }
         }
      }
   }
   /* first fit in order of start */
   struct x_slot **o = calloc(ng, sizeof(*o));
   for (unsigned i = 0; i < ng; i++) o[i] = &g[i];
   qsort(o, ng, sizeof(*o), x_slot_cmp_first);
   unsigned total = 0;
   for (unsigned i = 0; i < ng; i++) {
      unsigned size = o[i]->hi - o[i]->lo, al = (o[i]->lo % 4 == 0 && size >= 4) ? 4 : 2, at = 0;
      for (bool clash = true; clash;) {
         clash = false;
         for (unsigned j = 0; j < i; j++) {
            struct x_slot *p = o[j];
            if (p->last < o[i]->first || p->first > o[i]->last) continue;   /* not live together */
            if (p->at < at + size && at < p->at + (p->hi - p->lo)) { at = ALIGN_POT(p->at + (p->hi - p->lo), al); clash = true; }
         }
      }
      o[i]->at = at; total = MAX2(total, at + size);
   }
   /* rewrite: each macro by the group holding its old offset */
   foreach_block (block, &ir->block_list)
      foreach_instr (instr, &block->instr_list) {
         bool sp = instr->opc == OPC_SPILL_MACRO;
         if (!sp && instr->opc != OPC_RELOAD_MACRO) continue;
         unsigned off = sp ? instr->cat6.dst_offset : instr->srcs[1]->uim_val, lo = 0, hi = ng;
         while (hi - lo > 1) { unsigned mid = (lo + hi) / 2; if (g[mid].lo <= off) lo = mid; else hi = mid; }
         assert(g[lo].lo <= off && off < g[lo].hi);
         unsigned no = off0 + g[lo].at + (off - g[lo].lo);
         if (sp) instr->cat6.dst_offset = no; else instr->srcs[1]->uim_val = no;
      }
   bi = 0;
   foreach_block (block, &ir->block_list) block->index = bsave[bi++];
   free(m); free(g); free(o); free(bstart); free(bend); free(bsave);
   return total;
}

/* nx2android IR3_X_HALFSPILL: spill / reload macros whose slot lies inside the half bank region become register moves (first in the pass: before
 * the out-of-range offsets move into the base register and before the memory ordering dependencies are added) */
static struct ir3_instruction *
x_hs_mov(struct ir3_cursor at, unsigned dnum, int dflags, unsigned snum, int sflags, type_t st, type_t dt)
{
   struct ir3_instruction *mov = ir3_instr_create_at(at, OPC_MOV, 1, 1);
   ir3_dst_create(mov, dnum, dflags);
   ir3_src_create(mov, snum, sflags);
   mov->cat1.src_type = st; mov->cat1.dst_type = dt;
   return mov;
}

static struct ir3_instruction *
x_hs_alu(struct ir3_cursor at, opc_t opc, unsigned dnum, int dflags, unsigned snum, int sflags, unsigned s2num, bool s2imm)
{
   struct ir3_instruction *i = ir3_instr_create_at(at, opc, 1, 2);
   ir3_dst_create(i, dnum, dflags);
   ir3_src_create(i, snum, sflags);
   if (s2imm) ir3_src_create(i, INVALID_REG, IR3_REG_IMMED)->uim_val = s2num;
   else ir3_src_create(i, s2num, 0);
   return i;
}

static void
x_hs_convert(struct ir3 *ir, struct ir3_block *block)
{
   foreach_instr_safe (instr, &block->instr_list) {
      bool spill = instr->opc == OPC_SPILL_MACRO, reload = instr->opc == OPC_RELOAD_MACRO;
      if (!spill && !reload) continue;
      struct ir3_register *r = spill ? instr->srcs[1] : instr->dsts[0];
      if (r->flags & (IR3_REG_SHARED | IR3_REG_RELATIV | IR3_REG_IMMED | IR3_REG_CONST)) continue;
      unsigned num = (r->flags & IR3_REG_ARRAY) ? r->array.base : r->num;
      unsigned n = instr->srcs[2]->uim_val, off = spill ? instr->cat6.dst_offset : instr->srcs[1]->uim_val;
      bool half = r->flags & IR3_REG_HALF; unsigned bpc = half ? 2 : 4;
      if (off % 2 || off < ir->x_hs_off0) continue;
      off -= ir->x_hs_off0;
      if (ir->x_hs_base + (off + n * bpc) / 2 > ir->x_hs_cap) continue;
      struct ir3_cursor at = ir3_before_instr(instr);
      for (unsigned c = 0; c < n; c++) {
         unsigned h = ir->x_hs_base + (off + c * bpc) / 2, g = num + c, t = ir->x_hs_tmp;
         if (half) {
            if (spill) x_hs_mov(at, h, IR3_REG_HALF, g, IR3_REG_HALF, TYPE_U16, TYPE_U16);
            else x_hs_mov(at, g, IR3_REG_HALF, h, IR3_REG_HALF, TYPE_U16, TYPE_U16);
         } else if (spill) {
            x_hs_mov(at, h, IR3_REG_HALF, g, 0, TYPE_U32, TYPE_U16);              /* cov.u32u16 hlo, r */
            x_hs_alu(at, OPC_SHR_B, h + 1, IR3_REG_HALF, g, 0, 16, true);        /* shr.b hhi, r, 16 */
         } else {
            x_hs_mov(at, t, 0, h + 1, IR3_REG_HALF, TYPE_U16, TYPE_U32);          /* cov.u16u32 t, hhi */
            x_hs_alu(at, OPC_SHL_B, t, 0, t, 0, 16, true);                       /* shl.b t, t, 16 */
            x_hs_mov(at, g, 0, h, IR3_REG_HALF, TYPE_U16, TYPE_U32);              /* cov.u16u32 r, hlo */
            x_hs_alu(at, OPC_OR_B, g, 0, g, 0, t, false);                        /* or.b r, r, t */
         }
      }
      list_delinit(&instr->node);
   }
}

static void
add_spill_reload_deps(struct ir3_block *block)
{
   struct ir3_instruction *last_spill = NULL;

   foreach_instr (instr, &block->instr_list) {
      if ((instr->opc == OPC_SPILL_MACRO || instr->opc == OPC_RELOAD_MACRO) &&
          last_spill) {
         ir3_instr_add_dep(instr, last_spill);
      }

      if (instr->opc == OPC_SPILL_MACRO)
         last_spill = instr;
   }


   last_spill = NULL;

   foreach_instr_rev (instr, &block->instr_list) {
      if ((instr->opc == OPC_SPILL_MACRO || instr->opc == OPC_RELOAD_MACRO) &&
          last_spill) {
         ir3_instr_add_dep(last_spill, instr);
      }

      if (instr->opc == OPC_SPILL_MACRO)
         last_spill = instr;
   }
}

bool
ir3_lower_spill(struct ir3 *ir)
{
   foreach_block (block, &ir->block_list) {
      if (ir->x_hs) x_hs_convert(ir, block);

      foreach_instr_safe (instr, &block->instr_list) {
         if (instr->opc == OPC_SPILL_MACRO) {
            handle_oob_offset_spill(instr);
            split_spill(instr);
         } else if (instr->opc == OPC_RELOAD_MACRO) {
            handle_oob_offset_reload(instr);
            split_reload(instr);
         }
      }

      add_spill_reload_deps(block);

      foreach_instr (instr, &block->instr_list) {
         if (instr->opc == OPC_SPILL_MACRO || instr->opc == OPC_RELOAD_MACRO)
            ir->x_hs_left++;
         if (instr->opc == OPC_SPILL_MACRO)
            instr->opc = OPC_STP;
         else if (instr->opc == OPC_RELOAD_MACRO)
            instr->opc = OPC_LDP;
      }
   }

   return true;
}
