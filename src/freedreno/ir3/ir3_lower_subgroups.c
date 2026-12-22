/*
 * Copyright © 2021 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "ir3.h"
#include "ir3_nir.h"
#include "util/ralloc.h"

/* Lower several macro-instructions needed for shader subgroup support that
 * must be turned into if statements. We do this after RA and post-RA
 * scheduling to give the scheduler a chance to rearrange them, because RA
 * may need to insert OPC_META_READ_FIRST to handle splitting live ranges, and
 * also because some (e.g. BALLOT and READ_FIRST) must produce a shared
 * register that cannot be spilled to a normal register until after the if,
 * which makes implementing spilling more complicated if they are already
 * lowered.
 */

static void
replace_pred(struct ir3_block *block, struct ir3_block *old_pred,
             struct ir3_block *new_pred)
{
   for (unsigned i = 0; i < block->predecessors_count; i++) {
      if (block->predecessors[i] == old_pred) {
         block->predecessors[i] = new_pred;
         return;
      }
   }
}

static void
replace_physical_pred(struct ir3_block *block, struct ir3_block *old_pred,
                      struct ir3_block *new_pred)
{
   for (unsigned i = 0; i < block->physical_predecessors_count; i++) {
      if (block->physical_predecessors[i] == old_pred) {
         block->physical_predecessors[i] = new_pred;
         return;
      }
   }
}

static void
mov_immed(struct ir3_register *dst, struct ir3_block *block, unsigned immed)
{
   struct ir3_instruction *mov =
      ir3_instr_create_at(ir3_before_terminator(block), OPC_MOV, 1, 1);
   struct ir3_register *mov_dst = ir3_dst_create(mov, dst->num, dst->flags);
   mov_dst->wrmask = dst->wrmask;
   struct ir3_register *src = ir3_src_create(
      mov, INVALID_REG, (dst->flags & IR3_REG_HALF) | IR3_REG_IMMED);
   src->uim_val = immed;
   mov->cat1.dst_type = (dst->flags & IR3_REG_HALF) ? TYPE_U16 : TYPE_U32;
   mov->cat1.src_type = mov->cat1.dst_type;
   mov->repeat = util_last_bit(mov_dst->wrmask) - 1;
}

static void
mov_reg(struct ir3_block *block, struct ir3_register *dst,
        struct ir3_register *src)
{
   struct ir3_instruction *mov =
      ir3_instr_create_at(ir3_before_terminator(block), OPC_MOV, 1, 1);

   struct ir3_register *mov_dst =
      ir3_dst_create(mov, dst->num, dst->flags & (IR3_REG_HALF | IR3_REG_SHARED));
   struct ir3_register *mov_src =
      ir3_src_create(mov, src->num, src->flags & (IR3_REG_HALF | IR3_REG_SHARED));
   mov_dst->wrmask = dst->wrmask;
   mov_src->wrmask = src->wrmask;
   mov->repeat = util_last_bit(mov_dst->wrmask) - 1;

   mov->cat1.dst_type = (dst->flags & IR3_REG_HALF) ? TYPE_U16 : TYPE_U32;
   mov->cat1.src_type = (src->flags & IR3_REG_HALF) ? TYPE_U16 : TYPE_U32;
}

static void
binop(struct ir3_block *block, opc_t opc, struct ir3_register *dst,
      struct ir3_register *src0, struct ir3_register *src1)
{
   struct ir3_instruction *instr =
      ir3_instr_create_at(ir3_before_terminator(block), opc, 1, 2);

   unsigned flags = dst->flags & IR3_REG_HALF;
   struct ir3_register *instr_dst = ir3_dst_create(instr, dst->num, flags);
   struct ir3_register *instr_src0 = ir3_src_create(instr, src0->num, flags);
   struct ir3_register *instr_src1 = ir3_src_create(instr, src1->num, flags);

   instr_dst->wrmask = dst->wrmask;
   instr_src0->wrmask = src0->wrmask;
   instr_src1->wrmask = src1->wrmask;
   instr->repeat = util_last_bit(instr_dst->wrmask) - 1;
}

static void
triop(struct ir3_block *block, opc_t opc, struct ir3_register *dst,
      struct ir3_register *src0, struct ir3_register *src1,
      struct ir3_register *src2)
{
   struct ir3_instruction *instr =
      ir3_instr_create_at(ir3_before_terminator(block), opc, 1, 3);

   unsigned flags = dst->flags & IR3_REG_HALF;
   struct ir3_register *instr_dst = ir3_dst_create(instr, dst->num, flags);
   struct ir3_register *instr_src0 = ir3_src_create(instr, src0->num, flags);
   struct ir3_register *instr_src1 = ir3_src_create(instr, src1->num, flags);
   struct ir3_register *instr_src2 = ir3_src_create(instr, src2->num, flags);

   instr_dst->wrmask = dst->wrmask;
   instr_src0->wrmask = src0->wrmask;
   instr_src1->wrmask = src1->wrmask;
   instr_src2->wrmask = src2->wrmask;
   instr->repeat = util_last_bit(instr_dst->wrmask) - 1;
}

static void
do_reduce(struct ir3_block *block, reduce_op_t opc,
          struct ir3_register *dst, struct ir3_register *src0,
          struct ir3_register *src1)
{
   switch (opc) {
#define CASE(name)                                                             \
   case REDUCE_OP_##name:                                                      \
      binop(block, OPC_##name, dst, src0, src1);                               \
      break;

   CASE(ADD_U)
   CASE(ADD_F)
   CASE(MUL_F)
   CASE(MIN_U)
   CASE(MIN_S)
   CASE(MIN_F)
   CASE(MAX_U)
   CASE(MAX_S)
   CASE(MAX_F)
   CASE(AND_B)
   CASE(OR_B)
   CASE(XOR_B)

#undef CASE

   case REDUCE_OP_MUL_U:
      if (dst->flags & IR3_REG_HALF) {
         binop(block, OPC_MUL_S24, dst, src0, src1);
      } else {
         /* 32-bit multiplication macro - see ir3_nir_imul */
         binop(block, OPC_MULL_U, dst, src0, src1);
         triop(block, OPC_MADSH_M16, dst, src0, src1, dst);
         triop(block, OPC_MADSH_M16, dst, src1, src0, dst);
      }
      break;
   }
}

static struct ir3_block *
split_block(struct ir3 *ir, struct ir3_block *before_block,
            struct ir3_instruction *instr)
{
   struct ir3_block *after_block = ir3_block_create(ir);
   list_add(&after_block->node, &before_block->node);

   for (unsigned i = 0; i < ARRAY_SIZE(before_block->successors); i++) {
      after_block->successors[i] = before_block->successors[i];
      if (after_block->successors[i])
         replace_pred(after_block->successors[i], before_block, after_block);
   }

   for (unsigned i = 0; i < before_block->physical_successors_count; i++) {
      replace_physical_pred(before_block->physical_successors[i],
                            before_block, after_block);
   }

   ralloc_steal(after_block, before_block->physical_successors);
   after_block->physical_successors = before_block->physical_successors;
   after_block->physical_successors_sz = before_block->physical_successors_sz;
   after_block->physical_successors_count =
      before_block->physical_successors_count;

   before_block->successors[0] = before_block->successors[1] = NULL;
   before_block->physical_successors = NULL;
   before_block->physical_successors_count = 0;
   before_block->physical_successors_sz = 0;

   foreach_instr_from_safe (rem_instr, &instr->node,
                            &before_block->instr_list) {
      list_del(&rem_instr->node);
      list_addtail(&rem_instr->node, &after_block->instr_list);
      rem_instr->block = after_block;
   }

   after_block->divergent_condition = before_block->divergent_condition;
   before_block->divergent_condition = false;
   return after_block;
}

static void
link_blocks(struct ir3_block *pred, struct ir3_block *succ, unsigned index)
{
   pred->successors[index] = succ;
   ir3_block_add_predecessor(succ, pred);
   ir3_block_link_physical(pred, succ);
}

static void
link_blocks_jump(struct ir3_block *pred, struct ir3_block *succ)
{
   struct ir3_builder build = ir3_builder_at(ir3_after_block(pred));
   ir3_JUMP(&build);
   link_blocks(pred, succ, 0);
}

static void
link_blocks_branch(struct ir3_block *pred, struct ir3_block *target,
                   struct ir3_block *fallthrough, unsigned opc, unsigned flags,
                   struct ir3_instruction *condition)
{
   unsigned nsrc = condition ? 1 : 0;
   struct ir3_instruction *branch =
      ir3_instr_create_at(ir3_after_block(pred), opc, 0, nsrc);
   branch->flags |= flags;

   if (condition) {
      struct ir3_register *cond_dst = condition->dsts[0];
      struct ir3_register *src =
         ir3_src_create(branch, cond_dst->num, cond_dst->flags);
      src->def = cond_dst;
   }

   link_blocks(pred, target, 0);
   link_blocks(pred, fallthrough, 1);

   if (opc != OPC_BALL && opc != OPC_BANY) {
      pred->divergent_condition = true;
   }
}

static struct ir3_block *
create_if(struct ir3 *ir, struct ir3_block *before_block,
          struct ir3_block *after_block, unsigned opc, unsigned flags,
          struct ir3_instruction *condition)
{
   struct ir3_block *then_block = ir3_block_create(ir);
   list_add(&then_block->node, &before_block->node);

   link_blocks_branch(before_block, then_block, after_block, opc, flags,
                      condition);
   link_blocks_jump(then_block, after_block);

   return then_block;
}

static bool
lower_instr(struct ir3 *ir, struct ir3_block **block, struct ir3_instruction *instr)
{
   switch (instr->opc) {
   case OPC_BALLOT_MACRO:
   case OPC_ANY_MACRO:
   case OPC_ALL_MACRO:
   case OPC_ELECT_MACRO:
   case OPC_READ_COND_MACRO:
   case OPC_READ_GETLAST_MACRO:
   case OPC_SCAN_MACRO:
   case OPC_SCAN_CLUSTERS_MACRO:
      break;
   case OPC_READ_FIRST_MACRO:
      /* Moves to shared registers read the first active fiber, so we can just
       * turn read_first.macro into a move. However we must still use the macro
       * and lower it late because in ir3_cp we need to distinguish between
       * moves where all source fibers contain the same value, which can be copy
       * propagated, and moves generated from API-level ReadFirstInvocation
       * which cannot.
       */
      assert(instr->dsts[0]->flags & IR3_REG_SHARED);
      instr->opc = OPC_MOV;
      instr->cat1.dst_type =
         (instr->dsts[0]->flags & IR3_REG_HALF) ? TYPE_U16 : TYPE_U32;
      instr->cat1.src_type =
         (instr->srcs[0]->flags & IR3_REG_HALF) ? TYPE_U16 : TYPE_U32;
      return false;
   default:
      return false;
   }

   struct ir3_block *before_block = *block;
   struct ir3_block *after_block = split_block(ir, before_block, instr);

   if (instr->opc == OPC_SCAN_MACRO) {
      /* The pseudo-code for the scan macro is:
       *
       * while (true) {
       *    header:
       *    if (elect()) {
       *       exit:
       *       exclusive = reduce;
       *       inclusive = src OP exclusive;
       *       reduce = inclusive;
       *       break;
       *    }
       *    footer:
       * }
       *
       * This is based on the blob's sequence, and carefully crafted to avoid
       * using the shared register "reduce" except in move instructions, since
       * using it in the actual OP isn't possible for half-registers.
       */
      struct ir3_block *header = ir3_block_create(ir);
      list_add(&header->node, &before_block->node);

      struct ir3_block *exit = ir3_block_create(ir);
      list_add(&exit->node, &header->node);

      struct ir3_block *footer = ir3_block_create(ir);
      list_add(&footer->node, &exit->node);
      footer->reconvergence_point = true;

      after_block->reconvergence_point = true;

      link_blocks_jump(before_block, header);

      link_blocks_branch(header, exit, footer, OPC_GETONE,
                         IR3_INSTR_NEEDS_HELPERS, NULL);

      link_blocks_jump(exit, after_block);
      ir3_block_link_physical(exit, footer);

      link_blocks_jump(footer, header);

      struct ir3_register *exclusive = instr->dsts[0];
      struct ir3_register *inclusive = instr->dsts[1];
      struct ir3_register *reduce = instr->dsts[2];
      struct ir3_register *src = instr->srcs[0];

      mov_reg(exit, exclusive, reduce);
      do_reduce(exit, instr->cat1.reduce_op, inclusive, src, exclusive);
      mov_reg(exit, reduce, inclusive);
   } else if (instr->opc == OPC_SCAN_CLUSTERS_MACRO) {
      /* The pseudo-code for the scan macro is:
       *
       * while (true) {
       *    body:
       *    scratch = reduce;
       *
       *    inclusive = inclusive_src OP scratch;
       *
       *    static if (is exclusive scan)
       *       exclusive = exclusive_src OP scratch
       *
       *    if (getlast()) {
       *       store:
       *       reduce = inclusive;
       *       if (elect())
       *           break;
       *    } else {
       *       break;
       *    }
       * }
       * after_block:
       */
      struct ir3_block *body = ir3_block_create(ir);
      list_add(&body->node, &before_block->node);

      struct ir3_block *store = ir3_block_create(ir);
      list_add(&store->node, &body->node);

      after_block->reconvergence_point = true;

      link_blocks_jump(before_block, body);

      link_blocks_branch(body, store, after_block, OPC_GETLAST, 0, NULL);

      link_blocks_branch(store, after_block, body, OPC_GETONE,
                         IR3_INSTR_NEEDS_HELPERS, NULL);

      struct ir3_register *reduce = instr->dsts[0];
      struct ir3_register *inclusive = instr->dsts[1];
      struct ir3_register *inclusive_src = instr->srcs[1];

      /* We need to perform the following operations:
       *  - inclusive = inclusive_src OP reduce
       *  - exclusive = exclusive_src OP reduce (iff exclusive scan)
       * Since reduce is initially in a shared register, we need to copy it to a
       * scratch register before performing the operations.
       *
       * The scratch register used is:
       *  - an explicitly allocated one if op is 32b mul_u.
       *    - necessary because we cannot do 'foo = foo mul_u bar' since mul_u
       *      clobbers its destination.
       *  - exclusive if this is an exclusive scan (and not 32b mul_u).
       *    - since we calculate inclusive first.
       *  - inclusive otherwise.
       *
       * In all cases, this is the last destination.
       */
      struct ir3_register *scratch = instr->dsts[instr->dsts_count - 1];

      mov_reg(body, scratch, reduce);
      do_reduce(body, instr->cat1.reduce_op, inclusive, inclusive_src, scratch);

      /* exclusive scan */
      if (instr->srcs_count == 3) {
         struct ir3_register *exclusive_src = instr->srcs[2];
         struct ir3_register *exclusive = instr->dsts[2];
         do_reduce(body, instr->cat1.reduce_op, exclusive, exclusive_src,
                   scratch);
      }

      mov_reg(store, reduce, inclusive);
   } else {
      /* For ballot, the destination must be initialized to 0 before we do
       * the movmsk because the condition may be 0 and then the movmsk will
       * be skipped.
       */
      if (instr->opc == OPC_BALLOT_MACRO) {
         mov_immed(instr->dsts[0], before_block, 0);
      }

      struct ir3_instruction *condition = NULL;
      unsigned branch_opc = 0;
      unsigned branch_flags = 0;

      switch (instr->opc) {
      case OPC_BALLOT_MACRO:
      case OPC_READ_COND_MACRO:
      case OPC_ANY_MACRO:
      case OPC_ALL_MACRO:
         condition = instr->srcs[0]->def->instr;
         break;
      default:
         break;
      }

      switch (instr->opc) {
      case OPC_BALLOT_MACRO:
      case OPC_READ_COND_MACRO:
         after_block->reconvergence_point = true;
         branch_opc = OPC_BR;
         break;
      case OPC_ANY_MACRO:
         branch_opc = OPC_BANY;
         break;
      case OPC_ALL_MACRO:
         branch_opc = OPC_BALL;
         break;
      case OPC_ELECT_MACRO:
         after_block->reconvergence_point = true;
         branch_opc = OPC_GETONE;
         branch_flags = instr->flags & IR3_INSTR_NEEDS_HELPERS;
         break;
      case OPC_READ_GETLAST_MACRO:
         after_block->reconvergence_point = true;
         branch_opc = OPC_GETLAST;
         branch_flags = instr->flags & IR3_INSTR_NEEDS_HELPERS;
         break;
      default:
         UNREACHABLE("bad opcode");
      }

      struct ir3_block *then_block =
         create_if(ir, before_block, after_block, branch_opc, branch_flags,
                   condition);

      switch (instr->opc) {
      case OPC_ALL_MACRO:
      case OPC_ANY_MACRO:
      case OPC_ELECT_MACRO:
         mov_immed(instr->dsts[0], then_block, 1);
         mov_immed(instr->dsts[0], before_block, 0);
         break;

      case OPC_BALLOT_MACRO: {
         unsigned wrmask = instr->dsts[0]->wrmask;
         unsigned comp_count = util_last_bit(wrmask);
         struct ir3_instruction *movmsk = ir3_instr_create_at(
            ir3_before_terminator(then_block), OPC_MOVMSK, 1, 0);
         struct ir3_register *dst =
            ir3_dst_create(movmsk, instr->dsts[0]->num, instr->dsts[0]->flags);
         dst->wrmask = wrmask;
         movmsk->repeat = comp_count - 1;
         break;
      }

      case OPC_READ_GETLAST_MACRO:
      case OPC_READ_COND_MACRO: {
         struct ir3_instruction *mov = ir3_instr_create_at(
            ir3_before_terminator(then_block), OPC_MOV, 1, 1);
         ir3_dst_create(mov, instr->dsts[0]->num, instr->dsts[0]->flags);
         struct ir3_register *new_src = ir3_src_create(mov, 0, 0);
         unsigned idx = instr->opc == OPC_READ_COND_MACRO ? 1 : 0;
         *new_src = *instr->srcs[idx];
         mov->cat1.dst_type =
            (instr->dsts[0]->flags & IR3_REG_HALF) ? TYPE_U16 : TYPE_U32;
         mov->cat1.src_type =
            (new_src->flags & IR3_REG_HALF) ? TYPE_U16 : TYPE_U32;
         mov->flags |= IR3_INSTR_NEEDS_HELPERS;
         break;
      }

      default:
         UNREACHABLE("bad opcode");
      }
   }

   *block = after_block;
   list_delinit(&instr->node);
   return true;
}

static bool
lower_block(struct ir3 *ir, struct ir3_block **block)
{
   bool progress = true;

   bool inner_progress;
   do {
      inner_progress = false;
      foreach_instr (instr, &(*block)->instr_list) {
         if (lower_instr(ir, block, instr)) {
            /* restart the loop with the new block we created because the
             * iterator has been invalidated.
             */
            progress = inner_progress = true;
            break;
         }
      }
   } while (inner_progress);

   return progress;
}

bool
ir3_lower_subgroups(struct ir3 *ir)
{
   bool progress = false;

   foreach_block (block, &ir->block_list)
      progress |= lower_block(ir, &block);

   return progress;
}

static const struct glsl_type *
glsl_type_for_def(nir_def *def)
{
   assert(def->num_components == 1);
   return def->bit_size == 1 ? glsl_bool_type()
                             : glsl_uintN_t_type(def->bit_size);
}

static bool
filter_scan_reduce(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);

   switch (intrin->intrinsic) {
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      return true;
   default:
      return false;
   }
}

typedef nir_def *(*reduce_cluster)(nir_builder *, nir_op, nir_def *);

/* Execute `reduce` for each cluster in the subgroup with only the invocations
 * in the current cluster active.
 */
static nir_def *
foreach_cluster(nir_builder *b, nir_op op, nir_def *inclusive,
                unsigned cluster_size, reduce_cluster reduce)
{
   nir_def *id = nir_load_subgroup_invocation(b);
   nir_def *cluster_size_imm = nir_imm_int(b, cluster_size);

   /* cur_cluster_end = cluster_size;
    * while (true) {
    *    if (gl_SubgroupInvocationID < cur_cluster_end) {
    *       cluster_val = reduce(inclusive);
    *       break;
    *    }
    *
    *    cur_cluster_end += cluster_size;
    * }
    */
   nir_variable *cur_cluster_end_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "cur_cluster_end");
   nir_store_var(b, cur_cluster_end_var, cluster_size_imm, 1);
   nir_variable *cluster_val_var = nir_local_variable_create(
      b->impl, glsl_type_for_def(inclusive), "cluster_val");

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *cur_cluster_end = nir_load_var(b, cur_cluster_end_var);
      nir_def *in_cur_cluster = nir_ult(b, id, cur_cluster_end);

      nir_if *nif = nir_push_if(b, in_cur_cluster);
      {
         nir_def *reduced = reduce(b, op, inclusive);
         nir_store_var(b, cluster_val_var, reduced, 1);
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, nif);

      nir_def *next_cluster_end =
         nir_iadd(b, cur_cluster_end, cluster_size_imm);
      nir_store_var(b, cur_cluster_end_var, next_cluster_end, 1);
   }
   nir_pop_loop(b, loop);

   return nir_load_var(b, cluster_val_var);
}

static nir_def *
read_last(nir_builder *b, nir_op op, nir_def *val)
{
   return nir_read_getlast_ir3(b, val);
}

static nir_def *
reduce_clusters(nir_builder *b, nir_op op, nir_def *val)
{
   return nir_reduce_clusters_ir3(b, val, .reduction_op = op);
}

static nir_def *
lower_scan_reduce(struct nir_builder *b, nir_instr *instr, void *data)
{
   struct ir3_shader_variant *v = data;

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   unsigned bit_size = intrin->def.bit_size;
   assert(bit_size < 64);

   nir_op op = nir_intrinsic_reduction_op(intrin);
   nir_const_value ident_val = nir_alu_binop_identity(op, bit_size);
   nir_def *ident = nir_build_imm(b, 1, bit_size, &ident_val);
   nir_def *inclusive = intrin->src[0].ssa;
   nir_def *exclusive = ident;
   unsigned cluster_size = nir_intrinsic_has_cluster_size(intrin)
                              ? nir_intrinsic_cluster_size(intrin)
                              : 0;
   bool clustered = cluster_size != 0;
   unsigned subgroup_size, max_subgroup_size;
   ir3_shader_get_subgroup_size(v->compiler, &v->shader_options, v->type,
                                &subgroup_size, &max_subgroup_size);

   if (subgroup_size == 0) {
      subgroup_size = max_subgroup_size;
   }

   /* Should have been lowered by nir_lower_subgroups. */
   assert(cluster_size != 1);

   /* Only clustered reduce operations are supported. */
   assert(intrin->intrinsic == nir_intrinsic_reduce || !clustered);

   unsigned max_brcst_cluster_size = clustered ? MIN2(cluster_size, 8) : 8;

   for (unsigned brcst_cluster_size = 2;
        brcst_cluster_size <= max_brcst_cluster_size; brcst_cluster_size *= 2) {
      nir_def *brcst = nir_brcst_active_ir3(b, ident, inclusive,
                                            .cluster_size = brcst_cluster_size);
      inclusive = nir_build_alu2(b, op, inclusive, brcst);

      if (intrin->intrinsic == nir_intrinsic_exclusive_scan)
         exclusive = nir_build_alu2(b, op, exclusive, brcst);
   }

   switch (intrin->intrinsic) {
   case nir_intrinsic_reduce:
      if (!clustered || cluster_size >= subgroup_size) {
         /* The normal (non-clustered) path does a full reduction of all brcst
          * clusters.
          */
         return nir_reduce_clusters_ir3(b, inclusive, .reduction_op = op);
      } else if (cluster_size <= 8) {
         /* After the brcsts have been executed, each brcst cluster has its
          * reduction in its last fiber. So if the cluster size is at most the
          * maximum brcst cluster size (8) we can simply iterate the clusters
          * and read the value from their last fibers.
          */
         return foreach_cluster(b, op, inclusive, cluster_size, read_last);
      } else {
         /* For larger clusters, we do a normal reduction for every cluster.
          */
         return foreach_cluster(b, op, inclusive, cluster_size,
                                reduce_clusters);
      }
   case nir_intrinsic_inclusive_scan:
      return nir_inclusive_scan_clusters_ir3(b, inclusive, .reduction_op = op);
   case nir_intrinsic_exclusive_scan:
      return nir_exclusive_scan_clusters_ir3(b, inclusive, exclusive,
                                             .reduction_op = op);
   default:
      UNREACHABLE("filtered intrinsic");
   }
}

bool
ir3_nir_opt_subgroups(nir_shader *nir, struct ir3_shader_variant *v)
{
   if (!v->compiler->info->props.has_getfiberid)
      return false;

   return nir_shader_lower_instructions(nir, filter_scan_reduce,
                                        lower_scan_reduce, v);
}

bool
ir3_nir_lower_subgroups_filter(const nir_intrinsic_instr *intrin, const void *data)
{
   const struct ir3_compiler *compiler = data;

   switch (intrin->intrinsic) {
   case nir_intrinsic_reduce:
      if (nir_intrinsic_cluster_size(intrin) == 1) {
         return true;
      }
      if (nir_intrinsic_cluster_size(intrin) > 0 && !compiler->info->props.has_getfiberid) {
         return true;
      }
      FALLTHROUGH;
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      switch (nir_intrinsic_reduction_op(intrin)) {
      case nir_op_imul:
      case nir_op_imin:
      case nir_op_imax:
      case nir_op_umin:
      case nir_op_umax:
         if (intrin->def.bit_size == 64) {
            return true;
         }
         FALLTHROUGH;
      default:
         return intrin->def.num_components > 1;
      }
   case nir_intrinsic_read_invocation:
      return !compiler->info->props.has_movs;
   default:
      return true;
   }
}

static bool
filter_shuffle(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_intrinsic) {
      return false;
   }

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);

   switch (intrin->intrinsic) {
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_shuffle_xor:
      return true;
   default:
      return false;
   }
}

static nir_def *
shuffle_to_uniform(nir_builder *b, nir_intrinsic_op op, struct nir_def *val,
                   struct nir_def *id)
{
   switch (op) {
   case nir_intrinsic_shuffle:
      return nir_rotate(b, val, id);
   case nir_intrinsic_shuffle_up:
      return nir_shuffle_up_uniform_ir3(b, val, id);
   case nir_intrinsic_shuffle_down:
      return nir_shuffle_down_uniform_ir3(b, val, id);
   case nir_intrinsic_shuffle_xor:
      return nir_shuffle_xor_uniform_ir3(b, val, id);
   default:
      UNREACHABLE("filtered intrinsic");
   }
}

/* Transforms a shuffle operation into a loop that only uses shuffles with
 * (dynamically) uniform indices. This is based on the blob's sequence and
 * carefully makes sure that the least amount of iterations are performed (i.e.,
 * one iteration per distinct index) while keeping all invocations active during
 * each shfl operation. This is necessary since shfl does not update its dst
 * when its src is inactive.
 *
 * done = false;
 * while (true) {
 *    next_index = read_invocation_cond_ir3(index, !done);
 *    shuffled = op_uniform(val, next_index);
 *
 *    if (index == next_index) {
 *       result = shuffled;
 *       done = true;
 *    }
 *
 *    if (subgroupAll(done)) {
 *       break;
 *    }
 * }
 */
static nir_def *
make_shuffle_uniform(nir_builder *b, nir_def *val, nir_def *index,
                     nir_intrinsic_op op)
{
   nir_variable *done =
      nir_local_variable_create(b->impl, glsl_bool_type(), "done");
   nir_store_var(b, done, nir_imm_false(b), 1);
   nir_variable *result =
      nir_local_variable_create(b->impl, glsl_type_for_def(val), "result");

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *next_index = nir_read_invocation_cond_ir3(
         b, index->bit_size, index, nir_inot(b, nir_load_var(b, done)));
      next_index->divergent = false;
      nir_def *shuffled = shuffle_to_uniform(b, op, val, next_index);

      nir_if *nif = nir_push_if(b, nir_ieq(b, index, next_index));
      {
         nir_store_var(b, result, shuffled, 1);
         nir_store_var(b, done, nir_imm_true(b), 1);
      }
      nir_pop_if(b, nif);

      nir_break_if(b, nir_vote_all(b, 1, nir_load_var(b, done)));
   }
   nir_pop_loop(b, loop);

   return nir_load_var(b, result);
}

/* Variant of make_shuffle_uniform for shuffle(val, abs_index) with a divergent
 * abs_index. Each iteration takes the absolute index and the relative offset
 * of the first unserved invocation, and serves every invocation that wants the
 * same absolute source (a broadcast through read_invocation_cond_ir3) as well
 * as every invocation that wants the same relative offset (a uniform rotate).
 * Each iteration retires all invocations of at least one distinct absolute
 * index and one distinct relative offset, so the loop never takes more
 * iterations than make_shuffle_uniform, and a broadcast with a divergent index
 * (e.g. one source per half of the wave) takes one iteration per distinct
 * source instead of roughly one per invocation. An iteration costs a few more
 * instructions than in make_shuffle_uniform. All invocations stay active for
 * the shfl, as in make_shuffle_uniform.
 */
static nir_def *
make_shuffle_mixed(nir_builder *b, nir_def *val, nir_def *abs_index,
                   nir_def *rel_index)
{
   nir_variable *done =
      nir_local_variable_create(b->impl, glsl_bool_type(), "done");
   nir_store_var(b, done, nir_imm_false(b), 1);
   nir_variable *result =
      nir_local_variable_create(b->impl, glsl_type_for_def(val), "result");
   nir_store_var(b, result, nir_undef(b, 1, val->bit_size), 1);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_def *was_done = nir_load_var(b, done);
      nir_def *pending = nir_inot(b, was_done);
      nir_def *next_abs = nir_read_invocation_cond_ir3(
         b, abs_index->bit_size, abs_index, pending);
      next_abs->divergent = false;
      nir_def *next_rel = nir_read_invocation_cond_ir3(
         b, rel_index->bit_size, rel_index, pending);
      next_rel->divergent = false;

      nir_def *bcast = nir_read_invocation_cond_ir3(
         b, val->bit_size, val,
         nir_ieq(b, nir_load_subgroup_invocation(b), next_abs));
      bcast->divergent = false;
      nir_def *rot = shuffle_to_uniform(b, nir_intrinsic_shuffle, val, next_rel);

      nir_def *hit_abs = nir_ieq(b, abs_index, next_abs);
      nir_def *hit_rel = nir_ieq(b, rel_index, next_rel);
      nir_def *take_abs = nir_iand(b, pending, hit_abs);
      nir_def *take_rel =
         nir_iand(b, pending, nir_iand(b, nir_inot(b, hit_abs), hit_rel));

      nir_def *res = nir_load_var(b, result);
      res = nir_bcsel(b, take_rel, rot, res);
      res = nir_bcsel(b, take_abs, bcast, res);
      nir_store_var(b, result, res, 1);

      nir_def *now_done = nir_ior(b, was_done, nir_ior(b, hit_abs, hit_rel));
      nir_store_var(b, done, now_done, 1);
      nir_break_if(b, nir_vote_all(b, 1, now_done));
   }
   nir_pop_loop(b, loop);

   return nir_load_var(b, result);
}

static bool
is_subgroup_invocation(nir_def *d)
{
   if (nir_def_instr(d)->type == nir_instr_type_intrinsic) {
      return nir_instr_as_intrinsic(nir_def_instr(d))->intrinsic ==
             nir_intrinsic_load_subgroup_invocation;
   }
   if (nir_def_instr(d)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(d));
      if (alu->op == nir_op_iand) {
         for (int i = 0; i < 2; i++) {
            nir_def *o = alu->src[1 - i].src.ssa;
            if (nir_src_is_const(alu->src[i].src)) {
               uint64_t m = nir_src_as_uint(alu->src[i].src);
               if ((m == 0x7fu || m == 0x3fu) && is_subgroup_invocation(o))
                  return true;
            }
         }
      }
   }
   return false;
}

static bool
is_lane_and_imm(nir_def *d, uint64_t *mask_out)
{
   if (nir_def_instr(d)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(d));
   if (alu->op != nir_op_iand)
      return false;
   for (int i = 0; i < 2; i++) {
      if (nir_src_is_const(alu->src[i].src) &&
          is_subgroup_invocation(alu->src[1 - i].src.ssa)) {
         *mask_out = nir_src_as_uint(alu->src[i].src);
         return true;
      }
   }
   return false;
}

static bool
is_uniform_lt32(nir_def *d)
{
   if (d->divergent)
      return false;
   if (nir_def_instr(d)->type == nir_instr_type_load_const)
      return nir_const_value_as_uint(nir_instr_as_load_const(nir_def_instr(d))->value[0], d->bit_size) < 32u;
   if (nir_def_instr(d)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(d));
      if (alu->op == nir_op_iand) {
         for (int i = 0; i < 2; i++) {
            if (nir_src_is_const(alu->src[i].src) &&
                nir_src_as_uint(alu->src[i].src) <= 31u)
               return true;
         }
      }
   }
   return false;
}

/* Match 32-lane sub-warp shuffle patterns emitted by Switch/Tegra translators
 * on 64/128-lane waves:
 *   1. BFLY: (lane & 96) | ((lane & 31) ^ mask)  or  lane ^ mask  (uniform mask < 32)
 *      -> single-instruction shfl.xor(val, mask).
 *   2. Quad broadcast: (lane & 96) | ((lane & 0x1c) [+ or |] c), c in 0..3
 *      -> 2 shfl.xor (1, 2) + 2 bcsel, zero loops.
 *   3. IDX:  (lane & 96) | inner  (or + inner, uniform inner)
 *      -> 2 (64-lane) or 4 (128-lane) read_invocation_cond_ir3 + bcsel, zero loops.
 */
static int
subwarp_shfl_mode(void)
{
   static int v = -1;
   if (v < 0) {
      const char *e = getenv("IR3_X_SUBWARP_SHFL");
      v = e ? atoi(e) : 1;
   }
   return v;
}

static bool
is_subwarp_uniform(nir_def *d, int depth)
{
   if (!d || depth > 12)
      return false;
   if (!d->divergent)
      return true;
   nir_instr *in = nir_def_instr(d);
   if (in->type == nir_instr_type_load_const)
      return true;
   if (in->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(in);
   if (alu->op == nir_op_ushr) {
      if (is_subgroup_invocation(alu->src[0].src.ssa) &&
          nir_src_is_const(alu->src[1].src) &&
          nir_src_as_uint(alu->src[1].src) >= 5u)
         return true;
   }
   if (alu->op == nir_op_iand) {
      for (int i = 0; i < 2; i++) {
         if (nir_src_is_const(alu->src[i].src) &&
             (nir_src_as_uint(alu->src[i].src) & 0x1fu) == 0u &&
             is_subgroup_invocation(alu->src[1 - i].src.ssa))
            return true;
      }
   }
   if (alu->op == nir_op_ult || alu->op == nir_op_uge) {
      if (is_subgroup_invocation(alu->src[0].src.ssa) &&
          nir_src_is_const(alu->src[1].src) &&
          (nir_src_as_uint(alu->src[1].src) & 0x1fu) == 0u)
         return true;
      if (is_subgroup_invocation(alu->src[1].src.ssa) &&
          nir_src_is_const(alu->src[0].src) &&
          (nir_src_as_uint(alu->src[0].src) & 0x1fu) == 0u)
         return true;
   }
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_iadd: case nir_op_isub: case nir_op_iand: case nir_op_ior:
   case nir_op_ixor: case nir_op_ishl: case nir_op_ushr: case nir_op_ishr:
   case nir_op_ineg: case nir_op_inot: case nir_op_ieq:  case nir_op_ine:
   case nir_op_ult:  case nir_op_uge:  case nir_op_ilt:  case nir_op_ige:
   case nir_op_umin: case nir_op_umax: case nir_op_imin: case nir_op_imax:
   case nir_op_bcsel:
   case nir_op_ufind_msb: case nir_op_ufind_msb_rev:
   case nir_op_find_lsb:  case nir_op_bit_count:
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
         if (!is_subwarp_uniform(alu->src[i].src.ssa, depth + 1))
            return false;
      }
      return true;
   default:
      return false;
   }
}

static bool
is_subwarp_idx_in_range(nir_def *d, int depth)
{
   if (!d || depth > 8)
      return false;
   nir_instr *in = nir_def_instr(d);
   if (in->type == nir_instr_type_load_const) {
      uint32_t v = nir_const_value_as_uint(nir_instr_as_load_const(in)->value[0], d->bit_size);
      return v <= 31u || v == 0xffffffffu;
   }
   if (in->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(in);
   switch (alu->op) {
   case nir_op_mov:
      return is_subwarp_idx_in_range(alu->src[0].src.ssa, depth + 1);
   case nir_op_find_lsb:
   case nir_op_ufind_msb:
   case nir_op_ufind_msb_rev:
      return d->bit_size == 32;
   case nir_op_iand:
      for (int i = 0; i < 2; i++) {
         if (nir_src_is_const(alu->src[i].src) &&
             nir_src_as_uint(alu->src[i].src) <= 31u)
            return true;
      }
      return false;
   case nir_op_umin:
      for (int i = 0; i < 2; i++) {
         if (nir_src_is_const(alu->src[i].src) &&
             nir_src_as_uint(alu->src[i].src) <= 31u)
            return true;
      }
      return is_subwarp_idx_in_range(alu->src[0].src.ssa, depth + 1) &&
             is_subwarp_idx_in_range(alu->src[1].src.ssa, depth + 1);
   case nir_op_bcsel:
      return is_subwarp_idx_in_range(alu->src[1].src.ssa, depth + 1) &&
             is_subwarp_idx_in_range(alu->src[2].src.ssa, depth + 1);
   case nir_op_isub:
      if (nir_src_is_const(alu->src[0].src) && nir_src_as_uint(alu->src[0].src) == 31u &&
          nir_def_instr(alu->src[1].src.ssa)->type == nir_instr_type_alu) {
         nir_op sop = nir_instr_as_alu(nir_def_instr(alu->src[1].src.ssa))->op;
         if (sop == nir_op_ufind_msb_rev || sop == nir_op_ufind_msb || sop == nir_op_find_lsb)
            return true;
      }
      return false;
   case nir_op_iadd:
      for (int i = 0; i < 2; i++) {
         if (nir_src_is_const(alu->src[i].src) && nir_src_as_uint(alu->src[i].src) == 31u &&
             nir_def_instr(alu->src[1 - i].src.ssa)->type == nir_instr_type_alu) {
            nir_alu_instr *neg = nir_instr_as_alu(nir_def_instr(alu->src[1 - i].src.ssa));
            if (neg->op == nir_op_ineg &&
                nir_def_instr(neg->src[0].src.ssa)->type == nir_instr_type_alu) {
               nir_op sop = nir_instr_as_alu(nir_def_instr(neg->src[0].src.ssa))->op;
               if (sop == nir_op_ufind_msb_rev || sop == nir_op_ufind_msb || sop == nir_op_find_lsb)
                  return true;
            }
         }
      }
      return false;
   default:
      return false;
   }
}

static nir_def *
try_lower_subwarp_shuffle(nir_builder *b, nir_def *val, nir_def *abs_index)
{
   if (nir_def_instr(abs_index)->type != nir_instr_type_alu)
      return NULL;
   nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(abs_index));

   /* Direct ixor(lane, mask) with uniform mask < 32 */
   if (alu->op == nir_op_ixor) {
      for (int i = 0; i < 2; i++) {
         nir_def *a = alu->src[i].src.ssa;
         nir_def *m = alu->src[1 - i].src.ssa;
         if (is_subgroup_invocation(a) && is_uniform_lt32(m))
            return nir_shuffle_xor_uniform_ir3(b, val, m);
      }
      return NULL;
   }

   nir_def *inner = NULL;
   uint64_t hi_mask = 0;
   nir_op comb_op = alu->op;
   if (subwarp_shfl_mode() > 0 && is_lane_and_imm(abs_index, &hi_mask) &&
       (hi_mask == 96u || hi_mask == 32u || hi_mask == 0xffffffe0u)) {
      inner = nir_imm_int(b, 0);
      comb_op = nir_op_ior;
   } else {
      if (alu->op != nir_op_ior && alu->op != nir_op_iadd)
         return NULL;
      for (int i = 0; i < 2; i++) {
         uint64_t m = 0;
         if (is_lane_and_imm(alu->src[i].src.ssa, &m) &&
             (m == 96u || m == 32u || m == 0xffffffe0u)) {
            hi_mask = m;
            inner = alu->src[1 - i].src.ssa;
            break;
         }
      }
      if (!inner)
         return NULL;
   }

   unsigned max_sg = b->shader->info.max_subgroup_size;
   bool full_hi = (hi_mask != 32u || (max_sg > 0 && max_sg <= 64));

   /* Pattern 1: BFLY -> inner is (lane & 31) ^ mask  or  (lane ^ mask) & 31 */
   if (full_hi && nir_def_instr(inner)->type == nir_instr_type_alu) {
      nir_alu_instr *ia = nir_instr_as_alu(nir_def_instr(inner));
      nir_def *xor_def = NULL;
      bool masked31 = false;
      if (ia->op == nir_op_ixor) {
         xor_def = inner;
      } else if (ia->op == nir_op_iand) {
         for (int i = 0; i < 2; i++) {
            if (nir_src_is_const(ia->src[i].src) &&
                nir_src_as_uint(ia->src[i].src) == 31u) {
               xor_def = ia->src[1 - i].src.ssa;
               masked31 = true;
               break;
            }
         }
      }
      if (xor_def && nir_def_instr(xor_def)->type == nir_instr_type_alu &&
          nir_instr_as_alu(nir_def_instr(xor_def))->op == nir_op_ixor) {
         nir_alu_instr *xa = nir_instr_as_alu(nir_def_instr(xor_def));
         for (int i = 0; i < 2; i++) {
            nir_def *lhs = xa->src[i].src.ssa;
            nir_def *rhs = xa->src[1 - i].src.ssa;
            uint64_t lm = 0;
            bool lhs_ok = (is_lane_and_imm(lhs, &lm) && lm == 31u) ||
                          (masked31 && is_subgroup_invocation(lhs));
            if (lhs_ok && !rhs->divergent && (masked31 || is_uniform_lt32(rhs))) {
               nir_def *m31 = masked31 ? nir_iand_imm(b, rhs, 31u) : rhs;
               return nir_shuffle_xor_uniform_ir3(b, val, m31);
            }
         }
      }
   }

   /* Pattern 2: 4-lane quad broadcast: (lane & 96) | ((lane & 0x1c) [+ or |] c), c in 0..3 */
   if (full_hi && nir_def_instr(inner)->type == nir_instr_type_alu) {
      nir_def *qbase = inner;
      uint64_t qoff = 0;
      bool qok = false;
      nir_alu_instr *ia = nir_instr_as_alu(nir_def_instr(inner));
      if (ia->op == nir_op_iadd || ia->op == nir_op_ior) {
         for (int i = 0; i < 2; i++) {
            if (nir_src_is_const(ia->src[i].src)) {
               uint64_t c = nir_src_as_uint(ia->src[i].src);
               if (c <= 3u) {
                  qbase = ia->src[1 - i].src.ssa;
                  qoff = c;
                  qok = true;
                  break;
               }
            }
         }
      } else {
         qok = true;
      }
      if (qok && nir_def_instr(qbase)->type == nir_instr_type_alu) {
         nir_alu_instr *qa = nir_instr_as_alu(nir_def_instr(qbase));
         if (qa->op == nir_op_iand) {
            for (int i = 0; i < 2; i++) {
               if (nir_src_is_const(qa->src[i].src) && nir_src_as_uint(qa->src[i].src) == 0x1cu) {
                  nir_def *ls = qa->src[1 - i].src.ssa;
                  bool is_lane_x = is_subgroup_invocation(ls);
                  if (!is_lane_x && nir_def_instr(ls)->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *li = nir_instr_as_intrinsic(nir_def_instr(ls));
                     if (li->intrinsic == nir_intrinsic_load_local_invocation_index)
                        is_lane_x = true;
                     else if (li->intrinsic == nir_intrinsic_load_local_invocation_id &&
                              qa->src[1 - i].swizzle[0] == 0 &&
                              b->shader->info.workgroup_size[0] % 32 == 0)
                        is_lane_x = true;
                  }
                  if (is_lane_x) {
                     nir_def *lane = nir_load_subgroup_invocation(b);
                     nir_def *s1 = nir_shuffle_xor_uniform_ir3(b, val, nir_imm_int(b, 1));
                     nir_def *b0 = nir_ieq_imm(b, nir_iand_imm(b, lane, 1), qoff & 1u);
                     nir_def *v1 = nir_bcsel(b, b0, val, s1);
                     nir_def *s2 = nir_shuffle_xor_uniform_ir3(b, v1, nir_imm_int(b, 2));
                     nir_def *b1 = nir_ieq_imm(b, nir_iand_imm(b, lane, 2), qoff & 2u);
                     return nir_bcsel(b, b1, v1, s2);
                  }
               }
            }
         }
      }
   }

   /* Pattern 4 (IR3_X_SUBWARP_SHFL): SHFL.UP -> ior(lane & hi_mask, iadd(lane & 31, -delta)) */
   if (subwarp_shfl_mode() > 0 && full_hi && comb_op == nir_op_ior &&
       val->bit_size == 32 && nir_def_instr(inner)->type == nir_instr_type_alu) {
      nir_alu_instr *ia = nir_instr_as_alu(nir_def_instr(inner));
      if (ia->op == nir_op_iadd) {
         for (int i = 0; i < 2; i++) {
            uint64_t lm = 0;
            if (is_lane_and_imm(ia->src[i].src.ssa, &lm) && lm == 31u &&
                nir_src_is_const(ia->src[1 - i].src)) {
               int32_t c = (int32_t)nir_src_as_uint(ia->src[1 - i].src);
               if (c >= -31 && c <= -1) {
                  return nir_shuffle_up_uniform_ir3(b, val, nir_imm_int(b, (uint32_t)(-c)));
               }
            }
         }
      }
   }

   /* Pattern 3: IDX -> uniform or subwarp-uniform inner, 32-bit value */
   bool sw_uni = false;
   if (inner->divergent && subwarp_shfl_mode() > 0 && comb_op == nir_op_ior &&
       val->bit_size == 32 && is_subwarp_uniform(inner, 0) && is_subwarp_idx_in_range(inner, 0)) {
      sw_uni = true;
   }
   if ((!inner->divergent || sw_uni) && val->bit_size == 32) {
      unsigned nchunks = (hi_mask == 32u || (max_sg > 0 && max_sg <= 64)) ? 2 : 4;
      if (max_sg > 0 && max_sg <= 32)
         nchunks = 1;
      nir_def *lane = nir_load_subgroup_invocation(b);
      nir_def *lane_hi = sw_uni ? nir_iand_imm(b, lane, 0xffffffe0u) : NULL;
      nir_def *res[4];
      for (unsigned c = 0; c < nchunks; c++) {
         unsigned base = c * 32u;
         nir_def *idx = base == 0 ? inner :
            (comb_op == nir_op_ior ? nir_ior_imm(b, inner, base) : nir_iadd_imm(b, inner, base));
         nir_def *cond = nir_ieq(b, lane, idx);
         if (sw_uni)
            cond = nir_iand(b, nir_ieq_imm(b, lane_hi, base), cond);
         res[c] = nir_read_invocation_cond_ir3(b, 32, val, cond);
      }
      if (nchunks == 1)
         return res[0];
      nir_def *lo = nir_bcsel(b, nir_ult_imm(b, lane, 32u), res[0], res[1]);
      if (nchunks == 2)
         return lo;
      nir_def *hi = nir_bcsel(b, nir_ult_imm(b, lane, 96u), res[2], res[3]);
      return nir_bcsel(b, nir_ult_imm(b, lane, 64u), lo, hi);
   }

   return NULL;
}

/* IR3_X_SHFL_LDS=1 (nx2android): a shuffle whose absolute index is divergent and that none of the loop-free forms above takes is
 * exchanged through shared memory in a compute shader, instead of the rotate waterfall (one trip per distinct lane delta in the
 * wave, ~41-48 cycles each). Each invocation stores its value at its own slot of its wave's row, then reads the slot of the
 * wanted lane in the same row: (subgroup id * subgroup size + lane) and (subgroup id * subgroup size + (index & (size - 1))).
 * Fences (subgroup scope, shared memory) before the store (the row's previous reads are done: write-after-read) and between the
 * store and the load (the row's stores are visible). For an active source lane the value is the one the waterfall returns; an
 * inactive or out-of-range source lane is undefined in both (SPIR-V OpGroupNonUniformShuffle). The rows sit past the shader's
 * own shared memory (info.shared_size grows by the workgroup size rounded up to 128 lanes, 4 bytes each), only where that still
 * fits the device's compute shared memory and the workgroup size is fixed.
 */
struct shfl_lds_state {
   unsigned base;     /* byte offset of the rows */
   unsigned stride;   /* 4 (scalar) or 16 (batched vec4) bytes per lane */
   bool ok, used;
};

static bool
shfl_lds_enabled(void)
{
   static int v = -1;
   if (v < 0) {
      const char *e = getenv("IR3_X_SHFL_LDS");
      v = e ? (atoi(e) > 0) : 1;
   }
   return v;
}

static nir_def *
shfl_lds(nir_builder *b, struct shfl_lds_state *st, nir_def *val, nir_def *abs_index)
{
   unsigned shift = (st->stride == 16) ? 4 : 2;
   nir_def *sgsz = nir_load_subgroup_size(b);
   nir_def *wbase = nir_imul(b, nir_load_subgroup_id(b), sgsz);
   nir_def *own = nir_ishl_imm(b, nir_iadd(b, wbase, nir_load_subgroup_invocation(b)), shift);
   nir_def *src = nir_ishl_imm(b, nir_iadd(b, wbase, nir_iand(b, abs_index, nir_iadd_imm(b, sgsz, -1))), shift);
   unsigned imm_base = st->base <= 4095 ? st->base : 0;
   if (st->base > 4095) {
      own = nir_iadd_imm(b, own, st->base);
      src = nir_iadd_imm(b, src, st->base);
   }
   nir_barrier(b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_SUBGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
   nir_store_shared(b, val, own, .base = imm_base, .align_mul = st->stride, .write_mask = 0x1);
   nir_barrier(b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_SUBGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
   st->used = true;
   return nir_load_shared(b, 1, 32, src, .base = imm_base, .align_mul = st->stride);
}

static bool
instr_blocks_shfl_batch(nir_instr *instr)
{
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
      switch (ii->intrinsic) {
      case nir_intrinsic_barrier:
      case nir_intrinsic_store_shared:
      case nir_intrinsic_load_shared:
      case nir_intrinsic_shared_atomic:
      case nir_intrinsic_shared_atomic_swap:
      case nir_intrinsic_demote:
      case nir_intrinsic_demote_if:
      case nir_intrinsic_terminate:
      case nir_intrinsic_terminate_if:
         return true;
      default:
         return false;
      }
   }
   return instr->type == nir_instr_type_call || instr->type == nir_instr_type_jump;
}

static bool
def_depends_on_any(nir_def *d, nir_def **targets, unsigned ntargets, nir_block *blk, int depth)
{
   if (!d || depth > 8)
      return true;
   for (unsigned i = 0; i < ntargets; i++)
      if (d == targets[i])
         return true;
   nir_instr *in = nir_def_instr(d);
   if (in->block != blk)
      return false;
   if (in->type == nir_instr_type_alu) {
      nir_alu_instr *a = nir_instr_as_alu(in);
      for (unsigned i = 0; i < nir_op_infos[a->op].num_inputs; i++) {
         if (def_depends_on_any(a->src[i].src.ssa, targets, ntargets, blk, depth + 1))
            return true;
      }
      return false;
   }
   if (in->type == nir_instr_type_load_const)
      return false;
   return true;
}

static bool
batch_shfl_lds(nir_shader *nir, struct shfl_lds_state *st)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;
      nir_foreach_block(block, impl) {
         nir_intrinsic_instr *shfls[128];
         unsigned n = 0;
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
               if (ii->intrinsic == nir_intrinsic_shuffle &&
                   ii->src[0].ssa->bit_size == 32 &&
                   ii->src[0].ssa->num_components == 1 &&
                   ii->src[1].ssa->divergent) {
                  if (n < ARRAY_SIZE(shfls))
                     shfls[n++] = ii;
               }
            }
         }
         if (n < 2)
            continue;

         bool used[128] = {0};
         for (unsigned i = 0; i < n; i++) {
            if (used[i])
               continue;
            nir_intrinsic_instr *group[4];
            nir_def *gdefs[4];
            unsigned gidx[4];
            unsigned ng = 0;
            group[ng] = shfls[i];
            gdefs[ng] = &shfls[i]->def;
            gidx[ng] = i;
            ng++;
            nir_def *abs_index = shfls[i]->src[1].ssa;

            nir_instr *cur = nir_instr_next(&shfls[i]->instr);
            unsigned steps = 0;
            unsigned max_ng = (subwarp_shfl_mode() >= 3) ? 4 : 2;
            while (cur && ng < max_ng && steps < 48) {
               if (instr_blocks_shfl_batch(cur))
                  break;
               if (cur->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *ci = nir_instr_as_intrinsic(cur);
                  if (ci->intrinsic == nir_intrinsic_shuffle &&
                      ci->src[0].ssa->bit_size == 32 &&
                      ci->src[0].ssa->num_components == 1 &&
                      ci->src[1].ssa == abs_index) {
                     int found = -1;
                     for (unsigned k = i + 1; k < n; k++) {
                        if (shfls[k] == ci) { found = (int)k; break; }
                     }
                     if (found >= 0 && !used[found] &&
                         !def_depends_on_any(ci->src[0].ssa, gdefs, ng, block, 0)) {
                        bool after_first = false;
                        nir_instr *vdef = nir_def_instr(ci->src[0].ssa);
                        if (vdef->block == block) {
                           for (nir_instr *scan = nir_instr_next(&shfls[i]->instr);
                                scan && scan != cur; scan = nir_instr_next(scan)) {
                              if (scan == vdef) { after_first = true; break; }
                           }
                        }
                        if (!after_first) {
                           group[ng] = ci;
                           gdefs[ng] = &ci->def;
                           gidx[ng] = (unsigned)found;
                           ng++;
                        }
                     }
                  }
               }
               cur = nir_instr_next(cur);
               steps++;
            }

            if (ng < 2)
               continue;

            b.cursor = nir_before_instr(&group[0]->instr);
            nir_def *vals[4];
            for (unsigned g = 0; g < ng; g++)
               vals[g] = group[g]->src[0].ssa;
            nir_def *vvec = nir_vec(&b, vals, ng);

            nir_def *sgsz = nir_load_subgroup_size(&b);
            nir_def *wbase = nir_imul(&b, nir_load_subgroup_id(&b), sgsz);
            nir_def *own = nir_ishl_imm(&b, nir_iadd(&b, wbase, nir_load_subgroup_invocation(&b)), 4);
            nir_def *src = nir_ishl_imm(&b, nir_iadd(&b, wbase, nir_iand(&b, abs_index, nir_iadd_imm(&b, sgsz, -1))), 4);
            unsigned imm_base = st->base <= 4095 ? st->base : 0;
            if (st->base > 4095) {
               own = nir_iadd_imm(&b, own, st->base);
               src = nir_iadd_imm(&b, src, st->base);
            }
            nir_barrier(&b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_SUBGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
            nir_store_shared(&b, vvec, own, .base = imm_base, .align_mul = 16,
                             .write_mask = nir_component_mask(ng));
            nir_barrier(&b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_SUBGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
            nir_def *loaded = nir_load_shared(&b, ng, 32, src, .base = imm_base, .align_mul = 16);
            st->used = true;

            for (unsigned g = 0; g < ng; g++) {
               nir_def *ch = nir_channel(&b, loaded, g);
               nir_def_replace(&group[g]->def, ch);
               used[gidx[g]] = true;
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

static nir_def *
lower_shuffle(nir_builder *b, nir_instr *instr, void *data)
{
   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   nir_def *val = intrin->src[0].ssa;
   nir_def *index = intrin->src[1].ssa;

   if (intrin->intrinsic == nir_intrinsic_shuffle) {
      nir_def *abs_index = index;
      /* A uniform absolute index is a broadcast, which needs no loop. The new
       * paths are only used for 32-bit values; other bit sizes keep the
       * rotate-based lowering below.
       */
      if (!abs_index->divergent && val->bit_size == 32) {
         nir_def *res = nir_read_invocation_cond_ir3(
            b, val->bit_size, val,
            nir_ieq(b, nir_load_subgroup_invocation(b), abs_index));
         res->divergent = false;
         return res;
      }
      nir_def *subwarp = try_lower_subwarp_shuffle(b, val, abs_index);
      if (subwarp)
         return subwarp;
      if (data == (void *)(uintptr_t)1)
         return NULL;
      struct shfl_lds_state *st = data;
      if (st && st->ok && val->bit_size == 32 && val->num_components == 1)
         return shfl_lds(b, st, val, abs_index);
      /* The hw only does relative shuffles/rotates so transform shuffle(val, x)
       * into rotate(val, x - gl_SubgroupInvocationID) which is valid since we
       * make sure to only use it with uniform indices.
       */
      index = nir_isub(b, index, nir_load_subgroup_invocation(b));
      if (val->bit_size == 32)
         return make_shuffle_mixed(b, val, abs_index, index);
   }

   if (data == (void *)(uintptr_t)1)
      return NULL;
   if (!index->divergent) {
      return shuffle_to_uniform(b, intrin->intrinsic, val, index);
   }

   return make_shuffle_uniform(b, val, index, intrin->intrinsic);
}

/* Lower (relative) shuffles to be able to use the shfl instruction. One quirk
 * of shfl is that its index has to be dynamically uniform, so we transform the
 * standard NIR intrinsics into ir3-specific ones which require their index to
 * be uniform.
 */
bool
ir3_nir_lower_shuffle(nir_shader *nir, struct ir3_shader *shader)
{
   if (!shader->compiler->has_shfl) {
      return false;
   }

   nir_divergence_analysis(nir);
   struct shfl_lds_state st = {0};
   st.stride = 4;
   unsigned wg = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2];
   bool progress = false;
   if (shfl_lds_enabled() && mesa_shader_stage_is_compute(nir->info.stage) && !nir->info.workgroup_size_variable && wg) {
      st.base = align(nir->info.shared_size, 16);
      if (subwarp_shfl_mode() >= 2 &&
          st.base + align(wg, 128) * 16 <= shader->compiler->info->cs_shared_mem_size) {
         st.stride = 16;
         st.ok = true;
      } else {
         st.ok = st.base + align(wg, 128) * 4 <= shader->compiler->info->cs_shared_mem_size;
      }
   }
   if (st.ok && st.stride == 16) {
      progress |= nir_shader_lower_instructions(nir, filter_shuffle, lower_shuffle, (void *)(uintptr_t)1);
      nir_divergence_analysis(nir);
      progress |= batch_shfl_lds(nir, &st);
   }
   progress |= nir_shader_lower_instructions(nir, filter_shuffle, lower_shuffle,
                                             st.ok ? &st : NULL);
   if (st.used)
      nir->info.shared_size = st.base + align(wg, 128) * st.stride;
   return progress;
}

/* Subgroups of half a wave: each half of a 64-wide wave is its own subgroup.
 * Operations that depend on the subgroup size or span the subgroup are
 * confined to the half of the invocation, leaving only whole-wave operations
 * for the rest of the backend.
 */
#define HALF_SUBGROUP_SIZE 32

static nir_def *
half_index(nir_builder *b)
{
   return nir_ushr_imm(b, nir_load_subgroup_invocation(b),
                       util_logbase2(HALF_SUBGROUP_SIZE));
}

static nir_def *
half_invocation(nir_builder *b)
{
   return nir_iand_imm(b, nir_load_subgroup_invocation(b),
                       HALF_SUBGROUP_SIZE - 1);
}

/* Ballot of the invocations in the half of the current invocation. */
static nir_def *
half_ballot(nir_builder *b, nir_def *cond)
{
   nir_def *ballot = nir_ballot(b, 2, 32, cond);
   return nir_vector_extract(b, ballot, half_index(b));
}

static nir_def *
to_ballot_type(nir_builder *b, nir_def *mask, const nir_def *def)
{
   return nir_pad_vector_imm_int(b, nir_u2uN(b, mask, def->bit_size), 0,
                                 def->num_components);
}

static nir_def *
from_ballot_type(nir_builder *b, nir_def *value)
{
   return nir_u2u32(b, nir_channel(b, value, 0));
}

static nir_def *
build_half_mask(nir_builder *b, nir_intrinsic_op op)
{
   nir_def *id = half_invocation(b);

   switch (op) {
   case nir_intrinsic_load_subgroup_eq_mask:
      return nir_ishl(b, nir_imm_int(b, 1), id);
   case nir_intrinsic_load_subgroup_ge_mask:
      return nir_ishl(b, nir_imm_int(b, ~0), id);
   case nir_intrinsic_load_subgroup_gt_mask:
      return nir_ishl(b, nir_imm_int(b, ~1), id);
   case nir_intrinsic_load_subgroup_le_mask:
      return nir_inot(b, nir_ishl(b, nir_imm_int(b, ~1), id));
   case nir_intrinsic_load_subgroup_lt_mask:
      return nir_inot(b, nir_ishl(b, nir_imm_int(b, ~0), id));
   default:
      UNREACHABLE("not a subgroup mask");
   }
}

/* Reads a value from one invocation of each half. The indices are uniform
 * across the wave, so no half has to run on its own.
 */
static nir_def *
build_half_read(nir_builder *b, nir_def *val, nir_def *index[2])
{
   nir_def *lo = nir_read_invocation(b, val, index[0]);
   nir_def *hi = nir_read_invocation(b, val, index[1]);
   return nir_bcsel(b, nir_ieq_imm(b, half_index(b), 0), lo, hi);
}

static void
build_half_first(nir_builder *b, nir_def *first[2])
{
   nir_def *ballot = nir_ballot(b, 2, 32, nir_imm_true(b));
   for (unsigned i = 0; i < 2; i++) {
      nir_def *lsb = nir_find_lsb(b, nir_channel(b, ballot, i));
      first[i] = nir_iadd_imm(b, nir_iand_imm(b, lsb, HALF_SUBGROUP_SIZE - 1),
                              i * HALF_SUBGROUP_SIZE);
   }
}

static nir_def *
build_half_read_first(nir_builder *b, nir_def *val)
{
   nir_def *first[2];
   build_half_first(b, first);
   return build_half_read(b, val, first);
}

static nir_def *
build_half_read_invocation(nir_builder *b, nir_def *val, nir_def *index)
{
   nir_def *first[2], *indices[2];
   build_half_first(b, first);
   for (unsigned i = 0; i < 2; i++) {
      nir_def *id = nir_read_invocation(b, index, first[i]);
      indices[i] = nir_iadd_imm(b, nir_iand_imm(b, id, HALF_SUBGROUP_SIZE - 1),
                                i * HALF_SUBGROUP_SIZE);
   }
   return build_half_read(b, val, indices);
}

/* The upper half scans with the lower half replaced by the identity, which
 * leaves the lower half's own scan unchanged.
 */
static nir_def *
build_half_scan(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_op op = nir_intrinsic_reduction_op(intr);
   nir_def *val = intr->src[0].ssa;
   nir_const_value identity = nir_alu_binop_identity(op, val->bit_size);
   nir_def *identity_def =
      nir_replicate(b, nir_build_imm(b, 1, val->bit_size, &identity),
                    val->num_components);
   nir_def *upper = nir_ine_imm(b, half_index(b), 0);
   nir_def *upper_val = nir_bcsel(b, upper, val, identity_def);

   nir_def *lo, *hi;
   if (intr->intrinsic == nir_intrinsic_inclusive_scan) {
      lo = nir_inclusive_scan(b, val, .reduction_op = op);
      hi = nir_inclusive_scan(b, upper_val, .reduction_op = op);
   } else {
      lo = nir_exclusive_scan(b, val, .reduction_op = op);
      hi = nir_exclusive_scan(b, upper_val, .reduction_op = op);
   }
   return nir_bcsel(b, upper, hi, lo);
}

static nir_def *
build_num_half_subgroups(nir_builder *b)
{
   nir_def *count;

   if (b->shader->info.workgroup_size_variable) {
      nir_def *size = nir_load_workgroup_size(b);
      count = nir_imul(b, nir_imul(b, nir_channel(b, size, 0),
                                   nir_channel(b, size, 1)),
                       nir_channel(b, size, 2));
   } else {
      count = nir_imm_int(b, nir_static_workgroup_size(b->shader));
   }

   return nir_udiv_imm(b, nir_iadd_imm(b, count, HALF_SUBGROUP_SIZE - 1),
                       HALF_SUBGROUP_SIZE);
}

static nir_def *
build_half_vote_eq(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *val = intr->src[0].ssa;
   nir_def *first = build_half_read_first(b, val);
   nir_def *differs = nir_imm_false(b);

   for (unsigned i = 0; i < val->num_components; i++) {
      nir_def *x = nir_channel(b, val, i);
      nir_def *y = nir_channel(b, first, i);
      differs = nir_ior(b, differs, intr->intrinsic == nir_intrinsic_vote_feq
                                       ? nir_fneu(b, x, y)
                                       : nir_ine(b, x, y));
   }

   return nir_ieq_imm(b, half_ballot(b, differs), 0);
}

static bool
lower_half_subgroup_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                              void *data)
{
   b->cursor = nir_before_instr(&intr->instr);

   nir_def *res;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      res = nir_imm_int(b, HALF_SUBGROUP_SIZE);
      break;
   case nir_intrinsic_load_subgroup_invocation:
      res = half_invocation(b);
      break;
   case nir_intrinsic_load_subgroup_id:
      res = nir_iadd(b, nir_imul_imm(b, nir_load_subgroup_id(b), 2),
                     half_index(b));
      break;
   case nir_intrinsic_load_num_subgroups:
      res = build_num_half_subgroups(b);
      break;
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
      res = to_ballot_type(b, build_half_mask(b, intr->intrinsic), &intr->def);
      break;
   case nir_intrinsic_ballot:
      res = to_ballot_type(b, half_ballot(b, intr->src[0].ssa), &intr->def);
      break;
   case nir_intrinsic_inverse_ballot:
      res = nir_test_mask(b, nir_ushr(b, from_ballot_type(b, intr->src[0].ssa),
                                      half_invocation(b)), 1);
      break;
   case nir_intrinsic_ballot_bitfield_extract:
      res = nir_test_mask(b, nir_ushr(b, from_ballot_type(b, intr->src[0].ssa),
                                      intr->src[1].ssa), 1);
      break;
   case nir_intrinsic_ballot_bit_count_reduce:
      res = nir_bit_count(b, from_ballot_type(b, intr->src[0].ssa));
      break;
   case nir_intrinsic_ballot_bit_count_inclusive:
   case nir_intrinsic_ballot_bit_count_exclusive: {
      nir_intrinsic_op mask =
         intr->intrinsic == nir_intrinsic_ballot_bit_count_inclusive
            ? nir_intrinsic_load_subgroup_le_mask
            : nir_intrinsic_load_subgroup_lt_mask;
      res = nir_bit_count(b, nir_iand(b, from_ballot_type(b, intr->src[0].ssa),
                                      build_half_mask(b, mask)));
      break;
   }
   case nir_intrinsic_ballot_find_lsb:
      res = nir_find_lsb(b, from_ballot_type(b, intr->src[0].ssa));
      break;
   case nir_intrinsic_ballot_find_msb:
      res = nir_ufind_msb(b, from_ballot_type(b, intr->src[0].ssa));
      break;
   case nir_intrinsic_vote_any:
      res = nir_ine_imm(b, half_ballot(b, intr->src[0].ssa), 0);
      break;
   case nir_intrinsic_vote_all:
      res = nir_ieq_imm(b, half_ballot(b, nir_inot(b, intr->src[0].ssa)), 0);
      break;
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_vote_feq:
      res = build_half_vote_eq(b, intr);
      break;
   case nir_intrinsic_elect:
      res = nir_ieq(b, half_invocation(b),
                    nir_find_lsb(b, half_ballot(b, nir_imm_true(b))));
      break;
   case nir_intrinsic_read_first_invocation:
      res = build_half_read_first(b, intr->src[0].ssa);
      break;
   case nir_intrinsic_read_invocation:
      res = build_half_read_invocation(b, intr->src[0].ssa, intr->src[1].ssa);
      break;
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      res = build_half_scan(b, intr);
      break;
   case nir_intrinsic_shuffle: {
      nir_def *base = nir_iand_imm(b, nir_load_subgroup_invocation(b),
                                   ~(HALF_SUBGROUP_SIZE - 1));
      nir_def *id = nir_iand_imm(b, intr->src[1].ssa, HALF_SUBGROUP_SIZE - 1);
      res = nir_shuffle(b, intr->src[0].ssa, nir_ior(b, base, id));
      break;
   }
   case nir_intrinsic_reduce:
   case nir_intrinsic_rotate: {
      unsigned cluster_size = nir_intrinsic_cluster_size(intr);
      if (cluster_size && cluster_size <= HALF_SUBGROUP_SIZE)
         return false;
      nir_intrinsic_set_cluster_size(intr, HALF_SUBGROUP_SIZE);
      return true;
   }
   default:
      /* Relative shuffles and quad operations never leave the half for
       * defined results.
       */
      return false;
   }

   nir_def_replace(&intr->def, res);
   return true;
}

bool
ir3_nir_lower_half_subgroups(nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir, lower_half_subgroup_intrinsic,
                                              nir_metadata_control_flow, NULL);

   /* Subgroup intrinsics now refer to the whole wave. */
   nir->info.api_subgroup_size = 2 * HALF_SUBGROUP_SIZE;
   nir->info.max_subgroup_size = 2 * HALF_SUBGROUP_SIZE;
   nir->info.min_subgroup_size = 2 * HALF_SUBGROUP_SIZE;

   return progress;
}
