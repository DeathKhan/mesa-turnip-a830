/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * SPDX-License-Identifier: MIT
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 */

#ifndef TU_COMMON_H
#define TU_COMMON_H

#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tuple>
#ifdef HAVE_VALGRIND
#include <memcheck.h>
#include <valgrind.h>
#define VG(x) x
#else
#define VG(x) ((void)0)
#endif

#undef MESA_LOG_TAG
#define MESA_LOG_TAG "TU"

#include "fd6_hw.h"
#include "perfcntrs/freedreno_perfcntr.h"

#include <vulkan/vk_icd.h>
#include <vulkan/vulkan.h>

#include "c11/threads.h"
#include "util/bitscan.h"
#include "util/detect_os.h"
#include "util/list.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/perf/cpu_trace.h"
#include "util/perf/u_trace.h"
#include "util/rounding.h"
#include "util/sparse_array.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/xmlconfig.h"
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_debug_report.h"
#include "vk_device.h"
#include "vk_dispatch_table.h"
#include "vk_drm_syncobj.h"
#include "vk_extensions.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_instance.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_physical_device.h"
#include "vk_pipeline_cache.h"
#include "vk_queue.h"
#include "vk_sync.h"
#include "vk_sync_timeline.h"
#include "wsi_common.h"

#include "common/freedreno_common.h"
#include "common/freedreno_dev_info.h"
#include "fdl/freedreno_layout.h"
#include "ir3/ir3_compiler.h"
#include "ir3/ir3_shader.h"
#include "tu_entrypoints.h"

#define MAX_VBS 32
#define MAX_VERTEX_ATTRIBS 32
#define MAX_RTS 8
#define MAX_VSC_PIPES 32
#define MAX_VIEWPORTS 16
#define MAX_VIEWPORT_SIZE (1 << 14)
#define MAX_SCISSORS 16
#define MAX_DISCARD_RECTANGLES 4
#define MAX_PUSH_CONSTANTS_SIZE 256
#define MAX_PUSH_DESCRIPTORS 32
#define MAX_DYNAMIC_UNIFORM_BUFFERS 16
#define MAX_DYNAMIC_STORAGE_BUFFERS 24
#define MAX_DYNAMIC_BUFFERS_SIZE                                             \
   (MAX_DYNAMIC_UNIFORM_BUFFERS + 2 * MAX_DYNAMIC_STORAGE_BUFFERS) *         \
   FDL6_TEX_CONST_DWORDS

/* (nx2android) Fixed dynamic-descriptor slots: every set owns
 * TU_X_DYN_SLOT_DESCS descriptors of the reserved set at set * slot, so a
 * shader compiled against a layout with NULL earlier sets (independent
 * sets, pipeline libraries) knows its offsets at compile time and never
 * takes the dynamic-offsets driver UBO path.  TU_X_DYN_SLOTS=0 turns it off.
 */
#define TU_X_DYN_SLOT_DESCS 24
#define TU_X_DYN_SLOT_BYTES (TU_X_DYN_SLOT_DESCS * 4 * FDL6_TEX_CONST_DWORDS)
#ifdef __cplusplus
extern "C" {
#endif
PUBLIC unsigned tu_x_dyn_slots(void);
/* 1: a geometry shader's memory writes run once per primitive (ir3_nir_lower_gs,
 * lower_gs_writes_once), so an application needs no claim of its own to keep
 * them from repeating; 0 with TU_X_GS_STORES_ALL=1.
 */
PUBLIC unsigned tu_x_gs_once(void);
/* TU_X_DRAWID_DESC=1 (read once): a graphics shader reads its dynamic
 * descriptors at "slot + draw number * TU_X_DYN_AREA_DESCS", so the draws of
 * one multi-draw (CP_DRAW_INDIRECT_MULTI gives each its number) can have
 * different uniform and storage buffers: the dynamic descriptors of draw n
 * are the n-th area of the upload. A plain draw is draw 0, as before. The
 * number reaches the fragment shader as a flat varying (VARYING_SLOT_VAR31),
 * through a geometry shader where there is one. Sets up to
 * TU_X_DYN_AREA_SETS - 1 only.
 */
#define TU_X_DYN_AREA_SETS 4
#define TU_X_DYN_AREA_DESCS (TU_X_DYN_AREA_SETS * TU_X_DYN_SLOT_DESCS)
PUBLIC unsigned tu_x_drawid_desc(void);
/* Uniform buffers by GPU address, as NVN binds them: each entry replaces the
 * dynamic uniform buffer descriptor of `binding` in the set bound at `set`
 * of the graphics bind point with (iova, range). Nothing is allocated or
 * copied here; the next draw uploads the dynamic descriptors once. A later
 * vkCmdBindDescriptorSets of that set puts the set's own descriptors back, so
 * the caller sends its buffers again after it. Needs the fixed dynamic slots
 * (tu_x_dyn_slots() != 0).
 */
/* TU_X_UBO_STATE=1 (the environment; with it the shaders differ, so it is in
 * the cache UUID): a dynamic uniform buffer is not read through the bindless
 * dynamic descriptors but through the stage's own uniform buffer state, one
 * entry of base and size that CP_LOAD_STATE6 sets (as the driver's parameter
 * buffers are). tu_x_dyn_ubos then keeps the addresses per set and binding,
 * and a draw whose buffers moved writes five words a buffer and stage into
 * the draw stream: no descriptor area, no new bindless base. It is what NVN's
 * BindUniformBuffer is on its GPU, and the form a draw's packets must have to
 * be written before the driver sees the draw.
 */
#define TU_X_UBO_DRAW_STATE 32 /* late group, requires GPUs with 64 groups */
#define TU_X_UBO_SLOTS 16      /* by-address buffers a shader stage can have, of each kind below */
/* Which register of the API the host translates (NVN's uniform buffer
 * bindings, 0-15 a stage) each dynamic uniform buffer binding of a set
 * layout is: chained to VkDescriptorSetLayoutCreateInfo. Such a binding's
 * index in the stage's uniform buffer state is then 1 + its register,
 * whatever the shader: a bind of a register is one state entry, written
 * without knowing the program (tu_x_enc_draw). The other dynamic uniform
 * buffers of a set follow, from 1 + TU_X_UBO_SLOTS, by their rank.
 */
#define TU_X_STYPE_UBO_REGS 1000990001
struct tu_x_ubo_regs {
   VkStructureType sType;
   const void *pNext;
   uint32_t n;
   uint8_t binding[32];
   uint8_t reg[32];
};
#define TU_X_UBO_BINDINGS 64   /* bindings of a set that can be one */
#define TU_X_UBO_MARK 0x7e     /* (tu_shader.cc: in place of the set, in a resource index) */
PUBLIC unsigned tu_x_ubo_state(void);
struct tu_x_ubo {
   uint64_t iova;
   uint32_t binding;
   uint32_t range;
};
PUBLIC void tu_x_dyn_ubos(VkCommandBuffer cb, uint32_t set, uint32_t count,
                          const struct tu_x_ubo *ubos);
/* Graphics descriptor bind for immutable native stage sets. Arguments obey
 * vkCmdBindDescriptorSets requirements. The caller guarantees descriptor-set
 * contents have not changed since their last bind; a same-handle descriptor
 * update requires a canonical bind first. By-address UBO overrides are reset
 * as in a canonical bind, so tu_x_dyn_ubos / tu_x_draw must follow when used.
 * Returns 1 after an address-only bind, or 0 after a complete canonical bind
 * when the fast-path conditions do not hold. Both return values perform the
 * bind: never retry it. Descriptor uploads and deferred draw-state groups are
 * unchanged. This entry point neither retains arguments nor submits work.
 */
PUBLIC uint32_t tu_x_bind_offsets(VkCommandBuffer cb, VkPipelineLayout layout,
                                 uint32_t first_set, uint32_t set_count,
                                 const VkDescriptorSet *sets,
                                 uint32_t offset_count, const uint32_t *offsets);
/* A draw as NVN makes it: what changed since the draw before is the uniform
 * buffers (GPU addresses, per set, as tu_x_dyn_ubos takes them), the vertex
 * buffers, the index buffer and the draw's range. The pipeline, the sets and
 * the dynamic state are the ones bound. One entry instead of the binds and
 * the draw call; `size` is sizeof(struct tu_x_draw), checked.
 */
struct tu_x_draw {
   uint32_t size;
   uint32_t n_sets;
   struct {
      uint32_t set, n;
      struct tu_x_ubo e[16];
   } u[3];
   uint32_t n_vb, indexed;
   struct {
      VkBuffer buf;
      VkDeviceSize off;
      uint32_t binding, pad;
   } vb[4];
   VkBuffer ib;
   VkDeviceSize ib_off;
   uint32_t index_type; /* VkIndexType */
   uint32_t count, instances, first;
   int32_t vertex_offset;
   uint32_t first_instance;
};
PUBLIC void tu_x_draw(VkCommandBuffer cb, const struct tu_x_draw *d);
/* A draw's own packets, written before the driver sees the draw (with
 * TU_X_UBO_STATE; NVN's recorded commands are the GPU's own, and this is
 * the same for the Adreno): the uniform buffers that moved, as the stage's
 * state entries; the vertex buffers that moved; the draw's base vertex and
 * instance; the draw. Nothing in them refers to a command buffer, so a
 * thread that records NVN commands can write them into memory the GPU
 * reads (tu_x_enc_draw, a pure function of its arguments), and a command
 * buffer later calls a run of them where the draw before left the
 * pipeline and every other state bound. tu_x_words merges these deltas into
 * complete draw states so skipped draws cannot discard inherited bindings.
 */
struct tu_x_enc {
   uint32_t n_ubo;
   struct {
      uint8_t stage;   /* 0 vertex, 1 fragment, 2 geometry */
      uint8_t idx;     /* its index in the stage's uniform buffer state:
                        * 1 + its rank among the set's dynamic uniform
                        * buffers by binding number */
      uint16_t pad;
      uint32_t range;
      uint64_t iova;
   } ubo[32];
   uint32_t n_vb;
   struct {
      uint32_t binding, pad;
      uint64_t iova, size;
   } vb[8];
   uint32_t topology;     /* VkPrimitiveTopology */
   uint32_t gs;           /* the program has a geometry stage */
   uint32_t indexed;
   uint32_t index_type;   /* VkIndexType */
   uint64_t index_iova;
   uint32_t max_index_count;
   uint32_t count, instances, first;
   int32_t vertex_offset;
   uint32_t first_instance;
};
/* -> the words written at dst (GPU address iova), 0 when cap is too small
 * or the draw cannot be written this way
 */
PUBLIC uint32_t tu_x_enc_draw(VkDevice device, uint32_t *dst, uint32_t cap,
                              uint64_t iova, const struct tu_x_enc *e);
/* Prototype limitation: opaque GPU-address runs cannot supply the CPU shadow
 * needed to merge incremental bindings into complete draw states. This entry
 * returns false without changing any state; callers must use tu_x_words or
 * issue the draw through the ordinary path.
 */
PUBLIC bool tu_x_run(VkCommandBuffer cb, uint64_t iova, uint32_t dwords,
                     uint32_t ndraws);
/* Accepts the encoder's packets kept in CPU memory. ndraws is 0 for a
 * bind-only prefix or 1 for one complete draw; other values are refused.
 * Binding deltas are merged into a complete late draw-state snapshot and the
 * original draw packet is copied. The input needs no GPU address of its own.
 */
/* init_at: where in them the draw's first word is (its geometry stage bit
 * is the bound program's to say, which whoever wrote them may not have
 * known); >= dwords: left as written.
 */
PUBLIC bool tu_x_words(VkCommandBuffer cb, const uint32_t *words,
                       uint32_t dwords, uint32_t ndraws, uint32_t init_at);
/* The command words recorded into a command buffer so far: its main, draw
 * and state streams. For measuring what a sequence of calls costs the
 * GPU's command processor.
 */
PUBLIC uint64_t tu_x_cmd_dwords(VkCommandBuffer cb);

/* Retained immediate graphics chunks, A8xx/sysmem/bindless prototype.
 * Begin diverts fresh command/constant arenas and returns NULL without effects
 * when ineligible. The caller records only state and direct graphics draws,
 * pins all pipelines, shader code, nonzero descriptor sets and referenced
 * resources, and keys reuse by inherited state and resource generations.
 * Set zero is inherited from `table` on every execution and must be non-NULL
 * when used. Set zero must not contain dynamic buffers or inline uniforms;
 * shaders which bake bindless base addresses into constants cannot be cached.
 * End always restores the command buffer and executes the capture once:
 * 1 = reusable, 0 = temporary (still retain through its submission fence),
 * -1 = command buffer error. Execute returns 0 without effects on incompatible
 * entry/renderpass state, 1 on success, -1 on allocation failure. After either
 * call the caller must fully rebind its canonical state before ordinary draws.
 * Active occlusion queries are supported: BeginQuery/EndQuery and reset/copy
 * operations remain outside capture. Reuse requires the same active-query
 * boolean because it affects early/late Z state. Query addresses and snapshots
 * are never retained. Other active query types remain unsupported.
 * There is no nested capture. Destroy only after every referencing submission
 * has completed, including the initial End submission, and no recorded command
 * buffer referencing it will be submitted again. Resetting the source
 * command buffer does not invalidate a chunk. No resource ownership transfers.
 */
/* Cheap command-buffer-state preflight; no command or allocation effects.
 * DM_VK_NATIVE_CACHE enables power-of-two eligibility reason counters. */
PUBLIC int tu_x_chunk_supported(VkCommandBuffer cb);
PUBLIC void *tu_x_chunk_begin(VkCommandBuffer cb);
PUBLIC int tu_x_chunk_end(VkCommandBuffer cb, void *chunk, VkDescriptorSet table);
PUBLIC int tu_x_chunk_execute(VkCommandBuffer cb, void *chunk, VkDescriptorSet table);
PUBLIC uint64_t tu_x_chunk_bytes(void *chunk);
PUBLIC void tu_x_chunk_destroy(VkDevice device, void *chunk);

/* TU_X_STORES_EARLYZ=1: a fragment shader that stores to memory keeps early
 * depth and LRZ (decided at the draw, so cached shaders follow it too). For
 * applications whose only fragment stores are bookkeeping that hidden pixels
 * need not do, as nx2android's texture pool read marks. */
bool tu_x_lazy_safe(void);   /* safe-constlen variants compiled at their first link (tu_device.cc) */
bool tu_x_gfx_no_preamble(void);   /* graphics shaders without a preamble (tu_device.cc) */
bool tu_x_gfx_auto_preamble(void);   /* ... unless it hoists enough work (tu_device.cc) */
bool tu_x_stores_earlyz(void);
/* nx2android TU_X_SYSLRZ / TU_X_SYSLRZ_FB / TU_X_LRZ_CNTL_RESET / TU_X_STENCIL_TOGGLE (tu_lrz.cc, tu_cmd_buffer.cc) */
int tu_x_env_int(const char *name, int def);
bool tu_x_syslrz(void);   /* slot size in bytes, 0 when off */
#ifdef __cplusplus
}
#endif

#define TU_MAX_VIS_STREAMS 4

/* With dynamic rendering, input attachment indices are shifted by 1 and
 * attachment 0 is used for input attachments without an InputAttachmentIndex
 * (which can only be depth/stencil).
 */
#define TU_DYN_INPUT_ATT_OFFSET 1

#define SAMPLE_LOCATION_MIN 0.f
#define SAMPLE_LOCATION_MAX 0.9375f

#define TU_MAX_DRM_DEVICES 8
#define MAX_VIEWS 6
#define MAX_HW_SCALED_VIEWS 6
#define MAX_BIND_POINTS 2 /* compute + graphics */
#define TU_D3D12_MAX_TEXEL_BUFFER_ELEMENTS ((1u << 29u) - 1u)
#define TU_TEXEL_BUFFER_MAX_WIDTH (1u << 14)
#define TU_TEXEL_BUFFER_MAX_HEIGHT (1u << 14)
#define TU_D3D12_MAX_STORAGE_BUFFER_RANGE_BYTES ((1u << 31u) - 1u)
/* We use ldc for uniform buffer loads, just like the Qualcomm driver, so
 * expose the same maximum range.
 * TODO: The SIZE bitfield is 15 bits, and in 4-dword units, so the actual
 * range might be higher.
 */
#define MAX_UNIFORM_BUFFER_RANGE 0x10000

/* Use the minimum maximum to guarantee that it can always fit in the safe
 * const file size, even with maximum push constant usage and driver params.
 */
#define MAX_INLINE_UBO_RANGE 256
#define MAX_INLINE_UBOS 4

#define A6XX_TEX_SAMP_DWORDS 4

/* We sample the fragment density map on the CPU, so technically the
 * minimum/maximum texel size is arbitrary. However sizes smaller than the
 * minimum tile width alignment of 32 are likely pointless, so we use that as
 * the minimum value. For the maximum just pick a value larger than anyone
 * would reasonably need.
 */
#define MIN_FDM_TEXEL_SIZE_LOG2 5
#define MIN_FDM_TEXEL_SIZE (1u << MIN_FDM_TEXEL_SIZE_LOG2)
#define MAX_FDM_TEXEL_SIZE_LOG2 10
#define MAX_FDM_TEXEL_SIZE (1u << MAX_FDM_TEXEL_SIZE_LOG2)

/* This granularity is arbitrary, but there are two competing concerns here:
 * 
 * - The fragment area has to always divide the offset, and we don't want the
 *   fragment area changing with the offset, so we have to clamp the fragment
 *   area to this granularity. Therefore larger granularities lead to lower
 *   minimum resolution.
 * - The larger the offset granularity, the choppier the motion is.
 *
 * Choose 8 as a compromise between the two.
 */
#define TU_FDM_OFFSET_GRANULARITY 8

enum tu_predicate_bit {
   TU_PREDICATE_LOAD_STORE = 0,
   TU_PREDICATE_PERFCNTRS = 1,
   TU_PREDICATE_CB_ENABLED = 2,
   TU_PREDICATE_VTX_STATS_RUNNING = 3,
   TU_PREDICATE_VTX_STATS_NOT_RUNNING = 4,
   TU_PREDICATE_FIRST_TILE = 5,
   TU_PREDICATE_SUBSAMPLED_FAST_STORE = 6,
   TU_PREDICATE_SUBSAMPLED_NO_FAST_STORE = 7,
   TU_PREDICATE_NON_SUBSAMPLED_FAST_STORE = 8,
   TU_PREDICATE_NON_SUBSAMPLED_NO_FAST_STORE = 9,
   TU_PREDICATE_MESH_TASK = 10,
   TU_PREDICATE_MESH = 11,
};

/* Onchip timestamp register layout. */
enum tu_onchip_addr {
   /* Registers 0-7 are defined by firmware to be shared between BR/BV.
    */

   /* See tu7_emit_concurrent_binning */
   TU_ONCHIP_CB_BR_TIMESTAMP,
   TU_ONCHIP_CB_BV_TIMESTAMP,
   TU_ONCHIP_CB_BV_DETERMINATION_FINISHED_TIMESTAMP,
   TU_ONCHIP_CB_BV_DISABLED_TIMESTAMP,
   TU_ONCHIP_BARRIER,
   TU_ONCHIP_CB_RESLIST_OVERFLOW,

   TU_ONCHIP_BR_U_TRACE_BARRIER,
   TU_ONCHIP_BV_U_TRACE_BARRIER,

   /* Registers 8-15 are defined by firmware to be split between BR and BV.
    * Each has their own copy.
    */
};

struct tu_rect2d_float {
   float x_start, y_start;
   float x_end, y_end;
};


#define TU_GENX(FUNC_NAME) FD_GENX(FUNC_NAME)

#define TU_CALLX(device, thing) FD_CALLX((device)->physical_device->info, thing)

/* vk object types */
struct tu_buffer;
struct tu_buffer_view;
struct tu_cmd_buffer;
struct tu_cmd_pool;
struct tu_descriptor_pool;
struct tu_descriptor_set;
struct tu_descriptor_set_layout;
struct tu_descriptor_update_template;
struct tu_device;
struct tu_device_memory;
struct tu_event;
struct tu_framebuffer;
struct tu_image;
struct tu_image_view;
struct tu_instance;
struct tu_physical_device;
struct tu_pipeline_layout;
struct tu_query_pool;
struct tu_queue;
struct tu_render_pass;
struct tu_sampler;

struct breadcrumbs_context;
struct tu_bo;
struct tu_cs;
struct tu_cs_entry;
struct tu_suballoc_bo;
struct tu_suballocator;
struct tu_subpass;
struct tu_u_trace_submission_data;

/* Helper for iterating over layers of an attachment that handles both
 * multiview and layered rendering cases.
 */
#define for_each_layer(layer, layer_mask, layers) \
   for (uint32_t layer = 0; \
        layer < ((layer_mask) ? (util_logbase2(layer_mask) + 1) : (layers)); \
        layer++) \
      if (!(layer_mask) || ((layer_mask) & BIT(layer)))

#endif /* TU_COMMON_H */
