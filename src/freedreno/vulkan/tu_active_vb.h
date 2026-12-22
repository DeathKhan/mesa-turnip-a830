/* SPDX-License-Identifier: MIT */
#pragma once

#include <stdbool.h>
#include <stdint.h>

/* No input metadata, an empty layout, or a reference beyond the bound
 * range takes the original full path. Keep actual slot IDs for sparse input.
 */
static inline uint32_t
tu_active_vb_mask(uint32_t bound, uint32_t active)
{
   return active && !(active & ~bound) ? active : bound;
}

/* Pipeline switches can expose a previously unused binding even without
 * another vkCmdBindVertexBuffers. A saved superset is already sufficient.
 */
static inline bool
tu_active_vb_rebuild(uint64_t iova, uint32_t saved, uint32_t need)
{
   return !iova || (need & ~saved);
}
