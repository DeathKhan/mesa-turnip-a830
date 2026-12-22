/* SPDX-License-Identifier: MIT */
#include "../tu_active_vb.h"
#include <stdio.h>

#define CHECK(c) do { if (!(c)) { \
   fprintf(stderr, "line %d: %s\n", __LINE__, #c); return 1; \
} } while (0)

int
main(void)
{
   /* Sparse and high slot numbers are hardware register indices. */
   CHECK(tu_active_vb_mask(UINT32_MAX, 0x80010001u) == 0x80010001u);
   CHECK(tu_active_vb_mask(0x1ffffu, 0x10001u) == 0x10001u);
   CHECK(tu_active_vb_mask(0x1fu, 0x21u) == 0x1fu);
   CHECK(tu_active_vb_mask(0x1fu, 0) == 0x1fu);
   CHECK(tu_active_vb_mask(0, UINT32_MAX) == 0);

   /* The next pipeline may expose slots that were previously unused.
    * Model draws in which no buffer is rebound, followed by a rebind
    * that invalidates the snapshot despite unchanged pipeline inputs.
    */
   for (unsigned saved = 0; saved < 256; ++saved) {
      for (unsigned used = 1; used < 256; ++used) {
         const unsigned need = tu_active_vb_mask(255, used);
         CHECK(need == used);
         CHECK(tu_active_vb_rebuild(0, saved, need));
         CHECK(tu_active_vb_rebuild(1, saved, need) == ((saved & used) != used));
      }
   }
   return 0;
}
