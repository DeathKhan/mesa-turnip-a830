# Mesa Turnip A830 (OOT-fix17)

Custom Mesa 27.0-devel Turnip Vulkan driver for **Qualcomm Adreno 830 (Snapdragon 8 Elite)**, tuned for **nup2android** (including *The Legend of Zelda: Ocarina of Time* Switch 2 Edition running at locked 40 fps in Kokiri Village and 60 fps in interiors on the AYN Odin 3 with zero visual cuts).

## Base & Commits
- Base: upstream `mesa/mesa@d4d193a299525fa9b417120746bcd7f8af8b8407`
- All custom optimizations are opt-in via `IR3_X_*` / `TU_X_*` environment variables and hashed into the Turnip pipeline cache UUID (`tu_device.cc`).

## Key Adreno 830 Optimizations (`OOT-fix10..fix17`)
- **`IR3_X_EARLY_PREAMBLE_FS=2`**: Guarantees hardware `early_preamble` on fragment shaders (preamble capped at `<= 250` instructions) for lower draw overhead and power.
- **`IR3_X_WAVE_OPT=2`**: Zero-spill monotonic wave-occupancy optimization (retries pressure-aware scheduling and constant rematerialization only when `max_waves` strictly increases with `STP==0 && LDP==0`).
- **`IR3_X_UBO_CONST_KEEP=1`**: Preserves UBO-to-constant-file promotion under `IR3_X_GFX_NOPREAMBLE=1`.
- **`IR3_X_FTZ_ELIDE=1`**: Elides redundant Maxwell FP32 subnormal-to-zero guards (Adreno 830 flushes FP32 denorms natively).
- **`IR3_X_PRIVATE_LDS=1`**: Promotes provably thread-private, zero-barrier shared memory (`local_invocation_index * stride`) to SSA variables and clears `shared_size = 0` (eliminating 18 KB LDS occupancy cap on froxel compute).
- **`IR3_X_SQRT_FROM_RSQ=1`**: Eliminates redundant same-block `cat4 fsqrt(x)` SFUs whenever `frsq(x)` is already computed (NaN-free across all inputs including `0.0`).
- **`IR3_X_BYTE_REPACK=1`**: Bit-exact 32-bit byte-provenance collapse for Maxwell `PRMT` byte-reassembly chains.
- **`IR3_X_DIVLOD_DEDUP=2`, `IR3_X_CUBEMAP_FUSE=1`, `IR3_X_3D_LOD0=1`, `IR3_X_UBO_ALIGN=1`, `IR3_X_UBO_COALESCE=1`, `IR3_X_SUBWARP_REDUCE=1`, `IR3_X_SUBWARP_SHFL=1`**: Targeted IR3/NIR passes for Maxwell-translated Switch 2 shaders on Adreno 830.

## Prebuilt Android Driver
Download `libvulkan_freedreno.so` or `turnip-a830-oot-fix17-adrenotools.zip` from the [Releases](https://github.com/DeathKhan/mesa-turnip-a830/releases) page, or use [DeathKhan/nup2android](https://github.com/DeathKhan/nup2android) which bundles this driver automatically.

## License
MIT / Mesa licenses — see `docs/license.rst`.
