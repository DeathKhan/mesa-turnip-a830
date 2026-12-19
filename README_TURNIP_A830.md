# Mesa Turnip A830 (OOT-fix19)

Custom Mesa 27.0-devel Turnip Vulkan driver for **Qualcomm Adreno 830 (Snapdragon 8 Elite)**, tuned for **nup2android** (including *The Legend of Zelda: Ocarina of Time* Switch 2 Edition at locked 40 fps in Kokiri Village and 60 fps in interiors, plus Donkey Kong Bananza, Super Mario Odyssey, Switch 2 Welcome Tour, Pokémon Legends: Arceus, Breath of the Wild, Tears of the Kingdom, Kirby, Animal Crossing, and Tomodachi Life on the AYN Odin 3 with zero visual cuts).

## Base & Commits
- Base: upstream `mesa/mesa@d4d193a299525fa9b417120746bcd7f8af8b8407`
- All custom compiler optimizations are opt-in via `IR3_X_*` / `TU_X_*` environment variables and hashed into the Turnip pipeline cache UUID (`tu_device.cc`).

## What is new in `OOT-fix19` (`v1.2.0-oot-fix19`)
- **Command-stream BO retention (`tu_cs.h` / `tu_cs.cc`)**: Retains command-stream BOs across `tu_cs_reset()` (with 128-recording idle decay, ported from `bmdhacks/armsx2-turnip`), eliminating per-frame kernel page faults on heavy >4 MiB command streams.
- **Non-root KGSL power constraints (`tu_knl_kgsl.cc`)**: Requests `KGSL_CONTEXT_PWR_CONSTRAINT` (with automatic fallback) when creating the KGSL submit queue, and exports `tu_x_set_pwr_constraint(VkQueue, uint32_t level)` so non-root Android 14–16 hosts (`nup2android v1.3.0+`) can set GPU clock floors/boost via `KGSL_PROP_PWR_CONSTRAINT` where SELinux blocks `KGSL_PROP_PWRCTRL`.
- **ARMv8.6-A + Full-LTO Android build**: Built with `-O3 -march=armv8.6-a+fp16+dotprod -mtune=cortex-x4 -fno-plt -fno-rtti -flto=full -Wl,-O3,--lto-O3,-Bsymbolic-functions,--gc-sections,--as-needed`. Measured in OoT Kokiri Village (1,509 draws/frame, AYN Odin 3): Turnip recorder thread CPU dropped **4.17–4.20 ms → 3.91–3.96 ms (-6.5%)**, replay **6.03–6.43 ms → 5.61–6.00 ms**, and NVN submit+present p95 **19.0–20.4 ms → 15.0–17.4 ms**.

## Key Adreno 830 Compiler Optimizations (`OOT-fix10..fix17`)
- **`IR3_X_EARLY_PREAMBLE_FS=2`**: Guarantees hardware `early_preamble` on fragment shaders (preamble capped at `<= 250` instructions) for lower draw overhead and power.
- **`IR3_X_WAVE_OPT=2`**: Zero-spill monotonic wave-occupancy optimization (retries pressure-aware scheduling and constant rematerialization only when `max_waves` strictly increases with `STP==0 && LDP==0`).
- **`IR3_X_UBO_CONST_KEEP=1`**: Preserves UBO-to-constant-file promotion under `IR3_X_GFX_NOPREAMBLE=1`.
- **`IR3_X_FTZ_ELIDE=1`**: Elides redundant Maxwell FP32 subnormal-to-zero guards (Adreno 830 flushes FP32 denorms natively).
- **`IR3_X_PRIVATE_LDS=1`**: Promotes provably thread-private, zero-barrier shared memory (`local_invocation_index * stride`) to SSA variables and clears `shared_size = 0`.
- **`IR3_X_SQRT_FROM_RSQ=1`**: Eliminates redundant same-block `cat4 fsqrt(x)` SFUs whenever `frsq(x)` is already computed (NaN-free across all inputs including `0.0`).
- **`IR3_X_BYTE_REPACK=1`**: Bit-exact 32-bit byte-provenance collapse for Maxwell `PRMT` byte-reassembly chains.
- **`IR3_X_DIVLOD_DEDUP=2`, `IR3_X_CUBEMAP_FUSE=1`, `IR3_X_3D_LOD0=1`, `IR3_X_UBO_ALIGN=1`, `IR3_X_UBO_COALESCE=1`, `IR3_X_SUBWARP_REDUCE=1`, `IR3_X_SUBWARP_SHFL=1`**: Targeted IR3/NIR passes for Maxwell-translated Switch / Switch 2 shaders on Adreno 830.

## Prebuilt Android Driver
Download `libvulkan_freedreno.so` or `turnip-a830-oot-fix18-adrenotools.zip` from the [Releases](https://github.com/DeathKhan/mesa-turnip-a830/releases) page, or use [DeathKhan/nup2android](https://github.com/DeathKhan/nup2android) which bundles this driver automatically.

## License
MIT / Mesa licenses — see `docs/license.rst`.
