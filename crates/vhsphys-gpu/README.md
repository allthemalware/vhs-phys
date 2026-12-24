# vhsphys-gpu

GPU compute kernels and VRAM-resident playback pipeline primitives for `vhsphys-core`.

`vhsphys-gpu` provides hardware-verified WebGPU (`wgpu` 30 / WGSL) implementations of the core DSP, head playback, and deck-electronics kernels, checked for numerical parity against the CPU reference functions in `vhsphys-core`. Default context creation (`Gpu::new`) requires no optional `wgpu` features, uses zero `f64` inside WGSL, avoids decoupled look-back, and stays within `wgpu::Limits::default()` buffer and `16,384`-byte workgroup storage bounds up to `MAX_LEN = 4_194_304` (`1 << 22`) samples per dispatch.

## Building, Testing, and Benchmarking

Run all commands from `crates/vhsphys-gpu/`:

```sh
cargo build --release
VHSGPU_REQUIRE_ADAPTER=1 cargo test --release -- --nocapture --test-threads=1
cargo clippy --release --all-targets -- -D warnings
cargo run --release --example bench
VHSGPU_REQUIRE_ADAPTER=1 cargo run --release --example bench_phase2
```

By default, tests skip with a printed notice if no hardware adapter is available. Setting `VHSGPU_REQUIRE_ADAPTER=1` turns a missing hardware adapter into a test failure, and `VHSGPU_ALLOW_SOFTWARE=1` opts in to CPU/software Vulkan adapters such as `llvmpipe`. Full suite validation runs `63` tests (`2` library unit tests plus `61` hardware tests across `11` integration test binaries: `agc_doc`, `boxcar`, `deck_ops`, `discriminator`, `fir`, `iir`, `interference`, `phase2_chain`, `playback`, `pulse`, and `sub_deemphasis`). End-to-end `Session` and `Chain` integration via `GpuPlaybackAccel` is selectable in `vhsphys-cli` with `--backend <auto|cpu|gpu>`.

## Kernel Designs

**`Fir` (`src/fir.rs`, `src/shaders/fir_tiled.wgsl`)**
Tiled centred convolution for odd tap counts `1..=511` (`Fir::new`, `Fir::encode`, `Fir::run`). Each workgroup of 256 threads loads a 256-sample output tile plus symmetric `(L - 1) / 2` edge-clamped halos (up to 766 floats) into workgroup memory, then accumulates the tap dot product in `f32` matching `vhsphys_core::dsp::fir_centred`.

**`IirCascade` (`src/iir.rs`, `src/shaders/iir_scan.wgsl`)**
Cascaded biquad filters (`Initial::Zero`, `Initial::Settled(f64)`, explicit `SectionState` continuation via `encode_with_state*`, and zero-sync on-GPU settling via `encode_settled_from*` reading `scalar_buf[scalar_index]`) evaluated via a three-dispatch reduce-then-scan affine state-space prefix scan. Sections are partitioned into fused `S = 2` block-lower-triangular pairs plus at most one `S = 1` remainder, sharing a reusable `IirWorkspace`. `local_scan` and `finalize` use coalesced `(BLOCK_K + 1)`-padded LDS tile staging (`WG_SIZE = 128`, `BLOCK_K = 16`, `TILE_STRIDE = 17`) aliased with double-buffered SoA Hillis-Steele scans (`8,704 B <= 16,384 B` LDS), followed by single-workgroup `wg_scan` across host-precomputed `A^(16 * 2^p)` powers. Coefficients, states, and scan combines execute in compensated double-`f32` (`vec2<f32>` hi+lo pairs) using guarded Knuth `two_sum` (`params.zero_mask = 0u` XOR) and Veltkamp 12-bit splitting.

**`PulseRenderer` (`src/pulse.rs`, `src/shaders/pulse_gather.wgsl`)**
Lorentzian pulse superposition (`out[i] += c / (h^2 + x^2)`) by tiled spatial gather (`WG_SIZE = 128`). The host splits `shift`, each `Transition.t`, `h0`, and `1 / um_per_sample` into integer plus fractional or `df32` pairs so sub-sample offsets remain accurate past sample 716,625, and precomputes `W = max |warp|` over `ctl.warp`. Each workgroup binary-searches sorted transitions for `tt` in `[tile_a - 57 - W - 1, tile_b + 57 + W + 1]`, streams all candidates through workgroup memory in 128-entry chunks without a fixed candidate cap, interpolates `warp`, `dd`, `mag`, and optional `lateral`, and accumulates relative to integer sample delta `(sample_i - tc_int) - tc_frac`. `PulseRenderer::encode_from_count_buf` reads the transition count directly from a GPU buffer so `RecordKernel` outputs can feed playback without CPU readback.

**`Discriminator` (`src/discriminator.rs`, `src/shaders/discriminator.wgsl`)**
Continuous-time Schmitt limiter and delay-line FM discriminator matching `vhsphys_core::ntsc::electronics::discriminate` for `delay` in `0.5..=16.0` samples (`delay` split into `(delay_int: i32, delay_frac: f32)`). A three-dispatch reduce-then-scan (`limiter_reduce`, `limiter_scan_blocks`, `limiter_resolve` in 1024-sample blocks) scans `(idx << 1) | pol` tags so limiter state holds through dropouts of arbitrary length with `state[0]` set from `x[0] >= 0.0`. `discriminate_integrate` computes `f32` threshold-crossing edge fractions, evaluates each 1/4-sample cell integral in closed form in O(1) handling up to 3 edges per cell (1 undelayed plus up to 2 delayed edges when non-quarter-sample delays straddle a sample boundary, holding pre-`t = 0` delayed state at `state[0]`), and applies the 7-tap `[1, 2, 3, 4, 3, 2, 1] / 16` triangle decimation filter via workgroup shared memory.

**`Boxcar` (`src/boxcar.rs`, `src/shaders/boxcar_scan.wgsl`)**
Moving-average boxcar filter and centred track azimuth smoother (`azimuth_window`, `encode_boxcar*`, `encode_azimuth*`, `encode_azimuth_add*`) matching `vhsphys_core::dsp::boxcar` and `head::azimuth_smooth`. A three-dispatch compensated `df32` reduce-then-scan (`WG_SIZE = 256`, `BLOCK_K = 8`, `TILE_STRIDE = 9`, `13,348 B <= 16,384 B` LDS) eliminates high-DC catastrophic cancellation while keeping `BoxcarWorkspace` to block/workgroup aggregates (`0.84 MiB` PAL, `0.71 MiB` NTSC, `4.03 MiB` at `MAX_LEN`) with no full-length prefix buffer. Handles `w < 2` passthrough, `w > len`, `d = (w - 1) / 2` re-alignment with zero-padded tail, and transparent `src == dst` scratch staging.

**`AgcKernel` and `DocKernel` (`src/agc_doc.rs`, `src/shaders/agc.wgsl`, `src/shaders/doc.wgsl`)**
`AgcKernel` implements feed-forward RF AGC (`encode_with_workspace`, `encode_in_place*`) using a single-workgroup `df32` initial mean reduction over `min(n, 4000)` followed by a 3-dispatch `df32` first-order affine prefix scan (`WG_SIZE = 256`, `BLOCK_K = 8`, `9,216 B` aliased LDS, `AgcWorkspace`) with zero mid-pass CPU readback and no `f32` stalling on long AGC time constants. `DocKernel` decomposes `vhsphys_core`'s dropout compensator into three exact stages using `DocWorkspace`: a 2-dispatch tropical `(max, *)` envelope scan (`env_local_scan -> env_wg_scan`), a 3-dispatch 7-state 21-bit packed FSM function-composition scan (`11,264 B <= 16,384 B` LDS), and a 100%-coalesced `line_len`-strided `1H` recirculation walk (`RECIRC_WG_SIZE = 64`), plus `extract_dropout_bb*` for OS=3 baseband dropout flag reduction.

**`DeckOps` (`src/deck_ops.rs`, `src/shaders/deck_philox.wgsl`, `src/shaders/deck_ops.wgsl`)**
Provides head playback front-end noise and baseband/RF segment plumbing (`6,144 B` LDS in `deck_ops.wgsl`, `0 B` LDS in `deck_philox.wgsl`). Pure-`u32` `Philox-4x32-10` (16-bit half `mul_hi_lo`) feeds unbiased `(0, 1]` Box-Muller Gaussian pairs `(z0, z1)` recomputed in registers across `am_noise` and `head_mix` without an extra `N`-sample noise buffer. Remaining kernels implement `reverse_f32` and `contour_fade_add` (`contour_low_band`), `scale_f32`, `chroma_extract_box3`, `chroma_kill_dropout`, 4-mode single-workgroup `df32` `reduce_stats` (`FirstScalar`, `MeanF32`, `MeanU32Mask`, `RmsF32`), host-folded `prod_to_ire`, `add_scalar_and_decimate3`, and split-phase `(7, 7, 8)` radix `df32` `supply_disturbance` preserving sub-`1e-4` IRE accuracy past global sample `g0 = 10_000_000_000i64`.

**`SubDeemphasisGpu` (`src/sub_deemphasis.rs`, `src/shaders/sub_deemphasis.wgsl`)**
Exact GPU inverse of record sub-emphasis (`LP`, `EP`, `HQ` NTSC/PAL) solving the nonlinear diode-limiter loop (`WG_SIZE = 64`, adaptive `CHUNK_M = 32`-aligned block size keeping active Schwarz workgroups within `<= 80` WGs and `<= 65_535`, e.g., `B = 64` at `65,536`, `B = 160` at `727,545`, `B = 832` at `4,194,304`, with `8,448 B` cooperative `(CHUNK_M + 1)`-padded LDS staging) using NIR XOR-guarded `df32` arithmetic (single-FMA `two_prod`, sloppy `df_add`, `quick_two_sum`, single-division `df_div`, Newton-refined `inverseSqrt` `df_sqrt`, direct `(2*clip*a)/(s + half_c1 + a)` limiter evaluation), mode-specialized compute entry points (`schwarz_s1`, `schwarz_s2`, `schwarz_s1_post`, `schwarz_s2_post`), and adaptive Schwarz overlap-save partitioning. Host setup computes bilinear state-space constants in `f64`, derives the worst-case Jacobian spectral radius `rho_worst` and overlap width `W` (`W = 2,176` for NTSC `LP`, `512` for `EP`, `384` for `HQ`), automatically switches to `sequential_solve` when `!off && (rho_worst >= 1 - 1e-6 || W > 8192)`, and supports zero-sync `encode_settled_from` reading `scalar_buf[scalar_index]`.

**`RfPickupKernel` (`src/interference.rs`, `src/shaders/interference_rf.wgsl`)**
Additive head-lead RF interference (`encode_rf_pickup_add` for `Cw`/`Am`/`Ssb` radio plus phase-cut triac dimmer bursts, `0 B` LDS, `256`-thread workgroups) alongside host `head_signal_gain` for permanent magnet head-core saturation and tape coercivity attenuation. Uses host `i128`/double-double modular phase reduction + `(7, 7, 8)` radix splitting and sparse per-sample dimmer span compaction (zero GPU dispatch when no dimmer ring events intersect `[g0, g0 + len)`).

**`RecordKernel` (`src/record.rs`, `src/shaders/record_track.wgsl`)**
GPU continuous-signal baseband-to-RF track recorder (`RecordConfig`, `RecordWorkspace`) matching `vhsphys_core::record::record_track`. Runs luma/chroma low-pass filtering, optional sub-emphasis, pre-emphasis, FM phase prefix scan, FM high-pass filtering, and hysteresis FSM transition compaction directly into device `GpuTransition` buffers and transition-count buffers for VRAM-resident playback.

**`VramPlaybackEngine` (`src/playback.rs`)**
Complete standard-neutral streaming playback engine (`VideoStandard::{Ntsc, Pal}`, `TapeSpeedMode::{Sp, Lp, Ep}`, optional `SubDeemphasisGpu` and `InterferenceParams`). Owns a 3-slot helical track cache `rf_ring[0..3]` (`track_n.rem_euclid(3)`) with bounded transition/control upload reuse so stepping `field_n -> field_n + 1` reuses tracks `[field_n, field_n + 1]` in VRAM and renders only `field_n + 2`, plus a 5-slot device transition ring `tr_ring[0..5]` (`TR_RING_CAP_ELEMS = 327_680` per slot) linking `RecordKernel` and `PulseRenderer::encode_from_count_buf` in VRAM for baseband-to-playback streaming (`process_segments_from_baseband`). Performs zero-compute 3-slice `copy_buffer_to_buffer` segment stitching into `seg_a`, runs the full RF-to-baseband deck chain without mid-field CPU reads, and overlaps queue execution and host readback via double-buffered `staging[0..2]`. `GpuPlaybackAccel` wraps `VramPlaybackEngine` to implement `PlaybackAccel` for `vhsphys-core` `Session` and `Chain` integration.

## Measured Error Figures

Measured with `VHSGPU_REQUIRE_ADAPTER=1 cargo test --release -- --nocapture --test-threads=1` on `AMD Radeon HD 7800 Series (RADV PITCAIRN)` (Vulkan, `DiscreteGpu`). All `63` tests passed (`2` library unit tests plus `61` hardware tests across `11` suites: `agc_doc`: 5/5, `boxcar`: 5/5, `deck_ops`: 9/9, `discriminator`: 5/5, `fir`: 5/5, `iir`: 8/8, `interference`: 6/6, `phase2_chain`: 3/3, `playback`: 5/5, `pulse`: 3/3, `sub_deemphasis`: 7/7).

The suite has since grown to 121 tests (13 library unit tests and 108 hardware tests across 17 suites: `agc_doc` 5, `boxcar` 5, `camera` 12, `crt` 5, `deck_ops` 9, `decode` 7, `discriminator` 6, `fir` 5, `iir` 8, `interference` 6, `phase2_chain` 3, `playback` 8, `playback_record` 4, `pulse` 3, `record` 7, `session_parity` 8, `sub_deemphasis` 7). On 2026-12-13 all pass, the card's tube scan reading the guard lines as the host's does. The figures below come from the 63-test run above.

### Phase 1 Baseline Kernels

| Kernel | Case (`n = 716,625` unless noted) | Max Abs Error | Max Rel Error | Spec Limit |
| --- | --- | --- | --- | --- |
| `Fir` | `kaiser_1mhz_14m` (`L = 71`) | `0.000e0` | `0.000e0` | `rel <= 1.0e-6` |
| `Fir` | `kaiser_3mhz_43m` (`L = 71`) | `0.000e0` | `0.000e0` | `rel <= 1.0e-6` |
| `Fir` | `identity_1tap` (`L = 1`) | `0.000e0` | `0.000e0` | `rel <= 1.0e-6` |
| `Fir` | `kaiser_511tap` (`L = 511`) | `0.000e0` | `0.000e0` | `rel <= 1.0e-6` |
| `Fir` | `max_len` (`L = 71`, `n = 4,194,304`) | `0.000e0` | `0.000e0` | `rel <= 1.0e-6` |
| `IirCascade` | `first_order_pz_pre` (`Zero` / `Settled`) | `0.000e0` | `0.000e0` | `rel <= 2.0e-5` |
| `IirCascade` | `first_order_pz_de` (`Zero` / `Settled`) | `0.000e0` | `0.000e0` | `rel <= 2.0e-5` |
| `IirCascade` | `butter_lp_4_3mhz` (`Zero` / `Settled`) | `5.960e-8` | `3.598e-8` | `rel <= 2.0e-5` |
| `IirCascade` | `butter_lp_2_1p2mhz` (`Zero` / `Settled`) | `0.000e0` | `0.000e0` | `rel <= 2.0e-5` |
| `IirCascade` | `peaking_3mhz` (`Zero` / `Settled`) | `0.000e0` | `0.000e0` | `rel <= 2.0e-5` |
| `IirCascade` | `butter_hp_2_50khz` (`Zero` / `Settled`) | `1.192e-7` | `8.566e-8` | `rel <= 2.0e-5` |
| `IirCascade` | `butter_lp_4_1mhz_14m` (`Zero` / `Settled`) | `0.000e0` | `0.000e0` | `rel <= 2.0e-5` |
| `IirCascade` | `one_pole_lp_122khz` (`Zero` / `Settled`) | `0.000e0` | `0.000e0` | `rel <= 2.0e-5` |
| `IirCascade` | `one_pole_hp_15hz` (`Zero`) | `1.192e-7` | `6.154e-8` | `rel <= 2.0e-5` |
| `IirCascade` | `one_pole_hp_15hz` (`Settled`) | `1.192e-7` | `6.253e-8` | `rel <= 2.0e-5` |
| `PulseRenderer` | `ntsc_shift0_no_lat` vs `f64` ref (`133,113` tr) | `8.196e-8` | `2.310e-7` | `rel <= 1.0e-5` |
| `PulseRenderer` | `ntsc_shift0_no_lat` vs CPU (`< 512` / `< 65,536` / full) | `5.513e-7` / `8.034e-5` / `3.239e-3` | `1.554e-6` / `2.265e-4` / `9.132e-3` | `1.0e-5` / `3.0e-4` / info |
| `PulseRenderer` | `ntsc_neg_shift_lat` vs `f64` ref (`133,243` tr) | `8.941e-8` | `2.409e-7` | `rel <= 1.0e-5` |
| `PulseRenderer` | `ntsc_neg_shift_lat` vs CPU (`< 512` / `< 65,536` / full) | `3.278e-7` / `7.714e-5` / `2.125e-3` | `8.835e-7` / `2.079e-4` / `5.728e-3` | `1.0e-5` / `3.0e-4` / info |
| `PulseRenderer` | `pal_shift0_lat` vs `f64` ref (`133,113` tr) | `5.960e-8` | `1.901e-7` | `rel <= 1.0e-5` |
| `PulseRenderer` | `pal_shift0_lat` vs CPU (`< 512` / `< 65,536` / full) | `2.533e-7` / `5.335e-5` / `1.760e-3` | `8.079e-7` / `1.701e-4` / `5.615e-3` | `1.0e-5` / `3.0e-4` / info |
| `PulseRenderer` | `pal_neg_shift_no_lat` vs `f64` ref (`133,243` tr) | `7.451e-8` | `2.189e-7` | `rel <= 1.0e-5` |
| `PulseRenderer` | `pal_neg_shift_no_lat` vs CPU (`< 512` / `< 65,536` / full) | `5.066e-7` / `6.352e-5` / `2.150e-3` | `1.488e-6` / `1.866e-4` / `6.314e-3` | `1.0e-5` / `3.0e-4` / info |
| `Discriminator` | `swept_clean` (`delay = 3.0, 2.7, 3.35`) | `2.384e-7` | - | `abs <= 1.0e-5` |
| `Discriminator` | `swept_low_cnr_8db` (`delay = 3.0 / 2.7 / 3.35`) | `2.384e-7` / `2.906e-7` / `2.384e-7` | - | `abs <= 1.0e-5` |
| `Discriminator` | `dropouts_and_0p02_hold` (`delay = 3.0, 2.7, 3.35`) | `2.384e-7` | - | `abs <= 1.0e-5` |
| `Discriminator` | `delay_min_0.5` / `delay_max_16.0` | `2.384e-7` / `2.384e-7` | - | `abs <= 1.0e-5` |
| `Discriminator` | `neg_start` / `zero_start` / sub-`th` (`delay = 3.0, 2.7, 3.35`) | `2.384e-7`..`2.682e-7` | - | `abs <= 1.0e-5` |
| `Discriminator` | `zero_hysteresis` (`th = 0`, `delay = 2.7`) | `2.682e-7` | - | `abs <= 1.0e-5` |
| `Discriminator` | `short_pos` / `short_neg` (`n = 1, 2, 3, 5`) | `0.000e0` | - | `abs <= 1.0e-5` |
| `Discriminator` | `short_pos` / `short_neg` (`n = 1000`, `delay = 3.0, 2.7, 3.35`) | `1.192e-7`..`1.490e-7` | - | `abs <= 1.0e-5` |
| `Discriminator` | `max_len` (`n = 4,194,304`, `delay = 3.35`) | `2.384e-7` | - | `abs <= 1.0e-5` |

### Phase 2 Kernels and Full-Field Integration

| Kernel / Suite | Case | Measured Error / Stats | Limit |
| --- | --- | --- | --- |
| `IirCascade` (Phase 2) | `butter_hp_4_50khz`..`butter_lp_8_4p5mhz` (`716,625`), `eq_peaks_2sec`, `lp6` `MAX_LEN` | `rel = 0.000e0`..`6.380e-8`; `lp6 MAX_LEN = 6.275e-8` | `rel <= 2.0e-5` |
| `IirCascade` (Phase 2) | `settled_from` (`idx=3` / `in[0]`), `with_state` (`split=2049`), `workspace` | `settled_from = 4.336e-9`..`6.492e-8`; `with_state = 0.000e0`..`7.821e-8`; `chain = 8.371e-8` | `rel <= 2.0e-5` |
| `Boxcar` | Width sweep (`1..=n+37`) at `716,625`, `738,465`, `4,194,304` | `abs <= 1.192e-7`, worst `rel = 9.172e-8` | `rel <= 2.0e-6` |
| `Boxcar` | High-DC stress (`100 + 0.5 sin`), `738,465` / `4,194,304` | `w=2` `0.000e0`; `w=15,91,1000` `abs = 7.629e-6`, `rel = 7.605e-8` | `rel <= 2.0e-6` |
| `Boxcar` | `azimuth` (NTSC `738,465` / PAL `874,965`) & `azimuth_add` | `rel = 2.679e-8` / `6.291e-8`; `add = 7.914e-8` | `rel <= 2.0e-6` |
| `AgcKernel` | `agc_ms` `0.2 / 6.0 / 50.0`, slow-TC stall (`50 ms`), `MAX_LEN` PAL | `rel_vs_f64 = 1.361e-7`..`2.231e-7`; slow-TC `1.986e-7` (vs CPU `f32` `1.509e-3`); `MAX_LEN` `1.402e-7` | `rel_vs_f64 <= 1.0e-5` |
| `DocKernel` | 6-line cascade (`rec = 0.85, 1.00`), `MAX_LEN`, chained `Agc -> Doc -> extract_dropout_bb` | `rf_mask` & `bb_dropout` bit-exact; `doc_rel = 0.000e0`; chained `rel_f64 = 6.176e-8`..`2.187e-7` | mask exact; `rel <= 1.0e-6` |
| `DeckOps` | `philox_raw` (`727,545` + wrapped offsets); `am_noise (z0)` & `head_mix (z1)` (`738,465`) | bit-exact vs `u64` ref; `\|mean\| <= 0.00165`, `\|var-1\| <= 0.00175`, `\|skew\| <= 0.00192`, `\|kurt\| <= 0.00370`, `max_acf <= 0.00261`, `corr = -0.00060` | bit-exact; statistical bounds |
| `DeckOps` | `contour_low_band` (`727,545`), `reduce_stats` DC stress, `prod_to_ire`, `supply_disturbance` (`g0 in {-23_205, 0, 716_625, 1e10}`, `MAX_LEN`) | contour `rel = 5.213e-8`; `reduce` DC `0.000e0`; `prod_to_ire` NTSC/PAL `<= 3.052e-5 IRE`; `supply` `2.289e-5 IRE` (`MAX_LEN` tail `0.000e0`) | `<= 1e-5` / `<= 1e-4 IRE` |
| `phase2_chain` | `phase2_process_segment_ntsc_parity` (`N_seg = 727,545`, 1 encoder + 1 readback) | `carrier_err = 0.000e0`, `bb_dropout` exact (`doc_frac = 0.000578`), `luma_max_abs = 4.5776e-5` (`rel = 2.913e-7`), `cunder_max_abs = 2.1830e-6` (`rel = 2.031e-5`) | bit-exact dropout; baseband parity |
| `phase2_chain` | `phase2_process_segment_pal_parity` (`N_seg = 864,045`, 1 encoder + 1 readback) | `carrier_err = 0.000e0`, `bb_dropout` exact (`doc_frac = 0.000489`), `luma_max_abs = 5.1498e-4` (`rel = 4.797e-6`), `cunder_max_abs = 2.2128e-6` (`rel = 1.870e-5`) | bit-exact dropout; baseband parity |
| `phase2_chain` | `phase2_full_render_to_baseband_zero_mid_readback` (NTSC SP `render_rf -> process_segment`) | `carrier = 0.2557`, `sync = -40.22`, `black = 5.46`, `white = 93.04`, `swing = 133.27`, `doc_frac = 0.001001`, 0 NaNs/infs | physical invariants + 0 mid-sync |
| `SubDeemphasisGpu` | `lp` / `ep` / `hq_ntsc` / `hq_pal` (`727,545` & `4,194,304`), roundtrip, tiny/huge cancellation (`1e-18..1e6`), fallback | `lp`: `abs = 1.526e-5`, `rel = 7.865e-8`; `ep`: `abs <= 2.670e-5`, `rel <= 1.354e-7`; `hq`/`3state`/`fallback`: `abs = 1.526e-5`, `rel <= 1.102e-7`; tiny `1e-18` vs `f64`: `rel <= 2.279e-7`; `sat_1e6`: `rel <= 4.883e-10` | `<= 5e-4` / `<= 2e-5` rel |
| `RfPickupKernel` | `Cw`/`Am`/`Ssb` (`g0` in `-23,205..1e10`), dimmer (`30/90/145 deg`), combined `Am/Ssb+dimmer`, `0.44*FS_RF` at `4,194,304` | Radio `<= 7.451e-8` (extreme `<= 2.279e-7`); dimmer `<= 1.043e-7`; combined `2.980e-8` | `<= 8.0e-6` / `<= 8.5e-6` abs |
| `playback` (`NTSC/PAL SP`) | 5-field NTSC SP (`defects+contour+supply+azimuth`) & 4-field PAL SP (`874,965`/`864,045`, `eq_peaks+supply`) vs `f64` pulse ref | `luma_max_abs <= 0.00008` IRE (`rms <= 0.000025`), `cunder = 0.00000`, `doc_diffs = 0`, `carrier_err = 0.000000`, ring hit counts exact | `<= 0.015` IRE; exact ring cache |
| `playback` (`LP/EP/HQ/Itf/Pipe`) | NTSC `lp`/`ep`/`sp_hq`; `head_magnet + Am/Ssb + dimmer`; 6-field overlapped `staging[0..2]` vs sync | `lp/ep/hq`: `luma <= 0.00011` IRE; `itf Am/Ssb`: `luma <= 0.00482` IRE, `cunder = 0.00000`, `doc_diffs = 0`; pipe == sync bit-identical | `<= 0.015` IRE; bit-exact overlap |

## Benchmark Results

Measured on `AMD Radeon HD 7800 Series (RADV PITCAIRN)` (`DiscreteGpu`, `Vulkan`), using GPU timestamp queries (`TIMESTAMP_QUERY` + `TIMESTAMP_QUERY_INSIDE_ENCODERS`, median of 50 runs after 5 warm-up runs).

### Phase 1 Kernels (`cargo run --release --example bench`)

`n = 716,625` samples, `131,000` pulse transitions. The `IirCascade` timings show the Phase 2 optimization (`S = 2` fused pairs plus coalesced `(K + 1)`-padded LDS) alongside the original Phase 1 unoptimized baseline:

| Kernel | GPU (ms) | CPU (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `Fir` (luma LP, 71 taps) | `0.612` | `23.404` | `38.27x` |
| `IirCascade` (`butter_lp` 4th, 2 sec) | `1.089` (was `2.557`) | `2.892` | `2.66x` (was `1.13x`) |
| `IirCascade` (de-emph 1st, 1 sec) | `0.573` (was `1.281`) | `2.726` | `4.76x` (was `2.12x`) |
| `PulseRenderer` (131k tr, `lateral`) | `1.034` | `6.623` | `6.40x` |
| `Discriminator` (`th = 0.03`, `d = 3.0`) | `0.468` | `8.042` | `17.19x` |

### Phase 2 Kernels and Full NTSC SP Field (`cargo run --release --example bench_phase2`)

| Kernel / Pipeline | Samples | GPU (ms) | CPU (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `Boxcar (w=91)` | `727,545` | `0.267` | `0.791` | `2.96x` |
| `AzimuthAdd (58um, 12deg)` | `738,465` | `0.296` | `1.383` | `4.66x` |
| `AgcKernel` | `727,545` | `0.266` | `1.611` | `6.06x` |
| `DocKernel` | `727,545` | `0.412` | `1.989` | `4.82x` |
| `DeckOps::head_mix` | `738,465` | `0.229` | `1.986` | `8.66x` |
| `DeckOps::chroma_extract_box3` | `727,545` | `0.033` | `0.122` | `3.74x` |
| `DeckOps::add_scalar_decimate3` | `727,545` | `0.032` | `0.079` | `2.46x` |
| `DeckOps::supply_disturbance` | `242,515` | `0.106` | `6.707` | `63.32x` |
| `NTSC SP render_rf(n)` | `738,465` | `7.145` | `32.823` | `4.59x` |
| `NTSC SP process_segment` | `727,545` | `9.348` | `40.392` | `4.32x` |
| `Full SP field (1-enc GPU TS)` | `727,545` | `16.566` | `74.326` | `4.49x` |
| `Full SP field (e2e+readback)` | `727,545` | `17.992` | `74.326` | `4.13x` |

Additional `bench_phase2` measurements collected on the same HD 7870 (`Warmup: 5 runs`, `Median: 50 runs`, `TIMESTAMP_QUERY` for kernel/1-enc rows and wall-clock for host-readback / pipelined throughput):

| Kernel / Streaming Mode | Samples | GPU (ms) | CPU (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `SubDeemphasis::LP` | `727,545` | `6.606` | `6.978` | `1.06x` |
| `SubDeemphasis::EP` | `727,545` | `1.840` | `6.942` | `3.77x` |
| `SubDeemphasis::HQ` | `727,545` | `1.245` | `7.084` | `5.69x` |
| `RfPickup::Am` | `738,465` | `1.140` | `6.698` | `5.88x` |
| `RfPickup::Ssb` | `738,465` | `1.056` | `6.446` | `6.10x` |
| `RfPickup::Dimmer` | `738,465` | `0.015` | `0.051` | `3.52x` |
| `RfPickup::Am+Dimmer` | `738,465` | `1.152` | `7.059` | `6.13x` |
| `VramPlayback NTSC (1-enc TS)` | `727,545` | `14.833` | `74.326` | `5.01x` |
| `VramPlayback NTSC (sync e2e)` | `727,545` | `18.248` | `74.326` | `4.07x` |
| `VramPlayback NTSC (pipe e2e)` | `727,545` | `15.613` | `74.326` | `4.76x` |
| `VramPlayback PAL (1-enc TS)` | `864,045` | `14.127` | `60.299` | `4.27x` |
| `VramPlayback PAL (pipe e2e)` | `864,045` | `14.898` | `60.299` | `4.05x` |

`VramPlaybackEngine::vram_usage()` footprint measured on HD 7870 (`ring + pipeline + workspaces` stays within the core device budget of `~39.9 MiB` NTSC / `~47.1 MiB` PAL, with host-mapped `staging[0..2]` and control/transition upload slots reported separately):

- **NTSC SP (`N_trk = 738,465`, `N_seg = 727,545`)**: `45.10 MiB` total (`35.41 MiB` ring+pipeline+workspaces, `5.47 MiB` `staging[0..2]`, `4.23 MiB` upload cache).
- **PAL SP (`N_trk = 874,965`, `N_seg = 864,045`)**: `53.52 MiB` total (`42.00 MiB` ring+pipeline+workspaces, `6.51 MiB` `staging[0..2]`, `5.01 MiB` upload cache).

## Known Gaps

- **`vhsphys-core` / `vhsphys-cli` integration**: `GpuPlaybackAccel` is wired into `Session`, `Chain`, and `vhsphys-cli` (`--backend <auto|cpu|gpu>`); `IirCascade` uses `vhsphys_core::dsp::Biquad::coeffs()` and `Cascade::sections()` directly via `BiquadCoeffs`.
- **CPU `render_pulses` `f32` position rounding**: CPU `vhsphys_core::head::render_pulses` evaluates `i as f32 - tc as f32`, which rounds `tc` by up to ~1/16 sample near sample 716,625 (up to `3.239e-3` full-field difference against CPU), whereas `PulseRenderer` uses integer+fraction splitting and matches the `f64` position reference to `<= 8.941e-8` abs across the full field.
- **Camera noise**: the card's tube scan matches the host's, guard lines included, but draws its own noise, so a frame agrees with the host's in its statistics and not sample for sample. The CLI therefore runs the camera tubes on the host and the card takes their baseband (`VHSPHYS_GPU_CAMERA=1` runs them on the card). `decode_baseband` and `crt` run on the card.
- **Deferred**: the native GUI viewport and the FFI plugin wrapper.
