# Turning the core into a plugin

The core has no I/O and no global state; the CLI is only a thin ffmpeg wrapper
around `pipeline::Session`.

## API

```rust
let params = vhsphys_core::config::build(Some("worn"), toml_text, seed)?;
let mut s = Session::with_start(params, start_frame);   // absolute timeline position
s.push(&frame);                 // 754x480 RGB, frames in timeline order
while s.ready() > 0 { for f in s.process(8) { /* output frame */ } }
s.finish();                     // flush the tail
```

* Input frames are always `ACTIVE_W x ACTIVE_H` RGB8 (754 x 480 in the 525-line engine,
  740 x 576 in `vhsphys_core::pal`). A host plugin resamples to and from this size (the CLI
  uses ffmpeg's Lanczos/bicubic).
* The standard and the RF sample rate choose the engine at compile time:
  `vhsphys_core::{ntsc, pal}` at the default `12x`, `ntsc_rf8` / `pal_rf8` at `8x` and
  `ntsc_rf16` / `pal_rf16` at `16x`, each with its own `config`, `pipeline` and `audio`. The
  crate root is `ntsc`.
* Latency is three frames: `ready()` becomes positive once frame `k+3` has been
  pushed (or after `finish`).
* `with_start` makes tape position, defects and timebase functions of the
  absolute frame index, so the same tape is produced wherever the host starts
  rendering. Tested in `tests/pipeline.rs::windowed_session_matches_a_full_run`.
* `Params` is `Clone + Serialize + Deserialize`: every field is a UI parameter
  candidate. A sensible plugin UI is the `Condition` struct (sliders for tape
  age, storage, head wear, deck age and temperature ...) plus an "advanced" panel
  that exposes raw physical parameters.
* A camera tube (`params.camera`, off by default) puts the pickup-tube stage ahead of the recorder: frames
  given to `push` (or `push_fields(f0, f1)` for field-sequential pictures) go through the scanned target before
  they are encoded, and the iris can follow an automation track. The target's charge starts at dark equilibrium with
  the session and lasts for frames, so a host that seeks pushes a pre-roll of a few frames (a long tail is a few
  tens) before the first frame it wants (`docs/CAMERA.md`). The stage is built only when a tube is selected.
* A host with several generations uses `Chain::with_start(stages, start)` instead
  of a `Session` (same `push` / `ready` / `process` / `finish`).
* Sound goes through `audio::AudioProcessor::new(&params, rate, channels)` and
  `process(interleaved, start_sample)` (or `process_into`, which allocates nothing), whose
  output is delayed by `latency()` samples. A realtime host computes the Hi-Fi fields on another
  thread (`hifi_fields`, `offer_field`, `release_fields`; `docs/AUDIO.md`, "Streaming in a host").
  [Tayp](https://github.com/allthemalware/tayp) is a CLAP audio plugin built this way.

## Hosting model

Hosts such as After Effects, Premiere or OpenFX request frames at arbitrary times,
often in parallel. Two workable designs:

1. **Sequential cache (recommended).** Keep one `Session` per effect instance.
   When a requested frame is `next_out`, continue; when the host seeks, create a
   new `Session::with_start(params, k - 3)` and push the three frames before it
   (cost: three extra frames per seek). Parameter changes create a new session
   (calibration takes ~0.1 s).
2. **Stateless per frame.** Build a short-lived session for `k-3 .. k+3` for every
   request: simple and thread safe, about 6-7x the per-frame cost. With a camera tube on the session also needs
   the pre-roll above for every request.

## C ABI (`vhsphys-ffi`)

`crates/vhsphys-ffi` wraps `Session::with_start`, `Chain::with_start` and
`audio::AudioProcessor` behind a C ABI (`cdylib`, `staticlib` and `rlib`
targets) with declarations in `crates/vhsphys-ffi/include/vhsphys.h`.

* **Optional GPU feature.** Build with `--features gpu` to enable
  `vhsphys-gpu` acceleration (`VHSPHYS_BACKEND_AUTO` attaches the GPU when an
  adapter is available and falls back to CPU otherwise; `VHSPHYS_BACKEND_GPU`
  requires a working adapter and fails with `out_err` when unavailable or when
  built without `gpu`). `VHSPHYS_BACKEND_CPU` always runs on CPU.
* **Session lifecycle.** Call `vhsphys_session_create(preset, toml_ptr,
  toml_len, start_frame, backend, out_err)` (default seed `1` unless `seed` is
  set in TOML; free any non-null `*out_err` with `vhsphys_string_free`), push
  `ACTIVE_W x ACTIVE_H` RGB8 frames via `vhsphys_session_push_rgb8` (`stride = 0`
  for tightly packed `width * 3` bytes), drain ready frames with
  `vhsphys_session_ready` and `vhsphys_session_process_rgb8`, flush the tail
  with `vhsphys_session_finish`, and release with `vhsphys_session_destroy`.
  Input frames are converted into continuous baseband/RF signals, passed through
  the deck model, and scanned through the CRT beam as the final step before
  `Frame` output.
* **Chain and audio entry points.** Multi-generation dubbing uses
  `vhsphys_chain_create` / `vhsphys_chain_push_rgb8` / `vhsphys_chain_ready` /
  `vhsphys_chain_process_rgb8` / `vhsphys_chain_finish` /
  `vhsphys_chain_destroy`. Audio uses `vhsphys_audio_create`,
  `vhsphys_audio_latency`, `vhsphys_audio_process_f32` and
  `vhsphys_audio_destroy`.
* **Thread safety.** Individual opaque handles (`VhsphysSession`,
  `VhsphysChain`, `VhsphysAudio`) are not thread-safe for concurrent access.
  Sequential-cache hosts must protect each handle with a per-instance mutex
  (destroying and recreating with `start_frame = k - 3` on seeks); stateless
  per-frame hosts may run independent handles concurrently on separate threads.
* **Error handling.** Functions returning `VhsphysStatus` return `VHSPHYS_OK`
  (`0`) on success or a non-zero error code on null pointers, invalid UTF-8,
  `ACTIVE_W x ACTIVE_H` dimension mismatches, undersized strides or processing
  failures, with details available via `vhsphys_*_last_error`.

`ntsc-rs` (https://github.com/valadaptive/ntsc-rs) is a good reference for the
plugin crates (OpenFX, After Effects, Premiere) built around a Rust effect core.

## Performance notes

About 28 fps on 8 threads for the full chain at 754x480 (about 2 fps with a camera tube,
`docs/PERFORMANCE.md`). The time is spread over the deck, the head and the record stage, with no
single hot spot above 6 %. Options if more speed is needed: the `8x` engines (1820 samples/line,
about a quarter faster), caching the per-field transitions across parameter changes that only
touch playback, GPU offload of the pulse rendering and the deck.

## Things a plugin should add

* Field-accurate output (59.94 fps) for interlaced hosts: decode fields instead
  of frames; the per-field structure already exists.
* A progress/abort path (the session is already batch based).
* Routing the host's sound through `audio::AudioProcessor` (wow and flutter from the same
  timebase error, linear track hiss and dropouts, the Hi-Fi carrier's dropouts and fallback); the
  Tayp's engine (`src/engine.rs` in its repository) shows the realtime side.
