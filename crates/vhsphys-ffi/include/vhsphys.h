#ifndef VHSPHYS_H
#define VHSPHYS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Active picture dimensions enforced for input and output RGB8 frames:
 *   525-line standards ("ntsc", "pal60"): 754 x 480
 *   625-line standard  ("pal"):           740 x 576
 */
#define VHSPHYS_NTSC_ACTIVE_W 754u
#define VHSPHYS_NTSC_ACTIVE_H 480u
#define VHSPHYS_PAL_ACTIVE_W 740u
#define VHSPHYS_PAL_ACTIVE_H 576u

/*
 * Input frame lookahead before ready() becomes positive (before finish() is called).
 */
#define VHSPHYS_SESSION_LOOKAHEAD 3

/*
 * Status codes returned by fallible C ABI functions.
 */
typedef enum VhsphysStatus {
    VHSPHYS_OK = 0,
    VHSPHYS_ERR_NULL_POINTER = 1,
    VHSPHYS_ERR_INVALID_UTF8 = 2,
    VHSPHYS_ERR_INVALID_ARGUMENT = 3,
    VHSPHYS_ERR_CONFIG = 4,
    VHSPHYS_ERR_DIMENSION_MISMATCH = 5,
    VHSPHYS_ERR_BUFFER_TOO_SMALL = 6,
    VHSPHYS_ERR_BACKEND_UNAVAILABLE = 7,
    VHSPHYS_ERR_PROCESSING = 8,
    VHSPHYS_ERR_PANIC = 9
} VhsphysStatus;

/*
 * Execution backend preference for tape-playback simulation.
 *
 * - VHSPHYS_BACKEND_AUTO: Use GPU acceleration when built with the `gpu` feature
 *   and a compatible adapter is available; fall back to CPU otherwise.
 * - VHSPHYS_BACKEND_CPU: Always run on CPU.
 * - VHSPHYS_BACKEND_GPU: Require GPU acceleration; creation fails if unavailable
 *   or if built without the `gpu` feature.
 */
typedef enum VhsphysBackend {
    VHSPHYS_BACKEND_AUTO = 0,
    VHSPHYS_BACKEND_CPU = 1,
    VHSPHYS_BACKEND_GPU = 2
} VhsphysBackend;

/*
 * Opaque simulation handles.
 *
 * Thread safety:
 * - An individual handle (VhsphysSession, VhsphysChain, or VhsphysAudio) is NOT
 *   thread-safe for concurrent access without external synchronization.
 * - Sequential cache hosting (recommended): keep one handle per effect instance
 *   guarded by a per-instance mutex. Continue while requested frames match the
 *   next output; on seek to frame k, destroy the handle, create a new one with
 *   start_frame = k - 3, and push the three pre-roll frames before k.
 * - Stateless per-frame hosting: create independent short-lived handles per worker
 *   thread (no lock needed when handles are not shared across threads).
 */
typedef struct VhsphysSession VhsphysSession;
typedef struct VhsphysChain VhsphysChain;
typedef struct VhsphysAudio VhsphysAudio;

/* ---- Utility ---- */

/*
 * Free a NUL-terminated error string allocated by this library (e.g. out_err).
 * Passing NULL is a safe no-op.
 */
void vhsphys_string_free(char *s);

/*
 * Return a static NUL-terminated description for a VhsphysStatus code.
 */
const char *vhsphys_status_message(VhsphysStatus status);

/*
 * Return 1 if this library was built with the `gpu` feature and a GPU adapter can
 * be initialized, or 0 otherwise.
 */
int32_t vhsphys_gpu_available(void);

/* ---- Single-generation streaming session ---- */

/*
 * Create a streaming VHS simulation session anchored at absolute timeline frame
 * `start_frame`.
 *
 * - `preset`: optional NUL-terminated preset name (NULL uses default condition).
 * - `toml_ptr`, `toml_len`: optional UTF-8 TOML configuration bytes (may be NULL
 *   when `toml_len == 0`). Default seed is 1 unless overridden in TOML (`seed = N`).
 * - `start_frame`: absolute frame index (equivalent to `Session::with_start`).
 * - `backend`: compute backend preference.
 * - `out_err`: optional pointer receiving a heap-allocated error string on failure
 *   (caller frees with `vhsphys_string_free`); set to NULL on success.
 *
 * Returns NULL on failure.
 */
VhsphysSession *vhsphys_session_create(
    const char *preset,
    const char *toml_ptr,
    size_t toml_len,
    int64_t start_frame,
    VhsphysBackend backend,
    char **out_err
);

/*
 * Push one RGB8 input frame into the session.
 * Enforces exact active dimensions (`width == ACTIVE_W`, `height == ACTIVE_H`).
 * `stride` is the row byte stride; pass 0 for tightly packed `width * 3` bytes.
 */
VhsphysStatus vhsphys_session_push_rgb8(
    VhsphysSession *handle,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgb_ptr,
    size_t stride
);

/*
 * Return the number of output frames currently ready to process, or -1 if
 * `handle` is NULL.
 */
int64_t vhsphys_session_ready(const VhsphysSession *handle);

/*
 * Process up to `max_frames` ready output frames into `out_rgb_ptr` as tightly
 * packed RGB8 (`ACTIVE_W * ACTIVE_H * 3` bytes per frame).
 *
 * `out_rgb_ptr` must have capacity for at least `max_frames * frame_bytes` bytes
 * whenever `max_frames > 0`. Writes the number of frames produced to
 * `*out_frames_count`.
 */
VhsphysStatus vhsphys_session_process_rgb8(
    VhsphysSession *handle,
    size_t max_frames,
    uint8_t *out_rgb_ptr,
    size_t *out_frames_count
);

/*
 * Signal end-of-stream so the remaining lookahead tail becomes ready.
 */
VhsphysStatus vhsphys_session_finish(VhsphysSession *handle);

/*
 * Destroy a session handle and release its resources. Passing NULL is a no-op.
 */
void vhsphys_session_destroy(VhsphysSession *handle);

/*
 * Query expected frame width/height/byte-size, active backend, and last error.
 */
uint32_t vhsphys_session_width(const VhsphysSession *handle);
uint32_t vhsphys_session_height(const VhsphysSession *handle);
size_t vhsphys_session_frame_bytes(const VhsphysSession *handle);
VhsphysBackend vhsphys_session_active_backend(const VhsphysSession *handle);
const char *vhsphys_session_last_error(const VhsphysSession *handle);

/* ---- Multi-generation dubbing chain ---- */

/*
 * Create a multi-generation dubbing chain (`Chain::with_start`) with
 * `generations` (>= 1) decks.
 */
VhsphysChain *vhsphys_chain_create(
    const char *preset,
    const char *toml_ptr,
    size_t toml_len,
    size_t generations,
    int64_t start_frame,
    VhsphysBackend backend,
    char **out_err
);

VhsphysStatus vhsphys_chain_push_rgb8(
    VhsphysChain *handle,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgb_ptr,
    size_t stride
);

int64_t vhsphys_chain_ready(const VhsphysChain *handle);

VhsphysStatus vhsphys_chain_process_rgb8(
    VhsphysChain *handle,
    size_t max_frames,
    uint8_t *out_rgb_ptr,
    size_t *out_frames_count
);

VhsphysStatus vhsphys_chain_finish(VhsphysChain *handle);

void vhsphys_chain_destroy(VhsphysChain *handle);

uint32_t vhsphys_chain_width(const VhsphysChain *handle);
uint32_t vhsphys_chain_height(const VhsphysChain *handle);
size_t vhsphys_chain_frame_bytes(const VhsphysChain *handle);
size_t vhsphys_chain_generations(const VhsphysChain *handle);
VhsphysBackend vhsphys_chain_active_backend(const VhsphysChain *handle);
const char *vhsphys_chain_last_error(const VhsphysChain *handle);

/* ---- Audio processor ---- */

/*
 * Create an audio processor (`audio::AudioProcessor::new`) at `sample_rate` Hz
 * and `channels` (>= 1) interleaved channels.
 */
VhsphysAudio *vhsphys_audio_create(
    const char *preset,
    const char *toml_ptr,
    size_t toml_len,
    double sample_rate,
    size_t channels,
    char **out_err
);

/*
 * Return the processing latency in sample frames, or 0 if `handle` is NULL.
 */
size_t vhsphys_audio_latency(const VhsphysAudio *handle);

/*
 * Return the channel count configured on `handle`, or 0 if `handle` is NULL.
 */
size_t vhsphys_audio_channels(const VhsphysAudio *handle);

/*
 * Process `frame_count` interleaved f32 audio frames (`frame_count * channels`
 * floats) starting at absolute sample index `start_sample`.
 * `in_interleaved` and `out_interleaved` may point to the same buffer.
 */
VhsphysStatus vhsphys_audio_process_f32(
    VhsphysAudio *handle,
    const float *in_interleaved,
    size_t frame_count,
    int64_t start_sample,
    float *out_interleaved
);

const char *vhsphys_audio_last_error(const VhsphysAudio *handle);

void vhsphys_audio_destroy(VhsphysAudio *handle);

#ifdef __cplusplus
}
#endif

#endif /* VHSPHYS_H */
