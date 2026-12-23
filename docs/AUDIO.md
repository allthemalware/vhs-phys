# Linear audio

The sound of an old tape is the same machine as the picture. `audio::AudioProcessor` reads the
audio track of the tape and deck that `Params` describes, and each artefact is derived from a
parameter the picture model already has. Nothing is painted on. Estimated numbers are tagged
`[est]`; numbers that come from the format sheets or from the picture model are named as such.

## The chain

One processor per `Params`, `channels` interleaved channels at `rate` Hz. For each channel:

1. **Record.** A level control (peak envelope, attack 10 ms, release 500 ms, 4:1 above an
   envelope of 0.5, `[est]`) and tape saturation `tanh(x)`. The record deck's `drive_offset` (the
   bias drift that distorts its picture carrier) shifts the saturation and adds even harmonics.
2. **Wow and flutter.** A variable delay (4-point Lagrange) of
   `k_wow * Mech::wow(t) + k_flutter * Mech::flutter(t)`, with `Mech::new(params.mech, params.seed)`
   at `t = sample / rate`. Both channels share it: there is one capstan. The transport model is
   evaluated every 16 samples and interpolated linearly (flutter above about 1.5 kHz is lost; it is
   a few microseconds and well below audibility there).
3. **Spacing loss and dropouts.** Spacing `d` costs `exp(-2 pi f d / v)` (`54.6 d / lambda` dB), with
   `v = speed.tape_speed_m_s()`. A symmetric 49-tap filter per loss value approximates that
   Lorentzian response; a bank of them, spaced by a factor 1.6 in `d`, is crossfaded by the
   instantaneous spacing. The permanent part is the worn head: `h0_um` above new plus
   `extra_spacing_um` (mean of both heads) and 0.8 `rough_um` of the oxide. The varying part is the
   tape's debris: `tape.defects_in_band` returns the defects whose centre lies in the track's band
   and the stretch of tape under the head, at position `position_m * 1e6 + v * t` um. A defect is a disc of radius `r`; at each instant its
   lateral chord overlaps the track's band by a fraction `c` of the band width (as `Tape::paint` does
   with the head width). The head reads the whole width, so in the amplitude domain the output is
   `(1 - c)` at the permanent loss plus `c` at the extra loss: debris lifts the tape by `strength` um
   with the envelope `(1 - x^2)^2` along its footprint, but only over the covered fraction; a void
   removes `strength * c` of the level. Overlapping defects take the coverage-weighted mean lift. A
   small particle on the 1000 um mono track therefore does almost nothing, while a particle of 200 um
   radius on a 350 um stereo track blanks the highs. A clean tape never leaves the permanent filter. Mono reads the whole 1000 um band at the tape edge, stereo two 350 um tracks at its
   ends, so the channels see different defects.
4. **Head response and equaliser.** Net response: a 2nd-order high-pass at 80 Hz (`[est]`) and a
   2nd-order low-pass at `10.5 kHz * speed ratio` (10.5 / 5.25 / 3.5 kHz at SP / LP / EP; the format
   gives about 10 kHz at SP and about 4 kHz at EP). The corner is proportional to the tape speed
   because the equaliser is aligned for a fixed wavelength: it boosts the nominal spacing loss
   (0.36 um, `[est]`) and gap loss (1 um gap, `[est]`) up to the corner, 7.6 dB there at every speed.
   Wear and dirt, which the equaliser does not know about, lower the response below it through step 3.
5. **Hiss** is white noise added *before* the equaliser, so the equaliser's boost shapes it (a gentle
   rise to the corner, then the low-pass) and a slower tape, whose head voltage is proportional to
   the speed, hisses more: `sigma = sqrt(s_head^2 + s_tape^2) / speed_ratio` (at 48 kHz; see
   "Sample rate"), with
   `s_head = hiss_head * 10^((40 - cnr_db) / 20)` and `s_tape = hiss_tape * media_am_noise / 0.02`
   (mean over the two heads). Both are the picture's noise figures, which `condition.rs` already
   derives from the deck's age and the tape's age, storage and quality. `hiss_head` and `hiss_tape`
   are tuned so that a good SP tape measures about 42 dB SNR (format sheet), against a -20 dBFS tone.
6. **Hum.** `deck.supply.hum_ire` (the ripple that makes hum bars in the picture) is added at twice
   the mains frequency with amplitude `hum_per_ire * hum_ire` (`[est]`, 1.3e-4 per IRE p-p), the mains
   fundamental at 0.4 of that (`[est]`) and, for peaky ripple (`ripple_peakiness`), the 4th and 6th
   harmonics. Same on all channels. Dry capacitors (30 IRE) give -48 dBFS.
7. Clip to +-1.

## Determinism and latency

Everything random or time-dependent is a pure function of the absolute sample index: noise is drawn
per block of 1024 samples from `Rng::new(seed, stream + channel, block)`, hum, transport and defects
are functions of time. The hum's sinusoids are taken at each sample from its absolute index (not by
rotating a phasor from the start of a call), and the gain of a magnet on its way in is taken at
every sample, so any split of the input gives the same output bit for bit
(`tests/audio_stream.rs` checks blocks of 1, 64, 333 and 4096 samples). A processor started at
`start` reproduces the same tape once its filters have settled (the level control only acts above
0.5, so it carries no history in normal programme).

The output is delayed by `latency()` samples (1.5 ms of room for the wow excursion plus the half
length of the loss filter, 24 samples at 48 kHz: 98 samples at 48 kHz); the equaliser adds under
0.3 ms. The first `latency()` output samples are the empty tape. `AudioParams.enabled = false`
returns the input unchanged.

## Sample rate

The levels and the loss bank are set at 48 kHz and keep their physical meaning at any rate. The hiss
is white noise of a fixed spectral density: its rms per sample grows with the square root of the
rate (`sigma` and the Hi-Fi FM noise both). The spacing loss is `exp(-alpha |w|)` with `alpha`
proportional to the rate, so the bank's nodes scale with the rate (they cover the same spacings,
up to about 4.9 um of lift at SP) and the filter's half length grows with it (24 samples at
48 kHz, 48 at 96 kHz, 96 at 192 kHz: the same 0.5 ms), so the latency is the same time at every
rate. At 48 kHz nothing changes. `tests/audio_stream.rs` compares 44.1, 96 and 192 kHz with
48 kHz: the hiss in two bands within 0.3 dB, and the dulling of a tone by the dropouts of a dirty
EP tape within 1 dB in every 20 ms window.

## Streaming in a host

`process_into(input, start, output)` writes into a caller's buffer and allocates nothing once the
working buffers have met the densest stretch of defects (they start with room for 64). A Hi-Fi
field needs the tape's roughness walk along its whole track, about 1 ms of work; a host that runs
on an audio thread computes fields elsewhere: `hifi_fields()` is a `Send` copy of what they depend
on, `HifiFields::compute(n)` gives field `n`, `offer_field` hands it to the processor and
`release_fields` lets it give up the ones the host no longer needs (both return what they give up,
so the host can drop it on its own thread). `fields_touched(start, frames)` names the fields a
call reads, and `set_field_cache_capacity` sizes the cache. Fields computed elsewhere give the same
output bit for bit. `restart()` makes the next call start from empty tape. A seek resets the
buffers in place, without allocating. [Tayp](https://github.com/allthemalware/tayp), a CLAP plugin in its own repository, is built on these. The pieces that do not depend on the raster (the level control, saturation, the variable delay, the noise and the spacing-loss bank) are in `tape_audio.rs`, which Tayp's cassette and reel decks use too.

## Parameters

`AudioParams` (TOML table `audio`): `enabled`, `alc_*`, `sat_drive`, `bias_coupling`, `corner_sp_hz`,
`low_cut_hz`, `gap_um`, `nominal_spacing_um`, `hiss_head`, `hiss_tape`, `wow_gain`, `flutter_gain`,
`max_delay_ms`, `transport_step`, `hum_per_ire`, `hum_fundamental`. All the other couplings read
`Params` directly (`heads`, `tape`, `deck.supply`, `mech`, `record`, `speed`), so a change to the
picture model changes the sound with it.

`condition.rs` sets `wow_gain` and `flutter_gain`. `wow_gain` (65) and `flutter_gain` (4) are
constants (`[est]`): the picture sees only what the drum servo leaves of the capstan's error, the
audio head sees it directly, and the deck's wear already enters through the `Mech` parameters that
`condition.rs` derives for the picture. They are chosen so that the rms speed deviation of a tone
is 0.03 % for a pristine deck, 0.06 % good, 0.14 % worn and 0.22 % ruined (real VHS linear audio is
specified around 0.1 to 0.2 %).

## Measured (48 kHz)

| quantity | value |
|---|---|
| -3 dB bandwidth, pristine SP / LP / EP | 8.3 / 4.8 / 3.3 kHz (10.1 / 5.0 / 3.3 with a steady transport: wow smears a high tone over several bins of a single-bin meter) |
| SNR of a -20 dBFS 1 kHz tone with a notch (tone and sidebands within 20 Hz excluded), pristine / good SP | 43.6 / 42.3 dB |
| EP hiss against SP | about 1.85 times the rms |
| speed deviation, 3 kHz tone, pristine / good / worn / bad / ruined | 0.026 / 0.057 / 0.139 / 0.177 / 0.221 % |
| delay rms, same decks | 13 / 30 / 72 / 92 / 115 us |
| hum, `dry-caps` / `pristine` | -48 / -111 dBFS |
| speed (one thread) | 300 s of stereo in 2.5 to 3.8 s, 80 to 120 times real time |

## Hi-Fi

Hi-Fi audio is modelled as an option, off by default: `--set audio.hifi=true` (config: `[audio]` / `hifi = true`). The carriers are 1.3 MHz (left) and 1.7 MHz (right) in the 525-line format, and 1.4 MHz and 1.8 MHz in the 625-line format (even channels use L, odd use R, mono uses L).

With field period `P = rate / (2 * FRAME_RATE)` samples, field `n` holds samples `ceil(n P) .. ceil((n + 1) P) - 1`, at normalised position `s = (k - n P) / P` along the track. Relative to a clean tape with a centred head, the carrier level at `s` is `A(s) = w0(s) * mag(s) * exp(-2 pi dd(s) f_c / HEAD_SPEED)`, where `w0` is the head's lateral share over its own track from `tracking::lateral_weights` (using the recording speed's track pitch as the Hi-Fi head width and the same random wander stream as the picture), and `dd` (in metres) and `mag` come from `Tape::paint` on the same track. Video head clog and wear do not apply because the Hi-Fi heads are separate.

The detector threshold is `A_th = 1 - hifi_tracking_threshold_um / TRACK_PITCH_UM` (the level of a head 18 um off an SP track, and the same fraction of the track pitch at LP and EP). Where `A < A_th` inside a field that plays Hi-Fi, the deck holds the last output sample from before the dip (dropout hold). A field is lost when `A < A_th` continuously for longer than 2 ms (`[est]`) anywhere in it on either channel. A single lost field never switches; `plays_hifi(n)` is false when any pair of consecutive fields `m - 1` and `m` in `n - 30 ..= n` (30-field recovery, `[est]`) is lost. Both the Hi-Fi and linear paths run on every chunk and mix as `g * hifi + (1 - g) * linear`, where `g` ramps linearly over 5 ms (`[est]`) starting at the first sample of any field where `plays_hifi` changes.

While Hi-Fi plays, there is no level control or tape saturation; the path takes 5 % of the capstan's wow and flutter (the drum servo follows the capstan), 10 % of the supply hum, a head-switch buzz at the field rate (59.94 or 50 Hz) with amplitude `audio.head_switch_buzz` (default 0.002, -54 dB) decaying in 0.4 ms, and FM noise `hiss * 1e-4 / max(A, A_th)` (-80 dBFS rms at `A = 1`, `[est]`, before the 2:1 compander, which is not modelled).

| parameter | default | meaning |
|---|---|---|
| `audio.hifi` | `false` | Enable the depth-multiplex Hi-Fi audio model |
| `audio.head_switch_buzz` | `0.002` | Amplitude of the field-rate head-switch buzz (-54 dB, decays in 0.4 ms) |
| `audio.hifi_tracking_threshold_um` | `18.0` | Equivalent SP tracking offset setting the Hi-Fi carrier threshold (same fraction at LP/EP) |

## Tape-edge lift

The linear audio track sits in the 1000 um band at the tape's top edge, where a stretched or slack tape lifts off the head (`tape.edge_top_um`, the same value the picture uses). The lift is extra head-to-tape spacing that falls off across the band: `lift(y) = E * exp(-y / EDGE_DECAY_UM)`, with `y` the distance from the top edge, `E` the lift at the edge and `EDGE_DECAY_UM = 200` um (`[est]`).

Each strip of a track reads through its own spacing and the head sums them, so the track's spacing response is the average over its width. It is taken over 16 equal strips at their centres: `H(f) = (1/16) * sum_j exp(-2 pi f (d_s + lift(y_j)) / v)`, where `d_s` is the static spacing from wear and roughness. The mono track reads `y` from 0 to 1000 um, stereo channel 0 (outer) from 0 to 350 um and channel 1 (inner) from 650 to 1000 um. At SP an edge lift of 1 um costs a mono track about 2 dB at 8 kHz and the outer stereo track about 6 dB, the inner one well under 1 dB.

Defects sit on top of the edge lift: each node of the defect filter bank is the same strip average with the node's extra loss added to every strip. This treats a defect as covering the same fraction of every strip.

Without a tension lane, `E` is fixed for the whole run. With one, `E` follows the lane: it is read on a 4 ms grid of absolute times, and where it differs between two grid points the outputs of their two filters are cross-faded linearly. Where the lift is zero the plain spacing filter is used. The Hi-Fi carriers are on the helical tracks and take no loss from this model; the fallback to the linear track does.

## Limits

Creases in the tape's video area do not reach the audio band. Dropouts on the wide mono track are shallow: a disc of at most 800 um across covers at
most 0.8 of the 1000 um band, so the highs fall by about 4 dB at best. The loss filter is a 49-tap approximation of the exponential (at 48 kHz; the same length in time at other rates): within about 1.5 dB for lifts up to 1.4 um at SP, understating the low-frequency loss of deeper ones. The SMPS ripple (38 kHz) is
above the audio band and is not coupled. The Hi-Fi path has no output filter (a deck's is about 20 kHz), so at sample rates above
48 kHz it passes the input and the FM noise up to the Nyquist frequency.
