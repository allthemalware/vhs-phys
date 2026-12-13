# Automation lanes

A schedule (`crates/vhsphys-core/src/automation.rs`) holds keyframe tracks by name. A lane is a track that is added to the
knob of the same name, with its keyframes in input frames counted from the start of the programme. A lane at zero changes
nothing, and a schedule without the track leaves the output bit for bit as it was.

## Lanes: the transport and the heads

`tension_error` and `head_clog` move the two condition keys of the same name from one track to the next. Track `n` (one
field, so half a frame) reads its lanes at frame position `n / 2`, as the tracking and head tracks do.

* **`tension_error`** (offset to the key, range -1 to 1; negative is too slack, positive too tight). The knob does not
  act on one parameter: it sets the tape-edge lift at the top and the bottom of the track (`tape.edge_top_um`,
  `tape.edge_bottom_um`), the rms of the tape-path resonance (`mech.tension_ns`), the flagging kick at head-in
  (`mech.flag_us`) and the head-switch skew at head-out (`mech.switch_us`). A lane moves all five together, from the
  figures `condition::tension_terms` gives for the knob plus the lane.
* **`head_clog`** (offset to the key, range 0 to 1). It moves the extra spacing and the gain of the clogged head
  (`condition::clog_terms`). The clog sits on one head only, the one the condition chose (`TransportKnobs::clog_head`); the
  other head is never touched by this lane.

What was configured on top of the condition (an advanced setting that changed `mech.tension_ns`, say) stays on top: a term
moves by the difference between the knob moved by the lane and the knob as it stands, not to the value the knob alone would
give. The sum of the knob and the lane is kept inside the knob's own range (`TENSION_ERROR_RANGE`, `HEAD_CLOG_RANGE`), so a
lane cannot push the transport further than the knob goes. Parameters that did not come from a condition carry no knobs
(`Params::transport_knobs` is `None`) and take both as zero.

* **Same draws.** The random processes of a track never depend on the lanes. The tape-path resonance is the same bank of
  random-phase sinusoids at another rms (`mech::Mech::fill_warp_with`), and the tape's defects, creases and roughness are
  the tape's own (`tape::Tape::paint_with` moves only the edge lift). A constant lane therefore gives exactly the picture
  of the knob moved by the same offset, to the bit, and a lane that steps changes only the tracks after the step.
* **The `tension_offset` track keeps its meaning.** It still adds its own flagging skew to the warp of the track, on top of
  whatever `tension_error` gives.
* **The sound.** The linear audio track builds its own transport and tape from the parameters and does not follow these
  lanes yet.
