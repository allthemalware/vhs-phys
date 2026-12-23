//! A field whose first lines carry no burst. The APC has nothing to compare there, so it starts
//! at its reference phase rather than at the angle of a burst that is not there, which would be
//! whatever rounding noise sits in its place. The colour after the burst returns is then the same
//! whatever that noise is, and close to the colour of the clean field.

use vhsphys_core::ntsc::config;
use vhsphys_core::ntsc::consts::*;
use vhsphys_core::ntsc::decode::{decode_baseband, StreamView};
use vhsphys_core::ntsc::pipeline::Session;
use vhsphys_core::ntsc::video::{Baseband, Frame};

/// Field 0's first lines that lose their colour-under, bursts included.
const DROP_LINES: usize = 3;
/// Lines of the vertical interval before them that lose it too, so that no filtered remainder of
/// an earlier burst reaches the first line's burst window.
const LEAD_LINES: i64 = 5;
/// Samples before a line's sync at which the dropout ends, leaving the next line's burst whole.
const EDGE_LEAD: i64 = 10;
/// The line measured, well after the burst has returned.
const CHECK_LINE: usize = DROP_LINES + 12;
/// Size of the noise left where the burst is missing: the size of a rounding difference.
const NOISE: f32 = 1e-7;

fn solid(rgb: [u8; 3]) -> Frame {
    let mut f = Frame::new(ACTIVE_W, ACTIVE_H);
    for px in f.rgb.chunks_mut(3) {
        px.copy_from_slice(&rgb);
    }
    f
}

/// Mean colour amplitude and angle (degrees) over the middle half of field 0's line `j`.
fn colour_of_line(bb: &Baseband, j: usize) -> (f64, f64) {
    let base = (FIELD_FIRST_LINE[0] + j) * BB_PER_LINE + ACTIVE_START;
    let (mut u, mut v) = (0.0f64, 0.0f64);
    for x in ACTIVE_W / 4..3 * ACTIVE_W / 4 {
        u += bb.cu[base + x] as f64;
        v += bb.cv[base + x] as f64;
    }
    let n = (ACTIVE_W / 2) as f64;
    let (u, v) = (u / n, v / n);
    ((u * u + v * v).sqrt(), v.atan2(u).to_degrees())
}

fn wrap_deg(a: f64) -> f64 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

#[test]
fn a_field_that_starts_without_burst_does_not_lock_to_the_noise_in_its_place() {
    let p = config::build(Some("pristine"), "", 5).unwrap();
    let mut s = Session::new(p);
    let frame = solid([191, 40, 40]);
    for _ in 0..4 {
        s.push(&frame);
    }
    s.finish();
    let k = 1i64;
    let fields: Vec<_> = (2 * k..=2 * k + 2).map(|n| s.debug_field(n)).collect();
    let luma: Vec<f32> = fields.iter().flat_map(|d| d.luma.iter().copied()).collect();
    let cunder: Vec<f32> = fields.iter().flat_map(|d| d.cunder.iter().copied()).collect();
    let bb0 = fields[0].bb_start;
    let decode = |cu: &[f32]| {
        let view = StreamView { bb0, luma: &luma, cunder: cu };
        decode_baseband(k, &view, &s.params.decode, &s.params.composite, &s.params.interference)
    };
    let clean = decode(&cunder);

    let line_start = |j: i64| (k * LINES as i64 + FIELD_FIRST_LINE[0] as i64 + j) * BB_PER_LINE as i64 - bb0;
    let (a, b) = (line_start(-LEAD_LINES) as usize, (line_start(DROP_LINES as i64) - EDGE_LEAD) as usize);
    let with_noise = |noise: &dyn Fn(usize) -> f32| {
        let mut cu = cunder.clone();
        for (i, v) in cu[a..b].iter_mut().enumerate() {
            *v = NOISE * noise(i);
        }
        decode(&cu)
    };
    let one = with_noise(&|i| (i as f32 * 1.3).sin());
    let other = with_noise(&|i| -(i as f32 * 0.7).cos());

    let (amp_clean, hue_clean) = colour_of_line(&clean, CHECK_LINE);
    let (amp_one, hue_one) = colour_of_line(&one, CHECK_LINE);
    let (amp_other, hue_other) = colour_of_line(&other, CHECK_LINE);
    assert!(amp_clean > 1.0, "the test colour must be well above the noise: {amp_clean}");
    let dh = wrap_deg(hue_one - hue_other);
    assert!(dh.abs() < 0.01, "the noise in the missing burst moved the hue {CHECK_LINE} lines down by {dh:.3} deg");
    assert!((amp_one / amp_other - 1.0).abs() < 1e-4, "the noise moved the colour level: {amp_one} against {amp_other}");
    let dc = wrap_deg(hue_one - hue_clean);
    assert!(dc.abs() < 3.0, "hue {dc:.2} deg off the clean field's once the burst is back");
}
