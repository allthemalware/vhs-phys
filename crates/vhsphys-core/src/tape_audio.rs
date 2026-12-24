//! Pieces of a tape sound path that do not depend on the raster or the format: the level
//! control, tape saturation, the variable delay of the transport, noise as a pure function of
//! the absolute sample index, and the spacing loss `exp(-2 pi f d / v)` as a bank of filters.
//! The VHS audio path (`audio.rs`, compiled once per raster) and the cassette and reel decks of
//! Tayp (a separate crate that builds on this library) share them.

use crate::dsp::lagrange3;
use crate::rng::Rng;
use std::f64::consts::PI;

/// Noise is generated in blocks of this many samples, each seeded from its block index.
const NOISE_BLOCK: usize = 1024;
/// Spacing-loss filter bank: first non-zero node and the ratio between nodes (in units of
/// the dimensionless loss rate `alpha`, see `SpacingLoss`), up to `ALPHA_MAX`.
const ALPHA_FIRST: f64 = 0.04;
const ALPHA_RATIO: f64 = 1.6;
const ALPHA_MAX: f64 = 7.0;

/// Automatic level control: a peak envelope follower (fast attack, slow release) drives a
/// compressor with a hard threshold, so signals below it pass untouched and the gain does
/// not depend on the history.
pub struct Alc {
    pub env: f64,
    thr: f64,
    ratio: f64,
    att: f64,
    rel: f64,
}

impl Alc {
    /// Threshold (full scale = 1), ratio, attack and release (ms) at `rate` Hz.
    pub fn new(threshold: f64, ratio: f64, attack_ms: f64, release_ms: f64, rate: f64) -> Self {
        let coef = |ms: f64| (-1.0 / (ms.max(1e-3) * 1e-3 * rate)).exp();
        Self { env: 0.0, thr: threshold.max(1e-3), ratio: ratio.max(1.0), att: coef(attack_ms), rel: coef(release_ms) }
    }

    #[inline]
    pub fn tick(&mut self, x: f64) -> f64 {
        let a = x.abs();
        let c = if a > self.env { self.att } else { self.rel };
        self.env = c * self.env + (1.0 - c) * a;
        if self.env > self.thr {
            x * (self.thr + (self.env - self.thr) / self.ratio) / self.env
        } else {
            x
        }
    }
}

/// Tape saturation with a bias offset `b`; the DC the offset creates is not recorded.
#[inline]
pub fn saturate(x: f64, drive: f64, b: f64) -> f64 {
    ((drive * (x + b)).tanh() - (drive * b).tanh()) / drive
}

/// Sample of `buf` that is `delay` samples (>= 1) older than index `n`, by 4-point Lagrange
/// interpolation. Reads `buf[n + 1 - floor(delay) - 3 ..= n + 1 - floor(delay)]`.
#[inline]
pub fn read_delayed(buf: &[f32], n: usize, delay: f64) -> f32 {
    let whole = delay.floor();
    let h = lagrange3(1.0 + (delay - whole));
    let m = n + 1 - whole as usize;
    (h[0] * buf[m] as f64 + h[1] * buf[m - 1] as f64 + h[2] * buf[m - 2] as f64 + h[3] * buf[m - 3] as f64) as f32
}

/// White Gaussian noise that is a pure function of (seed, stream, absolute sample index):
/// block `b` is drawn from `Rng::new(seed, stream, b)`.
pub struct NoiseGen {
    seed: u64,
    stream: u64,
    block: i64,
    buf: Vec<f32>,
}

impl NoiseGen {
    pub fn new(seed: u64, stream: u64) -> Self {
        Self { seed, stream, block: i64::MIN, buf: vec![0.0; NOISE_BLOCK] }
    }

    /// Unit-variance noise for samples `k0 .. k0 + out.len()`.
    pub fn fill(&mut self, k0: i64, out: &mut [f32]) {
        for (i, o) in out.iter_mut().enumerate() {
            let k = k0 + i as i64;
            let b = k.div_euclid(NOISE_BLOCK as i64);
            if b != self.block {
                let mut rng = Rng::new(self.seed, self.stream, b);
                for v in self.buf.iter_mut() {
                    *v = rng.gauss();
                }
                self.block = b;
            }
            *o = self.buf[k.rem_euclid(NOISE_BLOCK as i64) as usize];
        }
    }
}

/// Dimensionless loss rate of a spacing `d_um`: the loss at angular frequency `w` (rad per
/// sample) is `exp(-alpha |w|)`, which is the spacing loss `exp(-2 pi f d / v)`.
pub fn alpha_of(d_um: f64, rate: f64, speed_m_s: f64) -> f64 {
    rate * d_um * 1e-6 / speed_m_s
}

/// Symmetric FIR whose response is `exp(-alpha |w|)` for `|w| <= pi`, windowed and normalised
/// to unit gain at DC. (The impulse response of that spectrum is a Lorentzian, the same
/// kernel as the picture's head pulse.)
pub fn spacing_taps(alpha: f64, half: usize) -> Vec<f32> {
    let mut h = vec![0.0f64; 2 * half + 1];
    spacing_taps_into(alpha, &spacing_window(half), &mut h);
    h.into_iter().map(|v| v as f32).collect()
}

/// The raised-cosine window over the `2 * half + 1` taps of a spacing-loss filter.
fn spacing_window(half: usize) -> Vec<f64> {
    (0..2 * half + 1).map(|j| 0.5 * (1.0 + (PI * (j as f64 - half as f64) / (half as f64 + 1.0)).cos())).collect()
}

/// `spacing_taps` in double precision, filling the `2 * half + 1` values of `h`. `window` is
/// `spacing_window` of the same `half`.
fn spacing_taps_into(alpha: f64, window: &[f64], h: &mut [f64]) {
    let half = h.len() / 2;
    if alpha < 1e-9 {
        h.fill(0.0);
        h[half] = 1.0;
        return;
    }
    let tail = (-alpha * PI).exp();
    for (j, (v, window)) in h.iter_mut().zip(window).enumerate() {
        let n = j as f64 - half as f64;
        let sign = if (j as i64 - half as i64) % 2 == 0 { 1.0 } else { -1.0 };
        let lorentz = alpha * (1.0 - sign * tail) / (alpha * alpha + n * n) / PI;
        *v = lorentz * window;
    }
    let sum: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= sum);
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Time-varying spacing loss as a small bank of fixed filters, crossfaded by the extra
/// loss rate. Node 0 is the permanent loss of the worn head (a constant spacing), the others
/// add geometrically spaced extra spacing; a clean tape only ever uses node 0.
pub struct SpacingLoss {
    pub half: usize,
    /// Extra `alpha` of each node.
    nodes: Vec<f64>,
    taps: Vec<Vec<f32>>,
    /// Room to build a strip profile's filters in: one strip's taps and their mean.
    strip: Vec<f64>,
    mean: Vec<f64>,
    /// `spacing_window(half)`, which every build of every node shares.
    window: Vec<f64>,
    /// The strips of the last rebuild, to build the nodes above 0 from when dirt first needs them.
    alphas: Vec<f64>,
    /// Whether the nodes above 0 match the last rebuild.
    dirt_nodes_current: bool,
}

impl SpacingLoss {
    /// `scale` is the sample rate over `REF_RATE`: the loss rate of a spacing is proportional
    /// to the rate, so the nodes scale with it to cover the same spacings.
    pub fn new(alpha_static: f64, half: usize, scale: f64) -> Self {
        let mut nodes = vec![0.0];
        let mut a = ALPHA_FIRST * scale;
        while a < ALPHA_MAX * scale * ALPHA_RATIO.sqrt() {
            nodes.push(a);
            a *= ALPHA_RATIO;
        }
        let taps = nodes.iter().map(|e| spacing_taps(alpha_static + e, half)).collect();
        let room = vec![0.0; 2 * half + 1];
        Self { half, nodes, taps, strip: room.clone(), mean: room, window: spacing_window(half), alphas: vec![], dirt_nodes_current: true }
    }

    /// `new` for a head whose track sits at a different spacing from strip to strip: `alphas`
    /// is the permanent loss rate of each of the equally wide strips.
    pub fn with_strips(alphas: &[f64], half: usize, scale: f64) -> Self {
        let mut bank = Self::new(0.0, half, scale);
        bank.set_strips(alphas);
        bank
    }

    /// Rebuild the filters for other strips, without allocating. The head sums what its strips
    /// read, and a filter is linear in its spectrum, so each node is the mean of the strips'
    /// filters, each with the node's extra loss.
    pub fn set_strips(&mut self, alphas: &[f64]) {
        self.set_clean_strips(alphas);
        self.build_dirt_nodes();
    }

    /// `set_strips` for node 0 alone, which is all a stretch without dirt reads. The other nodes
    /// are stale until `build_dirt_nodes`. Allocates only if there are more strips than before.
    pub(crate) fn set_clean_strips(&mut self, alphas: &[f64]) {
        self.alphas.clear();
        self.alphas.extend_from_slice(alphas);
        self.dirt_nodes_current = false;
        self.build_nodes(0, 1);
    }

    /// Bring the nodes above 0 up to the strips of the last rebuild, if they are not there.
    pub(crate) fn build_dirt_nodes(&mut self) {
        if !self.dirt_nodes_current {
            self.build_nodes(1, self.nodes.len());
            self.dirt_nodes_current = true;
        }
    }

    /// Whether `apply` reads the dirt filters for a sample with extra loss rate `e` and covered
    /// fraction `cover`. A NaN counts as dirt.
    #[inline]
    pub(crate) fn is_dirty(e: f32, cover: f32) -> bool {
        !(e as f64 <= 0.0 || cover <= 0.0)
    }

    /// Build the filters of nodes `from .. to` from the stored strips.
    fn build_nodes(&mut self, from: usize, to: usize) {
        let share = 1.0 / self.alphas.len() as f64;
        for (taps, extra) in self.taps[from..to].iter_mut().zip(&self.nodes[from..to]) {
            self.mean.fill(0.0);
            for alpha in &self.alphas {
                spacing_taps_into(alpha + extra, &self.window, &mut self.strip);
                self.mean.iter_mut().zip(&self.strip).for_each(|(m, v)| *m += share * v);
            }
            taps.iter_mut().zip(&self.mean).for_each(|(t, m)| *t = *m as f32);
        }
    }

    /// `x` holds `2 * half` past samples followed by the new ones; `out` gets one value per
    /// new sample, delayed by `half`. `dirt` is `(extra loss rate, covered fraction)` per
    /// output sample, or `None` when nothing touches this stretch. The head reads the whole
    /// track width, so the amplitude is the uncovered fraction at the permanent loss plus the
    /// covered fraction at the extra loss, in the amplitude domain.
    pub fn apply(&self, x: &[f32], dirt: Option<(&[f32], &[f32])>, out: &mut [f32]) {
        let len = 2 * self.half + 1;
        for (i, o) in out.iter_mut().enumerate() {
            let win = &x[i..i + len];
            let clean = dot(&self.taps[0], win);
            let (e, cover) = dirt.map_or((0.0, 0.0), |(e, c)| (e[i], c[i]));
            *o = if !Self::is_dirty(e, cover) {
                clean
            } else {
                debug_assert!(self.dirt_nodes_current, "dirt read before its filters were built");
                let e = e as f64;
                let j = match self.nodes.iter().position(|n| *n > e) {
                    None => self.nodes.len() - 1,
                    Some(j) => j - 1,
                };
                let lossy = if j + 1 >= self.nodes.len() {
                    dot(&self.taps[j], win)
                } else {
                    let w = ((e - self.nodes[j]) / (self.nodes[j + 1] - self.nodes[j])) as f32;
                    (1.0 - w) * dot(&self.taps[j], win) + w * dot(&self.taps[j + 1], win)
                };
                clean + cover * (lossy - clean)
            };
        }
    }
}

