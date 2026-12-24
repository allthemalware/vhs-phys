//! A reference for speed changes that move the output: the present render's pictures and inner
//! signals over a spread of decks, saved, and compared later with a changed build.
//!
//! `cargo run --release -p vhsphys-core --example speed_reference -- save DIR`
//! `... -- compare DIR [--cases a,b,...] [--max-luma-rms X] [--max-luma-p999 X]
//! [--max-cunder-rms X] [--min-psnr X]`
//!
//! `compare` exits 1 when a threshold is breached and 2 when it cannot compare.

use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};
use std::time::Instant;
use vhsphys_core::frame::Frame;

/// Frames in the clip.
const FRAMES: usize = 6;
/// Fields whose inner signals are saved.
const FIELDS: std::ops::RangeInclusive<i64> = 2..=7;
/// Renders timed per case; the fastest is kept, as the others were held up by something else.
const TIMING_RUNS: usize = 3;
/// A line counts as changed when any of its luma samples moves by more than this, IRE.
const LINE_DIFF_IRE: f32 = 0.5;
/// The share of luma samples at or below the reported percentile.
const PERCENTILE: f64 = 0.999;
/// Peak value of an 8-bit picture.
const PEAK_8BIT: f64 = 255.0;
/// Exit status when a threshold is breached.
const EXIT_BREACH: u8 = 1;
/// Exit status when the tool cannot do what was asked.
const EXIT_ERROR: u8 = 2;
/// The file that marks a directory as holding a saved reference.
const MANIFEST: &str = "manifest.txt";
/// The file of a case's scalars and time.
const SCALARS: &str = "scalars.txt";

const USAGE: &str = "usage: speed_reference save DIR\n       speed_reference compare DIR [--cases a,b,...] \
[--max-luma-rms X] [--max-luma-p999 X] [--max-cunder-rms X] [--min-psnr X]";

const LP: &str = "[condition]\ntape_speed = \"lp\"\n";
const EP: &str = "[condition]\ntape_speed = \"ep\"\n";
const COMPOSITE: &str = "[composite]\nenabled = true\ndecoder = \"comb1h\"\n";

#[derive(Clone, Copy)]
enum Engine {
    Ntsc,
    Pal,
}

struct Case {
    name: &'static str,
    engine: Engine,
    preset: &'static str,
    text: &'static str,
    seed: u64,
}

const fn case(name: &'static str, engine: Engine, preset: &'static str, text: &'static str, seed: u64) -> Case {
    Case { name, engine, preset, text, seed }
}

const CASES: &[Case] = &[
    case("ntsc-worn-sp", Engine::Ntsc, "worn", "", 42),
    case("ntsc-worn-lp", Engine::Ntsc, "worn", LP, 42),
    case("ntsc-worn-ep", Engine::Ntsc, "worn", EP, 42),
    case("ntsc-good-sp", Engine::Ntsc, "good", "", 8),
    case("ntsc-pristine-sp", Engine::Ntsc, "pristine", "", 1),
    case("ntsc-bad-sp", Engine::Ntsc, "bad", "", 7),
    case("ntsc-mistracked-sp", Engine::Ntsc, "mistracked", "", 2),
    case("ntsc-worn-composite", Engine::Ntsc, "worn", COMPOSITE, 42),
    case("pal-worn-sp", Engine::Pal, "worn", "", 42),
    case("pal-good-lp", Engine::Pal, "good", LP, 8),
];

/// Frame `i` of a clip in which everything moves: bars that slide sideways, a ramp that
/// climbs, a bright block that crosses the picture and fine stripes at the bottom.
fn moving_frame(w: usize, h: usize, i: usize) -> Frame {
    let mut f = Frame::new(w, h);
    let bars: [[u8; 3]; 7] =
        [[191, 191, 191], [191, 191, 0], [0, 191, 191], [0, 191, 0], [191, 0, 191], [191, 0, 0], [0, 0, 191]];
    for y in 0..h {
        for x in 0..w {
            let xs = (x + 23 * i) % w;
            let c: [u8; 3] = if y < h / 2 {
                bars[xs * 7 / w]
            } else if y < h * 3 / 4 {
                let g = ((xs * 255 / (w - 1)) as u8).wrapping_add((y % 7) as u8);
                [g, g / 2 + 40, 255 - g]
            } else if (xs / 3) % 2 == 0 {
                [255, 255, 255]
            } else {
                [0, 0, 0]
            };
            let block = x >= 40 + 31 * i && x < 140 + 31 * i && y >= 60 + 17 * i && y < 130 + 17 * i;
            let p = (y * w + x) * 3;
            f.rgb[p..p + 3].copy_from_slice(if block { &[255, 250, 235] } else { &c });
        }
    }
    f
}

/// The signals inside the machine for one field.
struct Field {
    rf: Vec<f32>,
    luma: Vec<f32>,
    cunder: Vec<f32>,
    doc_fraction: f32,
    carrier_level: f32,
    n_transitions: usize,
}

/// Everything saved for one case.
struct Render {
    pictures: Vec<Vec<u8>>,
    fields: Vec<Field>,
    ms_per_frame: f64,
    /// Samples in one baseband line of the case's engine.
    bb_per_line: usize,
}

macro_rules! engine_render {
    ($engine:ident) => {
        mod $engine {
            use super::*;
            use vhsphys_core::$engine::config;
            use vhsphys_core::$engine::consts::{ACTIVE_H, ACTIVE_W, BB_PER_LINE};
            use vhsphys_core::$engine::pipeline::Session;

            pub fn render(c: &Case) -> Result<Render, String> {
                let p = config::build(Some(c.preset), c.text, c.seed)?;
                let clip: Vec<Frame> = (0..FRAMES).map(|i| moving_frame(ACTIVE_W, ACTIVE_H, i)).collect();
                let mut best = f64::INFINITY;
                let mut pictures = Vec::new();
                for _ in 0..TIMING_RUNS {
                    let params = p.clone();
                    let start = Instant::now();
                    let out = Session::run(params, &clip);
                    best = best.min(start.elapsed().as_secs_f64());
                    pictures = out.into_iter().map(|f| f.rgb).collect();
                }
                let mut s = Session::new(p);
                for f in &clip {
                    s.push(f);
                }
                s.finish();
                let fields = FIELDS
                    .map(|n| {
                        let d = s.debug_field(n);
                        Field {
                            rf: d.rf,
                            luma: d.luma,
                            cunder: d.cunder,
                            doc_fraction: d.doc_fraction,
                            carrier_level: d.carrier_level,
                            n_transitions: d.n_transitions,
                        }
                    })
                    .collect();
                Ok(Render { pictures, fields, ms_per_frame: best * 1.0e3 / FRAMES as f64, bb_per_line: BB_PER_LINE })
            }
        }
    };
}

engine_render!(ntsc);
engine_render!(pal);

fn render(c: &Case) -> Result<Render, String> {
    match c.engine {
        Engine::Ntsc => ntsc::render(c),
        Engine::Pal => pal::render(c),
    }
}

// ------------------------------------------------------------------ files

fn io_error(path: &Path, e: std::io::Error) -> String {
    format!("{}: {e}", path.display())
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| io_error(path, e))
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| io_error(path, e))
}

fn write_f32(path: &Path, v: &[f32]) -> Result<(), String> {
    write(path, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn read_f32(path: &Path) -> Result<Vec<f32>, String> {
    Ok(read(path)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Write one case under `dir` and return the bytes written.
fn save_case(dir: &Path, r: &Render) -> Result<u64, String> {
    fs::create_dir_all(dir).map_err(|e| io_error(dir, e))?;
    let mut scalars = format!("ms_per_frame {}\n", r.ms_per_frame);
    let mut bytes = 0;
    for (i, p) in r.pictures.iter().enumerate() {
        write(&dir.join(format!("frame{i}.rgb")), p)?;
        bytes += p.len();
    }
    for (n, f) in FIELDS.zip(&r.fields) {
        for (kind, v) in [("rf", &f.rf), ("luma", &f.luma), ("cunder", &f.cunder)] {
            write_f32(&dir.join(format!("field{n}.{kind}.f32")), v)?;
            bytes += std::mem::size_of_val(v.as_slice());
        }
        scalars += &format!("field {n} {} {} {}\n", f.doc_fraction, f.carrier_level, f.n_transitions);
    }
    write(&dir.join(SCALARS), scalars.as_bytes())?;
    Ok((bytes + scalars.len()) as u64)
}

/// Read one case back; `bb_per_line` comes from the present build.
fn load_case(dir: &Path, bb_per_line: usize) -> Result<Render, String> {
    let path = dir.join(SCALARS);
    let text = String::from_utf8(read(&path)?).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{}: not a scalars file of this tool", path.display());
    let mut lines = text.lines();
    let ms_per_frame = lines.next().and_then(|l| l.strip_prefix("ms_per_frame ")).and_then(|v| v.parse().ok()).ok_or_else(bad)?;
    let mut fields = Vec::new();
    for n in FIELDS {
        let words: Vec<&str> = lines.next().ok_or_else(bad)?.split_whitespace().collect();
        let [_, number, doc, carrier, transitions] = words[..] else { return Err(bad()) };
        if number.parse() != Ok(n) {
            return Err(bad());
        }
        let signal = |kind: &str| read_f32(&dir.join(format!("field{n}.{kind}.f32")));
        fields.push(Field {
            rf: signal("rf")?,
            luma: signal("luma")?,
            cunder: signal("cunder")?,
            doc_fraction: doc.parse().map_err(|_| bad())?,
            carrier_level: carrier.parse().map_err(|_| bad())?,
            n_transitions: transitions.parse().map_err(|_| bad())?,
        });
    }
    let pictures = (0..FRAMES).map(|i| read(&dir.join(format!("frame{i}.rgb")))).collect::<Result<_, _>>()?;
    Ok(Render { pictures, fields, ms_per_frame, bb_per_line })
}

// ------------------------------------------------------------------ metrics

/// |a - b| per sample. A sample that is not a number on either side counts as infinitely far,
/// so that it can never pass a threshold.
fn abs_diff(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter()
        .zip(b)
        .map(|(a, b)| {
            let d = (a - b).abs();
            if d.is_nan() {
                f32::INFINITY
            } else {
                d
            }
        })
        .collect()
}

fn rms(v: &[f32]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    (v.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / v.len() as f64).sqrt()
}

/// `value` over the reference's size; nothing over nothing is no difference.
fn relative(value: f64, reference: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value / reference
    }
}

/// The smallest value with at least `share` of the samples at or below it.
fn percentile(v: &[f32], share: f64) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    let mut sorted = v.to_vec();
    let rank = ((share * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    *sorted.select_nth_unstable_by(rank - 1, f32::total_cmp).1
}

fn changed_lines(diff: &[f32], per_line: usize, limit: f32) -> usize {
    diff.chunks(per_line).filter(|line| line.iter().any(|&d| d > limit)).count()
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let sum: f64 = a.iter().zip(b).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum();
    if sum == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (PEAK_8BIT * PEAK_8BIT * a.len() as f64 / sum).log10()
}

/// How far one case is from its reference. The defaults are those of an identical case.
#[derive(Clone, Copy)]
struct Metrics {
    identical: bool,
    luma_rms: f64,
    luma_p999: f64,
    luma_max: f64,
    luma_lines: usize,
    cunder_rms: f64,
    cunder_max: f64,
    rf_rms: f64,
    doc_fraction: f64,
    carrier_level: f64,
    n_transitions: i64,
    psnr_mean: f64,
    psnr_min: f64,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            identical: true,
            luma_rms: 0.0,
            luma_p999: 0.0,
            luma_max: 0.0,
            luma_lines: 0,
            cunder_rms: 0.0,
            cunder_max: 0.0,
            rf_rms: 0.0,
            doc_fraction: 0.0,
            carrier_level: 0.0,
            n_transitions: 0,
            psnr_mean: f64::INFINITY,
            psnr_min: f64::INFINITY,
        }
    }
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn same_field(a: &Field, b: &Field) -> bool {
    same_bits(&a.rf, &b.rf)
        && same_bits(&a.luma, &b.luma)
        && same_bits(&a.cunder, &b.cunder)
        && same_bits(&[a.doc_fraction, a.carrier_level], &[b.doc_fraction, b.carrier_level])
        && a.n_transitions == b.n_transitions
}

fn scalar_diff(a: f32, b: f32) -> f64 {
    abs_diff(&[a], &[b])[0] as f64
}

fn measure(now: &Render, saved: &Render) -> Result<Metrics, String> {
    let same_shape = now.pictures.len() == saved.pictures.len()
        && now.pictures.iter().zip(&saved.pictures).all(|(a, b)| a.len() == b.len())
        && now.fields.len() == saved.fields.len()
        && now
            .fields
            .iter()
            .zip(&saved.fields)
            .all(|(a, b)| a.rf.len() == b.rf.len() && a.luma.len() == b.luma.len() && a.cunder.len() == b.cunder.len());
    if !same_shape {
        return Err("the saved signals or pictures are not the size of the present build's".into());
    }
    if now.pictures == saved.pictures && now.fields.iter().zip(&saved.fields).all(|(a, b)| same_field(a, b)) {
        return Ok(Metrics::default());
    }
    let mut m = Metrics { identical: false, ..Metrics::default() };
    let (mut luma, mut rf, mut rf_ref) = (Vec::new(), Vec::new(), Vec::new());
    let (mut cunder, mut cunder_ref) = (Vec::new(), Vec::new());
    for (a, b) in now.fields.iter().zip(&saved.fields) {
        let diff = abs_diff(&a.luma, &b.luma);
        // lines are counted field by field, as each field starts a line of its own
        m.luma_lines += changed_lines(&diff, now.bb_per_line, LINE_DIFF_IRE);
        luma.extend(diff);
        cunder.extend(abs_diff(&a.cunder, &b.cunder));
        cunder_ref.extend_from_slice(&b.cunder);
        rf.extend(abs_diff(&a.rf, &b.rf));
        rf_ref.extend_from_slice(&b.rf);
        m.doc_fraction = m.doc_fraction.max(scalar_diff(a.doc_fraction, b.doc_fraction));
        m.carrier_level = m.carrier_level.max(scalar_diff(a.carrier_level, b.carrier_level));
        let change = a.n_transitions as i64 - b.n_transitions as i64;
        if change.abs() > m.n_transitions.abs() {
            m.n_transitions = change;
        }
    }
    m.luma_rms = rms(&luma);
    m.luma_p999 = percentile(&luma, PERCENTILE) as f64;
    m.luma_max = luma.iter().copied().fold(0.0, f32::max) as f64;
    let cunder_size = rms(&cunder_ref);
    m.cunder_rms = relative(rms(&cunder), cunder_size);
    m.cunder_max = relative(cunder.iter().copied().fold(0.0, f32::max) as f64, cunder_size);
    m.rf_rms = relative(rms(&rf), rms(&rf_ref));
    let psnrs: Vec<f64> = now.pictures.iter().zip(&saved.pictures).map(|(a, b)| psnr(a, b)).collect();
    m.psnr_min = psnrs.iter().copied().fold(f64::INFINITY, f64::min);
    // an equal frame has no finite figure, so the mean is over the frames that differ
    let differing: Vec<f64> = psnrs.into_iter().filter(|p| p.is_finite()).collect();
    if !differing.is_empty() {
        m.psnr_mean = differing.iter().sum::<f64>() / differing.len() as f64;
    }
    Ok(m)
}

// ------------------------------------------------------------------ thresholds

#[derive(Default)]
struct Thresholds {
    max_luma_rms: Option<f64>,
    max_luma_p999: Option<f64>,
    max_cunder_rms: Option<f64>,
    min_psnr: Option<f64>,
}

/// One line for each threshold the case breaches.
fn breaches(name: &str, m: &Metrics, t: &Thresholds) -> Vec<String> {
    let mut out = Vec::new();
    let maxima = [
        ("luma rms", m.luma_rms, t.max_luma_rms),
        ("luma p99.9", m.luma_p999, t.max_luma_p999),
        ("cunder rms", m.cunder_rms, t.max_cunder_rms),
    ];
    for (metric, value, limit) in maxima {
        if let Some(limit) = limit {
            if value.is_nan() || value > limit {
                out.push(format!("{name}: {metric} {value} is over {limit}"));
            }
        }
    }
    if let Some(limit) = t.min_psnr {
        if m.psnr_min < limit {
            out.push(format!("{name}: min PSNR {} is under {limit}", m.psnr_min));
        }
    }
    out
}

fn exit_status(breaches: &[String]) -> u8 {
    if breaches.is_empty() {
        0
    } else {
        EXIT_BREACH
    }
}

// ------------------------------------------------------------------ commands

fn git_head() -> Option<String> {
    let out = Command::new("git").args(["rev-parse", "HEAD"]).current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn save(dir: &Path) -> Result<u8, String> {
    let manifest = dir.join(MANIFEST);
    if manifest.exists() {
        return Err(format!("{} exists: not writing over a saved reference", manifest.display()));
    }
    fs::create_dir_all(dir).map_err(|e| io_error(dir, e))?;
    let mut text = String::new();
    let mut bytes = 0;
    for c in CASES {
        let r = render(c)?;
        bytes += save_case(&dir.join(c.name), &r)?;
        println!("{}: saved, {:.1} ms per frame", c.name, r.ms_per_frame);
        text += &format!("case {}\n", c.name);
    }
    if let Some(head) = git_head() {
        text += &format!("head {head}\n");
    }
    // written last, so a save that failed half way can be run again
    write(&manifest, text.as_bytes())?;
    println!("saved {} cases, {:.1} MB", CASES.len(), (bytes + text.len() as u64) as f64 / 1.0e6);
    Ok(0)
}

fn print_case(name: &str, m: &Metrics, now_ms: f64, saved_ms: f64) {
    if m.identical {
        println!("{name}: identical");
    } else {
        println!("{name}:");
        println!(
            "  luma IRE: rms {:.4}, p99.9 {:.4}, max {:.4}, lines over {LINE_DIFF_IRE}: {}",
            m.luma_rms, m.luma_p999, m.luma_max, m.luma_lines
        );
        println!("  cunder: rms {:.3e}, max {:.3e} (of the reference rms)", m.cunder_rms, m.cunder_max);
        println!("  rf: rms {:.3e} (of the reference rms)", m.rf_rms);
        println!(
            "  scalars: doc_fraction {:.3e}, carrier_level {:.3e}, n_transitions {:+}",
            m.doc_fraction, m.carrier_level, m.n_transitions
        );
        println!("  pictures PSNR dB: mean {:.2}, min {:.2}", m.psnr_mean, m.psnr_min);
    }
    println!("  time: {now_ms:.1} ms per frame, saved {saved_ms:.1}, {:+.1} %", percent_change(now_ms, saved_ms));
}

fn percent_change(now: f64, saved: f64) -> f64 {
    (now / saved - 1.0) * 100.0
}

/// The worst of each metric over the cases.
fn worst(all: &[Metrics]) -> Metrics {
    all.iter().fold(Metrics::default(), |w, m| Metrics {
        identical: w.identical && m.identical,
        luma_rms: w.luma_rms.max(m.luma_rms),
        luma_p999: w.luma_p999.max(m.luma_p999),
        luma_max: w.luma_max.max(m.luma_max),
        luma_lines: w.luma_lines.max(m.luma_lines),
        cunder_rms: w.cunder_rms.max(m.cunder_rms),
        cunder_max: w.cunder_max.max(m.cunder_max),
        rf_rms: w.rf_rms.max(m.rf_rms),
        doc_fraction: w.doc_fraction.max(m.doc_fraction),
        carrier_level: w.carrier_level.max(m.carrier_level),
        n_transitions: if m.n_transitions.abs() > w.n_transitions.abs() { m.n_transitions } else { w.n_transitions },
        psnr_mean: w.psnr_mean.min(m.psnr_mean),
        psnr_min: w.psnr_min.min(m.psnr_min),
    })
}

fn compare(dir: &Path, cases: &[&Case], thresholds: &Thresholds) -> Result<u8, String> {
    // every case is looked for before any is rendered, so a missing one is reported at once
    if !dir.join(MANIFEST).is_file() {
        return Err(format!("{} holds no saved reference", dir.display()));
    }
    for c in cases {
        if !dir.join(c.name).join(SCALARS).is_file() {
            return Err(format!("case {} is missing from {}", c.name, dir.display()));
        }
    }
    let mut all = Vec::new();
    let mut broken = Vec::new();
    let mut slowest = f64::NEG_INFINITY;
    for c in cases {
        let now = render(c)?;
        let saved = load_case(&dir.join(c.name), now.bb_per_line)?;
        let m = measure(&now, &saved).map_err(|e| format!("{}: {e}", c.name))?;
        print_case(c.name, &m, now.ms_per_frame, saved.ms_per_frame);
        slowest = slowest.max(percent_change(now.ms_per_frame, saved.ms_per_frame));
        broken.extend(breaches(c.name, &m, thresholds));
        all.push(m);
    }
    let w = worst(&all);
    println!(
        "worst of {} cases: luma rms {:.4}, p99.9 {:.4}, max {:.4}, lines {}; cunder rms {:.3e}, max {:.3e}; rf rms {:.3e}; \
         doc_fraction {:.3e}, carrier_level {:.3e}, n_transitions {:+}; PSNR mean {:.2}, min {:.2}; time {slowest:+.1} %",
        all.len(),
        w.luma_rms,
        w.luma_p999,
        w.luma_max,
        w.luma_lines,
        w.cunder_rms,
        w.cunder_max,
        w.rf_rms,
        w.doc_fraction,
        w.carrier_level,
        w.n_transitions,
        w.psnr_mean,
        w.psnr_min,
    );
    for b in &broken {
        println!("breach: {b}");
    }
    Ok(exit_status(&broken))
}

fn parse_threshold(flag: &str, value: &str) -> Result<f64, String> {
    value.parse::<f64>().ok().filter(|v| !v.is_nan()).ok_or_else(|| format!("{flag}: '{value}' is not a number"))
}

fn run(args: &[String]) -> Result<u8, String> {
    match args {
        [command, dir] if command == "save" => save(Path::new(dir)),
        [command, dir, options @ ..] if command == "compare" => {
            let mut cases: Vec<&Case> = CASES.iter().collect();
            let mut t = Thresholds::default();
            for pair in options.chunks(2) {
                let [flag, value] = pair else { return Err(USAGE.into()) };
                match flag.as_str() {
                    "--cases" => {
                        cases = value
                            .split(',')
                            .map(|name| CASES.iter().find(|c| c.name == name).ok_or_else(|| format!("unknown case '{name}'")))
                            .collect::<Result<_, _>>()?;
                    }
                    "--max-luma-rms" => t.max_luma_rms = Some(parse_threshold(flag, value)?),
                    "--max-luma-p999" => t.max_luma_p999 = Some(parse_threshold(flag, value)?),
                    "--max-cunder-rms" => t.max_cunder_rms = Some(parse_threshold(flag, value)?),
                    "--min-psnr" => t.min_psnr = Some(parse_threshold(flag, value)?),
                    _ => return Err(USAGE.into()),
                }
            }
            compare(Path::new(dir), &cases, &t)
        }
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(status) => ExitCode::from(status),
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(EXIT_ERROR)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_and_percentile_of_small_vectors() {
        let a = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(rms(&abs_diff(&a, &a)), 0.0);
        assert_eq!(percentile(&abs_diff(&a, &a), PERCENTILE), 0.0);
        assert!((rms(&[3.0, 4.0]) - 12.5f64.sqrt()).abs() < 1e-12);
        assert_eq!(percentile(&[4.0, 1.0, 3.0, 2.0], 0.5), 2.0);
        assert_eq!(percentile(&[4.0, 1.0, 3.0, 2.0], PERCENTILE), 4.0);
        assert_eq!(abs_diff(&[f32::NAN], &[0.0]), [f32::INFINITY]);
    }

    #[test]
    fn a_line_with_several_changed_samples_is_counted_once() {
        let a = [0.0; 8];
        assert_eq!(changed_lines(&abs_diff(&a, &a), 4, LINE_DIFF_IRE), 0);
        let b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.6, -0.7, 0.5];
        assert_eq!(changed_lines(&abs_diff(&a, &b), 4, LINE_DIFF_IRE), 1);
    }

    #[test]
    fn psnr_of_equal_and_different_frames() {
        assert_eq!(psnr(&[10, 20, 30], &[10, 20, 30]), f64::INFINITY);
        // every value off by one: 20 log10(255)
        assert!((psnr(&[10, 20, 30], &[11, 19, 31]) - 48.130_803_608_679_1).abs() < 1e-9);
        assert!(psnr(&[0, 0], &[255, 255]).abs() < 1e-12);
    }

    #[test]
    fn thresholds_give_the_exit_status() {
        let equal = Metrics::default();
        let strict = Thresholds {
            max_luma_rms: Some(0.0),
            max_luma_p999: Some(0.0),
            max_cunder_rms: Some(0.0),
            min_psnr: Some(parse_threshold("--min-psnr", "inf").unwrap()),
        };
        assert_eq!(exit_status(&breaches("a", &equal, &strict)), 0);
        let off = Metrics { luma_rms: 0.2, psnr_min: 60.0, ..equal };
        assert_eq!(breaches("a", &off, &strict).len(), 2);
        assert_eq!(exit_status(&breaches("a", &off, &strict)), EXIT_BREACH);
        let loose = Thresholds { max_luma_rms: Some(0.2), min_psnr: Some(50.0), ..Thresholds::default() };
        assert_eq!(exit_status(&breaches("a", &off, &loose)), 0);
        assert_eq!(exit_status(&breaches("a", &off, &Thresholds::default())), 0);
    }
}
