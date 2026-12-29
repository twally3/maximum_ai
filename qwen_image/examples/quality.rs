//! Read the logs and actual PNGs from benches/quality.sh. The slide comparison
//! embeds the untouched files so it works offline without a local server.
use std::{fmt::Write, fs, path::Path, process::Command};

#[cfg(qwen_metal)]
fn pixels(path: &Path) -> (u32, u32, Vec<u8>) {
    qwen_image::read_rgba(path).unwrap()
}

#[cfg(not(qwen_metal))]
fn pixels(_path: &Path) -> (u32, u32, Vec<u8>) {
    panic!("The comparison viewer requires Apple silicon");
}

// Average absolute channel change on black, and mean local SSIM on luma.
// Nonoverlapping 8x8 windows with uniform weights and population covariance.
fn compare(w: u32, h: u32, a: &[u8], b: &[u8]) -> (f64, f64, f64) {
    let (w, h) = (w as usize, h as usize);
    assert_eq!(
        (w % 8, h % 8, a.len(), b.len()),
        (0, 0, w * h * 4, w * h * 4)
    );
    let mut rgb = 0u64;
    let mut alpha = 0u64;
    let mut similarity = 0.;
    for row in (0..h).step_by(8) {
        for col in (0..w).step_by(8) {
            let (mut x, mut y, mut xx, mut yy, mut xy) = (0., 0., 0., 0., 0.);
            for j in row..row + 8 {
                for i in col..col + 8 {
                    let p = (j * w + i) * 4;
                    let gray = |v: &[u8]| {
                        0.299 * v[p] as f64 + 0.587 * v[p + 1] as f64 + 0.114 * v[p + 2] as f64
                    };
                    let (u, v) = (gray(a), gray(b));
                    x += u;
                    y += v;
                    xx += u * u;
                    yy += v * v;
                    xy += u * v;
                    for k in p..p + 3 {
                        rgb += a[k].abs_diff(b[k]) as u64;
                    }
                    alpha += a[p + 3].abs_diff(b[p + 3]) as u64;
                }
            }
            x /= 64.;
            y /= 64.;
            let (c1, c2) = (2.55_f64.powi(2), 7.65_f64.powi(2));
            similarity += (2. * x * y + c1) * (2. * (xy / 64. - x * y) + c2)
                / ((x * x + y * y + c1) * (xx / 64. - x * x + yy / 64. - y * y + c2));
        }
    }
    let n = (w * h) as f64;
    (
        rgb as f64 / (3. * n),
        alpha as f64 / n,
        similarity * 64. / n,
    )
}

// Count the actual work in each request, excluding warm-up and estimates.
fn evaluations(log: &str, job: usize) -> usize {
    let run = log.split("\nRun ").nth(job).expect("missing job log");
    let count = run
        .lines()
        .filter(|line| {
            line.starts_with("Step ")
                && !line.ends_with("(reused)")
                && !line.ends_with("(extrapolated)")
        })
        .count();
    assert!(count > 0, "missing denoising steps for job {job}");
    count
}

fn main() {
    let root = Path::new("outputs/qwen_image/quality");
    let mut data = String::new();
    let mut csv = String::from(
        "model,scene,mode,seconds,metal_gb_before_denoising,rgb_mae,alpha_mae,luma_ssim,denoiser_evaluations\n",
    );
    let modes = [
        "bf16",
        "light",
        "balanced",
        "taylor",
        "merge",
        "taylor-merge",
        "q8",
        "q4",
    ];
    for (model, scene, line) in [
        ("turbo", "teapot", 1),
        ("turbo", "lake", 2),
        ("turbo", "edit", 3),
        ("base", "teapot", 1),
        ("turbo", "wide", 0),
    ] {
        let reference = root.join("bf16").join(model).join(format!("{scene}.png"));
        if scene == "wide"
            && (!reference.exists()
                || !modes[1..]
                    .iter()
                    .any(|mode| root.join(mode).join("turbo/wide.png").exists()))
        {
            continue;
        }
        let (w, h, original) = pixels(&reference);
        for mode in modes {
            let dir = root.join(mode).join(model);
            let path = dir.join(format!("{scene}.png"));
            if !path.exists() {
                continue;
            }
            let (iw, ih, other) = pixels(&path);
            assert_eq!((iw, ih), (w, h));
            let (rgb, alpha, ssim) = compare(w, h, &original, &other);
            let log_name = if scene == "wide" {
                "wide.log"
            } else {
                "run.log"
            };
            let log = fs::read_to_string(dir.join(log_name)).unwrap();
            let calls = evaluations(&log, line);
            let (seconds, mem) = if scene == "wide" {
                (
                    log.lines()
                        .find_map(|s| s.strip_prefix("real "))
                        .unwrap()
                        .parse::<f64>()
                        .unwrap(),
                    0.,
                )
            } else {
                let times = fs::read_to_string(dir.join("times.jsonl")).unwrap();
                let result = times.lines().nth(line).unwrap();
                assert!(result.contains("\"ok\":true"));
                let seconds = result
                    .split("\"seconds\":")
                    .nth(1)
                    .unwrap()
                    .trim_end_matches('}')
                    .parse::<f64>()
                    .unwrap();
                let mut mem = 0.;
                let gb = log
                    .lines()
                    .filter_map(|s| {
                        if let Some(m) = s.strip_prefix("Metal allocated ") {
                            mem = m.trim_end_matches("GB").parse::<f64>().unwrap();
                        }
                        s.starts_with("Prefix ready").then_some(mem)
                    })
                    .nth(line)
                    .unwrap();
                (seconds, gb)
            };
            let encoded = Command::new("/usr/bin/base64")
                .arg("-i")
                .arg(&path)
                .output()
                .unwrap();
            assert!(encoded.status.success());
            let image = String::from_utf8(encoded.stdout).unwrap();
            let memory = if mem > 0. {
                format!("{mem:.2}")
            } else {
                String::new()
            };
            writeln!(
                &mut csv,
                "{model},{scene},{mode},{seconds:.3},{memory},{rgb:.3},{alpha:.4},{ssim:.5},{calls}"
            )
            .unwrap();
            writeln!(&mut data,"{{job:'{model}-{scene}',mode:'{mode}',w:{w},h:{h},time:{seconds},calls:{calls},gb:{mem},rgb:{rgb:.3},alpha:{alpha:.4},ssim:{ssim:.5},src:'data:image/png;base64,{}'}},",image.trim()).unwrap();
        }
    }
    let html = include_str!("../benches/quality.html").replace("/* RESULTS */", &data);
    fs::write(root.join("index.html"), html).unwrap();
    fs::write(root.join("results.csv"), &csv).unwrap();
    print!("{csv}");
}

#[test]
fn metrics() {
    let a = [128; 256];
    let b = [64; 256];
    assert_eq!(compare(8, 8, &a, &a), (0., 0., 1.));
    let (rgb, alpha, s) = compare(8, 8, &a, &b);
    assert_eq!((rgb, alpha), (64., 64.));
    assert!(s > 0.79 && s < 0.81);
}

#[test]
fn evaluations_exclude_warmup_and_estimates() {
    let log = "Step 1/1 1s\nRun 1 1s\nStep 1/4 1s\nStep 2/4 0s (reused)\nStep 3/4 1s\nStep 4/4 0s (extrapolated)\nRun 1 2s";
    assert_eq!(evaluations(log, 0), 1);
    assert_eq!(evaluations(log, 1), 2);
}
