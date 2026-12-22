//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use icarus::align::{align_pair, AlignParams, PairResult};
use icarus::dp::DpWork;
use icarus::geom::{Transform, V3};
use icarus::prep::{prepare, PrepParams, Prepared};
use icarus::structure::{read_structure, Structure};

pub fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

pub fn load(name: &str) -> Structure {
    read_structure(&data(name), None, false).unwrap()
}

pub fn load_atoms(name: &str) -> Structure {
    read_structure(&data(name), None, true).unwrap()
}

pub fn prep(s: Structure) -> Prepared {
    prepare(s, &PrepParams::default())
}

pub fn run(a: Structure, b: Structure) -> PairResult {
    let mut w = DpWork::default();
    align_pair(&prep(a), &prep(b), &AlignParams::default(), &mut w)
}

/// Align two structures; returns the result and both prepared structures.
pub fn aligned(a: Structure, b: Structure) -> (PairResult, Prepared, Prepared) {
    let (pa, pb) = (prep(a), prep(b));
    let mut w = DpWork::default();
    let r = align_pair(&pa, &pb, &AlignParams::default(), &mut w);
    (r, pa, pb)
}

/// Rotation by `deg` degrees around the axis through `p` along `u` (unit).
pub fn rotation_about(p: V3, u: V3, deg: f64) -> Transform {
    let (s, c) = deg.to_radians().sin_cos();
    let (x, y, z) = (u[0], u[1], u[2]);
    let r = [
        [
            c + x * x * (1.0 - c),
            x * y * (1.0 - c) - z * s,
            x * z * (1.0 - c) + y * s,
        ],
        [
            y * x * (1.0 - c) + z * s,
            c + y * y * (1.0 - c),
            y * z * (1.0 - c) - x * s,
        ],
        [
            z * x * (1.0 - c) - y * s,
            z * y * (1.0 - c) + x * s,
            c + z * z * (1.0 - c),
        ],
    ];
    let rp = [
        r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
        r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
        r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
    ];
    Transform {
        r,
        t: [p[0] - rp[0], p[1] - rp[1], p[2] - rp[2]],
    }
}

pub fn transform_residues(s: &mut Structure, from: usize, tr: &Transform) {
    for i in from..s.len() {
        s.ca[i] = tr.apply(&s.ca[i]);
        let b = &mut s.backbone[i];
        for a in [&mut b.n, &mut b.ca, &mut b.c, &mut b.o]
            .into_iter()
            .flatten()
        {
            *a = tr.apply(a);
        }
    }
}

/// A copy of `a` whose second half is rotated by 50 degrees about a hinge.
pub fn hinged(a: &Structure) -> Structure {
    hinged_at(a, a.len() / 2, 50.0)
}

/// Residues `h..` turned by `deg` degrees about an axis through residue `h`,
/// roughly perpendicular to the chain there.
pub fn hinged_at(a: &Structure, h: usize, deg: f64) -> Structure {
    let mut b = a.clone();
    let axis = {
        let d = [
            a.ca[h + 1][0] - a.ca[h - 1][0],
            a.ca[h + 1][1] - a.ca[h - 1][1],
            a.ca[h + 1][2] - a.ca[h - 1][2],
        ];
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        // an axis roughly perpendicular to the chain at the hinge
        let v = [d[1] / n, -d[0] / n, 0.0];
        let nv = (v[0] * v[0] + v[1] * v[1]).sqrt();
        [v[0] / nv, v[1] / nv, 0.0]
    };
    transform_residues(&mut b, h, &rotation_about(a.ca[h], axis, deg));
    b
}

/// The icarus binary built for these tests.
pub fn icarus() -> Command {
    Command::new(env!("CARGO_BIN_EXE_icarus"))
}

pub fn run_ok(cmd: &mut Command) -> Output {
    let o = cmd.output().unwrap();
    assert!(
        o.status.success(),
        "command failed: {cmd:?}\nstderr:\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    o
}

pub fn run_fail(cmd: &mut Command) -> Output {
    let o = cmd.output().unwrap();
    assert!(!o.status.success(), "command should have failed: {cmd:?}");
    o
}

pub fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

pub fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// The first `n` tab-separated columns of every line.
pub fn keep_columns(text: &str, n: usize) -> String {
    text.lines()
        .map(|l| l.split('\t').take(n).collect::<Vec<_>>().join("\t") + "\n")
        .collect()
}

/// Every line without its tab-separated column `k` (0-based).
pub fn drop_column(text: &str, k: usize) -> String {
    text.lines()
        .map(|l| {
            l.split('\t')
                .enumerate()
                .filter(|(i, _)| *i != k)
                .map(|(_, x)| x)
                .collect::<Vec<_>>()
                .join("\t")
                + "\n"
        })
        .collect()
}
