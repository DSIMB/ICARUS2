//! Statistical significance of an alignment: P-values, E-values and bits from
//! null models of the rigid and connected kernel sums, per mode, fitted on
//! unrelated pairs of experimental and predicted structures.
//!
//! The P-value of a score S of two structures is the share of unrelated
//! pairs with the same descriptors (`crate::descriptors`: lengths and, if the
//! model has them, what each structure is made of) that score at least S.
//!
//! - **Bounded log-barrier quantiles.** Because the kernel sum S is bounded above
//!   by the shorter chain length `L_min` (floored at `exp(k_lo)` for tiny peptides
//!   below the lower spline knot via `lmin_eff`), quantiles at the survival `LEVELS`
//!   are modelled linearly in a knot-clamped descriptor basis (`row`) on the
//!   log-barrier scale `ln T(S / L_min_eff)`, where `T(x) = -ln(max(1 - x, 1e-4))`,
//!   and inverted strictly inside `(0, L_min_eff)` via
//!   `Q_k = L_min_eff * (1 - exp(-exp(eta_k)))`. Sorted, they do not cross; between
//!   two levels `ln P` is linear in `S`; below the first, `P = 1`.
//! - **Tail.** Beyond the threshold quantile `Q` (`LEVELS[tau]`), the excess on the
//!   log-barrier scale `y = max(0, (T(S/L_min_eff) - T(Q/L_min_eff)) / spread)`, with
//!   `spread = max(T(Q/L_min_eff) - T(Q'/L_min_eff), min_spread * T(Q/L_min_eff), 1e-6)`,
//!   follows a generalised Pareto distribution: `P = tau (1 + k y / sigma)^(-1/k)`
//!   (`k = 0`: `tau exp(-y / sigma)`), never 0. The scale `sigma` is a constant or
//!   linear in the clamped log lengths. (Legacy unclamped `ln S` nulls survive only
//!   in `ln_p_model_v22` as fixed input features for the homology classifier.)
//! - **Recalibration.** The P-value printed is max(p, g(p)), g being the share
//!   of unrelated pairs of fold groups the model had not seen whose P-value
//!   was at most p (a table; beyond its end, p times the ratio reached
//!   there). It can raise a P-value and never lowers it.
//! - **Upper limit.** The 97.5th percentile of the printed P-value when the
//!   tail and the recalibration are fitted again on draws of the fold groups.
//!
//! The reported E-value (`evalue`, `bits`) is the rigid score's; the
//! connected one has its own null (`evalue_conn`); the combined one is
//! Bonferroni's: twice the smaller of the two P-values.
//!
//! `icarus msa` has two nulls of its own, of the rigid score: two structures
//! aligned as it aligns two seeds (`seed_pair`), and a structure aligned to
//! a consensus model that does not hold it (`onto_model`). The significance
//! of a member of a multiple alignment is made of them (`crate::mc::MemberSig`).

use crate::align::Mode;
use crate::descriptors::Descriptors;
use crate::evalue_coef::{
    Null, V22Null, LEVELS, MSA_MODEL, MSA_SEED, NULLS, RANGE, RANGE_MODEL, V22_GLOBAL,
};

/// What the P-value of a solution rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Basis {
    /// Inside the recalibration table and the range of the structures the
    /// null was fitted on.
    Table,
    /// Below the end of the recalibration table: the tail model scaled by the
    /// end-of-table recalibration factor.
    Tail,
    /// A length or another descriptor of one of the structures lies outside
    /// the range of the structures the null was fitted on.
    Range,
    /// No null was fitted for this kind of alignment: the P-value is 1
    /// (`msa::MemberSig::unfitted`).
    Unfitted,
}

impl Basis {
    pub fn name(self) -> &'static str {
        match self {
            Basis::Table => "table",
            Basis::Tail => "tail",
            Basis::Range => "range",
            Basis::Unfitted => "none",
        }
    }

    /// The marker in words, for a line of a report.
    pub fn words(self) -> &'static str {
        match self {
            Basis::Table => "inside the recalibration table",
            Basis::Tail => "below the end of the recalibration table (tail model scaled by the end-of-table recalibration factor)",
            Basis::Range => "a structure outside the range of those the null was fitted on",
            Basis::Unfitted => "no null was fitted for this kind of alignment",
        }
    }
}

/// What the nulls know of two structures, in words (for a report): the
/// descriptors of the candidate that was fitted (`Null::candidate`).
pub fn conditioned_on() -> &'static str {
    match NULLS[0][0].candidate {
        0 => "of these lengths",
        1 => "of these lengths and helix and strand contents",
        _ => "of these lengths, helix and strand contents and compactness",
    }
}

/// Significance of one alignment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Significance {
    /// Natural logs of the P-values: rigid (the reported one), connected,
    /// combined.
    pub ln_p_rigid: f64,
    pub ln_p_conn: f64,
    pub ln_p_comb: f64,
    /// ln of the upper limit of the rigid P-value.
    pub ln_p_upper: f64,
    pub basis: Basis,
    /// ln of the upper limit and basis of the connected P-value.
    pub ln_p_conn_upper: f64,
    pub basis_conn: Basis,
    /// ln of the P-values of the model before its recalibration, rigid and
    /// connected: what the null gives for structures of fold groups it was
    /// fitted on (two features of the probability of homology,
    /// `output::homology_features`; not what the E-values are made of).
    pub ln_p_model: [f64; 2],
}

impl Significance {
    /// ln of the E-value (rigid score) for a search of `n` structures.
    pub fn ln_evalue(&self, n: u64) -> f64 {
        self.ln_p_rigid + ln_n(n)
    }
    pub fn ln_evalue_conn(&self, n: u64) -> f64 {
        self.ln_p_conn + ln_n(n)
    }
    pub fn ln_evalue_comb(&self, n: u64) -> f64 {
        self.ln_p_comb + ln_n(n)
    }
    pub fn ln_evalue_upper(&self, n: u64) -> f64 {
        self.ln_p_upper + ln_n(n)
    }
    pub fn ln_evalue_conn_upper(&self, n: u64) -> f64 {
        self.ln_p_conn_upper + ln_n(n)
    }
    /// -log2 of the P-value of the rigid score: E = n 2^-bits.
    pub fn bits(&self) -> f64 {
        -self.ln_p_rigid / std::f64::consts::LN_2
    }
}

/// ln of the structures searched (at least 1).
fn ln_n(n: u64) -> f64 {
    (n.max(1) as f64).ln()
}

/// An E-value as printed in tables and reports: three significant digits and
/// a two-digit exponent ("1.23e-05", "4.50e+02"), from its natural log so that
/// values below the smallest double stay readable.
pub fn format_ln(ln_e: f64) -> String {
    format_ln_digits(ln_e, 2)
}

/// As `format_ln`, with `digits` decimals in the mantissa.
pub fn format_ln_digits(ln_e: f64, digits: usize) -> String {
    if !ln_e.is_finite() {
        return if ln_e > 0.0 {
            "inf".to_string()
        } else {
            format!("{:.*}e+00", digits, 0.0)
        };
    }
    let l10 = ln_e / std::f64::consts::LN_10;
    let mut x = l10.floor();
    let unit = 10f64.powi(digits as i32);
    let mut m = (10f64.powf(l10 - x) * unit).round() / unit;
    if m >= 10.0 {
        m /= 10.0;
        x += 1.0;
    }
    let x = x as i64;
    format!(
        "{m:.*}e{}{:02}",
        digits,
        if x < 0 { '-' } else { '+' },
        x.abs()
    )
}

/// `format_ln` of the E-value `e`.
pub fn format(e: f64) -> String {
    format_ln(e.ln())
}

/// Natural cubic spline basis of `x` at `knots`: 1, x and one cubic term per
/// inner knot but the last; linear outside the first and the last knot.
fn natural_basis(x: f64, knots: &[f64], out: &mut Vec<f64>) {
    let k = knots.len();
    let cube = |v: f64| if v > 0.0 { v * v * v } else { 0.0 };
    let d = |j: usize| (cube(x - knots[j]) - cube(x - knots[k - 1])) / (knots[k - 1] - knots[j]);
    out.push(1.0);
    out.push(x);
    let last = d(k - 2);
    for j in 0..k - 2 {
        out.push(d(j) - last);
    }
}

/// The values of a structure's descriptors as they enter the basis, in the
/// order helix, strand, elements, longest helix, compactness, breaks (the
/// last as ln(1 + breaks)), each held inside the range of the model.
fn entering(null: &Null, d: &Descriptors) -> [f64; 6] {
    let raw = [
        d.helix,
        d.strand,
        d.elements,
        d.long_helix,
        d.compact,
        d.breaks.ln_1p(),
    ];
    let mut out = [0.0; 6];
    for k in 0..6 {
        out[k] = raw[k].clamp(null.lo[k], null.hi[k]);
    }
    out
}

/// Which of two structures `a` (the query) and `b` is structure 1 of a
/// basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Roles {
    /// The shorter (`a` at equal lengths): the basis does not change when
    /// the two are swapped.
    Shorter,
    /// `a`.
    First,
    /// `b`.
    Second,
}

impl Roles {
    /// In global and local modes 1 is the shorter, in gloloc the query, in
    /// locglo the target (1 sets the scale of the kernel).
    fn of(mode: Mode) -> Self {
        match mode {
            Mode::Global | Mode::Local => Roles::Shorter,
            Mode::Gloloc => Roles::First,
            Mode::Locglo => Roles::Second,
        }
    }

    fn apply<'a>(
        self,
        a: &'a Descriptors,
        b: &'a Descriptors,
    ) -> (&'a Descriptors, &'a Descriptors) {
        let swap = match self {
            Roles::Shorter => b.len < a.len,
            Roles::First => false,
            Roles::Second => true,
        };
        if swap {
            (b, a)
        } else {
            (a, b)
        }
    }
}

fn ln_len(d: &Descriptors) -> f64 {
    (d.len.max(1) as f64).ln()
}

/// Design-matrix basis row for structures `s1` and `s2` in their respective roles,
/// with log lengths clamped to outer knots (preventing runaway extrapolation on tiny
/// or giant chains while keeping `t = x2_raw - x1_raw` continuous and zero at equal lengths).
fn row(null: &Null, symmetric: bool, s1: &Descriptors, s2: &Descriptors) -> Vec<f64> {
    let (x1_raw, x2_raw) = (ln_len(s1), ln_len(s2));
    let x1 = x1_raw.clamp(null.knots1[0], null.knots1[null.knots1.len() - 1]);
    let x2 = x2_raw.clamp(null.knots2[0], null.knots2[null.knots2.len() - 1]);
    let (mut b1, mut b2) = (Vec::new(), Vec::new());
    natural_basis(x1, null.knots1, &mut b1);
    natural_basis(x2, null.knots2, &mut b2);
    let mut cols = Vec::with_capacity(b1.len() * b2.len() + 78);
    for u in &b1 {
        for v in &b2 {
            cols.push(u * v);
        }
    }
    if null.candidate == 0 {
        return cols;
    }
    let (d1, d2) = (entering(null, s1), entering(null, s2));
    let (h1, e1, h2, e2) = (d1[0], d1[1], d2[0], d2[1]);
    let [cx1, cx2, cs, ct] = null.centre;
    let s = (x1 + x2) / 2.0 - cs;
    let k_lo = null.knots1[0];
    let t = (x2_raw.max(k_lo) - x1_raw.max(k_lo)).clamp(
        0.0,
        (null.knots2[null.knots2.len() - 1] - null.knots1[0]).max(0.0),
    );
    let tc = t - ct;
    let (z1, z2) = (x1 - cx1, x2 - cx2);
    if symmetric {
        let base = [
            h1 + h2,
            e1 + e2,
            h1 * h2,
            e1 * e2,
            h1 * e2 + e1 * h2,
            h1 * h1 + h2 * h2,
            e1 * e1 + e2 * e2,
            h1 * e1 + h2 * e2,
        ];
        cols.extend(base);
        cols.extend(base.map(|v| v * s));
        cols.extend(base.map(|v| v * tc));
        cols.extend([
            (h1 - h2) * t,
            (e1 - e2) * t,
            (h1 * h1 - h2 * h2) * t,
            (e1 * e1 - e2 * e2) * t,
        ]);
    } else {
        let base = [
            h1,
            e1,
            h2,
            e2,
            h1 * h1,
            e1 * e1,
            h2 * h2,
            e2 * e2,
            h1 * e1,
            h2 * e2,
            h1 * h2,
            e1 * e2,
            h1 * e2,
            e1 * h2,
        ];
        cols.extend(base);
        cols.extend(base.map(|v| v * z1));
        cols.extend(base.map(|v| v * z2));
    }
    if null.candidate == 2 {
        // elements, longest helix, compactness, breaks of 1 and of 2
        let (m1, m2) = (&d1[2..6], &d2[2..6]);
        if symmetric {
            cols.extend((0..4).map(|k| m1[k] + m2[k]));
            cols.extend((0..4).map(|k| m1[k] * m1[k] + m2[k] * m2[k]));
            cols.extend((0..4).map(|k| m1[k] * m2[k]));
            cols.extend((0..4).map(|k| (m1[k] + m2[k]) * s));
            cols.extend((0..4).map(|k| (m1[k] - m2[k]) * t));
        } else {
            let flat: Vec<f64> = m1.iter().chain(m2).copied().collect();
            cols.extend(flat.iter());
            cols.extend(flat.iter().map(|v| v * v));
            cols.extend((0..4).map(|k| m1[k] * m2[k]));
            cols.extend(flat.iter().map(|v| v * z1));
            cols.extend(flat.iter().map(|v| v * z2));
        }
    }
    cols
}

/// Quantiles of S strictly in `(0, lmin)` at the `LEVELS`, inverted from sorted
/// quantiles of `ln T(S / lmin)`: `Q_k = lmin * (1 - exp(-exp(eta_k)))`.
fn quantiles(null: &Null, row: &[f64], lmin: f64) -> Vec<f64> {
    let mut eta: Vec<f64> = null
        .coef
        .iter()
        .map(|c| {
            // (a table of another basis would be cut short without a word)
            assert_eq!(c.len(), row.len(), "table and basis disagree");
            c.iter().zip(row).map(|(a, b)| a * b).sum::<f64>()
        })
        .collect();
    eta.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eta.iter()
        .map(|&v| -lmin * (-v.min(50.0).exp()).exp_m1())
        .collect()
}

/// ln G(y) of the generalised Pareto tail.
fn ln_tail(y: f64, shape: f64, scale: f64) -> f64 {
    let y = y.max(0.0);
    if shape > 1e-9 {
        -(shape * y / scale).ln_1p() / shape
    } else {
        -y / scale
    }
}

/// A scale of the tail that depends on the lengths stays above this share of
/// its value at the centre of the lengths.
const SCALE_FLOOR: f64 = 0.1;

/// Floor on `1 - S / L_min` in the log-barrier tail transform
/// `T(x) = -ln(max(1 - x, LOG_BARRIER_EPS))`.
/// Corresponds to RMSD ~ 0.01 * d0 (~0.03–0.08 A, well below coordinate
/// precision), keeping `ln P` and `bits` finite at exact self-alignment
/// (`S = L_min`).
pub const LOG_BARRIER_EPS: f64 = 1e-4;

/// Log-barrier transform `T(S / L_min) = -ln(max(1 - S / L_min, eps))`
/// respecting the exact mathematical upper bound `S <= L_min`.
#[inline]
pub fn log_barrier(s: f64, lmin: f64) -> f64 {
    -(1.0 - s / lmin).max(LOG_BARRIER_EPS).ln()
}

/// Scale of the tail for structures of log lengths `x1` and `x2` (in their
/// roles), clamped to the fitted outer knots.
fn tail_scale(null: &Null, x1_raw: f64, x2_raw: f64) -> f64 {
    let [a, b] = null.slope;
    if a == 0.0 && b == 0.0 {
        return null.scale;
    }
    let x1 = x1_raw.clamp(null.knots1[0], null.knots1[null.knots1.len() - 1]);
    let x2 = x2_raw.clamp(null.knots2[0], null.knots2[null.knots2.len() - 1]);
    (null.scale + a * (x1 - null.centre[0]) + b * (x2 - null.centre[1]))
        .max(SCALE_FLOOR * null.scale)
}

/// ln of the P-value of the model, and, when the score lies beyond the
/// threshold, its excess in units of `scale` (the local spread on the
/// log-barrier scale `T(S / L_min)` times the scale of the tail). The spread
/// is the distance between two transformed quantiles; where they nearly
/// coincide it is held at the share `min_spread` of the transformed threshold,
/// half the typical one: the excess is otherwise without bound.
fn ln_p_model(null: &Null, q: &[f64], s: f64, lmin: f64, scale: f64) -> (f64, Option<f64>) {
    let last = null.tau;
    if s.is_nan() || s < q[0] {
        return (0.0, None);
    }
    if s >= q[last] {
        let t_tau = log_barrier(q[last], lmin);
        let t_sp = log_barrier(q[null.spread], lmin);
        let t_s = log_barrier(s, lmin);
        let spread = (t_tau - t_sp).max(null.min_spread * t_tau).max(1e-6);
        let y = ((t_s - t_tau) / spread).max(0.0);
        return (
            LEVELS[last].ln() + ln_tail(y, null.shape, scale),
            Some(y / scale),
        );
    }
    let mut m = 0;
    while m + 2 <= last && s >= q[m + 1] {
        m += 1;
    }
    let f = if q[m + 1] > q[m] {
        ((s - q[m]) / (q[m + 1] - q[m])).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let (a, b) = (LEVELS[m].ln(), LEVELS[m + 1].ln());
    (a + f * (b - a), None)
}

/// Linear interpolation of `ys` at `x` on the increasing grid `xs`, held at
/// its ends.
fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let i = xs.partition_point(|v| *v <= x) - 1;
    let f = (x - xs[i]) / (xs[i + 1] - xs[i]);
    ys[i] + f * (ys[i + 1] - ys[i])
}

/// The recalibration with the table (`ln_p` decreasing from 0, `ln_g`):
/// max(p, g(p)); beyond the end of the table, p times the ratio reached there.
fn recalibrated(grid: &[f64], ln_g: &[f64], ln_p: f64) -> f64 {
    let n = grid.len();
    if ln_p < grid[n - 1] {
        return (ln_p + (ln_g[n - 1] - grid[n - 1]).max(0.0)).min(0.0);
    }
    // the grid decreases: find the segment that holds ln_p
    let i = grid.partition_point(|v| *v > ln_p).clamp(1, n - 1);
    let f = if grid[i - 1] > grid[i] {
        (grid[i - 1] - ln_p) / (grid[i - 1] - grid[i])
    } else {
        0.0
    };
    let g = ln_g[i - 1] + f * (ln_g[i] - ln_g[i - 1]);
    ln_p.max(g).min(0.0)
}

/// ln of the upper limit of the printed P-value (`y`: the excess in units of
/// the scale of the tail, beyond the threshold).
fn upper(null: &Null, ln_p: f64, y: Option<f64>, printed: f64) -> f64 {
    let u = match y {
        // the table of the body: ln p of the model from 0 down to the threshold
        None => recalibrated(null.upper_ln_p, null.upper_ln, ln_p),
        Some(y) => {
            let (ys, us) = (null.upper_u, null.upper_tail);
            let n = ys.len();
            if y <= ys[n - 1] {
                interp(ys, us, y)
            } else {
                // beyond the table: on the non-positive slope of its last segment
                let slope = ((us[n - 1] - us[n - 2]) / (ys[n - 1] - ys[n - 2])).min(0.0);
                us[n - 1] + (y - ys[n - 1]) * slope
            }
        }
    };
    u.max(printed).min(0.0)
}

/// Effective shorter-chain length consistent with the lower knot clamp in `row`:
/// equals `lmin` for every pair inside the fitted length range (`lmin >= exp(k_lo)`),
/// while flooring tiny peptides (`< 33 aa`) at `exp(k_lo)` so clamped fractional null
/// quantiles cannot shrink proportionally to `lmin` and produce spurious `1e-11` P-values
/// on random 5-residue overlaps.
fn lmin_eff(null: &Null, a: &Descriptors, b: &Descriptors) -> f64 {
    let lmin = a.len.min(b.len).max(1) as f64;
    let k_lo = null.knots1[0].min(null.knots2[0]);
    lmin.max(k_lo.exp())
}

/// (ln of the printed P-value, ln of its upper limit, whether the model's
/// P-value lies below the end of the recalibration table, ln of the P-value
/// of the model before the recalibration).
fn p_value(
    null: &Null,
    roles: Roles,
    a: &Descriptors,
    b: &Descriptors,
    s: f64,
) -> (f64, f64, bool, f64) {
    if s.is_nan() || s <= 0.0 {
        return (0.0, 0.0, false, 0.0);
    }
    let (s1, s2) = roles.apply(a, b);
    let lmin = lmin_eff(null, a, b);
    let q = quantiles(null, &row(null, roles == Roles::Shorter, s1, s2), lmin);
    let (lp, y) = ln_p_model(null, &q, s, lmin, tail_scale(null, ln_len(s1), ln_len(s2)));
    let printed = recalibrated(null.map_ln_p, null.map_ln_g, lp);
    let beyond = lp < null.map_ln_p[null.map_ln_p.len() - 1];
    (printed, upper(null, lp, y, printed), beyond, lp)
}

fn outside(d: &Descriptors, range: &[(f64, f64); 7]) -> bool {
    let v = [
        d.len as f64,
        d.helix,
        d.strand,
        d.elements,
        d.long_helix,
        d.compact,
        d.breaks,
    ];
    v.iter()
        .zip(range.iter())
        .any(|(x, (lo, hi))| x < lo || x > hi)
}

/// A length or another descriptor of the structure lies outside the range of
/// the structures the nulls were fitted on.
pub fn outside_range(d: &Descriptors) -> bool {
    outside(d, &RANGE)
}

/// One P-value of a null of `icarus msa`, with its upper limit and what it
/// rests on.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PValue {
    pub ln_p: f64,
    pub ln_upper: f64,
    pub basis: Basis,
}

fn basis(beyond: bool, out: bool) -> Basis {
    if out {
        Basis::Range
    } else if beyond {
        Basis::Tail
    } else {
        Basis::Table
    }
}

/// P-value of the rigid kernel sum of two structures aligned as `icarus msa`
/// aligns two seeds (`crate::mc::seed_pairs`): the share of unrelated pairs
/// with their descriptors that score as high so aligned.
pub fn seed_pair(a: &Descriptors, b: &Descriptors, raw_rigid: f64) -> PValue {
    let (ln_p, ln_upper, beyond, _) = p_value(&MSA_SEED, Roles::Shorter, a, b, raw_rigid);
    PValue {
        ln_p,
        ln_upper,
        basis: basis(beyond, outside_range(a) || outside_range(b)),
    }
}

/// P-value of the rigid kernel sum of a structure aligned to a consensus
/// model that was built without it (`crate::mc::Seeded::member`): the share
/// of structures unrelated to those of the model, with its descriptors, that
/// score as high on a model with these descriptors.
pub fn onto_model(member: &Descriptors, model: &Descriptors, raw_rigid: f64) -> PValue {
    let (ln_p, ln_upper, beyond, _) = p_value(&MSA_MODEL, Roles::First, member, model, raw_rigid);
    PValue {
        ln_p,
        ln_upper,
        basis: basis(
            beyond,
            outside_range(member) || outside(model, &RANGE_MODEL),
        ),
    }
}

fn nulls(mode: Mode) -> &'static [Null; 2] {
    &NULLS[match mode {
        Mode::Global => 0,
        Mode::Local => 1,
        Mode::Gloloc => 2,
        Mode::Locglo => 3,
    }]
}

/// Unclamped symmetric design-matrix row for the fixed linear-tail `ln S` global nulls.
fn row_v22(null: &V22Null, s1: &Descriptors, s2: &Descriptors) -> Vec<f64> {
    let (x1, x2) = (ln_len(s1), ln_len(s2));
    let (mut b1, mut b2) = (Vec::new(), Vec::new());
    natural_basis(x1, null.knots1, &mut b1);
    natural_basis(x2, null.knots2, &mut b2);
    let mut cols = Vec::with_capacity(b1.len() * b2.len() + 78);
    for u in &b1 {
        for v in &b2 {
            cols.push(u * v);
        }
    }
    if null.candidate == 0 {
        return cols;
    }
    let raw = |d: &Descriptors| {
        [
            d.helix.clamp(null.lo[0], null.hi[0]),
            d.strand.clamp(null.lo[1], null.hi[1]),
            d.elements.clamp(null.lo[2], null.hi[2]),
            d.long_helix.clamp(null.lo[3], null.hi[3]),
            d.compact.clamp(null.lo[4], null.hi[4]),
            d.breaks.ln_1p().clamp(null.lo[5], null.hi[5]),
        ]
    };
    let (d1, d2) = (raw(s1), raw(s2));
    let (h1, e1, h2, e2) = (d1[0], d1[1], d2[0], d2[1]);
    let [_, _, cs, ct] = null.centre;
    let s = (x1 + x2) / 2.0 - cs;
    let t = x2 - x1;
    let tc = t - ct;
    let base = [
        h1 + h2,
        e1 + e2,
        h1 * h2,
        e1 * e2,
        h1 * e2 + e1 * h2,
        h1 * h1 + h2 * h2,
        e1 * e1 + e2 * e2,
        h1 * e1 + h2 * e2,
    ];
    cols.extend(base);
    cols.extend(base.map(|v| v * s));
    cols.extend(base.map(|v| v * tc));
    cols.extend([
        (h1 - h2) * t,
        (e1 - e2) * t,
        (h1 * h1 - h2 * h2) * t,
        (e1 * e1 - e2 * e2) * t,
    ]);
    if null.candidate == 2 {
        let (m1, m2) = (&d1[2..6], &d2[2..6]);
        cols.extend((0..4).map(|k| m1[k] + m2[k]));
        cols.extend((0..4).map(|k| m1[k] * m1[k] + m2[k] * m2[k]));
        cols.extend((0..4).map(|k| m1[k] * m2[k]));
        cols.extend((0..4).map(|k| (m1[k] + m2[k]) * s));
        cols.extend((0..4).map(|k| (m1[k] - m2[k]) * t));
    }
    cols
}

/// Model-only `ln P` of the global rigid and connected scores under the fixed
/// linear-tail `ln S` global nulls (`V22_GLOBAL`). The fixed `homology_coef`
/// classifier (`prob`, `prob_logodds`) was trained on these exact two features;
/// keeping them decoupled from the bounded log-barrier E-value refit prevents
/// any drift in homology probability or search ranking.
pub fn ln_p_model_v22(a: &Descriptors, b: &Descriptors, raw_rigid: f64, raw_conn: f64) -> [f64; 2] {
    let [rigid, conn] = &V22_GLOBAL;
    let (s1, s2) = Roles::Shorter.apply(a, b);
    let (x1, x2) = (ln_len(s1), ln_len(s2));
    let mut out = [0.0f64; 2];
    for (idx, (null, s)) in [(rigid, raw_rigid), (conn, raw_conn)]
        .into_iter()
        .enumerate()
    {
        if s.is_nan() || s <= 0.0 {
            out[idx] = 0.0;
            continue;
        }
        let r = row_v22(null, s1, s2);
        let mut q: Vec<f64> = null
            .coef
            .iter()
            .map(|c| {
                assert_eq!(c.len(), r.len(), "v22 table and basis disagree");
                c.iter().zip(&r).map(|(a, b)| a * b).sum::<f64>()
            })
            .collect();
        q.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for v in &mut q {
            *v = v.exp();
        }
        let last = null.tau;
        if s < q[0] {
            out[idx] = 0.0;
        } else if s >= q[last] {
            let spread = (q[last] - q[null.spread])
                .max(null.min_spread * q[last])
                .max(1e-6);
            let [sa, sb] = null.slope;
            let scale = (null.scale + sa * (x1 - null.centre[0]) + sb * (x2 - null.centre[1]))
                .max(SCALE_FLOOR * null.scale);
            let y = (s - q[last]) / spread;
            out[idx] = LEVELS[last].ln() + ln_tail(y, null.shape, scale);
        } else {
            let mut m = 0;
            while m + 2 <= last && s >= q[m + 1] {
                m += 1;
            }
            let f = if q[m + 1] > q[m] {
                ((s - q[m]) / (q[m + 1] - q[m])).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let (la, lb) = (LEVELS[m].ln(), LEVELS[m + 1].ln());
            out[idx] = la + f * (lb - la);
        }
    }
    out
}

/// Significance of the kernel sums `raw_rigid` and `raw_conn` (as in
/// `summary::Scores`) of structures `a` (structure 1, the
/// query) and `b` aligned in `mode`.
pub fn significance(
    mode: Mode,
    a: &Descriptors,
    b: &Descriptors,
    raw_rigid: f64,
    raw_conn: f64,
) -> Significance {
    let [rigid, conn] = nulls(mode);
    let roles = Roles::of(mode);
    let out = outside_range(a) || outside_range(b);
    let (lr, ur, beyond, mr) = p_value(rigid, roles, a, b, raw_rigid);
    let (lc, uc, beyond_c, mc) = p_value(conn, roles, a, b, raw_conn);
    Significance {
        ln_p_rigid: lr,
        ln_p_conn: lc,
        // Bonferroni: valid whatever links the two scores
        ln_p_comb: (lr.min(lc) + std::f64::consts::LN_2).min(0.0),
        ln_p_upper: ur,
        basis: basis(beyond, out),
        ln_p_conn_upper: uc,
        basis_conn: basis(beyond_c, out),
        ln_p_model: [mr, mc],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spline_is_linear_outside_its_knots() {
        let knots = [1.0, 2.0, 3.0, 4.0];
        let at = |x: f64| {
            let mut v = Vec::new();
            natural_basis(x, &knots, &mut v);
            v
        };
        for (x0, x1, x2) in [(5.0, 6.0, 7.0), (-2.0, -1.0, 0.0)] {
            let (a, b, c) = (at(x0), at(x1), at(x2));
            for k in 0..a.len() {
                assert!((c[k] - 2.0 * b[k] + a[k]).abs() < 1e-9, "column {k}");
            }
        }
        assert_eq!(at(2.5).len(), 4);
    }

    #[test]
    fn the_table_raises_and_never_lowers() {
        // g(p) = p above ln p = -2, 2 p below
        let grid = [0.0, -2.0, -2.0001, -6.0];
        let ln_g = [0.0, -2.0, -2.0001 + 2f64.ln(), -6.0 + 2f64.ln()];
        assert!((recalibrated(&grid, &ln_g, -1.0) + 1.0).abs() < 1e-12);
        assert!((recalibrated(&grid, &ln_g, -4.0) - (-4.0 + 2f64.ln())).abs() < 1e-9);
        // beyond the table: the ratio of its end
        assert!((recalibrated(&grid, &ln_g, -20.0) - (-20.0 + 2f64.ln())).abs() < 1e-9);
        // a table below p changes nothing
        let low = [0.0, -3.0, -9.0, -20.0];
        assert_eq!(recalibrated(&grid, &low, -4.0), -4.0);
        assert_eq!(recalibrated(&grid, &low, -30.0), -30.0);
    }

    #[test]
    fn tail_and_interpolation() {
        assert_eq!(ln_tail(0.0, 0.1, 0.4), 0.0);
        assert!((ln_tail(2.0, 0.0, 0.5) + 4.0).abs() < 1e-12);
        assert!(ln_tail(1e6, 0.2, 0.4).is_finite());
        let (xs, ys) = ([0.0, 1.0, 3.0], [0.0, -1.0, -5.0]);
        assert_eq!(interp(&xs, &ys, 2.0), -3.0);
        assert_eq!(interp(&xs, &ys, 9.0), -5.0);
    }

    #[test]
    fn evalues_print_with_two_exponent_digits() {
        assert_eq!(format(1.234e-5), "1.23e-05");
        assert_eq!(format(450.0), "4.50e+02");
        assert_eq!(format(1.0), "1.00e+00");
        assert_eq!(format(9.996e-3), "1.00e-02");
        assert_eq!(format_ln(-1000.0), "5.08e-435");
        assert_eq!(format(0.0), "0.00e+00");
        assert_eq!(format_ln_digits(0.0123456f64.ln(), 3), "1.235e-02");
    }

    #[test]
    fn evalue_scales_with_the_search() {
        let s = Significance {
            ln_p_rigid: -10.0,
            ln_p_conn: -12.0,
            ln_p_comb: -11.5,
            ln_p_upper: -8.0,
            basis: Basis::Table,
            ln_p_conn_upper: -9.5,
            basis_conn: Basis::Tail,
            ln_p_model: [-10.5, -12.5],
        };
        assert!((s.ln_evalue(1000) - s.ln_evalue(1) - 1000f64.ln()).abs() < 1e-12);
        assert_eq!(s.ln_evalue(0), s.ln_evalue(1));
        assert!((s.ln_evalue_comb(1) + 11.5).abs() < 1e-12);
        assert!((s.ln_evalue_upper(1) + 8.0).abs() < 1e-12);
        assert!((s.ln_evalue_conn_upper(1) + 9.5).abs() < 1e-12);
        assert!((s.bits() - 10.0 / std::f64::consts::LN_2).abs() < 1e-12);
    }

    #[test]
    fn log_barrier_tail_removes_self_match_floor_and_stays_finite() {
        // 1QYS_A (Top7, 92 aa, helix 0.359, strand 0.337)
        let top7 = Descriptors {
            len: 92,
            helix: 0.3587,
            strand: 0.3370,
            elements: 7.6,
            long_helix: 0.174,
            compact: 0.0,
            breaks: 0.0,
        };
        let n_pdb = 549_381u64;
        let self_sig = significance(Mode::Global, &top7, &top7, 92.0, 92.0);
        assert!(self_sig.ln_p_rigid.is_finite());
        assert!(self_sig.bits().is_finite());
        // Previously E ~ 0.934 for self-match in PDB; with log-barrier it is << 1e-10
        assert!(self_sig.ln_evalue(n_pdb) < (-20.0f64) * std::f64::consts::LN_10);
        // Monotonic from TM 0.6 -> 0.85 -> 0.98 -> 0.995 -> 1.000
        let mut prev = 0.0;
        for tm in [0.60, 0.75, 0.85, 0.95, 0.98, 0.995, 1.00] {
            let s = significance(Mode::Global, &top7, &top7, 92.0 * tm, 92.0 * tm);
            assert!(s.ln_p_rigid <= prev + 1e-12, "non-monotone at tm={tm}");
            prev = s.ln_p_rigid;
        }
    }

    #[test]
    fn bounded_quantiles_and_clamped_knots_handle_short_helices_and_extremes() {
        let mk = |len: usize, helix: f64, strand: f64| Descriptors {
            len,
            helix,
            strand,
            elements: 3.0,
            long_helix: helix,
            compact: 0.0,
            breaks: 0.0,
        };
        // Short 38-aa single helix (self-match & nested in 300-aa helical protein)
        // Previously unbounded ln S predicted Q_01 > L_min, locking P > 0.01 even at S = L_min.
        let h38 = mk(38, 0.95, 0.0);
        let h300 = mk(300, 0.85, 0.0);
        for mode in [Mode::Global, Mode::Local, Mode::Gloloc, Mode::Locglo] {
            let [nr, nc] = nulls(mode);
            let roles = Roles::of(mode);
            for (a, b) in [
                (&h38, &h38),
                (&h38, &h300),
                (&mk(5, 0.8, 0.0), &mk(5, 0.8, 0.0)),
                (&mk(5000, 0.4, 0.3), &mk(5000, 0.4, 0.3)),
            ] {
                let lmin = a.len.min(b.len) as f64;
                let (s1, s2) = roles.apply(a, b);
                for n in [nr, nc] {
                    let le = lmin_eff(n, a, b);
                    let q = quantiles(n, &row(n, roles == Roles::Shorter, s1, s2), le);
                    assert!(
                        q.iter().all(|&v| v > 0.0 && v < le),
                        "{mode:?} len=({},{}) q_max={} lmin_eff={le}",
                        a.len,
                        b.len,
                        q.last().unwrap()
                    );
                }
                let sig = significance(mode, a, b, lmin, lmin);
                assert!(sig.ln_p_rigid.is_finite() && sig.ln_p_conn.is_finite());
                assert!(sig.ln_p_upper.is_finite() && sig.ln_p_conn_upper.is_finite());
                assert!(sig.ln_p_upper >= sig.ln_p_rigid - 1e-12);
                assert!(sig.ln_p_conn_upper >= sig.ln_p_conn - 1e-12);
            }
            // Tiny 5-residue peptides (e.g. SCOPe40 d2ciob_) must NEVER get tiny P-values
            // against unrelated proteins or even on self-match (only 5 residues of evidence).
            let p5 = mk(5, 0.0, 0.0);
            let p128 = mk(128, 0.35, 0.25);
            let s_pep = significance(mode, &p128, &p5, 3.6, 3.6);
            assert!(
                s_pep.ln_p_rigid.exp() > 0.5,
                "{mode:?} 5-aa random overlap P too small: {}",
                s_pep.ln_p_rigid.exp()
            );
            let s_pep_self = significance(mode, &p5, &p5, 5.0, 5.0);
            assert!(
                s_pep_self.ln_p_rigid.exp() > 0.5,
                "{mode:?} 5-aa self-match P too small: {}",
                s_pep_self.ln_p_rigid.exp()
            );
            let s_self = significance(mode, &h38, &h38, 38.0, 38.0);
            assert!(
                s_self.ln_p_rigid < 1e-3f64.ln(),
                "{mode:?} 38-aa helix self P too high: {}",
                s_self.ln_p_rigid.exp()
            );
            let s_giant = significance(
                mode,
                &mk(5000, 0.4, 0.3),
                &mk(5000, 0.4, 0.3),
                5000.0,
                5000.0,
            );
            assert!(
                s_giant.ln_p_rigid < 1e-10f64.ln(),
                "{mode:?} 5000-aa self P too high: {}",
                s_giant.ln_p_rigid.exp()
            );
        }
    }
}
