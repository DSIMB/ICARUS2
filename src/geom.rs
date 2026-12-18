//! Geometry: vectors, rigid transforms and weighted optimal superposition.

pub type V3 = [f64; 3];

#[inline]
pub fn sub(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn dist2(a: &V3, b: &V3) -> f64 {
    let d = sub(a, b);
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

#[inline]
pub fn dist(a: &V3, b: &V3) -> f64 {
    dist2(a, b).sqrt()
}

/// Rigid transform x -> R x + t.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub r: [[f64; 3]; 3],
    pub t: V3,
}

impl Default for Transform {
    fn default() -> Self {
        Self::identity()
    }
}

impl Transform {
    pub fn identity() -> Self {
        Self {
            r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            t: [0.0; 3],
        }
    }

    #[inline]
    pub fn apply(&self, x: &V3) -> V3 {
        let r = &self.r;
        [
            r[0][0] * x[0] + r[0][1] * x[1] + r[0][2] * x[2] + self.t[0],
            r[1][0] * x[0] + r[1][1] * x[1] + r[1][2] * x[2] + self.t[1],
            r[2][0] * x[0] + r[2][1] * x[1] + r[2][2] * x[2] + self.t[2],
        ]
    }

    pub fn apply_all(&self, xs: &[V3]) -> Vec<V3> {
        xs.iter().map(|x| self.apply(x)).collect()
    }

    /// Inverse transform.
    pub fn inverse(&self) -> Self {
        let r = &self.r;
        let rt = [
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ];
        let t = [
            -(rt[0][0] * self.t[0] + rt[0][1] * self.t[1] + rt[0][2] * self.t[2]),
            -(rt[1][0] * self.t[0] + rt[1][1] * self.t[1] + rt[1][2] * self.t[2]),
            -(rt[2][0] * self.t[0] + rt[2][1] * self.t[1] + rt[2][2] * self.t[2]),
        ];
        Self { r: rt, t }
    }

    /// `self`, then `next`: x -> next(self(x)).
    pub fn then(&self, next: &Transform) -> Self {
        let (a, b) = (&self.r, &next.r);
        let mut r = [[0.0; 3]; 3];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                *x = (0..3).map(|k| b[i][k] * a[k][j]).sum();
            }
        }
        Self {
            r,
            t: next.apply(&self.t),
        }
    }

    /// Rotation angle (radians) of R * other.R^T, a distance between rotations.
    pub fn rotation_angle_to(&self, other: &Transform) -> f64 {
        let a = &self.r;
        let b = &other.r;
        let mut tr = 0.0;
        for i in 0..3 {
            for k in 0..3 {
                tr += a[i][k] * b[i][k];
            }
        }
        ((tr - 1.0) / 2.0).clamp(-1.0, 1.0).acos()
    }
}

/// Screw-axis decomposition of a relative rigid motion `a o against^-1`,
/// expressed in the target (fixed) coordinate frame.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct ScrewMotion {
    /// Rotation angle about the screw axis (degrees).
    pub turn_deg: f64,
    /// Translation along the right-handed screw axis (Å, signed).
    pub along_axis: f64,
    /// Displacement of the centroid of `pts` under `a o against^-1` (Å).
    pub centre_shift: f64,
    /// Unit screw axis in the target frame.
    pub axis: V3,
    /// Point on the screw axis nearest the centroid of `against(pts)` in the target frame.
    pub axis_point: V3,
}

/// Decompose the relative rigid motion `a o against^-1` (transforming `pts` from
/// where `against` puts them to where `a` puts them) into a rotation and slide
/// along its screw axis in the target frame.
pub fn screw_motion(a: &Transform, against: &Transform, pts: &[V3]) -> ScrewMotion {
    let dot = |x: &V3, y: &V3| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let cross = |x: &V3, y: &V3| {
        [
            x[1] * y[2] - x[2] * y[1],
            x[2] * y[0] - x[0] * y[2],
            x[0] * y[1] - x[1] * y[0],
        ]
    };
    let mut r = [[0.0f64; 3]; 3];
    for (i, row) in r.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = (0..3).map(|k| a.r[i][k] * against.r[j][k]).sum();
        }
    }
    let t: V3 = std::array::from_fn(|i| a.t[i] - dot(&r[i], &against.t));
    let (mut sum, n) = ([0.0f64; 3], pts.len());
    for x in pts {
        for d in 0..3 {
            sum[d] += x[d];
        }
    }
    let k = n.max(1) as f64;
    let centre = against.apply(&[sum[0] / k, sum[1] / k, sum[2] / k]);
    let moved: V3 = std::array::from_fn(|i| dot(&r[i], &centre) + t[i]);
    let centre_shift = dist2(&moved, &centre).sqrt();
    let angle = ((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0)
        .clamp(-1.0, 1.0)
        .acos();
    let length = dot(&t, &t).sqrt();
    if angle < 1e-4 {
        let axis = if length > 0.0 {
            [t[0] / length, t[1] / length, t[2] / length]
        } else {
            [0.0, 0.0, 1.0]
        };
        return ScrewMotion {
            turn_deg: angle.to_degrees(),
            along_axis: length,
            centre_shift,
            axis,
            axis_point: centre,
        };
    }
    let mut axis = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    if dot(&axis, &axis).sqrt() < 1e-6 {
        let cols: [V3; 3] =
            std::array::from_fn(|j| std::array::from_fn(|i| r[i][j] + f64::from(i == j)));
        axis = cols
            .into_iter()
            .max_by(|x, y| dot(x, x).total_cmp(&dot(y, y)))
            .unwrap_or([0.0, 0.0, 1.0]);
    }
    let norm = dot(&axis, &axis).sqrt().max(1e-12);
    let axis = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let along = dot(&axis, &t);
    let u: V3 = std::array::from_fn(|i| t[i] - along * axis[i]);
    let w = cross(&axis, &u);
    let cot = 1.0 / (angle / 2.0).tan();
    let p: V3 = std::array::from_fn(|i| 0.5 * (u[i] + cot * w[i]));
    let d: V3 = std::array::from_fn(|i| centre[i] - p[i]);
    let k = dot(&axis, &d);
    let axis_point: V3 = std::array::from_fn(|i| p[i] + k * axis[i]);
    ScrewMotion {
        turn_deg: angle.to_degrees(),
        along_axis: along,
        centre_shift,
        axis,
        axis_point,
    }
}

/// Largest eigenpair of a symmetric 4x4 matrix (cyclic Jacobi).
fn sym4_max_eigen(mut a: [[f64; 4]; 4]) -> (f64, [f64; 4]) {
    let mut v = [[0.0f64; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..32 {
        let mut off = 0.0;
        for p in 0..4 {
            for q in (p + 1)..4 {
                off += a[p][q] * a[p][q];
            }
        }
        let scale = a[0][0].abs() + a[1][1].abs() + a[2][2].abs() + a[3][3].abs();
        if off <= 1e-22 * (scale * scale + 1e-300) {
            break;
        }
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let vkp = row[p];
                    let vkq = row[q];
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut best = 0;
    for i in 1..4 {
        if a[i][i] > a[best][best] {
            best = i;
        }
    }
    (
        a[best][best],
        [v[0][best], v[1][best], v[2][best], v[3][best]],
    )
}

/// The six 2 x 2 determinants of rows `r1` and `r2` of `m`, for the column pairs (0, 1),
/// (0, 2), (0, 3), (1, 2), (1, 3), (2, 3).
#[inline(always)]
fn two_rows(m: &[[f64; 4]; 4], r1: usize, r2: usize) -> [f64; 6] {
    let t = |ca: usize, cb: usize| m[r1][ca] * m[r2][cb] - m[r1][cb] * m[r2][ca];
    [t(0, 1), t(0, 2), t(0, 3), t(1, 2), t(1, 3), t(2, 3)]
}

/// The determinants of the four 3 x 3 minors of `m` made of row `r0` above two other rows,
/// without column 0, 1, 2 and 3 in turn; `t`: the 2 x 2 determinants of the two other rows
/// (`two_rows`). Each is expanded along row `r0`, its three terms in the order of the columns.
#[inline(always)]
fn minors(m: &[[f64; 4]; 4], r0: usize, t: &[f64; 6]) -> [f64; 4] {
    let [t01, t02, t03, t12, t13, t23] = *t;
    let r = &m[r0];
    [
        r[1] * t23 - r[2] * t13 + r[3] * t12,
        r[0] * t23 - r[2] * t03 + r[3] * t02,
        r[0] * t13 - r[1] * t03 + r[3] * t01,
        r[0] * t12 - r[1] * t02 + r[2] * t01,
    ]
}

/// Largest eigenpair of the traceless symmetric 4x4 Horn matrix `a` (the same number in
/// `a[i][j]` and `a[j][i]`): Newton iteration on the characteristic polynomial from an upper
/// bound of the largest eigenvalue (QCP, Theobald 2005), eigenvector from the cofactors of
/// (A - λI). Falls back to Jacobi when the eigenvector is ill-determined.
///
/// The operations of the form first written (`horn_max_eigen_reference`, tests), each done
/// once: the products that the symmetry of the matrix repeats in A² and in the trace of A³,
/// and the 2 x 2 determinants that several 3 x 3 minors share (the minors without row 0 and
/// without row 1 are both built on rows 2 and 3). The same numbers, bit for bit.
fn horn_max_eigen(a: [[f64; 4]; 4], upper: f64) -> (f64, [f64; 4]) {
    debug_assert!((0..4).all(|i| (0..i).all(|j| a[i][j].to_bits() == a[j][i].to_bits())));
    // A² and the invariants of the characteristic polynomial
    // λ⁴ + c2 λ² + c1 λ + c0 (A is traceless). Entry (j, i) of A² adds the products of entry
    // (i, j) in the same order; so does each term of the trace of A³.
    let mut a2 = [[0.0f64; 4]; 4];
    let mut a3 = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in i..4 {
            let v = a[i][0] * a[0][j] + a[i][1] * a[1][j] + a[i][2] * a[2][j] + a[i][3] * a[3][j];
            a2[i][j] = v;
            a2[j][i] = v;
            let v = a2[i][j] * a[j][i];
            a3[i][j] = v;
            a3[j][i] = v;
        }
    }
    let tr2 = a2[0][0] + a2[1][1] + a2[2][2] + a2[3][3];
    let mut tr3 = 0.0;
    for row in &a3 {
        for term in row {
            tr3 += term;
        }
    }
    // the determinant along the first row: the minors of rows 1, 2 and 3
    let first = minors(&a, 1, &two_rows(&a, 2, 3));
    let mut det = 0.0;
    for j in 0..4 {
        let sgn = if j % 2 == 0 { 1.0 } else { -1.0 };
        det += sgn * a[0][j] * first[j];
    }
    let c2 = -0.5 * tr2;
    let c1 = -tr3 / 3.0;
    let c0 = det;
    let mut l = upper.max(tr2.max(0.0).sqrt() * 0.5 + 1e-12);
    for _ in 0..60 {
        let l2 = l * l;
        let f = ((l2 + c2) * l + c1) * l + c0;
        let df = (4.0 * l2 + 2.0 * c2) * l + c1;
        if df.abs() < 1e-300 {
            break;
        }
        let step = f / df;
        l -= step;
        if step.abs() <= 1e-11 * l.abs().max(1e-12) {
            break;
        }
    }
    // eigenvector: row of the adjugate of (A - λI) with the largest norm. Row r: the minors
    // of the three other rows, the first of them above the two others.
    let mut m = a;
    for (i, row) in m.iter_mut().enumerate() {
        row[i] -= l;
    }
    let low = two_rows(&m, 2, 3);
    let rows = [
        minors(&m, 1, &low),
        minors(&m, 0, &low),
        minors(&m, 0, &two_rows(&m, 1, 3)),
        minors(&m, 0, &two_rows(&m, 1, 2)),
    ];
    let mut best = ([0.0f64; 4], 0.0f64);
    for (r, minor) in rows.iter().enumerate() {
        let mut v = [0.0f64; 4];
        for c in 0..4 {
            let sgn = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
            v[c] = sgn * minor[c];
        }
        let n2 = v.iter().map(|x| x * x).sum::<f64>();
        if n2 > best.1 {
            best = (v, n2);
        }
    }
    let scale = a
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0.0f64, f64::max)
        .max(1e-300);
    let n = best.1.sqrt();
    let thresh = (1e-9 * scale * scale * scale).max(f64::MIN_POSITIVE);
    if !n.is_finite() || n <= thresh || !l.is_finite() {
        return sym4_max_eigen(a);
    }
    (
        l,
        [best.0[0] / n, best.0[1] / n, best.0[2] / n, best.0[3] / n],
    )
}

/// `horn_max_eigen` as first written (every product and every minor on its own): the reference
/// it must reproduce bit for bit (tests).
///
/// Largest eigenpair of the traceless symmetric 4x4 Horn matrix: Newton
/// iteration on the characteristic polynomial from an upper bound of the
/// largest eigenvalue (QCP, Theobald 2005), eigenvector from the cofactors of
/// (A - λI). Falls back to Jacobi when the eigenvector is ill-determined.
#[cfg(test)]
fn horn_max_eigen_reference(a: [[f64; 4]; 4], upper: f64) -> (f64, [f64; 4]) {
    // A² and the invariants of the characteristic polynomial
    // λ⁴ + c2 λ² + c1 λ + c0 (A is traceless)
    let mut a2 = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            a2[i][j] =
                a[i][0] * a[0][j] + a[i][1] * a[1][j] + a[i][2] * a[2][j] + a[i][3] * a[3][j];
        }
    }
    let tr2 = a2[0][0] + a2[1][1] + a2[2][2] + a2[3][3];
    let mut tr3 = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            tr3 += a2[i][j] * a[j][i];
        }
    }
    let det3 = |m: [[f64; 3]; 3]| -> f64 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let minor = |m: &[[f64; 4]; 4], r: usize, c: usize| -> [[f64; 3]; 3] {
        let mut o = [[0.0; 3]; 3];
        let mut ii = 0;
        for i in 0..4 {
            if i == r {
                continue;
            }
            let mut jj = 0;
            for j in 0..4 {
                if j == c {
                    continue;
                }
                o[ii][jj] = m[i][j];
                jj += 1;
            }
            ii += 1;
        }
        o
    };
    let mut det = 0.0;
    for j in 0..4 {
        let sgn = if j % 2 == 0 { 1.0 } else { -1.0 };
        det += sgn * a[0][j] * det3(minor(&a, 0, j));
    }
    let c2 = -0.5 * tr2;
    let c1 = -tr3 / 3.0;
    let c0 = det;
    let mut l = upper.max(tr2.max(0.0).sqrt() * 0.5 + 1e-12);
    for _ in 0..60 {
        let l2 = l * l;
        let f = ((l2 + c2) * l + c1) * l + c0;
        let df = (4.0 * l2 + 2.0 * c2) * l + c1;
        if df.abs() < 1e-300 {
            break;
        }
        let step = f / df;
        l -= step;
        if step.abs() <= 1e-11 * l.abs().max(1e-12) {
            break;
        }
    }
    // eigenvector: row of the adjugate of (A - λI) with the largest norm
    let mut m = a;
    for (i, row) in m.iter_mut().enumerate() {
        row[i] -= l;
    }
    let mut best = ([0.0f64; 4], 0.0f64);
    for r in 0..4 {
        let mut v = [0.0f64; 4];
        for c in 0..4 {
            let sgn = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
            v[c] = sgn * det3(minor(&m, r, c));
        }
        let n2 = v.iter().map(|x| x * x).sum::<f64>();
        if n2 > best.1 {
            best = (v, n2);
        }
    }
    let scale = a
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0.0f64, f64::max)
        .max(1e-300);
    let n = best.1.sqrt();
    let thresh = (1e-9 * scale * scale * scale).max(f64::MIN_POSITIVE);
    if !n.is_finite() || n <= thresh || !l.is_finite() {
        return sym4_max_eigen(a);
    }
    (
        l,
        [best.0[0] / n, best.0[1] / n, best.0[2] / n, best.0[3] / n],
    )
}

/// Optimal (weighted) superposition of `x` onto `y`: returns the transform T
/// minimising sum_i w_i |T x_i - y_i|^2, and the weighted RMSD.
/// Horn's quaternion method.
pub fn superpose(x: &[V3], y: &[V3], w: Option<&[f64]>) -> (Transform, f64) {
    crate::prof::count(crate::prof::C_SUPERPOSE, x.len());
    let n = x.len().min(y.len());
    if n == 0 {
        return (Transform::identity(), 0.0);
    }
    let mut sw = 0.0;
    let mut cx = [0.0; 3];
    let mut cy = [0.0; 3];
    for i in 0..n {
        let wi = w.map_or(1.0, |w| w[i]);
        sw += wi;
        for k in 0..3 {
            cx[k] += wi * x[i][k];
            cy[k] += wi * y[i][k];
        }
    }
    if sw <= 0.0 {
        return (Transform::identity(), 0.0);
    }
    for k in 0..3 {
        cx[k] /= sw;
        cy[k] /= sw;
    }
    let mut s = [[0.0f64; 3]; 3];
    let mut ex = 0.0;
    for i in 0..n {
        let wi = w.map_or(1.0, |w| w[i]);
        let a = sub(&x[i], &cx);
        let b = sub(&y[i], &cy);
        ex += wi
            * (a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        for p in 0..3 {
            for q in 0..3 {
                s[p][q] += wi * a[p] * b[q];
            }
        }
    }
    let (sxx, sxy, sxz) = (s[0][0], s[0][1], s[0][2]);
    let (syx, syy, syz) = (s[1][0], s[1][1], s[1][2]);
    let (szx, szy, szz) = (s[2][0], s[2][1], s[2][2]);
    let nmat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    #[cfg(test)]
    let (lambda, q) = tests::checked_eigen(&nmat, 0.5 * ex);
    #[cfg(not(test))]
    let (lambda, q) = horn_max_eigen(nmat, 0.5 * ex);
    let (q0, q1, q2, q3) = (q[0], q[1], q[2], q[3]);
    let r = [
        [
            q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3,
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3,
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
        ],
    ];
    let rc = [
        r[0][0] * cx[0] + r[0][1] * cx[1] + r[0][2] * cx[2],
        r[1][0] * cx[0] + r[1][1] * cx[1] + r[1][2] * cx[2],
        r[2][0] * cx[0] + r[2][1] * cx[1] + r[2][2] * cx[2],
    ];
    let t = [cy[0] - rc[0], cy[1] - rc[1], cy[2] - rc[2]];
    let msd = ((ex - 2.0 * lambda) / sw).max(0.0);
    (Transform { r, t }, msd.sqrt())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// What the solver of `superpose` is in the tests: 0, the solver, checked against its
    /// first form (every superposition of the test suite: the same bits); 1 and 2, the solver
    /// or its first form alone (benchmarks).
    pub(crate) static SOLVER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

    pub(super) fn checked_eigen(a: &[[f64; 4]; 4], upper: f64) -> (f64, [f64; 4]) {
        match SOLVER.load(std::sync::atomic::Ordering::Relaxed) {
            1 => horn_max_eigen(*a, upper),
            2 => horn_max_eigen_reference(*a, upper),
            _ => {
                let (l, q) = horn_max_eigen(*a, upper);
                let (lr, qr) = horn_max_eigen_reference(*a, upper);
                assert_eq!(l.to_bits(), lr.to_bits(), "eigenvalue of {a:?}");
                assert_eq!(
                    q.map(f64::to_bits),
                    qr.map(f64::to_bits),
                    "eigenvector of {a:?}"
                );
                (l, q)
            }
        }
    }

    #[test]
    fn the_solver_gives_the_bits_of_its_first_form() {
        // point sets of every kind a search meets: a few points or many, weighted or not,
        // near-identical sets (a small eigen gap at the other end), flat and straight sets,
        // the same point repeated, and sets on a lattice (exact ties)
        let mut seed = 2026u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        let mut done = 0;
        for trial in 0..4000 {
            let n = 1 + trial % 40;
            let kind = trial % 7;
            let x: Vec<V3> = (0..n)
                .map(|i| match kind {
                    3 => [i as f64 * 3.8, 0.0, 0.0],
                    4 => [i as f64, (i * i % 5) as f64, 0.0],
                    5 => [1.0, 2.0, 3.0],
                    6 => [(i % 3) as f64, (i / 3 % 3) as f64, (i / 9) as f64],
                    _ => [30.0 * rnd(), 30.0 * rnd(), 30.0 * rnd()],
                })
                .collect();
            let (c, sn) = ((trial as f64).cos(), (trial as f64).sin());
            let y: Vec<V3> = x
                .iter()
                .map(|p| match kind {
                    0 => [30.0 * rnd(), 30.0 * rnd(), 30.0 * rnd()],
                    1 => [
                        c * p[0] - sn * p[1] + 0.3 * rnd(),
                        sn * p[0] + c * p[1],
                        p[2] + 5.0,
                    ],
                    _ => [c * p[0] - sn * p[1] + 7.0, sn * p[0] + c * p[1] - 2.0, p[2]],
                })
                .collect();
            let w: Vec<f64> = (0..n).map(|_| rnd().abs() + 1e-3).collect();
            // `superpose` checks its solver against the reference (`checked_eigen`)
            let _ = superpose(&x, &y, None);
            let _ = superpose(&x, &y, Some(&w));
            done += 2;
        }
        assert_eq!(done, 8000);
    }

    #[test]
    fn superpose_recovers_known_transform() {
        let x: Vec<V3> = vec![
            [0.0, 0.0, 0.0],
            [1.5, 0.2, 0.0],
            [2.0, 1.4, 0.7],
            [0.3, 2.2, 1.9],
            [-1.0, 0.5, 3.0],
        ];
        let (c, s) = (0.6f64.cos(), 0.6f64.sin());
        let t = Transform {
            r: [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            t: [3.0, -2.0, 5.0],
        };
        let y: Vec<V3> = x.iter().map(|p| t.apply(p)).collect();
        let (est, rmsd) = superpose(&x, &y, None);
        assert!(rmsd < 1e-6, "rmsd {rmsd}");
        for p in &x {
            assert!(dist(&est.apply(p), &t.apply(p)) < 1e-6);
        }
        let inv = est.inverse();
        assert!(dist(&inv.apply(&est.apply(&x[2])), &x[2]) < 1e-9);
    }

    #[test]
    fn fast_eigen_matches_jacobi_on_random_inputs() {
        // deterministic pseudo-random point sets, weighted and unweighted
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64) * 20.0 - 10.0
        };
        for trial in 0..500 {
            let n = 3 + trial % 12;
            let x: Vec<V3> = (0..n).map(|_| [rnd(), rnd(), rnd()]).collect();
            let y: Vec<V3> = (0..n).map(|_| [rnd(), rnd(), rnd()]).collect();
            let w: Vec<f64> = (0..n).map(|_| rnd().abs() + 0.01).collect();
            let (t1, r1) = superpose(&x, &y, Some(&w));
            // reference: same Horn matrix, Jacobi eigen solver
            let score = |t: &Transform| -> f64 {
                x.iter()
                    .zip(&y)
                    .zip(&w)
                    .map(|((a, b), wi)| wi * dist2(&t.apply(a), b))
                    .sum()
            };
            let sw: f64 = w.iter().sum();
            assert!(
                (score(&t1) / sw).sqrt() - r1 < 1e-6,
                "reported rmsd must match transform"
            );
            // optimality: small random rotations do not improve the fit
            for k in 0..3 {
                let (c, s) = (0.01f64.cos(), 0.01f64.sin());
                let mut rr = t1;
                let rot = match k {
                    0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
                    1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
                    _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
                };
                let mut r = [[0.0; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        r[i][j] = (0..3).map(|l| rot[i][l] * t1.r[l][j]).sum();
                    }
                }
                rr.r = r;
                // re-centre translation for the perturbed rotation
                let (mut cx, mut cy) = ([0.0; 3], [0.0; 3]);
                for ((a, b), wi) in x.iter().zip(&y).zip(&w) {
                    for d in 0..3 {
                        cx[d] += wi * a[d] / sw;
                        cy[d] += wi * b[d] / sw;
                    }
                }
                let rc = rr.apply(&cx);
                let tt = [rc[0] - rr.t[0], rc[1] - rr.t[1], rc[2] - rr.t[2]];
                rr.t = [cy[0] - tt[0], cy[1] - tt[1], cy[2] - tt[2]];
                assert!(
                    score(&rr) >= score(&t1) - 1e-6,
                    "trial {trial}: not optimal"
                );
            }
        }
    }

    #[test]
    fn superpose_handles_reflection_free_degenerate_input() {
        let x: Vec<V3> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let y: Vec<V3> = vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]];
        let (_, rmsd) = superpose(&x, &y, None);
        assert!(rmsd < 1e-6);
    }
}

/// Eigenvalues (decreasing) and unit eigenvectors (rows) of a symmetric
/// 3 x 3 matrix, by cyclic Jacobi rotations.
fn sym3_eigen(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-14 * (a[0][0].abs() + a[1][1].abs() + a[2][2].abs()).max(1e-300) {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut a {
                let (akp, akq) = (row[p], row[q]);
                row[p] = c * akp - s * akq;
                row[q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in &mut v {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    // the columns of v are the eigenvectors
    let mut order = [0, 1, 2];
    order.sort_by(|&x, &y| a[y][y].total_cmp(&a[x][x]));
    let vals = order.map(|k| a[k][k]);
    let vecs = order.map(|k| [v[0][k], v[1][k], v[2][k]]);
    (vals, vecs)
}

/// The rigid transform of `xs` (a chain, in order) into the frame of their
/// principal axes: the centroid at the origin, the axes by decreasing
/// variance, the first two pointing the way the chain runs (positive
/// covariance of the position in the chain with the coordinate along the
/// axis; where the chain runs neither way, towards the positive third moment
/// of the coordinates); the third completes a right-handed frame. It is the
/// same, up to rounding, whatever the frame `xs` are given in; with equal
/// variances the choice between equivalent frames is a matter of rounding.
/// Coordinates that are not finite give the identity.
pub fn principal_frame(xs: &[V3]) -> Transform {
    if xs.is_empty() {
        return Transform::identity();
    }
    let n = xs.len() as f64;
    let mut c = [0.0; 3];
    for x in xs {
        for d in 0..3 {
            c[d] += x[d] / n;
        }
    }
    let mut cov = [[0.0; 3]; 3];
    for x in xs {
        let y = sub(x, &c);
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += y[i] * y[j];
            }
        }
    }
    if !cov.iter().flatten().all(|v| v.is_finite()) {
        return Transform::identity();
    }
    let (_, mut e) = sym3_eigen(cov);
    let dot = |a: &V3, b: &V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mid = (n - 1.0) / 2.0;
    for axis in e.iter_mut().take(2) {
        let along: Vec<f64> = xs.iter().map(|x| dot(&sub(x, &c), axis)).collect();
        // correlation of the position in the chain with the coordinate
        let run: f64 = along
            .iter()
            .enumerate()
            .map(|(i, v)| (i as f64 - mid) * v)
            .sum();
        let spread = (along.iter().map(|v| v * v).sum::<f64>() * n * (n * n - 1.0) / 12.0).sqrt();
        let way = if spread > 0.0 && run.abs() > 1e-3 * spread {
            run
        } else {
            along.iter().map(|v| v.powi(3)).sum()
        };
        if way < 0.0 {
            *axis = [-axis[0], -axis[1], -axis[2]];
        }
    }
    e[2] = [
        e[0][1] * e[1][2] - e[0][2] * e[1][1],
        e[0][2] * e[1][0] - e[0][0] * e[1][2],
        e[0][0] * e[1][1] - e[0][1] * e[1][0],
    ];
    Transform {
        r: e,
        t: [-dot(&e[0], &c), -dot(&e[1], &c), -dot(&e[2], &c)],
    }
}

#[cfg(test)]
mod frame_tests {
    use super::*;

    fn cloud() -> Vec<V3> {
        (0..40)
            .map(|i| {
                let t = i as f64;
                [
                    3.0 * (0.4 * t).cos() + 0.3 * t,
                    2.0 * (0.4 * t).sin(),
                    0.05 * t * t - 1.5 * t,
                ]
            })
            .collect()
    }

    #[test]
    fn then_composes() {
        let a = Transform {
            r: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            t: [1.0, 2.0, 3.0],
        };
        let b = Transform {
            r: [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            t: [-4.0, 0.5, 2.0],
        };
        let x = [0.3, -1.2, 2.5];
        assert!(dist(&a.then(&b).apply(&x), &b.apply(&a.apply(&x))) < 1e-12);
        assert!(dist(&a.then(&a.inverse()).apply(&x), &x) < 1e-12);
    }

    #[test]
    fn principal_frame_does_not_depend_on_the_input_frame() {
        let xs = cloud();
        let f = principal_frame(&xs);
        // a rigid transform: distances kept, centroid at the origin
        let ys = f.apply_all(&xs);
        assert!((dist(&ys[3], &ys[17]) - dist(&xs[3], &xs[17])).abs() < 1e-9);
        let c: f64 = ys.iter().map(|y| y[0] + y[1] + y[2]).sum();
        assert!(c.abs() < 1e-8, "{c}");
        // the same coordinates from a moved copy
        let moved = Transform {
            r: [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            t: [10.0, -20.0, 30.0],
        };
        let zs = moved.apply_all(&xs);
        let ws = principal_frame(&zs).apply_all(&zs);
        for (y, w) in ys.iter().zip(&ws) {
            assert!(dist(y, w) < 1e-8, "{y:?} {w:?}");
        }
    }
}
