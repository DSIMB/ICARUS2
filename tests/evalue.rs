//! E-values: verify that the null models compiled into the binary reproduce
//! the reference Python fit (`tests/data/evalue_ref.tsv`).

use icarus::align::Mode;
use icarus::descriptors::Descriptors;
use icarus::evalue::{onto_model, seed_pair, significance};

#[test]
fn rust_nulls_reproduce_the_python_fit() {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/evalue_ref.tsv"
    ))
    .unwrap();
    let mut n = 0;
    let mut seen = std::collections::BTreeSet::new();
    let close = |got: f64, want: f64| (got - want).abs() <= 1e-6 + 1e-6 * want.abs();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let num = |k: usize| f[k].parse::<f64>().unwrap();
        // the reference is the file the fitting code wrote at the model
        // freeze, kept as it is: it names the marker "table" by its name of
        // then, "calibrated"
        let marker = if f[21] == "calibrated" {
            "table"
        } else {
            f[21]
        };
        // length, helix, strand, elements, longest helix, compactness, breaks
        let structure = |k: usize| Descriptors {
            len: f[k].parse().unwrap(),
            helix: num(k + 1),
            strand: num(k + 2),
            elements: num(k + 3),
            long_helix: num(k + 4),
            compact: num(k + 5),
            breaks: num(k + 6),
        };
        let (a, b) = (structure(1), structure(8));
        let mode = match f[0] {
            "global" => Mode::Global,
            "local" => Mode::Local,
            "gloloc" => Mode::Gloloc,
            "locglo" => Mode::Locglo,
            // the two nulls of `icarus msa`: the rigid score only
            "msa_seed" | "msa_model" => {
                let p = if f[0] == "msa_seed" {
                    seed_pair(&a, &b, num(15))
                } else {
                    onto_model(&a, &b, num(15))
                };
                assert!(close(p.ln_p, num(17)), "{line}: ln P {}", p.ln_p);
                assert!(close(p.ln_upper, num(20)), "{line}: upper {}", p.ln_upper);
                assert_eq!(p.basis.name(), marker, "{line}");
                seen.insert((f[0].to_string(), f[21].to_string()));
                n += 1;
                continue;
            }
            m => panic!("mode {m}"),
        };
        let s = significance(mode, &a, &b, num(15), num(16));
        for (got, want, what) in [
            (s.ln_p_rigid, num(17), "rigid"),
            (s.ln_p_conn, num(18), "connected"),
            (s.ln_p_comb, num(19), "combined"),
            (s.ln_p_upper, num(20), "upper limit"),
            (s.ln_p_model[0], num(22), "model, rigid"),
            (s.ln_p_model[1], num(23), "model, connected"),
        ] {
            assert!(close(got, want), "{line}: {what} ln P {got} vs {want}");
        }
        assert_eq!(s.basis.name(), marker, "{line}");
        assert!(s.ln_p_upper >= s.ln_p_rigid - 1e-12, "{line}");
        if f.len() >= 26 {
            let marker_c = if f[25] == "calibrated" {
                "table"
            } else {
                f[25]
            };
            assert!(
                close(s.ln_p_conn_upper, num(24)),
                "{line}: conn upper {} vs {}",
                s.ln_p_conn_upper,
                num(24)
            );
            assert_eq!(s.basis_conn.name(), marker_c, "{line}");
            assert!(s.ln_p_conn_upper >= s.ln_p_conn - 1e-12, "{line}");
        }
        // the recalibration raises a P-value and never lowers it
        assert!(s.ln_p_rigid >= s.ln_p_model[0] - 1e-12, "{line}");
        assert!(s.ln_p_conn >= s.ln_p_model[1] - 1e-12, "{line}");
        seen.insert((f[0].to_string(), f[21].to_string()));
        n += 1;
    }
    assert!(n >= 450, "{n} reference cases");
    // every basis is met in every mode and in the two nulls of `icarus msa`
    assert_eq!(seen.len(), 18, "{seen:?}");
}
