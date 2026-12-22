//! File formats written from a summary.

mod common;

use common::*;
use icarus::formats;
use icarus::summary::{self, Summary};

fn lectin() -> Summary {
    let (r, a, b) = aligned(load("d1nls__.pdb"), load("d2bqpa_.pdb"));
    summary::build(&r, &a, &b, [None, None])
}

fn text(f: impl FnOnce(&mut dyn std::io::Write) -> std::io::Result<()>) -> String {
    let mut v: Vec<u8> = Vec::new();
    f(&mut v).unwrap();
    String::from_utf8(v).unwrap()
}

#[test]
fn fasta_holds_the_two_rows() {
    let s = lectin();
    let t = text(|w| formats::fasta::write(&s, w));
    let recs: Vec<&str> = t.split('>').filter(|x| !x.is_empty()).collect();
    assert_eq!(recs.len(), 2);
    for (k, rec) in recs.iter().enumerate() {
        let (head, body) = rec.split_once('\n').unwrap();
        assert!(head.starts_with(&s.inputs[k].name), "{head}");
        assert!(head.contains(&format!("[{}]", k + 1)));
        assert_eq!(body.replace('\n', ""), s.row(k + 1));
        assert!(body.lines().all(|l| l.len() <= 60));
    }
    assert!(t.contains("circular permutation"));
    assert!(t.contains("B2(") && t.contains("B1("));
}

#[test]
fn clustal_blocks_rebuild_the_rows() {
    let s = lectin();
    let t = text(|w| formats::clustal::write(&s, w));
    assert!(t.starts_with("CLUSTAL W"));
    let names = s.seq_names();
    for (k, name) in names.iter().enumerate() {
        let row: String = t
            .lines()
            .filter(|l| l.split_whitespace().next() == Some(name.as_str()))
            .map(|l| l.split_whitespace().nth(1).unwrap())
            .collect();
        assert_eq!(row, s.row(k + 1));
        let last = t
            .lines()
            .rfind(|l| l.split_whitespace().next() == Some(name.as_str()))
            .unwrap();
        let count: usize = last.split_whitespace().nth(2).unwrap().parse().unwrap();
        assert_eq!(count, s.inputs[k].length);
    }
}

#[test]
fn stockholm_tracks_align_with_the_sequences() {
    let s = lectin();
    let t = text(|w| formats::sto::write(&s, w));
    assert!(t.starts_with("# STOCKHOLM 1.0\n"));
    assert!(t.trim_end().ends_with("//"));
    let n = s.columns.len();
    let mut seen = 0;
    for l in t
        .lines()
        .filter(|l| !l.starts_with("#=G") && !l.starts_with('#') && *l != "//")
    {
        if l.is_empty() {
            continue;
        }
        assert_eq!(l.split_whitespace().nth(1).unwrap().len(), n, "{l}");
        seen += 1;
    }
    assert_eq!(seen, 2);
    for tag in ["body", "PU", "dist"] {
        let l = t
            .lines()
            .find(|l| l.starts_with(&format!("#=GC {tag} ")))
            .unwrap();
        assert_eq!(l.split_whitespace().nth(2).unwrap().len(), n, "{tag}");
    }
}

#[test]
fn m8_has_one_line_per_aligned_body() {
    let s = lectin();
    let lines = formats::m8::lines(&s);
    assert_eq!(
        lines.len(),
        s.bodies.iter().filter(|b| b.n_aligned > 0).count()
    );
    for l in &lines {
        let f: Vec<&str> = l.split('\t').collect();
        assert_eq!(f.len(), 15, "{l}");
        // the pair's E-value and bits on every body's line
        assert_eq!(f[10], icarus::evalue::format(s.scores.evalue));
        assert_eq!(f[11], format!("{:.1}", s.scores.bits));
        assert!(f[12].starts_with('B'));
        let (qs, qe): (usize, usize) = (f[6].parse().unwrap(), f[7].parse().unwrap());
        assert!(qs <= qe);
    }
}

#[test]
fn pairs_table_lists_every_residue_once() {
    let s = lectin();
    let t = text(|w| formats::pairs::write(&s, w));
    let mut lines = t.lines();
    assert_eq!(
        lines.next().unwrap(),
        "col\tbody\tpu\tpos1\tresid1\taa1\tpos2\tresid2\taa2\tdist"
    );
    let rows: Vec<Vec<&str>> = lines.map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), s.columns.len());
    for (k, col) in [(3usize, 0usize), (6, 1)] {
        let mut pos: Vec<usize> = rows.iter().filter_map(|r| r[k].parse().ok()).collect();
        pos.sort_unstable();
        assert_eq!(pos, (1..=s.inputs[col].length).collect::<Vec<_>>());
    }
}

#[test]
fn same_names_stay_distinct() {
    let (r, a, b) = aligned(load("d1nls__.pdb"), load("d1nls__.pdb"));
    let s = summary::build(&r, &a, &b, [None, None]);
    let names = s.seq_names();
    assert_ne!(names[0], names[1]);
    let t = text(|w| formats::clustal::write(&s, w));
    assert!(t.contains(&names[0]) && t.contains(&names[1]));
}
use icarus::structure::ResId;

fn lectin_atoms() -> (Summary, icarus::prep::Prepared, icarus::prep::Prepared) {
    let (r, a, b) = aligned(load_atoms("d1nls__.pdb"), load_atoms("d2bqpa_.pdb"));
    let s = summary::build(&r, &a, &b, [None, None]);
    (s, a, b)
}

#[test]
fn superposed_pdb_holds_both_structures() {
    let (s, a, b) = lectin_atoms();
    let t = text(|w| formats::pdb::write(&s, [&a.s, &b.s], w));
    let atoms: Vec<&str> = t.lines().filter(|l| l.starts_with("ATOM  ")).collect();
    let chain = |c: char| {
        atoms
            .iter()
            .filter(|l| l.as_bytes()[21] as char == c)
            .count()
    };
    assert_eq!(chain('A'), a.s.atoms.len());
    assert_eq!(chain('B'), b.s.atoms.len());
    for l in &atoms {
        assert!(l.len() <= 80, "{l}");
        let seg = l[72..76].trim();
        match l.as_bytes()[21] {
            b'A' => assert_eq!(seg, "", "the rigid chain has no segment id"),
            _ => assert!(seg.starts_with('B'), "{l}"),
        }
    }
    // the rigid structure keeps its input coordinates
    let first_a = atoms.iter().find(|l| l.as_bytes()[21] == b'A').unwrap();
    let x: f64 = first_a[30..38].trim().parse().unwrap();
    assert!((x - a.s.atoms[0].xyz[0]).abs() < 1e-3);
    // CA atoms: name in columns 13-16
    assert!(atoms.iter().any(|l| &l[12..16] == " CA "));
    assert!(t.contains("REMARK ICARUS"));
    // record names are 6 characters wide ("END   "), as strict readers match them
    assert_eq!(t.lines().last(), Some("END   "));
    // full TER records (serial and last residue), as strict readers expect
    let ter: Vec<&str> = t.lines().filter(|l| l.starts_with("TER")).collect();
    assert_eq!(ter.len(), 2);
    for (l, c) in ter.iter().zip(['A', 'B']) {
        assert!(l.starts_with("TER   "), "{l}");
        assert!(l[6..11].trim().parse::<usize>().is_ok(), "{l}");
        assert_eq!(l.as_bytes()[21] as char, c, "{l}");
    }
}

#[test]
fn moved_core_residues_sit_on_their_partners() {
    let (s, a, b) = lectin_atoms();
    let t = text(|w| formats::pdb::write(&s, [&a.s, &b.s], w));
    // CA coordinates per chain and residue number
    let ca = |chain: u8| -> std::collections::HashMap<String, [f64; 3]> {
        t.lines()
            .filter(|l| {
                l.starts_with("ATOM  ") && l.as_bytes()[21] == chain && &l[12..16] == " CA "
            })
            .map(|l| {
                let p = |a: usize, b: usize| l[a..b].trim().parse::<f64>().unwrap();
                (
                    l[22..27].trim().to_string(),
                    [p(30, 38), p(38, 46), p(46, 54)],
                )
            })
            .collect()
    };
    let (ca1, ca2) = (ca(b'A'), ca(b'B'));
    let mut checked = 0;
    for c in s
        .columns
        .iter()
        .filter(|c| c.dist.is_some_and(|d| d <= 5.0))
    {
        let (i1, i2) = (s.idx(c, 1).unwrap(), s.idx(c, 2).unwrap());
        let (x, y) = (
            ca1[&s.inputs[0].resid[i1].to_string()],
            ca2[&s.inputs[1].resid[i2].to_string()],
        );
        let d = ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2)).sqrt();
        assert!(d <= 5.01, "{d}");
        checked += 1;
    }
    assert!(checked > 100);
}

#[test]
fn pdb_atom_name_follows_pdb_columns() {
    use icarus::formats::pdb::pdb_atom_name;
    assert_eq!(pdb_atom_name(b" CA ", b" C"), " CA ");
    assert_eq!(pdb_atom_name(b"CA  ", b" C"), " CA ");
    assert_eq!(pdb_atom_name(b"OXT ", b"  "), " OXT");
    assert_eq!(pdb_atom_name(b"FE  ", b"FE"), "FE  ");
    assert_eq!(pdb_atom_name(b"HD21", b" H"), "HD21");
}

#[test]
fn resi_ranges_handle_icodes_negatives_and_holes() {
    let r = |num: i32, icode: u8| ResId { num, icode };
    let resid = vec![
        r(-2, b' '),
        r(-1, b' '),
        r(1, b' '),
        r(2, b' '),
        r(3, b' '),
        r(3, b'A'),
        r(4, b' '),
        r(7, b' '),
        r(8, b' '),
    ];
    let all: Vec<usize> = (0..resid.len()).collect();
    assert_eq!(
        formats::pymol_resi(&resid, all.clone()),
        "\\-2+\\-1+1+2+3+3A+4+7+8"
    );
    assert_eq!(formats::chimerax_resi(&resid, all), "-2,-1,1,2,3,3A,4,7,8");
    assert_eq!(formats::pymol_resi(&resid, vec![8, 2, 3]), "1+2+8");
    assert_eq!(formats::pymol_resi(&resid, vec![]), "");
}

#[test]
fn pml_colours_and_names_bodies_and_pus() {
    let (s, _, _) = lectin_atoms();
    let t = text(|w| formats::pml::write(&s, "x.superposed.pdb", w));
    assert!(t.contains("load x.superposed.pdb, icarus_superposition"));
    for b in &s.bodies {
        assert!(t.contains(&format!("select B{}, ", b.number)));
        assert!(t.contains(&format!("color icarus_B{0}, B{0}", b.number)));
    }
    assert!(t.contains("select PU1, "));
    assert!(t.contains("select aligned, "));
    // PyMOL splits every line at ';', comments included: a ';' in a comment runs its tail as a command
    assert!(!t.contains(';'), "a ';' in the .pml");
    let c = text(|w| formats::cxc::write(&s, "x.superposed.pdb", w));
    assert!(c.contains("open x.superposed.pdb"));
    assert!(c.contains("name B1 /B:"));
}

#[test]
fn scripts_run_nothing_from_the_names() {
    // a structure's name reaches the scripts' comments: neither ';' (PyMOL splits there, comments
    // included) nor a line break may turn it into a command
    let (mut s, _, _) = lectin_atoms();
    s.inputs[0].name = "a;system echo pwned".to_string();
    s.inputs[1].name = "b\nsystem echo pwned".to_string();
    for t in [
        text(|w| formats::pml::write(&s, "x.superposed.pdb", w)),
        text(|w| formats::cxc::write(&s, "x.superposed.pdb", w)),
    ] {
        assert!(
            t.lines().all(|l| !l.trim_start().starts_with("system")),
            "{t}"
        );
        assert!(t.lines().next().unwrap().contains("a,system echo pwned"));
    }
    // and a file name that would end a command is refused
    for bad in ["x;system echo pwned.pdb", "x\nsystem.pdb", "x#.pdb"] {
        let mut v: Vec<u8> = Vec::new();
        assert!(formats::pml::write(&s, bad, &mut v).is_err(), "{bad}");
        assert!(formats::cxc::write(&s, bad, &mut v).is_err(), "{bad}");
    }
}

#[test]
fn pml_object_names_are_distinct() {
    let (r, a, b) = aligned(load_atoms("d1nls__.pdb"), load_atoms("d1nls__.pdb"));
    let s = summary::build(&r, &a, &b, [None, None]);
    let names = formats::object_names(&s);
    assert_ne!(names[0], names[1]);
    let t = text(|w| formats::pml::write(&s, "x.pdb", w));
    assert!(t.contains(&format!("create {}, ", names[0])));
    assert!(t.contains(&format!("create {}, ", names[1])));
}
#[test]
fn align_json_describes_everything() {
    use icarus::formats::json;
    let s = lectin();
    let doc = json::AlignDoc::new(
        &s,
        json::Parameters {
            min_plddt: None,
            mode: icarus::align::Mode::Global,
            reference: icarus::align::Reference::Auto,
            db_size: 1,
        },
        None,
        vec!["out/a.pdb".into()],
    );
    let t = text(|w| json::write_align(&doc, w));
    let v: serde_json::Value = serde_json::from_str(&t).unwrap();
    assert_eq!(v["schema"], "icarus-align/1");
    assert_eq!(v["inputs"][0]["name"], "d1nls__");
    assert_eq!(v["peeled"], 2);
    assert_eq!(v["bodies"][0]["number"], 1);
    assert_eq!(v["topology"], "circular_permutation");
    assert_eq!(v["findings"][0]["type"], "circular_permutation");
    let rows = v["alignment"]["rows"].as_array().unwrap();
    assert_eq!(rows[0].as_str().unwrap().len(), s.columns.len());
    assert_eq!(rows[1].as_str().unwrap().len(), s.columns.len());
    assert_eq!(v["files"][0], "out/a.pdb");
    let line = json::pair_line(&s, 12.5);
    assert!(!line.contains('\n'));
    let p: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(p["schema"], "icarus-pair/1");
    assert_eq!(p["ms"], 12.5);
}

#[test]
fn viewer_ranges_do_not_select_excluded_insertion_codes() {
    let ids = vec![
        ResId {
            num: 3,
            icode: b' ',
        },
        ResId {
            num: 3,
            icode: b'A',
        },
        ResId {
            num: 4,
            icode: b' ',
        },
    ];
    assert_eq!(formats::chimerax_resi(&ids, vec![0, 2]), "3,4");
    assert_eq!(formats::pymol_resi(&ids, vec![0, 2]), "3+4");
}

#[test]
fn pdb_refuses_unrepresentable_author_numbers_instead_of_wrapping() {
    let (s, mut a, b) = lectin_atoms();
    a.s.resid[0].num = 10_001;
    let mut bytes = Vec::new();
    let result = formats::pdb::write(&s, [&a.s, &b.s], &mut bytes);
    assert!(result.is_err());
    assert!(bytes.is_empty(), "validate before writing any PDB bytes");
}

#[test]
fn json_preserves_author_ids_and_per_column_correspondences() {
    let mut s = lectin();
    s.inputs[0].resid[0] = ResId {
        num: -2,
        icode: b'A',
    };
    let v: serde_json::Value = serde_json::from_str(&formats::json::pair_line(&s, 0.0)).unwrap();
    assert_eq!(v["inputs"][0]["resid"][0], "-2A");
    let cols = v["alignment"]["columns"]
        .as_array()
        .expect("exact column mapping");
    assert_eq!(cols.len(), s.columns.len());
    for (c, original) in cols.iter().zip(&s.columns) {
        for label in [1, 2] {
            let key = format!("residue{label}");
            match s.idx(original, label) {
                Some(i) => {
                    assert_eq!(c[&key]["pos"], i + 1);
                    assert_eq!(c[&key]["resid"], s.input(label).resid[i].to_string());
                }
                None => assert!(c[&key].is_null()),
            }
        }
        match original.dist {
            Some(d) => assert!((c["distance"].as_f64().unwrap() - d).abs() < 1e-10),
            None => assert!(c["distance"].is_null()),
        }
    }
}

#[test]
fn batch_positions_follow_alignment_order_in_a_permutation() {
    let s = lectin();
    let stats = s.aln_stats(&s.columns);
    let aligned: Vec<_> = s.columns.iter().filter(|c| c.aligned()).collect();
    for label in [1, 2] {
        assert_eq!(
            stats.start[label - 1],
            s.idx(aligned[0], label).unwrap() + 1
        );
        assert_eq!(
            stats.end[label - 1],
            s.idx(aligned[aligned.len() - 1], label).unwrap() + 1
        );
    }
}

#[test]
fn chimerax_defines_a_core_selection_separate_from_all_aligned_pairs() {
    let mut s = lectin();
    for c in &mut s.columns {
        if c.aligned() {
            c.dist = Some(9.0);
        }
    }
    let k = s.columns.iter().position(|c| c.aligned()).unwrap();
    s.columns[k].dist = Some(3.0);
    let c = &s.columns[k];
    let res1 = s.inputs[0].resid[s.idx(c, 1).unwrap()].to_string();
    let res2 = s.inputs[1].resid[s.idx(c, 2).unwrap()].to_string();
    let txt = text(|w| formats::cxc::write(&s, "x.pdb", w));
    assert!(
        txt.lines()
            .any(|l| l == format!("name core_5A /A:{res1} | /B:{res2}")),
        "{txt}"
    );
}

#[test]
fn pml_cxc_and_pdb_include_rigid_groups_axes_rigid_object_and_ligands() {
    let mut a = load_atoms("d1nls__.pdb");
    let mut b = hinged(&a);
    // Attach a bound ligand HETATM near residue 10 of structure `a` and `b`.
    let lig_a = icarus::structure::LigandAtom {
        nearest_res: 10,
        resn: *b"ATP",
        resid: ResId {
            num: 501,
            icode: b' ',
        },
        name: *b" C1 ",
        element: *b" C",
        xyz: [a.ca[10][0] + 2.0, a.ca[10][1], a.ca[10][2]],
        bfactor: 15.0,
    };
    let lig_b = icarus::structure::LigandAtom {
        nearest_res: 10,
        resn: *b"GTP",
        resid: ResId {
            num: 502,
            icode: b' ',
        },
        name: *b" C1 ",
        element: *b" C",
        xyz: [b.ca[10][0] + 2.0, b.ca[10][1], b.ca[10][2]],
        bfactor: 18.0,
    };
    a.hetatms.push(lig_a);
    b.hetatms.push(lig_b);
    let (r, pa, pb) = aligned(a, b);
    let s = summary::build(&r, &pa, &pb, [None, None]);
    assert_eq!(s.rigid_groups.len(), 2);

    let pdb = text(|w| formats::pdb::write(&s, [&pa.s, &pb.s], w));
    let hets: Vec<&str> = pdb.lines().filter(|l| l.starts_with("HETATM")).collect();
    assert_eq!(hets.len(), 2, "{pdb}");
    assert!(hets
        .iter()
        .any(|l| l.contains("ATP") && l.as_bytes()[21] == b'A'));
    assert!(hets
        .iter()
        .any(|l| l.contains("GTP") && l.as_bytes()[21] == b'B'));
    assert!(pdb.contains("REMARK rigid superposition"));
    assert!(pdb.contains("REMARK group G2"));

    let pml = text(|w| formats::pml::write(&s, "x.superposed.pdb", w));
    assert!(!pml.contains(';'), "PyMOL script must not contain ';'");
    assert!(pml.contains("select G1, "));
    assert!(pml.contains("select G2, "));
    assert!(pml.contains("_rigid"));
    assert!(pml.contains("transform_selection"));
    assert!(pml.contains("axis_G1_G2"));
    assert!(pml.contains("hetatm"));

    let cxc = text(|w| formats::cxc::write(&s, "x.superposed.pdb", w));
    assert!(cxc.contains("name G1 "));
    assert!(cxc.contains("name G2 "));
    assert!(cxc.contains("shape cylinder"));
    assert!(cxc.contains("axis_G1_G2"));
    assert!(cxc.contains("ligand"));
}
