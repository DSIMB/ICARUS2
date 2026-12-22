//! Binary database of preprocessed structures (`.icdb`).
//!
//! Stores everything a comparison needs (sequence, residue ids, C-alpha
//! coordinates, secondary structure and the Protein Unit hierarchy) so that
//! structures are parsed, DSSP-assigned and peeled only once. Fragment
//! signatures are cheap and recomputed on load.
//!
//! Layout (little endian): magic "ICDB", u32 version, u32 count, then (from
//! version 2) a header extension: u32 length, then its fields; then the
//! records. Extension fields: the pLDDT threshold of `createdb --min-plddt`
//! (f32, NaN: not masked) and, from version 3, the hash of the records (u64,
//! FNV-1a 64 of every byte after the header), which identifies the database.
//! Readers skip extension bytes they do not know. Versions 1 (no extension)
//! and 2 are still read, but hold no identity: every file made from a
//! database refuses them (copy once with `icarus createdb OLD NEW`).

use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::prep::{fragment_signatures, Prepared, PuNode, PuTree};
use crate::structure::{ResId, Structure};

const MAGIC: &[u8; 4] = b"ICDB";
/// Format of the databases this version writes: 3 holds the hash of the records in the header extension (2: the pLDDT
/// threshold only, legacy unhashed format; 1: no extension).
pub const VERSION: u32 = 3;
/// Bytes of the header extension written by this version: the pLDDT threshold (f32) and the hash of the records
/// (FNV-1a 64 of every byte after the header, `DbWriter`).
const EXT_LEN: u32 = 12;
/// Offset of the hash of the records in the header.
const HASH_AT: u64 = 20;
/// Largest header extension accepted (guards against corrupt headers).
const EXT_MAX: u32 = 1 << 16;

/// pLDDT masking applied by `createdb`, as recorded in the database header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Masking {
    /// Not recorded (version 1 database).
    Unknown,
    /// Structures kept whole.
    None,
    /// Residues whose C-alpha B-factor (pLDDT) was below this value dropped.
    MinPlddt(f32),
}

impl Masking {
    pub fn of(min_plddt: Option<f32>) -> Self {
        min_plddt.map_or(Masking::None, Masking::MinPlddt)
    }

    /// The residues dropped, if known: `Some(None)` when none (no masking, or
    /// a threshold of 0, which keeps every pLDDT).
    pub fn threshold(self) -> Option<Option<f32>> {
        match self {
            Masking::Unknown => None,
            Masking::None => Some(None),
            Masking::MinPlddt(t) => Some((t > 0.0).then_some(t)),
        }
    }

    /// "createdb --min-plddt 70", "no pLDDT masking" or "masking not recorded".
    pub fn describe(self) -> String {
        match self {
            Masking::Unknown => "pLDDT masking not recorded".to_string(),
            Masking::None => "no pLDDT masking".to_string(),
            Masking::MinPlddt(t) => format!("createdb --min-plddt {t}"),
        }
    }
}

/// What the header of a database says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Header {
    pub version: u32,
    pub count: u32,
    pub masking: Masking,
    /// Offset of the first record: after the header and, from version 2,
    /// its extension.
    pub start: u64,
    /// The hash of the records (FNV-1a 64 of every byte after the header), written by `DbWriter` as it writes them;
    /// None for a database written before it was recorded.
    pub content_hash: Option<u64>,
}

/// Parse a header (magic included) from the start of `r`.
fn parse_header(r: &mut impl Read, path: &Path) -> Result<Header> {
    let not_db = || anyhow::anyhow!("{} is not an ICARUS database", path.display());
    let mut h = [0u8; 12];
    r.read_exact(&mut h).map_err(|_| not_db())?;
    if &h[0..4] != MAGIC {
        return Err(not_db());
    }
    let version = u32::from_le_bytes(h[4..8].try_into()?);
    let count = u32::from_le_bytes(h[8..12].try_into()?);
    let mut start = 12u64;
    let mut content_hash = None;
    let masking = match version {
        1 => Masking::Unknown,
        2 | 3 => {
            let mut n = [0u8; 4];
            r.read_exact(&mut n)
                .with_context(|| format!("{}: truncated database header", path.display()))?;
            let n = u32::from_le_bytes(n);
            if n > EXT_MAX {
                bail!("{}: corrupt database header", path.display());
            }
            start += 4 + u64::from(n);
            let mut ext = vec![0u8; n as usize];
            r.read_exact(&mut ext)
                .with_context(|| format!("{}: truncated database header", path.display()))?;
            // (format 3 only: an extension of format 2 holds no hash, whatever its length)
            if version == 3 {
                content_hash = Some(u64::from_le_bytes(
                    ext.get(4..12)
                        .with_context(|| format!("{}: truncated database header", path.display()))?
                        .try_into()
                        .expect("8 bytes"),
                ));
            }
            match ext.get(0..4) {
                Some(b) => {
                    let t = f32::from_le_bytes(b.try_into()?);
                    if t.is_nan() {
                        Masking::None
                    } else {
                        Masking::MinPlddt(t)
                    }
                }
                None => Masking::Unknown,
            }
        }
        v => bail!(
            "{}: unsupported database version {v} (written by a newer icarus?)",
            path.display()
        ),
    };
    Ok(Header {
        version,
        count,
        masking,
        start,
        content_hash,
    })
}

fn w_u8<W: Write>(w: &mut W, v: u8) -> std::io::Result<()> {
    w.write_all(&[v])
}
fn w_u16<W: Write>(w: &mut W, v: u16) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn w_u32<W: Write>(w: &mut W, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn w_i32<W: Write>(w: &mut W, v: i32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn w_f32<W: Write>(w: &mut W, v: f32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn w_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    let len = u16::try_from(s.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "database string too long ({} bytes, max {})",
                s.len(),
                u16::MAX
            ),
        )
    })?;
    w_u16(w, len)?;
    w.write_all(s.as_bytes())
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            bail!("truncated database");
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u16()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).to_string())
    }
}

/// Streaming `.icdb` writer: records are appended one at a time and the
/// record count in the header is patched by `finish`, so large collections
/// never need to be held in memory at once.
pub struct DbWriter {
    w: Hashing,
    count: u32,
}

/// The records' writer: every byte also goes into the hash of the records (FNV-1a 64).
struct Hashing {
    w: BufWriter<File>,
    h: u64,
}

impl Write for Hashing {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let n = self.w.write(b)?;
        for &x in &b[..n] {
            self.h = (self.h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.w.flush()
    }
}

impl DbWriter {
    /// `min_plddt`: the pLDDT threshold the structures were masked with.
    pub fn create(path: &Path, min_plddt: Option<f32>) -> Result<Self> {
        let mut w = BufWriter::new(
            File::create(path).with_context(|| format!("cannot create {}", path.display()))?,
        );
        w.write_all(MAGIC)?;
        w_u32(&mut w, VERSION)?;
        w_u32(&mut w, 0)?;
        w_u32(&mut w, EXT_LEN)?;
        w_f32(&mut w, min_plddt.unwrap_or(f32::NAN))?;
        w.write_all(&0u64.to_le_bytes())?;
        Ok(Self {
            w: Hashing {
                w,
                h: 0xcbf2_9ce4_8422_2325,
            },
            count: 0,
        })
    }

    pub fn push(&mut self, p: &Prepared) -> Result<()> {
        write_record(&mut self.w, p)?;
        self.count += 1;
        Ok(())
    }

    /// Append a record already written by `record_bytes`.
    pub fn push_bytes(&mut self, record: &[u8]) -> Result<()> {
        self.w.write_all(record)?;
        self.count += 1;
        Ok(())
    }

    /// Writes the record count and the hash of the records into the header and flushes; returns the count.
    pub fn finish(self) -> Result<u32> {
        let h = self.w.h;
        let mut f = self.w.w.into_inner().map_err(|e| e.into_error())?;
        f.seek(SeekFrom::Start(8))?;
        f.write_all(&self.count.to_le_bytes())?;
        f.seek(SeekFrom::Start(HASH_AT))?;
        f.write_all(&h.to_le_bytes())?;
        f.flush()?;
        Ok(self.count)
    }
}

pub fn write_db(path: &Path, items: &[Prepared], min_plddt: Option<f32>) -> Result<()> {
    let mut w = DbWriter::create(path, min_plddt)?;
    for p in items {
        w.push(p)?;
    }
    w.finish()?;
    Ok(())
}

/// The bytes of the record of `p` in a database (what `DbWriter::push` writes).
pub fn record_bytes(p: &Prepared) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    write_record(&mut v, p)?;
    Ok(v)
}

fn write_record<W: Write>(w: &mut W, p: &Prepared) -> Result<()> {
    let s = &p.s;
    w_str(w, &s.name)?;
    w_str(w, &s.chain)?;
    w_u32(w, s.len() as u32)?;
    w.write_all(&s.seq)?;
    for r in &s.resn {
        w.write_all(r)?;
    }
    for r in &s.resid {
        w_i32(w, r.num)?;
        w_u8(w, r.icode)?;
    }
    for c in &s.ca {
        for &v in c {
            w_f32(w, v as f32)?;
        }
    }
    for &b in &s.bfac {
        w_f32(w, b)?;
    }
    for &c in &p.ss {
        w_u8(w, c as u8)?;
    }
    let t = &p.tree;
    w_u16(w, t.nodes.len() as u16)?;
    for n in &t.nodes {
        w_u32(w, n.start as u32)?;
        w_u32(w, n.end as u32)?;
        w_u16(w, n.depth as u16)?;
        w_i32(w, n.parent.map_or(-1, |x| x as i32))?;
        w_u32(w, n.leaf_mask)?;
    }
    w_u16(w, t.leaves.len() as u16)?;
    for &l in &t.leaves {
        w_u16(w, l as u16)?;
    }
    w_u16(w, t.levels.len() as u16)?;
    for lv in &t.levels {
        w_u16(w, lv.len() as u16)?;
        for &x in lv {
            w_u16(w, x as u16)?;
        }
    }
    Ok(())
}

pub fn read_db(path: &Path) -> Result<Vec<Prepared>> {
    read_db_where(path, |_| true)
}

/// The structures of a database whose name `keep` accepts.
pub fn read_db_where(path: &Path, keep: impl Fn(&str) -> bool) -> Result<Vec<Prepared>> {
    let mut buf = Vec::new();
    BufReader::new(File::open(path).with_context(|| format!("cannot open {}", path.display()))?)
        .read_to_end(&mut buf)?;
    let mut cur = Cursor::new(buf.as_slice());
    let count = parse_header(&mut cur, path)?.count as usize;
    let mut r = Rd {
        b: &buf,
        p: cur.position() as usize,
    };
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.extend(record(&mut r, &keep)?);
    }
    Ok(out)
}

/// The next record of a database; None when `keep` refuses its name.
fn record(r: &mut Rd, keep: &dyn Fn(&str) -> bool) -> Result<Option<Prepared>> {
    let name = r.str()?;
    let chain = r.str()?;
    let n = r.u32()? as usize;
    let seq = r.take(n)?.to_vec();
    let mut resn = Vec::with_capacity(n);
    for _ in 0..n {
        let b = r.take(3)?;
        resn.push([b[0], b[1], b[2]]);
    }
    let mut resid = Vec::with_capacity(n);
    for _ in 0..n {
        let num = r.i32()?;
        let icode = r.u8()?;
        resid.push(ResId { num, icode });
    }
    let mut ca = Vec::with_capacity(n);
    for _ in 0..n {
        ca.push([r.f32()? as f64, r.f32()? as f64, r.f32()? as f64]);
    }
    let mut bfac = Vec::with_capacity(n);
    for _ in 0..n {
        bfac.push(r.f32()?);
    }
    let ss: Vec<char> = r.take(n)?.iter().map(|&c| c as char).collect();
    let nn = r.u16()? as usize;
    let mut nodes = Vec::with_capacity(nn);
    for _ in 0..nn {
        let start = r.u32()? as usize;
        let end = r.u32()? as usize;
        let depth = r.u16()? as usize;
        let parent = r.i32()?;
        let leaf_mask = r.u32()?;
        anyhow::ensure!(
            n == 0 || (start <= end && end < n),
            "corrupt database: Protein Unit span {start}..={end} out of bounds for length {n}"
        );
        nodes.push(PuNode {
            start,
            end,
            depth,
            parent: (parent >= 0).then_some(parent as usize),
            children: vec![],
            leaf_mask,
        });
    }
    for i in 0..nn {
        if let Some(p) = nodes[i].parent {
            anyhow::ensure!(
                p < nn && p != i,
                "corrupt database: Protein Unit parent index {p} out of bounds ({nn} nodes)"
            );
            nodes[p].children.push(i);
        }
    }
    let nl = r.u16()? as usize;
    let mut leaves = Vec::with_capacity(nl);
    for _ in 0..nl {
        let leaf = r.u16()? as usize;
        anyhow::ensure!(
            leaf < nn,
            "corrupt database: Protein Unit leaf index {leaf} out of bounds ({nn} nodes)"
        );
        leaves.push(leaf);
    }
    let nlv = r.u16()? as usize;
    let mut levels = Vec::with_capacity(nlv);
    for _ in 0..nlv {
        let k = r.u16()? as usize;
        let mut lv = Vec::with_capacity(k);
        for _ in 0..k {
            let idx = r.u16()? as usize;
            anyhow::ensure!(
                idx < nn,
                "corrupt database: Protein Unit level index {idx} out of bounds ({nn} nodes)"
            );
            lv.push(idx);
        }
        levels.push(lv);
    }
    if !keep(&name) {
        return Ok(None);
    }
    let frags = fragment_signatures(&ca);
    let s = Structure {
        name,
        chain,
        seq,
        resn,
        ca,
        resid,
        bfac,
        backbone: vec![],
        atoms: vec![],
        ..Default::default()
    };
    Ok(Some(Prepared {
        s,
        ss,
        tree: PuTree {
            nodes,
            leaves,
            levels,
        },
        frags,
        cache: Default::default(),
    }))
}

/// Where one structure of a database lies in its file.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Record {
    pub name: String,
    offset: u64,
    len: usize,
    /// Residues of the structure.
    #[serde(default)]
    pub residues: u32,
}

impl Record {
    /// Byte offset and length of the record in its database (for `read_at`).
    pub fn span(&self) -> (u64, u64) {
        (self.offset, self.len as u64)
    }
}

/// The records of a database, found without reading its structures (their
/// names and sizes only): `read_record` then reads one at a time.
pub fn index_db(path: &Path) -> Result<Vec<Record>> {
    let head = header(path)?;
    let count = head.count as usize;
    let mut f = BufReader::new(
        File::open(path).with_context(|| format!("cannot open {}", path.display()))?,
    );
    // (the records follow the header, whose length depends on its version)
    let mut at = head.start;
    f.seek_relative(at as i64)?;
    // a little-endian count of `bytes` bytes at the reader's position
    let int = |f: &mut BufReader<File>, at: &mut u64, bytes: usize| -> Result<usize> {
        let mut b = [0u8; 4];
        f.read_exact(&mut b[..bytes])
            .context("truncated database")?;
        *at += bytes as u64;
        Ok(u32::from_le_bytes(b) as usize)
    };
    let skip = |f: &mut BufReader<File>, at: &mut u64, bytes: usize| -> Result<()> {
        f.seek_relative(bytes as i64)?;
        *at += bytes as u64;
        Ok(())
    };
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let offset = at;
        let n = int(&mut f, &mut at, 2)?;
        let mut name = vec![0u8; n];
        f.read_exact(&mut name).context("truncated database")?;
        at += n as u64;
        let n = int(&mut f, &mut at, 2)?;
        skip(&mut f, &mut at, n)?;
        // per residue: code, name, number and insertion code, C-alpha,
        // B-factor, secondary structure
        let n = int(&mut f, &mut at, 4)?;
        let residues = n as u32;
        skip(&mut f, &mut at, n * (1 + 3 + 5 + 12 + 4 + 1))?;
        let nodes = int(&mut f, &mut at, 2)?;
        skip(&mut f, &mut at, nodes * 18)?;
        let leaves = int(&mut f, &mut at, 2)?;
        skip(&mut f, &mut at, leaves * 2)?;
        for _ in 0..int(&mut f, &mut at, 2)? {
            let k = int(&mut f, &mut at, 2)?;
            skip(&mut f, &mut at, k * 2)?;
        }
        out.push(Record {
            name: String::from_utf8_lossy(&name).to_string(),
            offset,
            len: (at - offset) as usize,
            residues,
        });
    }
    // the end of the last record is skipped, not read
    anyhow::ensure!(at <= std::fs::metadata(path)?.len(), "truncated database");
    Ok(out)
}

/// What the prefilter reads of a record: where it lies in the file, its name, its 1-letter sequence, its C-alpha
/// atoms (single precision, as stored) and its secondary structure letters.
pub struct Light {
    pub offset: u64,
    pub name: String,
    pub seq: Vec<u8>,
    pub ca: Vec<[f32; 3]>,
    pub ss: Vec<u8>,
}

/// Every record of a database in order, read from the disk as it goes (never the whole file in memory): `f` gets
/// batches of up to `batch` records. Returns the offset just after the last record.
pub fn scan_light(
    path: &Path,
    batch: usize,
    f: impl FnMut(Vec<Light>) -> Result<()>,
) -> Result<u64> {
    let head = header(path)?;
    scan_light_from(path, head.start, u64::from(head.count), batch, f)
}

/// `scan_light` of `count` records from the record that starts at byte `start` (an offset `scan_light` gave).
pub fn scan_light_from(
    path: &Path,
    start: u64,
    count: u64,
    batch: usize,
    mut f: impl FnMut(Vec<Light>) -> Result<()>,
) -> Result<u64> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("cannot read {}", path.display()))?
        .len();
    let mut r = BufReader::with_capacity(1 << 22, file);
    anyhow::ensure!(start <= file_len, "{}: truncated database", path.display());
    r.seek(SeekFrom::Start(start))?;
    let mut at = start;
    let trunc = || anyhow::anyhow!("{}: truncated database", path.display());
    let mut buf = Vec::new();
    let take = |r: &mut BufReader<File>, at: &mut u64, n: usize, buf: &mut Vec<u8>| -> Result<()> {
        let end = at.checked_add(n as u64).ok_or_else(trunc)?;
        if end > file_len {
            return Err(trunc());
        }
        buf.resize(n, 0);
        r.read_exact(buf).map_err(|_| trunc())?;
        *at = end;
        Ok(())
    };
    let skip = |r: &mut BufReader<File>, at: &mut u64, n: u64| -> Result<()> {
        let end = at.checked_add(n).ok_or_else(trunc)?;
        if end > file_len {
            return Err(trunc());
        }
        let delta = i64::try_from(n).map_err(|_| trunc())?;
        r.seek_relative(delta)?;
        *at = end;
        Ok(())
    };
    let int = |b: &[u8]| -> usize {
        let mut x = [0u8; 4];
        x[..b.len()].copy_from_slice(b);
        u32::from_le_bytes(x) as usize
    };
    let mut out = Vec::with_capacity(batch);
    for _ in 0..count {
        let offset = at;
        take(&mut r, &mut at, 2, &mut buf)?;
        let n = int(&buf);
        take(&mut r, &mut at, n, &mut buf)?;
        let name = String::from_utf8_lossy(&buf).to_string();
        take(&mut r, &mut at, 2, &mut buf)?;
        let n = int(&buf);
        skip(&mut r, &mut at, n as u64)?;
        take(&mut r, &mut at, 4, &mut buf)?;
        let n = int(&buf);
        let n_ca = n.checked_mul(12).ok_or_else(trunc)?;
        let n_res = (n as u64).checked_mul(8).ok_or_else(trunc)?;
        let n_bfac = (n as u64).checked_mul(4).ok_or_else(trunc)?;
        take(&mut r, &mut at, n, &mut buf)?;
        let seq = buf.clone();
        // residue names, numbers and insertion codes
        skip(&mut r, &mut at, n_res)?;
        take(&mut r, &mut at, n_ca, &mut buf)?;
        let ca: Vec<[f32; 3]> = buf
            .as_chunks::<12>()
            .0
            .iter()
            .map(|c| {
                let v = |k: usize| f32::from_le_bytes(c[k..k + 4].try_into().expect("4 bytes"));
                [v(0), v(4), v(8)]
            })
            .collect();
        // B-factors
        skip(&mut r, &mut at, n_bfac)?;
        take(&mut r, &mut at, n, &mut buf)?;
        let ss = buf.clone();
        // Protein Unit tree: nodes, leaves, levels
        take(&mut r, &mut at, 2, &mut buf)?;
        let k = int(&buf);
        skip(
            &mut r,
            &mut at,
            (k as u64).checked_mul(18).ok_or_else(trunc)?,
        )?;
        take(&mut r, &mut at, 2, &mut buf)?;
        let k = int(&buf);
        skip(
            &mut r,
            &mut at,
            (k as u64).checked_mul(2).ok_or_else(trunc)?,
        )?;
        take(&mut r, &mut at, 2, &mut buf)?;
        let mut b2 = Vec::new();
        for _ in 0..int(&buf) {
            take(&mut r, &mut at, 2, &mut b2)?;
            let k = int(&b2);
            skip(
                &mut r,
                &mut at,
                (k as u64).checked_mul(2).ok_or_else(trunc)?,
            )?;
        }
        out.push(Light {
            offset,
            name,
            seq,
            ca,
            ss,
        });
        if out.len() == batch {
            f(std::mem::replace(&mut out, Vec::with_capacity(batch)))?;
        }
    }
    if !out.is_empty() {
        f(out)?;
    }
    anyhow::ensure!(
        at <= std::fs::metadata(path)?.len(),
        "{}: truncated database",
        path.display()
    );
    Ok(at)
}

/// The structures of `path` that start at these byte offsets and have these lengths (records of `scan_light`),
/// in the order given; read and decoded in parallel via positional `pread` when 8 or more records are requested.
pub fn read_at(path: &Path, spans: &[(u64, u64)]) -> Result<Vec<Prepared>> {
    use rayon::prelude::*;
    use std::os::unix::fs::FileExt;
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    if spans.len() < 8 {
        let mut buf = Vec::new();
        let mut out = Vec::with_capacity(spans.len());
        for &(off, len) in spans {
            buf.resize(len as usize, 0);
            f.read_exact_at(&mut buf, off)
                .with_context(|| format!("truncated database {}", path.display()))?;
            let p = record(&mut Rd { b: &buf, p: 0 }, &|_| true)?;
            out.push(p.expect("every name is kept"));
        }
        return Ok(out);
    }
    spans
        .par_iter()
        .map_init(Vec::new, |buf, &(off, len)| {
            buf.resize(len as usize, 0);
            f.read_exact_at(buf, off)
                .with_context(|| format!("truncated database {}", path.display()))?;
            let p = record(&mut Rd { b: buf, p: 0 }, &|_| true)?;
            Ok(p.expect("every name is kept"))
        })
        .collect()
}

/// One structure of the database `path` (`rec` of `index_db`).
pub fn read_record(path: &Path, rec: &Record) -> Result<Prepared> {
    let mut f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    f.seek(SeekFrom::Start(rec.offset))?;
    let mut buf = vec![0u8; rec.len];
    f.read_exact(&mut buf)
        .with_context(|| format!("truncated database {}", path.display()))?;
    let p = record(&mut Rd { b: &buf, p: 0 }, &|_| true)?;
    Ok(p.expect("every name is kept"))
}

/// Error naming what to give instead when `path` is not a database file.
pub fn not_a_db(path: &Path, role: &str) -> anyhow::Error {
    let inner = path.join("structures.icdb");
    if path.is_dir() && inner.is_file() {
        anyhow::anyhow!(
            "{} is a directory, not a {role} database; give the database file it holds: {}",
            path.display(),
            inner.display()
        )
    } else if path.is_dir() {
        anyhow::anyhow!(
            "{} is a directory, not a {role} database (a .icdb file, see `icarus createdb`)",
            path.display()
        )
    } else if !path.exists() {
        anyhow::anyhow!(
            "{} does not exist (expected a .icdb file, see `icarus createdb`)",
            path.display()
        )
    } else {
        anyhow::anyhow!(
            "{} is not an ICARUS database (a .icdb file, see `icarus createdb`)",
            path.display()
        )
    }
}

/// Whether `path` is an ICARUS database (by its magic number).
pub fn is_db(path: &Path) -> bool {
    let mut m = [0u8; 4];
    File::open(path)
        .and_then(|mut f| f.read_exact(&mut m))
        .is_ok_and(|()| &m == MAGIC)
}

/// The header of a database (structure count, pLDDT masking), read alone.
pub fn header(path: &Path) -> Result<Header> {
    let f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    parse_header(&mut BufReader::new(f), path)
}

/// The hash of a database's records recomputed from them (one reading of the file) and compared with the one its
/// header holds: an error when they differ (records changed in place by another tool) or when the header holds none.
pub fn verify(path: &Path) -> Result<()> {
    let h = header(path)?;
    let Some(want) = h.content_hash else {
        bail!(
            "{} holds no hash of its records (written before it was recorded): copy it once with `icarus createdb {} \
             NEW.icdb`",
            path.display(),
            path.display()
        );
    };
    let mut f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    f.seek(SeekFrom::Start(h.start))?;
    let mut x: u64 = 0xcbf2_9ce4_8422_2325;
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .with_context(|| format!("cannot read {}", path.display()))?;
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            x = (x ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    anyhow::ensure!(
        x == want,
        "{}: its records do not have the hash its header holds ({x:016x}, the header says {want:016x}): the file was \
         changed after it was written (by another tool, in place); nothing was changed: make the database again \
         with `icarus createdb`",
        path.display()
    );
    Ok(())
}

/// Number of structures of a database, read from its header only.
pub fn peek_count(path: &Path) -> Result<u32> {
    Ok(header(path)?.count)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peek_count_reads_the_header() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("e.icdb");
        write_db(&p, &[], None).unwrap();
        assert_eq!(peek_count(&p).unwrap(), 0);
        std::fs::write(&p, "not a database at all").unwrap();
        assert!(peek_count(&p)
            .unwrap_err()
            .to_string()
            .contains("not an ICARUS database"));
    }

    fn lectin() -> Prepared {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/d1nls__.pdb");
        crate::prep::prepare(
            crate::structure::read_structure(&p, None, false).unwrap(),
            &crate::prep::PrepParams::default(),
        )
    }

    /// The header holds the hash of every byte of the records, written as they are: a change anywhere in a
    /// database (here in the middle of a record, size and count kept) gives another identity.
    #[test]
    fn the_header_holds_the_hash_of_all_the_records() {
        let d = tempfile::tempdir().unwrap();
        let a = d.path().join("a.icdb");
        write_db(&a, &[lectin(), lectin(), lectin()], None).unwrap();
        let h = header(&a).unwrap();
        let b = std::fs::read(&a).unwrap();
        assert_eq!(h.start, 28);
        assert_eq!(
            h.content_hash,
            Some(crate::runrec::fnv64(&b[28..]).unwrap())
        );
        let id = crate::prefilter::DbId::of(&a).unwrap();
        // one byte changed in the middle of the second record (nothing a reader of the ends would see)
        let mut c = b.clone();
        let mid = 28 + (b.len() - 28) / 2;
        c[mid] ^= 1;
        let m = d.path().join("m.icdb");
        std::fs::write(&m, &c).unwrap();
        assert_eq!(
            header(&m).unwrap().content_hash,
            h.content_hash,
            "the header is not rewritten by hand"
        );
        // (rewritten by a writer, as createdb or the copy of a database would: another hash)
        let items = read_db(&m).unwrap();
        let m2 = d.path().join("m2.icdb");
        write_db(&m2, &items, None).unwrap();
        let id2 = crate::prefilter::DbId::of(&m2).unwrap();
        assert_eq!((id2.size, id2.count), (id.size, id.count));
        assert_ne!(id2.content_hash, id.content_hash);
        // a database written before the hash was recorded: no identity, and the error says how to add it
        let mut old = b[..12].to_vec();
        old[4..8].copy_from_slice(&2u32.to_le_bytes());
        old.extend_from_slice(&4u32.to_le_bytes());
        old.extend_from_slice(&b[16..20]);
        old.extend_from_slice(&b[28..]);
        let o = d.path().join("old.icdb");
        std::fs::write(&o, &old).unwrap();
        assert_eq!(header(&o).unwrap().content_hash, None);
        let e = crate::prefilter::DbId::of(&o).unwrap_err().to_string();
        assert!(e.contains("icarus createdb"), "{e}");
        assert_eq!(read_db(&o).unwrap().len(), 3);
    }

    #[test]
    fn the_header_records_the_plddt_masking() {
        let d = tempfile::tempdir().unwrap();
        let (a, b) = (d.path().join("a.icdb"), d.path().join("b.icdb"));
        let items = [lectin()];
        write_db(&a, &items, Some(70.0)).unwrap();
        write_db(&b, &items, None).unwrap();
        let h = header(&a).unwrap();
        assert_eq!((h.version, h.count), (3, 1));
        assert_eq!(h.masking, Masking::MinPlddt(70.0));
        assert_eq!(h.masking.threshold(), Some(Some(70.0)));
        assert_eq!(header(&b).unwrap().masking, Masking::None);
        assert_eq!(Masking::MinPlddt(0.0).threshold(), Some(None));
        assert_eq!(read_db(&a).unwrap()[0].s.ca, items[0].s.ca);
    }

    #[test]
    fn version_1_databases_are_still_read() {
        let d = tempfile::tempdir().unwrap();
        let (v2, v1) = (d.path().join("v2.icdb"), d.path().join("v1.icdb"));
        write_db(&v2, &[lectin()], Some(70.0)).unwrap();
        // version 1: the same records without the header extension
        let b = std::fs::read(&v2).unwrap();
        let mut old = b[..12].to_vec();
        old[4..8].copy_from_slice(&1u32.to_le_bytes());
        old.extend_from_slice(&b[12 + 4 + EXT_LEN as usize..]);
        std::fs::write(&v1, &old).unwrap();
        let h = header(&v1).unwrap();
        assert_eq!((h.version, h.count), (1, 1));
        assert_eq!(h.masking, Masking::Unknown);
        assert_eq!(h.masking.threshold(), None);
        let (x, y) = (read_db(&v1).unwrap(), read_db(&v2).unwrap());
        assert_eq!(x[0].s.name, y[0].s.name);
        assert_eq!(x[0].s.ca, y[0].s.ca);
        assert_eq!(x[0].tree.nodes.len(), y[0].tree.nodes.len());
    }

    #[test]
    fn unknown_versions_and_extensions() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("x.icdb");
        // a version 2 extension with more bytes: extra bytes skipped, and no hash read from it (format 2 has none)
        let mut b = MAGIC.to_vec();
        for v in [2u32, 0, 12] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&50f32.to_le_bytes());
        b.extend_from_slice(&[7u8; 8]);
        std::fs::write(&p, &b).unwrap();
        assert_eq!(header(&p).unwrap().masking, Masking::MinPlddt(50.0));
        assert_eq!(header(&p).unwrap().content_hash, None);
        assert!(read_db(&p).unwrap().is_empty());
        b[4..8].copy_from_slice(&3u32.to_le_bytes());
        std::fs::write(&p, &b).unwrap();
        assert_eq!(
            header(&p).unwrap().content_hash,
            Some(0x0707_0707_0707_0707)
        );
        b[4..8].copy_from_slice(&4u32.to_le_bytes());
        std::fs::write(&p, &b).unwrap();
        let e = header(&p).unwrap_err().to_string();
        assert!(e.contains("unsupported database version 4"), "{e}");
    }

    #[test]
    fn records_are_indexed_and_read_one_at_a_time() {
        use crate::prep::{prepare, PrepParams};
        let chain = |name: &str, n: usize| {
            let ca: Vec<[f64; 3]> = (0..n)
                .map(|i| {
                    let t = i as f64;
                    [2.3 * (1.7 * t).cos(), 2.3 * (1.7 * t).sin(), 1.5 * t]
                })
                .collect();
            let s = Structure {
                name: name.into(),
                chain: "A".into(),
                seq: vec![b'A'; n],
                resn: vec![*b"ALA"; n],
                resid: (1..=n as i32)
                    .map(|num| ResId { num, icode: b' ' })
                    .collect(),
                bfac: vec![50.0; n],
                backbone: vec![Default::default(); n],
                ca,
                ..Default::default()
            };
            prepare(s, &PrepParams::default())
        };
        let items = [chain("one", 40), chain("two", 12), chain("three", 75)];
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("e.icdb");
        write_db(&p, &items, Some(70.0)).unwrap();
        let all = read_db(&p).unwrap();
        let index = index_db(&p).unwrap();
        let names: Vec<&str> = index.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, ["one", "two", "three"]);
        // (the records start after the header and its extension)
        let start = header(&p).unwrap().start;
        assert_eq!(start, 12 + 4 + u64::from(EXT_LEN));
        assert_eq!(index[0].offset, start);
        assert_eq!(
            index.iter().map(|r| r.len as u64).sum::<u64>() + start,
            std::fs::metadata(&p).unwrap().len()
        );
        for (k, rec) in index.iter().enumerate().rev() {
            let x = read_record(&p, rec).unwrap();
            assert_eq!(x.s.name, all[k].s.name);
            assert_eq!(x.s.ca, all[k].s.ca);
            assert_eq!(x.s.resid, all[k].s.resid);
            assert_eq!(x.ss, all[k].ss);
            assert_eq!(x.tree.leaves, all[k].tree.leaves);
            assert_eq!(x.frags, all[k].frags);
        }
        // a version 1 database (no header extension): the same records
        let v1 = d.path().join("v1.icdb");
        let b = std::fs::read(&p).unwrap();
        let mut old = b[..12].to_vec();
        old[4..8].copy_from_slice(&1u32.to_le_bytes());
        old.extend_from_slice(&b[start as usize..]);
        std::fs::write(&v1, &old).unwrap();
        let index1 = index_db(&v1).unwrap();
        assert_eq!(index1.len(), 3);
        assert_eq!(index1[0].offset, 12);
        for (k, rec) in index1.iter().enumerate() {
            let x = read_record(&v1, rec).unwrap();
            assert_eq!(
                (x.s.name.as_str(), &x.s.ca),
                (all[k].s.name.as_str(), &all[k].s.ca)
            );
        }
        // a database cut short is refused
        let bytes = std::fs::read(&p).unwrap();
        std::fs::write(&p, &bytes[..bytes.len() - 7]).unwrap();
        assert!(index_db(&p).is_err());
    }
}
