//! Resolve a structure argument of `icarus` (a query, a structure to align...) to a local structure file: an
//! existing file is used as it is; a UniProt accession gives the latest
//! AlphaFold DB model, a MGnify protein id (MGYP...) its ESM Atlas model, and
//! a PDB id the mmCIF file of RCSB. Downloads are cached (`$ICARUS_CACHE`,
//! else `$XDG_CACHE_HOME/icarus`, else `~/.cache/icarus`, else a private
//! `icarus-cache-UID` in the temporary directory) and written
//! atomically.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};

const ALPHAFOLD_API: &str = "https://alphafold.ebi.ac.uk/api/prediction";
const ESM_ATLAS: &str = "https://biohub.ai/api/data/esm-atlas/v1/fetchPredictedStructure";
/// The variable that holds the user's key for the ESM Atlas.
const ESM_ATLAS_KEY: &str = "BIOHUB_API_KEY";
const RCSB: &str = "https://files.rcsb.org/download";

/// What a query names.
#[derive(Debug, PartialEq, Eq)]
pub enum Id {
    Uniprot(String),
    Mgnify(String),
    Pdb(String),
}

/// A file resolved from the query, with a description for the status line.
pub struct Resolved {
    pub path: PathBuf,
    pub what: String,
}

/// The kind of identifier in `q` (None: not an identifier).
pub fn classify(q: &str) -> Option<Id> {
    let up = q.to_ascii_uppercase();
    let b = up.as_bytes();
    let alnum = |s: &[u8]| {
        s.iter()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
    };
    let digit = |c: u8| c.is_ascii_digit();
    let letter = |c: u8| c.is_ascii_uppercase();
    if up.len() == 16 && up.starts_with("MGYP") && b[4..].iter().all(|&c| digit(c)) {
        return Some(Id::Mgnify(up));
    }
    if up.len() == 4 && (b'1'..=b'9').contains(&b[0]) && alnum(b) {
        return Some(Id::Pdb(up.to_ascii_lowercase()));
    }
    if up.len() == 12 && up.starts_with("PDB_") && alnum(&b[4..]) {
        return Some(Id::Pdb(up.to_ascii_lowercase()));
    }
    // UniProt accession, https://www.uniprot.org/help/accession_numbers
    let unit = |s: &[u8]| s.len() == 4 && letter(s[0]) && alnum(&s[1..3]) && digit(s[3]);
    let uniprot = match b.len() {
        6 => {
            (matches!(b[0], b'O' | b'P' | b'Q') && digit(b[1]) && alnum(&b[2..5]) && digit(b[5]))
                || (letter(b[0])
                    && !matches!(b[0], b'O' | b'P' | b'Q')
                    && digit(b[1])
                    && unit(&b[2..]))
        }
        10 => {
            letter(b[0])
                && !matches!(b[0], b'O' | b'P' | b'Q')
                && digit(b[1])
                && unit(&b[2..6])
                && unit(&b[6..])
        }
        _ => false,
    };
    uniprot.then_some(Id::Uniprot(up))
}

pub fn cache_dir() -> PathBuf {
    let var = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    var("ICARUS_CACHE")
        .or_else(|| var("XDG_CACHE_HOME").map(|d| d.join("icarus")))
        .or_else(|| var("HOME").map(|d| d.join(".cache").join("icarus")))
        .unwrap_or_else(temp_cache_dir)
}

/// The last resort when no cache directory is set: a directory of this user
/// in the temporary directory (shared by all users, so it must be private).
fn temp_cache_dir() -> PathBuf {
    #[cfg(unix)]
    let name = format!("icarus-cache-{}", unsafe { libc::geteuid() });
    #[cfg(not(unix))]
    let name = "icarus-cache".to_string();
    std::env::temp_dir().join(name)
}

/// Create the cache directory if needed. The one in the temporary directory
/// is made readable by its owner only, and refused when it is a link or
/// belongs to another user (who could otherwise plant files in it).
pub(crate) fn make_cache_dir(dir: &Path) -> Result<()> {
    let private = *dir == temp_cache_dir();
    if !private {
        return std::fs::create_dir_all(dir)
            .with_context(|| format!("cannot create cache directory {}", dir.display()));
    }
    let mut b = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        b.mode(0o700);
    }
    match b.create(dir) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => {
            return Err(e)
                .with_context(|| format!("cannot create cache directory {}", dir.display()))
        }
    }
    let m = std::fs::symlink_metadata(dir)
        .with_context(|| format!("cannot read cache directory {}", dir.display()))?;
    anyhow::ensure!(
        m.file_type().is_dir(),
        "cache directory {} is not a directory (a link or a file): remove it or set ICARUS_CACHE",
        dir.display()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        anyhow::ensure!(
            m.uid() == unsafe { libc::geteuid() },
            "cache directory {} belongs to another user: remove it or set ICARUS_CACHE",
            dir.display()
        );
        if m.mode() & 0o077 != 0 {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
                .with_context(|| format!("cannot make {} private", dir.display()))?;
        }
    }
    Ok(())
}

/// The local file for a query: `q` itself if it exists, else the download of
/// the identifier it names.
pub fn resolve(q: &str) -> Result<Resolved> {
    let p = Path::new(q);
    if p.is_file() {
        return Ok(Resolved {
            path: p.to_path_buf(),
            what: format!("structure file {q}"),
        });
    }
    if p.is_dir() {
        bail!("{q} is a directory; the query is one structure file or identifier");
    }
    let Some(id) = classify(q) else {
        bail!(
            "{q} is neither an existing structure file nor a UniProt accession (e.g. Q9H165), \
             MGnify protein id (MGYP000000000000) or PDB id (e.g. 1UBQ)"
        );
    };
    let dir = cache_dir();
    make_cache_dir(&dir)?;
    match id {
        Id::Uniprot(acc) => alphafold(&acc, &dir),
        Id::Mgnify(id) => {
            let path = dir.join(format!("{id}.pdb"));
            let key = std::env::var(ESM_ATLAS_KEY).ok().filter(|k| !k.is_empty());
            if key.is_none() && !path.is_file() {
                bail!(
                    "the ESM Atlas gives its models to holders of an API key: set {ESM_ATLAS_KEY} to yours \
                     (https://biohub.ai), or download the model of {id} and give the file"
                );
            }
            cached(
                &path,
                &format!("{ESM_ATLAS}/{id}"),
                &format!("ESM Atlas model of {id}"),
                key.as_deref(),
            )
            .with_context(|| format!("no ESM Atlas model for {id}"))
        }
        Id::Pdb(id) => {
            let path = dir.join(format!("{id}.cif.gz"));
            cached(
                &path,
                &format!("{RCSB}/{id}.cif.gz"),
                &format!("PDB entry {id} (RCSB mmCIF)"),
                None,
            )
            .with_context(|| format!("cannot fetch PDB entry {id}"))
        }
    }
}

/// `p` as a local path: itself if it exists or does not name an identifier,
/// else the download of the identifier (a status line says which).
pub fn local(p: &Path, what: &str, quiet: bool) -> Result<PathBuf> {
    let Some(q) = p.to_str() else {
        return Ok(p.to_path_buf());
    };
    if p.exists() || classify(q).is_none() {
        return Ok(p.to_path_buf());
    }
    let r = resolve(q)?;
    crate::human::status(quiet, what, &r.what.to_string());
    Ok(r.path)
}

fn alphafold(acc: &str, dir: &Path) -> Result<Resolved> {
    let latest = agent()
        .get(&format!("{ALPHAFOLD_API}/{acc}"))
        .call()
        .map_err(anyhow::Error::from)
        .and_then(|mut r| Ok(r.body_mut().read_json::<serde_json::Value>()?))
        .and_then(|j| {
            let arr = j.as_array().context("unexpected AlphaFold API response")?;
            anyhow::ensure!(!arr.is_empty(), "empty answer");
            // Prefer the canonical first fragment (-F1) when multiple overlapping fragments exist.
            let m = arr
                .iter()
                .find(|e| {
                    e["entryId"]
                        .as_str()
                        .is_some_and(|id| id.ends_with("-F1") || id.contains("-F1-"))
                })
                .unwrap_or(&arr[0]);
            let url = m["pdbUrl"].as_str().context("no pdbUrl in the answer")?;
            Ok((
                url.to_string(),
                m["entryId"].as_str().unwrap_or(acc).to_string(),
            ))
        });
    match latest {
        Ok((url, entry)) => {
            let file = url.rsplit('/').next().unwrap_or(&url).to_string();
            cached(
                &dir.join(&file),
                &url,
                &format!(
                    "AlphaFold DB model {entry} ({})",
                    file.trim_end_matches(".pdb")
                ),
                None,
            )
        }
        Err(e) => {
            // offline: the newest model already downloaded (prefer highest version, then lowest fragment number)
            let prefix = format!("AF-{acc}-F");
            let mut have: Vec<PathBuf> = std::fs::read_dir(dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".pdb"))
                })
                .collect();
            let sort_key = |p: &Path| -> (u32, std::cmp::Reverse<u32>, String) {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let rest = name
                    .strip_prefix(&prefix)
                    .unwrap_or("")
                    .trim_end_matches(".pdb");
                let frag = rest
                    .split('-')
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(u32::MAX);
                let ver = rest
                    .rsplit("_v")
                    .next()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                (ver, std::cmp::Reverse(frag), name.to_string())
            };
            have.sort_by_key(|p| sort_key(p));
            match have.pop() {
                Some(path) => Ok(Resolved {
                    what: format!(
                        "cached AlphaFold DB model {} (cannot check for a newer one: {e:#})",
                        path.display()
                    ),
                    path,
                }),
                None => Err(e).with_context(|| format!("no AlphaFold DB model for {acc}")),
            }
        }
    }
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(120)))
        .user_agent(concat!("icarus/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

/// `path` if already downloaded, else download `url` to it (with the API key `key`, if the service asks for one).
fn cached(path: &Path, url: &str, what: &str, key: Option<&str>) -> Result<Resolved> {
    if path.metadata().is_ok_and(|m| m.len() > 0) {
        return Ok(Resolved {
            path: path.to_path_buf(),
            what: format!("{what}, cached"),
        });
    }
    let mut request = agent().get(url);
    if let Some(key) = key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let mut body = request
        .call()
        .map_err(|e| match e {
            ureq::Error::StatusCode(401 | 403) if key.is_some() => {
                anyhow::anyhow!("{url} refused the API key")
            }
            e => anyhow::Error::from(e).context(format!("download of {url} failed")),
        })?
        .into_body();
    let mut part = path.as_os_str().to_owned();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    part.push(format!(".{}-{nanos}.part", std::process::id()));
    let part = PathBuf::from(part);
    let n = (|| -> Result<u64> {
        // a new file only: never an existing file or a link planted at that name
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&part)?;
        let n = std::io::copy(&mut body.as_reader(), &mut f)?;
        f.flush()?;
        f.sync_all()?;
        Ok(n)
    })();
    match n {
        Ok(n) if n > 0 => std::fs::rename(&part, path)?,
        r => {
            let _ = std::fs::remove_file(&part);
            r.with_context(|| format!("download of {url} failed"))?;
            bail!("{url} returned an empty file");
        }
    }
    Ok(Resolved {
        path: path.to_path_buf(),
        what: format!("{what}, downloaded"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The key goes in the header the service reads, and only when there is one.
    #[test]
    fn a_download_carries_the_key_of_its_service() {
        use std::io::Read;
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model", server.local_addr().unwrap());
        let answers = std::thread::spawn(move || {
            (0..2)
                .map(|_| {
                    let (mut s, _) = server.accept().unwrap();
                    let (mut asked, mut buf) = (Vec::new(), [0u8; 1024]);
                    while !asked.windows(4).any(|w| w == b"\r\n\r\n") {
                        let n = s.read(&mut buf).unwrap();
                        asked.extend_from_slice(&buf[..n]);
                    }
                    s.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nATOM",
                    )
                    .unwrap();
                    String::from_utf8(asked).unwrap().to_ascii_lowercase()
                })
                .collect::<Vec<_>>()
        });
        let d = tempfile::tempdir().unwrap();
        cached(&d.path().join("a"), &url, "a model", Some("s3cret")).unwrap();
        cached(&d.path().join("b"), &url, "a model", None).unwrap();
        assert_eq!(std::fs::read(d.path().join("a")).unwrap(), b"ATOM");
        let asked = answers.join().unwrap();
        assert!(
            asked[0].contains("authorization: bearer s3cret"),
            "{}",
            asked[0]
        );
        assert!(!asked[1].contains("authorization"), "{}", asked[1]);
    }

    #[test]
    fn identifiers_are_told_apart() {
        for (q, id) in [
            ("Q9H165", Id::Uniprot("Q9H165".into())),
            ("p69905", Id::Uniprot("P69905".into())),
            ("A0A0B4J2F0", Id::Uniprot("A0A0B4J2F0".into())),
            ("MGYP002537940442", Id::Mgnify("MGYP002537940442".into())),
            ("1UBQ", Id::Pdb("1ubq".into())),
            ("pdb_00001abc", Id::Pdb("pdb_00001abc".into())),
        ] {
            assert_eq!(classify(q), Some(id), "{q}");
        }
        for q in [
            "model.pdb",
            "swissprot",
            "0ABC",
            "Q9H16",
            "MGYP12",
            "1UB",
            "d1nls__",
        ] {
            assert_eq!(classify(q), None, "{q}");
        }
    }
}
