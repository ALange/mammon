//! Importance-matrix (imatrix) files.
//!
//! Produced by `llama-imatrix` and used by `llama-quantize --imatrix` to weight
//! each input column of a weight matrix by how much it matters for the
//! calibration data. The format is a small self-describing binary blob:
//!
//! ```text
//! i32 n_entries
//! repeat n_entries:
//!     i32 name_len, u8[name_len] name      (GGUF tensor name, e.g. blk.0.attn_q.weight)
//!     i32 ncall                            (calibration batches seen)
//!     i32 nvals, f32[nvals] values         (one weight per input column)
//! optional footer: i32 n_chunks, repeat: i32 len, u8[len] chunk
//! ```

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub struct Imatrix {
    entries: HashMap<String, Vec<f32>>,
}

fn read_i32(data: &[u8], at: &mut usize) -> Result<i32> {
    if *at + 4 > data.len() {
        bail!("truncated imatrix file");
    }
    let v = i32::from_le_bytes([data[*at], data[*at + 1], data[*at + 2], data[*at + 3]]);
    *at += 4;
    Ok(v)
}

impl Imatrix {
    pub fn load(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let mut at = 0usize;
        let n = read_i32(&data, &mut at)?;
        if !(0..100_000).contains(&n) {
            bail!(
                "{} does not look like an imatrix file ({} entries)",
                path.display(),
                n
            );
        }
        let mut entries = HashMap::with_capacity(n as usize);
        for _ in 0..n {
            let name_len = read_i32(&data, &mut at)?;
            if !(0..1024).contains(&name_len) || at + name_len as usize > data.len() {
                bail!("corrupt imatrix entry (name length {name_len})");
            }
            let name = String::from_utf8_lossy(&data[at..at + name_len as usize]).to_string();
            at += name_len as usize;
            let _ncall = read_i32(&data, &mut at)?;
            let nvals = read_i32(&data, &mut at)?;
            if !(0..10_000_000).contains(&nvals) || at + 4 * nvals as usize > data.len() {
                bail!("corrupt imatrix entry '{name}' (value count {nvals})");
            }
            let mut values = Vec::with_capacity(nvals as usize);
            for _ in 0..nvals {
                values.push(f32::from_le_bytes([
                    data[at],
                    data[at + 1],
                    data[at + 2],
                    data[at + 3],
                ]));
                at += 4;
            }
            entries.insert(name, values);
        }
        // Some writers append calibration-file names; anything left is a footer.
        if entries.is_empty() {
            bail!("imatrix file has no entries");
        }
        Ok(Self { entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Importance weights for a tensor, if present and of the right width.
    pub fn weights(&self, name: &str, ncols: usize) -> Option<&[f32]> {
        self.entries
            .get(name)
            .filter(|v| v.len() == ncols)
            .map(|v| v.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn sample(entries: &[(&str, &[f32])]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(entries.len() as i32).to_le_bytes());
        for (name, values) in entries {
            out.extend_from_slice(&(name.len() as i32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&7i32.to_le_bytes()); // ncall
            out.extend_from_slice(&(values.len() as i32).to_le_bytes());
            for v in *values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        // Footer: one chunk name.
        out.extend_from_slice(&1i32.to_le_bytes());
        out.extend_from_slice(&5i32.to_le_bytes());
        out.extend_from_slice(b"calib");
        out
    }

    #[test]
    fn parses_entries_and_ignores_footer() {
        let dir = std::env::temp_dir().join("mammon-imatrix-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.dat");
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&sample(&[
            ("blk.0.attn_q.weight", &[1.0, 2.0, 3.0]),
            ("blk.0.ffn_down.weight", &[4.0, 5.0]),
        ]))
        .unwrap();
        drop(f);

        let im = Imatrix::load(&path).unwrap();
        assert_eq!(im.len(), 2);
        assert_eq!(
            im.weights("blk.0.attn_q.weight", 3).unwrap(),
            &[1.0, 2.0, 3.0]
        );
        // Wrong width is rejected rather than misapplied.
        assert!(im.weights("blk.0.attn_q.weight", 4).is_none());
        assert!(im.weights("missing", 3).is_none());
    }

    #[test]
    fn rejects_garbage() {
        let dir = std::env::temp_dir().join("mammon-imatrix-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.dat");
        std::fs::write(&path, b"not an imatrix").unwrap();
        assert!(Imatrix::load(&path).is_err());
    }
}
