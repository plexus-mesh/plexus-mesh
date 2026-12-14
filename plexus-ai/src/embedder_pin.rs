//! Pinned identity of the sentence-embedding model and integrity checks for
//! its files.
//!
//! # Why
//!
//! The embedder is fetched from Hugging Face at first use (until the app
//! bundles one). Unpinned, that download followed the repo's moving `main`
//! branch: an upstream change, a compromised account or a tampered cache
//! would silently swap the model that indexes every memory. Here the download
//! is fixed to one commit, and each file must match its recorded SHA-256 and
//! size before it is loaded.
//!
//! # Network call
//!
//! `BertEmbedder` downloads only when the files are not already present in
//! `<data_dir>/embedder/` or the hf-hub cache: three HTTPS GETs to
//! `huggingface.co` for [`BERT_REPO`] at [`BERT_REVISION`], no user data sent.
//!
//! # Updating the pin
//!
//! Read `sha` and each sibling's `lfs.sha256` / `size` from
//! `https://huggingface.co/api/models/<repo>?blobs=true`; for non-LFS files
//! (config.json) download the file at that revision, check that
//! `git hash-object` equals the API's `blobId`, and record its SHA-256.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, Result};
use sha2::{Digest, Sha256};

/// Hugging Face repo of the embedder.
pub const BERT_REPO: &str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2";

/// Commit of [`BERT_REPO`] the files are pinned to (lastModified 2026-01-28,
/// read from the HF API on 2026-12-14).
pub const BERT_REVISION: &str = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42";

/// One pinned file: its name in the repo, size and SHA-256 (lowercase hex).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinnedFile {
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub const CONFIG: PinnedFile = PinnedFile {
    name: "config.json",
    size: 645,
    sha256: "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
};

pub const TOKENIZER: PinnedFile = PinnedFile {
    name: "tokenizer.json",
    size: 9_081_518,
    sha256: "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
};

pub const WEIGHTS: PinnedFile = PinnedFile {
    name: "model.safetensors",
    size: 470_641_600,
    sha256: "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
};

/// Check `path` against `pin`: size first (cheap), then SHA-256.
///
/// Hashing the 470 MB weights costs seconds on a phone, so a successful check
/// writes a marker `<file>.sha256` holding the hash; later loads trust the
/// marker when it matches the pin *and* the size still matches. The marker
/// sits in the app's own data directory, so whoever could forge it could also
/// replace the code that checks it.
pub fn verify_pinned(path: &Path, pin: &PinnedFile) -> Result<()> {
    let size = std::fs::metadata(path)
        .map_err(|e| anyhow::anyhow!("{}: cannot read file: {e}", pin.name))?
        .len();
    if size != pin.size {
        bail!("{}: size {} does not match the pinned {}", pin.name, size, pin.size);
    }
    let marker = marker_path(path);
    if std::fs::read_to_string(&marker).is_ok_and(|m| m.trim() == pin.sha256) {
        return Ok(());
    }
    let actual = sha256_file(path)?;
    if actual != pin.sha256 {
        // Never leave a marker that vouches for wrong bytes.
        let _ = std::fs::remove_file(&marker);
        bail!("{}: SHA-256 does not match the pinned revision", pin.name);
    }
    // Best effort: without the marker the next load just hashes again.
    let _ = std::fs::write(&marker, &actual);
    Ok(())
}

/// `<file>.sha256` next to the checked file.
fn marker_path(path: &Path) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".sha256");
    std::path::PathBuf::from(name)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pin_for(bytes: &[u8]) -> (PinnedFile, String) {
        let hash = hex::encode(Sha256::digest(bytes));
        let leaked: &'static str = Box::leak(hash.clone().into_boxed_str());
        (
            PinnedFile {
                name: "f.bin",
                size: bytes.len() as u64,
                sha256: leaked,
            },
            hash,
        )
    }

    #[test]
    fn matching_file_passes_and_leaves_a_marker() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        std::fs::write(&path, b"weights").unwrap();
        let (pin, hash) = pin_for(b"weights");

        verify_pinned(&path, &pin).unwrap();

        let marker = std::fs::read_to_string(marker_path(&path)).unwrap();
        assert_eq!(marker.trim(), hash);
    }

    #[test]
    fn tampered_content_with_the_same_size_fails() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        std::fs::write(&path, b"weightz").unwrap();
        let (pin, _) = pin_for(b"weights");

        let err = verify_pinned(&path, &pin).unwrap_err().to_string();
        assert!(err.contains("SHA-256"), "{err}");
        assert!(!marker_path(&path).exists());
    }

    #[test]
    fn wrong_size_fails_before_hashing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        std::fs::write(&path, b"short").unwrap();
        let (pin, _) = pin_for(b"weights");

        let err = verify_pinned(&path, &pin).unwrap_err().to_string();
        assert!(err.contains("size"), "{err}");
    }

    #[test]
    fn a_marker_for_other_content_is_not_trusted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        // Same size as the pinned bytes, different content, and a marker that
        // vouches for exactly those wrong bytes.
        std::fs::write(&path, b"weightz").unwrap();
        std::fs::write(marker_path(&path), hex::encode(Sha256::digest(b"weightz"))).unwrap();
        let (pin, _) = pin_for(b"weights");

        assert!(verify_pinned(&path, &pin).is_err());
    }

    #[test]
    fn missing_file_fails() {
        let dir = tempfile::tempdir().unwrap();
        let (pin, _) = pin_for(b"x");
        assert!(verify_pinned(&dir.path().join("nope"), &pin).is_err());
    }

    #[test]
    fn pins_are_well_formed() {
        for pin in [CONFIG, TOKENIZER, WEIGHTS] {
            assert_eq!(pin.sha256.len(), 64, "{}", pin.name);
            assert!(pin.sha256.chars().all(|c| c.is_ascii_hexdigit()));
        }
        assert_eq!(BERT_REVISION.len(), 40);
    }
}
