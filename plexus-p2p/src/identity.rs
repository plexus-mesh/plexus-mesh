use anyhow::{Context, Result};
use libp2p::identity::Keypair;
use plexus_core::CoreError;
use std::fs;
use std::path::PathBuf;
use tracing::info;

pub struct IdentityStore {
    path: PathBuf,
}

/// The keypair in [bytes] (libp2p protobuf encoding, as
/// [Keypair::to_protobuf_encoding] writes it).
pub fn keypair_from_bytes(bytes: &[u8]) -> Result<Keypair> {
    Keypair::from_protobuf_encoding(bytes)
        .map_err(|e| CoreError::Unknown(e.to_string()).into())
}

/// A new Ed25519 identity, protobuf-encoded.
pub fn new_identity_bytes() -> Result<Vec<u8>> {
    Keypair::generate_ed25519()
        .to_protobuf_encoding()
        .map_err(|e| CoreError::Unknown(e.to_string()).into())
}

impl IdentityStore {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    /// The key file's bytes when it exists and holds a valid keypair; None
    /// when there is no file. Never creates one.
    pub fn read_existing(&self) -> Result<Option<Vec<u8>>> {
        if !self.path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(&self.path).context("Failed to read identity file")?;
        keypair_from_bytes(&bytes)?;
        Ok(Some(bytes))
    }

    pub fn load_or_generate(&self) -> Result<Keypair> {
        if self.path.exists() {
            info!("Loading identity from {:?}", self.path);
            let bytes = fs::read(&self.path).context("Failed to read identity file")?;
            let keypair = Keypair::from_protobuf_encoding(&bytes)
                .map_err(|e| CoreError::Unknown(e.to_string()))?;
            Ok(keypair)
        } else {
            info!("Generating new identity at {:?}", self.path);
            let keypair = Keypair::generate_ed25519();
            let bytes = keypair
                .to_protobuf_encoding()
                .map_err(|e| CoreError::Unknown(e.to_string()))?;

            if let Some(parent) = self.path.parent() {
                fs::create_dir_all(parent)?;
            }

            // Security Hardening: Set file permissions to 0600 (User Read/Write ONLY)
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                // Create file first to set permissions
                let file =
                    fs::File::create(&self.path).context("Failed to create identity file")?;
                let mut perms = file.metadata()?.permissions();
                perms.set_mode(0o600);
                file.set_permissions(perms)?;
            }

            fs::write(&self.path, bytes).context("Failed to write identity file")?;
            Ok(keypair)
        }
    }
}
