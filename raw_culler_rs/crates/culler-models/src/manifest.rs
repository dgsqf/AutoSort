//! Embedded and disk-overridable `models_manifest.json` loader + streaming SHA-256 verification.

use culler_core::{
    ArtifactCheckState, ArtifactStatusReport, CullerError, ModelArtifactSpec, ModelManifest,
    ModelPathsConfig, Result,
};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use url::Url;

const EMBEDDED_MANIFEST_JSON: &str = include_str!("../../../models_manifest.json");
const STREAM_CHUNK_BYTES: usize = 1024 * 1024; // 1 MiB constant-RAM buffer

/// Loads the model manifest from `paths.manifest_path` if specified, otherwise parses
/// the embedded `models_manifest.json`.
pub fn load_manifest(paths: &ModelPathsConfig) -> Result<ModelManifest> {
    if let Some(custom_path) = &paths.manifest_path {
        let content = std::fs::read_to_string(custom_path)?;
        let manifest: ModelManifest = serde_json::from_str(&content)?;
        return Ok(manifest);
    }
    let manifest: ModelManifest = serde_json::from_str(EMBEDDED_MANIFEST_JSON)?;
    Ok(manifest)
}

/// Validates that an artifact URL uses HTTPS and targets an allowlisted host.
pub fn validate_trusted_url(raw_url: &str, allowed_domains: &[String]) -> Result<Url> {
    let parsed = Url::parse(raw_url).map_err(|e| CullerError::UntrustedModelUrl {
        url: raw_url.to_string(),
        reason: e.to_string(),
    })?;

    if !parsed.scheme().eq_ignore_ascii_case("https") {
        return Err(CullerError::UntrustedModelUrl {
            url: raw_url.to_string(),
            reason: "Only HTTPS model provenance URLs are permitted".into(),
        });
    }

    let host = parsed
        .host_str()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let allowed = allowed_domains
        .iter()
        .any(|d| d.eq_ignore_ascii_case(&host));
    if !allowed {
        return Err(CullerError::UntrustedModelUrl {
            url: raw_url.to_string(),
            reason: format!("Host '{host}' is not in allowlist {allowed_domains:?}"),
        });
    }

    Ok(parsed)
}

/// Streams `filepath` in 1 MiB chunks and returns its lowercase hex SHA-256 digest.
pub fn compute_file_sha256(filepath: &Path) -> Result<String> {
    let mut file = File::open(filepath)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Constant-time hex digest comparison.
pub fn digests_match(actual_hex: &str, expected_hex: &str) -> bool {
    let a = actual_hex.trim().as_bytes();
    let b = expected_hex.trim().as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x.to_ascii_lowercase() ^ y.to_ascii_lowercase();
    }
    diff == 0
}

/// Verifies all artifacts declared in `manifest` inside `paths.models_dir` against their SHA-256 checksums.
pub fn verify_models_on_disk(
    paths: &ModelPathsConfig,
    manifest: &ModelManifest,
    mut on_checking: Option<&mut dyn FnMut(&ModelArtifactSpec, usize, usize)>,
) -> Vec<ArtifactStatusReport> {
    let total = manifest.models.len();
    let mut reports = Vec::with_capacity(total);

    for (idx, spec) in manifest.models.iter().enumerate() {
        if let Some(cb) = on_checking.as_deref_mut() {
            cb(spec, idx + 1, total);
        }
        let target = paths.resolve(&spec.filename);
        if !target.is_file() {
            reports.push(ArtifactStatusReport {
                spec: spec.clone(),
                path: target,
                state: ArtifactCheckState::Missing,
                actual_sha256: None,
            });
            continue;
        }

        match compute_file_sha256(&target) {
            Ok(actual) if digests_match(&actual, &spec.sha256) => {
                reports.push(ArtifactStatusReport {
                    spec: spec.clone(),
                    path: target,
                    state: ArtifactCheckState::Valid,
                    actual_sha256: Some(actual),
                });
            }
            Ok(actual) => {
                reports.push(ArtifactStatusReport {
                    spec: spec.clone(),
                    path: target,
                    state: ArtifactCheckState::ChecksumMismatch,
                    actual_sha256: Some(actual),
                });
            }
            Err(_) => {
                reports.push(ArtifactStatusReport {
                    spec: spec.clone(),
                    path: target,
                    state: ArtifactCheckState::Missing,
                    actual_sha256: None,
                });
            }
        }
    }

    reports
}
