//! Async background model downloader (`reqwest` + `tokio`) with HTTP Range resumption,
//! live speed/ETA telemetry, and atomic `.part` promotion after SHA-256 verification.

use crate::manifest::{digests_match, load_manifest, validate_trusted_url, verify_models_on_disk};
use culler_core::{
    ArtifactCheckState, CullerError, ModelArtifactSpec, ModelManifest, ModelPathsConfig, Result,
};
use futures_util::StreamExt;
use reqwest::header::{HeaderValue, RANGE, USER_AGENT};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Instant;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;

/// Live events emitted to the UI's Background Model Manager & Status Bar.
#[derive(Debug, Clone)]
pub enum ModelManagerEvent {
    Verifying {
        filename: String,
        index: usize,
        total: usize,
    },
    Downloading {
        filename: String,
        index: usize,
        total: usize,
        downloaded_bytes: u64,
        total_bytes: u64,
        speed_bps: f64,
        eta_secs: Option<u64>,
    },
    FileReady {
        filename: String,
        index: usize,
        total: usize,
    },
    AllVerified {
        total_models: usize,
        mock_mode: bool,
    },
    Failed {
        filename: String,
        error: String,
    },
}

/// Checks `./models/` against SHA-256 checksums and downloads any missing or corrupted files
/// asynchronously while streaming `ModelManagerEvent` updates to `tx`.
pub async fn ensure_models_ready_async(
    paths: ModelPathsConfig,
    mock_mode: bool,
    tx: Option<mpsc::UnboundedSender<ModelManagerEvent>>,
) -> Result<()> {
    let manifest = load_manifest(&paths)?;
    let total = manifest.models.len();

    if mock_mode || cfg!(feature = "mock-models") {
        if let Some(sender) = &tx {
            let _ = sender.send(ModelManagerEvent::AllVerified {
                total_models: total,
                mock_mode: true,
            });
        }
        return Ok(());
    }

    // Run initial SHA-256 check on blocking thread pool so UI & async runtime never stall
    let paths_for_check = paths.clone();
    let manifest_for_check = manifest.clone();
    let tx_for_check = tx.clone();
    let reports = tokio::task::spawn_blocking(move || {
        let mut cb = |spec: &ModelArtifactSpec, idx: usize, tot: usize| {
            if let Some(s) = &tx_for_check {
                let _ = s.send(ModelManagerEvent::Verifying {
                    filename: spec.filename.clone(),
                    index: idx,
                    total: tot,
                });
            }
        };
        verify_models_on_disk(&paths_for_check, &manifest_for_check, Some(&mut cb))
    })
    .await
    .map_err(|e| CullerError::ModelDownload {
        filename: "manifest".into(),
        reason: e.to_string(),
    })?;

    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| CullerError::ModelDownload {
            filename: "http_client".into(),
            reason: e.to_string(),
        })?;

    for (idx, report) in reports.into_iter().enumerate() {
        let index = idx + 1;
        if report.state == ArtifactCheckState::Valid {
            if let Some(s) = &tx {
                let _ = s.send(ModelManagerEvent::FileReady {
                    filename: report.spec.filename.clone(),
                    index,
                    total,
                });
            }
            continue;
        }

        if let Err(err) = download_and_verify_single(
            &client,
            &manifest,
            &report.spec,
            &report.path,
            index,
            total,
            tx.as_ref(),
        )
        .await
        {
            if let Some(s) = &tx {
                let _ = s.send(ModelManagerEvent::Failed {
                    filename: report.spec.filename.clone(),
                    error: err.to_string(),
                });
            }
            return Err(err);
        }

        if let Some(s) = &tx {
            let _ = s.send(ModelManagerEvent::FileReady {
                filename: report.spec.filename.clone(),
                index,
                total,
            });
        }
    }

    if let Some(s) = &tx {
        let _ = s.send(ModelManagerEvent::AllVerified {
            total_models: total,
            mock_mode: false,
        });
    }
    Ok(())
}

async fn download_and_verify_single(
    client: &reqwest::Client,
    manifest: &ModelManifest,
    spec: &ModelArtifactSpec,
    dest_path: &Path,
    index: usize,
    total: usize,
    tx: Option<&mpsc::UnboundedSender<ModelManagerEvent>>,
) -> Result<()> {
    let url = validate_trusted_url(&spec.url, &manifest.allowed_domains)?;
    if let Some(parent) = dest_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    let part_path = dest_path.with_extension(format!(
        "{}.part",
        dest_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("bin")
    ));

    let max_retries = 2usize;
    let mut last_err: Option<CullerError> = None;

    for attempt in 0..=max_retries {
        let existing_bytes = tokio::fs::metadata(&part_path)
            .await
            .map(|m| m.len())
            .unwrap_or(0);

        let mut req = client.get(url.clone()).header(
            USER_AGENT,
            HeaderValue::from_static("raw-culler-rs/0.2.0 (ONNX-SHA256)"),
        );
        if existing_bytes > 0 {
            if let Ok(hv) = HeaderValue::from_str(&format!("bytes={existing_bytes}-")) {
                req = req.header(RANGE, hv);
            }
        }

        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                last_err = Some(CullerError::ModelDownload {
                    filename: spec.filename.clone(),
                    reason: e.to_string(),
                });
                if attempt < max_retries {
                    tokio::time::sleep(std::time::Duration::from_secs((attempt + 1) as u64)).await;
                    continue;
                }
                break;
            }
        };

        let status = resp.status();
        if status.as_u16() == 416 {
            let _ = tokio::fs::remove_file(&part_path).await;
            continue;
        }
        if !status.is_success() {
            last_err = Some(CullerError::ModelDownload {
                filename: spec.filename.clone(),
                reason: format!("HTTP {status}"),
            });
            if attempt < max_retries && (status.is_server_error() || status.as_u16() == 429) {
                tokio::time::sleep(std::time::Duration::from_secs((attempt + 1) as u64)).await;
                continue;
            }
            break;
        }

        let is_partial = status.as_u16() == 206 && existing_bytes > 0;
        let rem_len = resp.content_length().unwrap_or(spec.byte_size);
        let expected_total = if is_partial {
            existing_bytes + rem_len
        } else {
            rem_len.max(spec.byte_size)
        };

        let mut hasher = Sha256::new();
        let mut downloaded: u64 = 0;

        let mut out_file = if is_partial {
            // Feed existing `.part` prefix into SHA-256 before appending
            let mut prev = tokio::fs::File::open(&part_path).await?;
            let mut buf = vec![0u8; 512 * 1024];
            loop {
                let n = prev.read(&mut buf).await?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                downloaded += n as u64;
            }
            tokio::fs::OpenOptions::new()
                .append(true)
                .open(&part_path)
                .await?
        } else {
            tokio::fs::File::create(&part_path).await?
        };

        let started = Instant::now();
        let base_bytes = downloaded;
        let mut last_emit = Instant::now();
        let mut stream = resp.bytes_stream();
        let mut stream_failed = false;

        while let Some(chunk_res) = stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    out_file.write_all(&chunk).await?;
                    hasher.update(&chunk);
                    downloaded += chunk.len() as u64;

                    if last_emit.elapsed().as_millis() >= 100 || downloaded >= expected_total {
                        last_emit = Instant::now();
                        let elapsed = started.elapsed().as_secs_f64().max(1e-3);
                        let speed = (downloaded.saturating_sub(base_bytes)) as f64 / elapsed;
                        let eta = if speed > 1024.0 && expected_total > downloaded {
                            Some(((expected_total - downloaded) as f64 / speed) as u64)
                        } else {
                            Some(0)
                        };
                        if let Some(s) = tx {
                            let _ = s.send(ModelManagerEvent::Downloading {
                                filename: spec.filename.clone(),
                                index,
                                total,
                                downloaded_bytes: downloaded,
                                total_bytes: expected_total,
                                speed_bps: speed,
                                eta_secs: eta,
                            });
                        }
                    }
                }
                Err(e) => {
                    last_err = Some(CullerError::ModelDownload {
                        filename: spec.filename.clone(),
                        reason: e.to_string(),
                    });
                    stream_failed = true;
                    break;
                }
            }
        }

        out_file.flush().await?;
        drop(out_file);

        if stream_failed {
            if attempt < max_retries {
                tokio::time::sleep(std::time::Duration::from_secs((attempt + 1) as u64)).await;
                continue;
            }
            break;
        }

        if let Some(s) = tx {
            let _ = s.send(ModelManagerEvent::Verifying {
                filename: spec.filename.clone(),
                index,
                total,
            });
        }

        let actual_hex = hex::encode(hasher.finalize());
        if !digests_match(&actual_hex, &spec.sha256) {
            let _ = tokio::fs::remove_file(&part_path).await;
            return Err(CullerError::ChecksumMismatch {
                filename: spec.filename.clone(),
                expected: spec.sha256.clone(),
                actual: actual_hex,
            });
        }

        tokio::fs::rename(&part_path, dest_path).await?;
        return Ok(());
    }

    Err(last_err.unwrap_or_else(|| CullerError::ModelDownload {
        filename: spec.filename.clone(),
        reason: "Exhausted download retries".into(),
    }))
}
