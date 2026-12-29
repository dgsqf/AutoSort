//! End-to-end 5-phase pipeline, XMP sidecar XML validation, manual correction/rejection
//! winner re-election, and non-destructive RAW invariance tests.

use culler_core::{
    AppConfig, Category, CullerError, ExportLinkMode, PhotoshootSources, PhotoshootStatus,
};
use culler_db::Database;
use culler_models::{load_manifest, validate_trusted_url, ModelsManager};
use culler_pipeline::{build_xmp_sidecar, run_export_phase, run_full_pipeline};
use image::{codecs::jpeg::JpegEncoder, ExtendedColorType, Rgb, RgbImage};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use tempfile::tempdir;

/// Synthesizes a valid RAW container (`.CR3` / `.ARW` / `.NEF`) embedding a 320x240 JPEG preview
/// with controlled sharpness, color profile, and filename hints so mock CLIP/InsightFace/DINOv2/FaceMesh
/// exercise every branch of the 5-phase engine deterministically.
fn write_synthetic_raw(path: &Path, base_rgb: [u8; 3], sharp_checker: bool) {
    let mut img = RgbImage::new(320, 240);
    for y in 0..240u32 {
        for x in 0..320u32 {
            let delta: i16 = if sharp_checker {
                if ((x / 2) + (y / 2)) % 2 == 0 {
                    45
                } else {
                    -45
                }
            } else {
                0
            };
            let r = (base_rgb[0] as i16 + delta).clamp(10, 245) as u8;
            let g = (base_rgb[1] as i16 + delta).clamp(10, 245) as u8;
            let b = (base_rgb[2] as i16 + delta).clamp(10, 245) as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    let mut jpeg_bytes = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg_bytes, 92)
        .encode(img.as_raw(), 320, 240, ExtendedColorType::Rgb8)
        .unwrap();

    // Little-endian TIFF header + padding + embedded JPEG preview + trailing sensor mock bytes
    let mut raw_container = vec![0x49, 0x49, 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00];
    raw_container.extend_from_slice(&[0u8; 256]);
    raw_container.extend_from_slice(&jpeg_bytes);
    raw_container.extend_from_slice(&[0x5A; 512]);
    std::fs::write(path, raw_container).unwrap();
}

#[test]
fn test_manifest_integrity_and_url_allowlist() {
    let mut cfg = AppConfig::default();
    cfg.models.manifest_path = None;
    let manifest = load_manifest(&cfg.models).unwrap();
    assert_eq!(manifest.models.len(), 7);

    for spec in &manifest.models {
        assert_eq!(spec.sha256.len(), 64);
        assert!(spec.byte_size > 100_000);
        validate_trusted_url(&spec.url, &manifest.allowed_domains).unwrap();
    }

    // Non-HTTPS or untrusted host must be rejected
    assert!(matches!(
        validate_trusted_url("http://huggingface.co/model.onnx", &manifest.allowed_domains),
        Err(CullerError::UntrustedModelUrl { .. })
    ));
    assert!(matches!(
        validate_trusted_url("https://evil.example.com/model.onnx", &manifest.allowed_domains),
        Err(CullerError::UntrustedModelUrl { .. })
    ));
}

#[test]
fn test_full_5_phase_pipeline_xmp_and_manual_reelection() {
    let tmp = tempdir().unwrap();
    let raw_src_dir = tmp.path().join("raw_input");
    let out_dir = tmp.path().join("out");
    let thumbs_dir = tmp.path().join("thumbs_cache");
    let db_path = tmp.path().join("culler.sqlite3");
    std::fs::create_dir_all(&raw_src_dir).unwrap();

    // 1. Create 5 synthetic RAW files:
    // - 3 portraits of personA (1 sharp open eyes, 1 soft alternate, 1 closed-eyes blink)
    // - 2 landscapes of a mountain burst
    let p_sharp = raw_src_dir.join("portrait_personA_open_01.CR3");
    let p_soft = raw_src_dir.join("portrait_personA_open_02.CR3");
    let p_blink = raw_src_dir.join("portrait_personA_blink_03.CR3");
    let l_1 = raw_src_dir.join("landscape_mountain_01.ARW");
    let l_2 = raw_src_dir.join("landscape_mountain_02.ARW");

    write_synthetic_raw(&p_sharp, [175, 130, 110], true);
    write_synthetic_raw(&p_soft, [174, 129, 111], false);
    write_synthetic_raw(&p_blink, [175, 130, 110], true);
    write_synthetic_raw(&l_1, [90, 145, 190], true);
    write_synthetic_raw(&l_2, [91, 144, 189], false);

    let orig_bytes_sharp = std::fs::read(&p_sharp).unwrap();

    let mut cfg = AppConfig::default();
    cfg.db_path = db_path.clone();
    cfg.thumbs_cache_dir = thumbs_dir;
    cfg.out_dir = out_dir.clone();
    cfg.mock_models = true;
    cfg.export_mode = ExportLinkMode::HardlinkOrSymlink;

    let db = Database::open(&db_path).unwrap();
    let shoot = db
        .create_photoshoot(
            "Studio & Mountain Test",
            &PhotoshootSources {
                files: vec![],
                folders: vec![raw_src_dir.to_string_lossy().to_string()],
                recursive: true,
            },
            Some(&out_dir),
        )
        .unwrap();

    let mgr = ModelsManager::new(cfg.models.clone(), true);
    let cancel = AtomicBool::new(false);
    let report = run_full_pipeline(shoot.id, &db, &mgr, &cfg, &cancel, |_| {}).unwrap();

    assert_eq!(report.ingest.discovered, 5);
    assert_eq!(report.ingest.ingested_new, 5);
    assert_eq!(report.classify.processed, 5);
    assert_eq!(report.score.scored_photos, 5);
    assert_eq!(report.score.closed_eyes_detected, 1);
    assert_eq!(report.export.exported_files, 5);
    assert_eq!(report.export.xmp_written, 5);
    assert!(mgr.active_model_name().is_none());

    // Verify photoshoot status & 4 canonical category folders in `out/`
    let updated_shoot = db.get_photoshoot(shoot.id).unwrap().unwrap();
    assert_eq!(updated_shoot.status, PhotoshootStatus::Ready);
    for cat in Category::ALL {
        assert!(out_dir.join(cat.as_str()).is_dir());
    }
    assert!(out_dir.join("portrait").join("subject_01").is_dir());
    assert!(out_dir
        .join("portrait")
        .join("subject_01")
        .join("portrait_personA_open_01.CR3")
        .exists());

    // Validate Adobe XMP sidecar content
    let xmp_path = out_dir
        .join("portrait")
        .join("subject_01")
        .join("portrait_personA_open_01.xmp");
    let xmp_content = std::fs::read_to_string(&xmp_path).unwrap();
    assert!(xmp_content.contains("<?xpacket begin="));
    assert!(xmp_content.contains("xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\""));
    assert!(xmp_content.contains("xmlns:dc=\"http://purl.org/dc/elements/1.1/\""));
    assert!(xmp_content.contains("xmlns:culler=\"http://local.rawculler/1.0/\""));
    assert!(xmp_content.contains("xmp:Rating=\"5\""));
    assert!(xmp_content.contains("<dc:subject>"));
    assert!(xmp_content.contains("<rdf:li>portrait</rdf:li>"));
    assert!(xmp_content.contains("<rdf:li>subject_01</rdf:li>"));

    // Verify blink portrait received 1-star rating due to EAR penalty
    let blink_xmp = std::fs::read_to_string(
        out_dir
            .join("portrait")
            .join("subject_01")
            .join("portrait_personA_blink_03.xmp"),
    )
    .unwrap();
    assert!(blink_xmp.contains("xmp:Rating=\"1\""));

    // Test manual rejection of the 5-star winner -> automatic re-election + re-sync out/
    let portrait_subjs = db.list_subjects(shoot.id, Some(Category::Portrait)).unwrap();
    assert_eq!(portrait_subjs.len(), 1);
    let old_winner_id = portrait_subjs[0].cover_photo_id.unwrap();

    db.update_photo_culling(old_winner_id, Some(true), None, false)
        .unwrap();
    let rejected_rec = db.get_photo_by_id(old_winner_id).unwrap().unwrap();
    let rej_xmp = build_xmp_sidecar(&rejected_rec);
    assert!(rej_xmp.contains("xmp:Rating=\"-1\""));
    assert!(rej_xmp.contains("xmp:Label=\"Reject\""));

    let portrait_subjs_after = db.list_subjects(shoot.id, Some(Category::Portrait)).unwrap();
    assert_ne!(portrait_subjs_after[0].cover_photo_id, Some(old_winner_id));

    // Re-sync `out/` after rejection & subject rename -> rejected photo must be excluded from `out/portrait/...`
    db.rename_subject(portrait_subjs[0].id, "Bride_Portraits")
        .unwrap();
    let sync_stats = run_export_phase(
        shoot.id,
        Some(&out_dir),
        true,
        &db,
        &cfg,
        &cancel,
        |_, _, _, _, _| {},
    )
    .unwrap();
    assert_eq!(sync_stats.rejected_skipped, 1);
    assert_eq!(sync_stats.exported_files, 4);
    assert!(out_dir
        .join("portrait")
        .join("Bride_Portraits")
        .join("portrait_personA_open_02.CR3")
        .exists());
    assert!(!out_dir
        .join("portrait")
        .join("Bride_Portraits")
        .join("portrait_personA_open_01.CR3")
        .exists());

    // Original source RAW file must remain 100% untouched byte-for-byte
    assert_eq!(std::fs::read(&p_sharp).unwrap(), orig_bytes_sharp);
}
