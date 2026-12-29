//! Phase 5 — Non-Destructive `out/` Directory Tree & Adobe `.XMP` Sidecar Exporter (`export.rs`).
//!
//! Creates the exact directory tree inside `out/`:
//! ```text
//! out/
//! ├── portrait/
//! │   ├── subject_01/
//! │   │   ├── IMG_0001.CR3   # hardlink/symlink (or copy)
//! │   │   └── IMG_0001.xmp   # valid Adobe XML/XMP sidecar with Rating, dc:subject & culler scores
//! │   └── uncategorized/
//! ├── landscape/
//! ├── wildlife/
//! └── other/
//! ```
//! Original RAW files are strictly read-only and never modified, moved, or deleted.

use culler_core::{
    AppConfig, Category, CullerError, ExportLinkMode, PhotoRecord, PhotoStatus, PipelinePhase,
    Result, UNCLASSIFIED_CLUSTER_LABEL,
};
use culler_db::Database;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::warn;

#[derive(Debug, Clone, Default)]
pub struct ExportStats {
    pub exported_files: usize,
    pub hardlinks_created: usize,
    pub symlinks_created: usize,
    pub copies_created: usize,
    pub xmp_written: usize,
    pub rejected_skipped: usize,
    pub missing_sources: usize,
}

fn rating_to_adobe_label(rating: i32) -> &'static str {
    if rating >= 5 {
        "Select"
    } else if rating >= 3 {
        "Second"
    } else {
        "Reject"
    }
}

fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Builds a standards-compliant Adobe Lightroom / Camera Raw / Bridge / Darktable `.xmp` sidecar.
pub fn build_xmp_sidecar(photo: &PhotoRecord) -> String {
    let (rating, label) = if photo.is_rejected {
        (-1, "Reject")
    } else {
        let r = photo.xmp_rating.unwrap_or(3).clamp(1, 5);
        (r, rating_to_adobe_label(r))
    };

    let category = photo
        .photo_type
        .unwrap_or(Category::Other)
        .as_str();
    let subject_id = photo
        .subject_cluster_id
        .as_deref()
        .unwrap_or(UNCLASSIFIED_CLUSTER_LABEL);
    let pose_group = photo
        .duplicate_group_id
        .clone()
        .unwrap_or_else(|| format!("single_{}", photo.id));
    let rejected_str = if photo.is_rejected { "true" } else { "false" };

    let final_s = format!("{:.2}", photo.final_score.unwrap_or(0.0));
    let sharp_g = format!("{:.2}", photo.sharpness_global.unwrap_or(0.0));
    let sharp_e = photo
        .sharpness_eyes
        .map(|v| format!("{v:.2}"))
        .unwrap_or_default();
    let ear_s = photo
        .ear_score
        .map(|v| format!("{v:.4}"))
        .unwrap_or_default();
    let expo_s = format!("{:.2}", photo.exposure_score.unwrap_or(0.0));
    let conf_s = photo
        .type_confidence
        .map(|v| format!("{v:.4}"))
        .unwrap_or_default();
    let rank_s = photo
        .rank_in_pose
        .map(|r| r.to_string())
        .unwrap_or_else(|| "1".to_string());

    let mut desc_parts = vec![
        format!("final_score={final_s}/100"),
        format!("sharpness_global={sharp_g}"),
        format!("exposure_score={expo_s}"),
    ];
    if !sharp_e.is_empty() {
        desc_parts.push(format!("sharpness_eyes={sharp_e}"));
    }
    if !ear_s.is_empty() {
        desc_parts.push(format!("ear_score={ear_s}"));
    }
    let desc_escaped = xml_escape(&desc_parts.join(" | "));

    let mut keywords = vec![category.to_string(), subject_id.to_string(), pose_group.clone()];
    if let Some(sname) = &photo.subject_name {
        if !sname.is_empty() && !keywords.contains(sname) {
            keywords.push(sname.clone());
        }
    }
    let bag_items = keywords
        .into_iter()
        .filter(|k| !k.is_empty())
        .map(|kw| format!("          <rdf:li>{}</rdf:li>", xml_escape(&kw)))
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"RAW Culler Rust Engine 0.2.0\">\n\
  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
    <rdf:Description rdf:about=\"\"\n\
        xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n\
        xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n\
        xmlns:culler=\"http://local.rawculler/1.0/\"\n\
        xmp:Rating=\"{rating}\"\n\
        xmp:Label=\"{label}\"\n\
        culler:is_rejected=\"{rejected_str}\"\n\
        culler:photo_type=\"{cat_attr}\"\n\
        culler:type_confidence=\"{conf_s}\"\n\
        culler:subject_cluster_id=\"{subj_attr}\"\n\
        culler:pose_group_id=\"{pose_attr}\"\n\
        culler:rank_in_pose=\"{rank_s}\"\n\
        culler:final_score=\"{final_s}\"\n\
        culler:sharpness_global=\"{sharp_g}\"\n\
        culler:sharpness_eyes=\"{sharp_e}\"\n\
        culler:ear_score=\"{ear_s}\"\n\
        culler:exposure_score=\"{expo_s}\">\n\
      <dc:subject>\n\
        <rdf:Bag>\n\
{bag_items}\n\
        </rdf:Bag>\n\
      </dc:subject>\n\
      <dc:description>\n\
        <rdf:Alt>\n\
          <rdf:li xml:lang=\"x-default\">{desc_escaped}</rdf:li>\n\
        </rdf:Alt>\n\
      </dc:description>\n\
    </rdf:Description>\n\
  </rdf:RDF>\n\
</x:xmpmeta>\n\
<?xpacket end=\"w\"?>\n",
        cat_attr = xml_escape(category),
        subj_attr = xml_escape(subject_id),
        pose_attr = xml_escape(&pose_group),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlacedMode {
    Hardlink,
    Symlink,
    Copy,
}

fn place_raw_non_destructive(
    src_path: &Path,
    dst_path: &Path,
    mode: ExportLinkMode,
    prefer_hardlink: bool,
) -> Result<PlacedMode> {
    let src_canon = std::fs::canonicalize(src_path).unwrap_or_else(|_| src_path.to_path_buf());
    if dst_path == src_path || dst_path == src_canon {
        return Err(CullerError::NonDestructiveGuard(format!(
            "Export destination overlaps original RAW file: {}",
            src_path.display()
        )));
    }

    if dst_path.symlink_metadata().is_ok() {
        std::fs::remove_file(dst_path)?;
    }

    if mode == ExportLinkMode::Copy {
        std::fs::copy(src_path, dst_path)?;
        return Ok(PlacedMode::Copy);
    }

    if prefer_hardlink && std::fs::hard_link(src_path, dst_path).is_ok() {
        return Ok(PlacedMode::Hardlink);
    }

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&src_canon, dst_path)?;
        Ok(PlacedMode::Symlink)
    }

    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_file(&src_canon, dst_path).is_ok() {
            Ok(PlacedMode::Symlink)
        } else {
            // Unprivileged Windows fallback without Developer Mode: hardlink or non-destructive copy
            if std::fs::hard_link(src_path, dst_path).is_ok() {
                Ok(PlacedMode::Hardlink)
            } else {
                std::fs::copy(src_path, dst_path)?;
                Ok(PlacedMode::Copy)
            }
        }
    }
}

fn safe_clean_export_tree(out_root: &Path, source_canon_set: &HashSet<PathBuf>) -> Result<()> {
    if !out_root.is_dir() {
        return Ok(());
    }
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    collect_clean_targets(out_root, &mut files, &mut dirs)?;

    for f in files {
        // Verify we never touch an original source path (not via symlink follow, check parent+name)
        if source_canon_set.contains(&f) {
            return Err(CullerError::NonDestructiveGuard(format!(
                "Refusing to clean out/ directory containing original RAW source {}",
                f.display()
            )));
        }
        let _ = std::fs::remove_file(&f);
    }

    dirs.sort_by_key(|d| std::cmp::Reverse(d.components().count()));
    for d in dirs {
        if d != out_root {
            let _ = std::fs::remove_dir(&d);
        }
    }
    Ok(())
}

fn collect_clean_targets(
    dir: &Path,
    files: &mut Vec<PathBuf>,
    dirs: &mut Vec<PathBuf>,
) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() || meta.is_file() {
            files.push(path);
        } else if meta.is_dir() {
            dirs.push(path.clone());
            collect_clean_targets(&path, files, dirs)?;
        }
    }
    Ok(())
}

/// Runs Phase 5: generates the non-destructive `out/<category>/<subject>/` tree with RAW links/copies
/// and Adobe `.xmp` sidecars.
pub fn run_export_phase(
    photoshoot_id: i64,
    out_dir_override: Option<&Path>,
    clean_before_export: bool,
    db: &Database,
    config: &AppConfig,
    cancel_token: &AtomicBool,
    mut on_progress: impl FnMut(PipelinePhase, usize, usize, &str, Option<String>),
) -> Result<ExportStats> {
    let mut stats = ExportStats::default();
    let photos = db.list_photos(
        photoshoot_id,
        Some(&[PhotoStatus::Scored, PhotoStatus::Exported]),
        true,
    )?;
    if photos.is_empty() {
        return Ok(stats);
    }

    let target_out = out_dir_override.unwrap_or(&config.out_dir);
    if !config.dry_run {
        std::fs::create_dir_all(target_out)?;
    }
    let out_root =
        std::fs::canonicalize(target_out).unwrap_or_else(|_| target_out.to_path_buf());

    let source_paths: HashSet<PathBuf> = photos
        .iter()
        .map(|p| PathBuf::from(&p.filepath))
        .collect();

    if !config.dry_run {
        if clean_before_export {
            safe_clean_export_tree(&out_root, &source_paths)?;
        }
        // Always ensure the 4 canonical category folders exist inside `out/`
        for cat in Category::ALL {
            std::fs::create_dir_all(out_root.join(cat.as_str()))?;
        }
    }

    let mut used_targets: HashSet<PathBuf> = HashSet::new();
    let mut exported_ids: Vec<i64> = Vec::with_capacity(photos.len());
    let total = photos.len();

    for (idx, photo) in photos.iter().enumerate() {
        if cancel_token.load(Ordering::Relaxed) {
            return Err(CullerError::Cancelled);
        }

        let src_path = Path::new(&photo.filepath);
        let filename = src_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("RAW");
        on_progress(PipelinePhase::Export, idx + 1, total, filename, None);

        if !src_path.is_file() {
            warn!("Missing source RAW during export: {}", src_path.display());
            stats.missing_sources += 1;
            continue;
        }

        // Rejected photos stay non-destructive in DB and are excluded from active category folders
        if photo.is_rejected {
            stats.rejected_skipped += 1;
            exported_ids.push(photo.id);
            continue;
        }

        let category = photo.photo_type.unwrap_or(Category::Other).as_str();
        let subject_folder = photo
            .subject_cluster_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(UNCLASSIFIED_CLUSTER_LABEL);

        let target_dir = out_root.join(category).join(subject_folder);
        let mut stem = src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("IMG")
            .to_string();
        let ext = src_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("RAW");

        let mut target_raw = target_dir.join(format!("{stem}.{ext}"));
        if used_targets.contains(&target_raw) {
            let short_hash: String = photo.file_hash.chars().take(6).collect();
            stem = format!("{stem}_{short_hash}");
            target_raw = target_dir.join(format!("{stem}.{ext}"));
        }
        used_targets.insert(target_raw.clone());
        let target_xmp = target_dir.join(format!("{stem}.xmp"));

        if config.dry_run {
            stats.exported_files += 1;
            continue;
        }

        std::fs::create_dir_all(&target_dir)?;
        match place_raw_non_destructive(
            src_path,
            &target_raw,
            config.export_mode,
            config.prefer_hardlink,
        )? {
            PlacedMode::Hardlink => stats.hardlinks_created += 1,
            PlacedMode::Symlink => stats.symlinks_created += 1,
            PlacedMode::Copy => stats.copies_created += 1,
        }

        let xmp_xml = build_xmp_sidecar(photo);
        std::fs::write(&target_xmp, xmp_xml)?;
        stats.xmp_written += 1;
        stats.exported_files += 1;
        exported_ids.push(photo.id);
    }

    if !config.dry_run && !exported_ids.is_empty() {
        db.mark_exported_batch(photoshoot_id, &exported_ids)?;
    }

    Ok(stats)
}
