//! Slint desktop UI controller bridging native OS pickers (`rfd`), background Tokio model
//! verifier/downloader, non-blocking 5-phase culling worker threads (`tokio::sync::mpsc` +
//! `slint::invoke_from_event_loop`), and SQLite-persisted manual corrections & rejections.

use crate::image_loader::ThumbnailMemoryCache;
use crate::{
    MainWindow, UiCategoryItem, UiPhotoCard, UiPhotoshoot, UiPoseRow, UiSubjectCard,
    UiTargetOption,
};
use chrono::{DateTime, Local, Utc};
use culler_core::{
    AppConfig, Category, CullerError, ExportLinkMode, PhotoRecord, PhotoshootSources,
    PipelineProgress, RAW_EXTENSIONS,
};
use culler_db::Database;
use culler_models::{ensure_models_ready_async, ModelManagerEvent, ModelsManager};
use culler_pipeline::{run_export_phase, run_full_pipeline};
use slint::{ComponentHandle, Model, SharedString, VecModel};
use std::collections::HashSet;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tracing::{error, info};

pub struct AppController {
    db: Database,
    config: Mutex<AppConfig>,
    models_manager: ModelsManager,
    rt_handle: tokio::runtime::Handle,
    ui_weak: slint::Weak<MainWindow>,
    thumbs: ThumbnailMemoryCache,
    picked_files: Mutex<Vec<PathBuf>>,
    picked_folders: Mutex<Vec<PathBuf>>,
    selected_photos: Mutex<HashSet<i64>>,
    cancel_token: Mutex<Option<Arc<AtomicBool>>>,
}

impl AppController {
    pub fn attach(
        window: &MainWindow,
        db: Database,
        config: AppConfig,
        rt_handle: tokio::runtime::Handle,
    ) -> Arc<Self> {
        let models_manager = ModelsManager::new(config.models.clone(), config.mock_models);

        window.set_license_tier_label(config.license_tier.display_name().into());
        window.set_export_copy_files(config.export_mode == ExportLinkMode::Copy);

        let ctrl = Arc::new(Self {
            db,
            config: Mutex::new(config),
            models_manager,
            rt_handle,
            ui_weak: window.as_weak(),
            thumbs: ThumbnailMemoryCache::new(),
            picked_files: Mutex::new(Vec::new()),
            picked_folders: Mutex::new(Vec::new()),
            selected_photos: Mutex::new(HashSet::new()),
            cancel_token: Mutex::new(None),
        });

        ctrl.refresh_dashboard();
        ctrl.spawn_background_model_verification();
        ctrl.wire_callbacks(window);
        ctrl
    }

    // =========================================================================
    // 1. Background Model Manager & SHA-256 Status Bar
    // =========================================================================

    pub fn spawn_background_model_verification(self: &Arc<Self>) {
        let (paths, mock_mode) = {
            let cfg = self.config.lock().unwrap();
            (cfg.models.clone(), cfg.mock_models)
        };

        if let Some(ui) = self.ui_weak.upgrade() {
            ui.set_models_failed(false);
            ui.set_models_downloading(false);
            ui.set_models_status_text("Verifying ./models/ against SHA-256 manifest...".into());
            ui.set_models_speed_eta_text("".into());
        }

        let (tx, mut rx) = mpsc::unbounded_channel::<ModelManagerEvent>();
        let ui_weak = self.ui_weak.clone();

        self.rt_handle.spawn(async move {
            while let Some(ev) = rx.recv().await {
                let ui_w = ui_weak.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(ui) = ui_w.upgrade() else {
                        return;
                    };
                    match ev {
                        ModelManagerEvent::Verifying {
                            filename,
                            index,
                            total,
                        } => {
                            ui.set_models_downloading(false);
                            ui.set_models_failed(false);
                            ui.set_models_status_text(
                                format!("Verifying SHA-256 ({index}/{total}): {filename}").into(),
                            );
                            ui.set_models_speed_eta_text("".into());
                        }
                        ModelManagerEvent::Downloading {
                            filename,
                            index,
                            total,
                            downloaded_bytes,
                            total_bytes,
                            speed_bps,
                            eta_secs,
                        } => {
                            let frac = if total_bytes > 0 {
                                (downloaded_bytes as f32 / total_bytes as f32).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let dl_mb = downloaded_bytes as f64 / (1024.0 * 1024.0);
                            let tot_mb = total_bytes as f64 / (1024.0 * 1024.0);
                            let mbps = speed_bps / (1024.0 * 1024.0);
                            let eta_str = eta_secs
                                .map(|s| format!("ETA {}s", s))
                                .unwrap_or_else(|| "ETA --".into());

                            ui.set_models_downloading(true);
                            ui.set_models_failed(false);
                            ui.set_models_progress(frac);
                            ui.set_models_status_text(
                                format!(
                                    "Downloading ({index}/{total}) {filename}: {dl_mb:.1}/{tot_mb:.1} MB"
                                )
                                .into(),
                            );
                            ui.set_models_speed_eta_text(
                                format!("{mbps:.1} MB/s · {eta_str}").into(),
                            );
                        }
                        ModelManagerEvent::FileReady {
                            filename,
                            index,
                            total,
                        } => {
                            ui.set_models_status_text(
                                format!("Verified ({index}/{total}): {filename}").into(),
                            );
                        }
                        ModelManagerEvent::AllVerified {
                            total_models,
                            mock_mode,
                        } => {
                            ui.set_models_ready(true);
                            ui.set_models_failed(false);
                            ui.set_models_downloading(false);
                            ui.set_models_progress(1.0);
                            ui.set_models_speed_eta_text("".into());
                            if mock_mode {
                                ui.set_models_status_text(
                                    "Mock AI Models Active (--mock-models) · Ready to Cull".into(),
                                );
                            } else {
                                ui.set_models_status_text(
                                    format!(
                                        "All {total_models}/{total_models} ONNX Models Verified (SHA-256 OK) · Ready"
                                    )
                                    .into(),
                                );
                            }
                        }
                        ModelManagerEvent::Failed { filename, error } => {
                            ui.set_models_ready(false);
                            ui.set_models_downloading(false);
                            ui.set_models_failed(true);
                            ui.set_models_speed_eta_text("".into());
                            ui.set_models_status_text(
                                format!("Model error on {filename}: {error}").into(),
                            );
                        }
                    }
                });
            }
        });

        self.rt_handle.spawn(async move {
            if let Err(e) = ensure_models_ready_async(paths, mock_mode, Some(tx)).await {
                error!("Background model verification/download failed: {e}");
            }
        });
    }

    // =========================================================================
    // 2. Dashboard & Native OS File/Folder Dialogs (`rfd`)
    // =========================================================================

    pub fn refresh_dashboard(&self) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let records = match self.db.list_photoshoots() {
            Ok(r) => r,
            Err(e) => {
                error!("Failed to list photoshoots: {e}");
                return;
            }
        };

        let items: Vec<UiPhotoshoot> = records
            .into_iter()
            .map(|rec| {
                let dt_text = DateTime::<Utc>::from_timestamp(rec.created_at as i64, 0)
                    .map(|dt| dt.with_timezone(&Local).format("%Y-%m-%d %H:%M").to_string())
                    .unwrap_or_else(|| "Recent".into());
                let (cover_image, has_cover) =
                    self.thumbs.load_slint_image(rec.cover_thumb_path.as_deref(), 320);

                UiPhotoshoot {
                    id: rec.id as i32,
                    name: rec.name.into(),
                    date_text: dt_text.into(),
                    photo_count: rec.photo_count as i32,
                    rejected_count: rec.rejected_count as i32,
                    status_text: rec.status.as_str().to_ascii_uppercase().into(),
                    status_kind: rec.status.as_str().into(),
                    needs_sync: rec.needs_sync,
                    out_dir: rec.out_dir.into(),
                    cover_image,
                    has_cover,
                }
            })
            .collect();

        ui.set_photoshoots(Rc::new(VecModel::from(items)).into());
    }

    fn update_picked_sources_ui(&self) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let files = self.picked_files.lock().unwrap();
        let folders = self.picked_folders.lock().unwrap();
        let total = files.len() + folders.len();
        ui.set_new_shoot_source_count(total as i32);

        if total == 0 {
            ui.set_new_shoot_sources_summary("No RAW files or folders selected yet.".into());
            return;
        }

        let mut parts = Vec::new();
        if !folders.is_empty() {
            let names: Vec<String> = folders
                .iter()
                .take(3)
                .map(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Folder")
                        .to_string()
                })
                .collect();
            parts.push(format!("{} folder(s): {}", folders.len(), names.join(", ")));

            if ui.get_new_shoot_name().trim().is_empty() {
                if let Some(first_name) = folders[0].file_name().and_then(|s| s.to_str()) {
                    ui.set_new_shoot_name(first_name.into());
                }
            }
        }
        if !files.is_empty() {
            parts.push(format!("{} explicit RAW file(s)", files.len()));
            if ui.get_new_shoot_name().trim().is_empty() {
                if let Some(parent_name) = files[0]
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                {
                    ui.set_new_shoot_name(parent_name.into());
                }
            }
        }
        ui.set_new_shoot_sources_summary(parts.join("  |  ").into());
    }

    // =========================================================================
    // 3. Non-Blocking Pipeline Execution + AtomicBool Cancellation
    // =========================================================================

    pub fn launch_culling_pipeline(self: &Arc<Self>, photoshoot_id: i64) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        if !ui.get_models_ready() {
            ui.set_status_toast("Wait for ONNX models verification before starting.".into());
            return;
        }

        let shoot = match self.db.get_photoshoot(photoshoot_id) {
            Ok(Some(s)) => s,
            _ => return,
        };

        let token = Arc::new(AtomicBool::new(false));
        {
            let mut active = self.cancel_token.lock().unwrap();
            if let Some(prev) = active.take() {
                prev.store(true, Ordering::Relaxed);
            }
            *active = Some(Arc::clone(&token));
        }

        ui.set_pipeline_shoot_name(shoot.name.clone().into());
        ui.set_pipeline_phase_num(1);
        ui.set_pipeline_phase_title("1. Ingesting RAW & Thumbnails".into());
        ui.set_pipeline_progress(0.0);
        ui.set_pipeline_counter_text("0 / 0".into());
        ui.set_pipeline_current_item("Initializing local pipeline...".into());
        ui.set_pipeline_elapsed_text("00:00".into());
        ui.set_pipeline_logs(
            Rc::new(VecModel::from(vec![SharedString::from(format!(
                "[00:00] Starting 5-phase pipeline for '{}'",
                shoot.name
            ))]))
            .into(),
        );
        ui.set_active_screen("progress".into());

        let (tx, mut rx) = mpsc::unbounded_channel::<PipelineProgress>();
        let ui_weak_progress = self.ui_weak.clone();

        self.rt_handle.spawn(async move {
            while let Some(ev) = rx.recv().await {
                let ui_w = ui_weak_progress.clone();
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(ui) = ui_w.upgrade() else {
                        return;
                    };
                    ui.set_pipeline_phase_num(ev.phase as i32);
                    ui.set_pipeline_phase_title(ev.phase.title().into());
                    let frac = if ev.total > 0 {
                        (ev.current as f32 / ev.total as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    ui.set_pipeline_progress(frac);
                    ui.set_pipeline_counter_text(format!("{} / {}", ev.current, ev.total).into());
                    ui.set_pipeline_current_item(ev.current_item.into());
                    let mins = (ev.elapsed_secs as u64) / 60;
                    let secs = (ev.elapsed_secs as u64) % 60;
                    let elapsed_fmt = format!("{mins:02}:{secs:02}");
                    ui.set_pipeline_elapsed_text(elapsed_fmt.clone().into());

                    if let Some(log_line) = ev.log_line {
                        let model = ui.get_pipeline_logs();
                        let mut existing: Vec<SharedString> = model.iter().collect();
                        existing.push(format!("[{elapsed_fmt}] {log_line}").into());
                        if existing.len() > 200 {
                            existing.drain(0..(existing.len() - 200));
                        }
                        ui.set_pipeline_logs(Rc::new(VecModel::from(existing)).into());
                    }
                });
            }
        });

        let ctrl = Arc::clone(self);
        let cfg = self.config.lock().unwrap().clone();
        let db = self.db.clone();
        let mgr = self.models_manager.clone();

        std::thread::spawn(move || {
            let outcome = run_full_pipeline(photoshoot_id, &db, &mgr, &cfg, &token, |prog| {
                let _ = tx.send(prog);
            });
            drop(tx);

            let ctrl_done = Arc::clone(&ctrl);
            let _ = slint::invoke_from_event_loop(move || {
                *ctrl_done.cancel_token.lock().unwrap() = None;
                ctrl_done.refresh_dashboard();
                match outcome {
                    Ok(rep) => {
                        info!(
                            "Finished pipeline for photoshoot {} in {:.2}s",
                            photoshoot_id, rep.elapsed_secs
                        );
                        if let Some(ui) = ctrl_done.ui_weak.upgrade() {
                            ui.set_status_toast(
                                format!(
                                    "Culled {} photos in {:.1}s",
                                    rep.score.scored_photos, rep.elapsed_secs
                                )
                                .into(),
                            );
                        }
                        ctrl_done.open_explorer(photoshoot_id);
                    }
                    Err(CullerError::Cancelled) => {
                        if let Some(ui) = ctrl_done.ui_weak.upgrade() {
                            ui.set_status_toast("Pipeline cancelled cleanly.".into());
                            ui.set_active_screen("dashboard".into());
                        }
                    }
                    Err(err) => {
                        error!("Pipeline failed: {err}");
                        if let Some(ui) = ctrl_done.ui_weak.upgrade() {
                            ui.set_status_toast(format!("Pipeline error: {err}").into());
                            ui.set_active_screen("dashboard".into());
                        }
                    }
                }
            });
        });
    }

    // =========================================================================
    // 4. 3-Level Photoshoot Explorer & Re-Election Refresh
    // =========================================================================

    pub fn open_explorer(&self, photoshoot_id: i64) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let Ok(Some(shoot)) = self.db.get_photoshoot(photoshoot_id) else {
            return;
        };

        self.selected_photos.lock().unwrap().clear();
        ui.set_selected_photo_count(0);
        ui.set_current_shoot_id(shoot.id as i32);
        ui.set_current_shoot_name(shoot.name.into());
        ui.set_current_shoot_needs_sync(shoot.needs_sync);
        ui.set_current_shoot_out_dir(shoot.out_dir.into());

        // Auto-select the first non-empty category if available
        let mut initial_cat = Category::Portrait;
        if let Ok(ov) = self.db.get_photoshoot_categories(photoshoot_id) {
            if let Some(non_empty) = ov
                .categories
                .iter()
                .find(|c| c.total_photo_count > 0)
                .map(|c| c.category)
            {
                initial_cat = non_empty;
            }
        }
        ui.set_selected_category(initial_cat.as_str().into());
        ui.set_explorer_subview("subjects".into());
        ui.set_active_screen("explorer".into());

        self.refresh_explorer_sidebar_and_subjects();
    }

    fn refresh_explorer_sidebar_and_subjects(&self) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let shoot_id = ui.get_current_shoot_id() as i64;
        if shoot_id <= 0 {
            return;
        }

        if let Ok(Some(shoot)) = self.db.get_photoshoot(shoot_id) {
            ui.set_current_shoot_needs_sync(shoot.needs_sync);
        }

        if let Ok(overview) = self.db.get_photoshoot_categories(shoot_id) {
            let cat_items: Vec<UiCategoryItem> = overview
                .categories
                .into_iter()
                .map(|c| UiCategoryItem {
                    key: c.category.as_str().into(),
                    label: c.category.display_label().into(),
                    photo_count: c.active_photo_count as i32,
                    subject_count: c.subject_count as i32,
                })
                .collect();
            ui.set_categories(Rc::new(VecModel::from(cat_items)).into());
            ui.set_rejected_total_count(overview.rejected_count as i32);
        }

        let sel_cat =
            Category::from_slug(ui.get_selected_category().as_str()).unwrap_or(Category::Portrait);
        if let Ok(subjs) = self.db.list_subjects(shoot_id, Some(sel_cat)) {
            let cards: Vec<UiSubjectCard> = subjs
                .into_iter()
                .map(|s| {
                    let (cover_image, has_cover) =
                        self.thumbs.load_slint_image(s.cover_thumb_path.as_deref(), 360);
                    UiSubjectCard {
                        id: s.id as i32,
                        name: s.name.into(),
                        category: s.category.as_str().into(),
                        photo_count: s.photo_count as i32,
                        pose_count: s.pose_count as i32,
                        rejected_count: s.rejected_count as i32,
                        top_score_text: s
                            .top_score
                            .map(|v| format!("{v:.1}"))
                            .unwrap_or_default()
                            .into(),
                        cover_image,
                        has_cover,
                    }
                })
                .collect();
            ui.set_subjects(Rc::new(VecModel::from(cards)).into());
        }
    }

    fn refresh_current_subject_poses(&self) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let subject_id = ui.get_current_subject_id() as i64;
        if subject_id <= 0 {
            return;
        }
        let hide_rej = ui.get_hide_rejected();
        let selected_set = self.selected_photos.lock().unwrap().clone();

        let Ok(Some(detail)) = self.db.get_subject_detail(subject_id) else {
            ui.set_explorer_subview("subjects".into());
            self.refresh_explorer_sidebar_and_subjects();
            return;
        };

        ui.set_current_subject_name(detail.subject.name.into());
        ui.set_current_subject_category(detail.subject.category.as_str().into());

        let rows: Vec<UiPoseRow> = detail
            .poses
            .into_iter()
            .filter_map(|pw| {
                let cards: Vec<UiPhotoCard> = pw
                    .photos
                    .iter()
                    .filter(|p| !hide_rej || !p.is_rejected)
                    .map(|p| self.photo_to_ui_card(p, selected_set.contains(&p.id), 360))
                    .collect();
                if cards.is_empty() && hide_rej {
                    None
                } else {
                    let len = cards.len() as i32;
                    Some(UiPoseRow {
                        id: pw.pose.id as i32,
                        name: pw.pose.name.into(),
                        photo_count: len,
                        photos: Rc::new(VecModel::from(cards)).into(),
                    })
                }
            })
            .collect();

        ui.set_pose_rows(Rc::new(VecModel::from(rows)).into());
        self.refresh_explorer_sidebar_and_subjects();
    }

    fn refresh_rejected_view(&self) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let shoot_id = ui.get_current_shoot_id() as i64;
        if shoot_id <= 0 {
            return;
        }
        let selected_set = self.selected_photos.lock().unwrap().clone();
        if let Ok(photos) = self.db.list_rejected_photos(shoot_id) {
            let cards: Vec<UiPhotoCard> = photos
                .iter()
                .map(|p| self.photo_to_ui_card(p, selected_set.contains(&p.id), 360))
                .collect();
            ui.set_rejected_photos(Rc::new(VecModel::from(cards)).into());
        }
        self.refresh_explorer_sidebar_and_subjects();
    }

    fn refresh_active_explorer_view(&self) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        match ui.get_explorer_subview().as_str() {
            "poses" => self.refresh_current_subject_poses(),
            "rejected" => self.refresh_rejected_view(),
            _ => self.refresh_explorer_sidebar_and_subjects(),
        }
        if ui.get_show_loupe_modal() {
            let primary_id = ui.get_loupe_primary().id as i64;
            if primary_id > 0 {
                if let Ok(Some(rec)) = self.db.get_photo_by_id(primary_id) {
                    ui.set_loupe_primary(self.photo_to_ui_card(&rec, true, 1024));
                }
            }
        }
    }

    fn photo_to_ui_card(&self, p: &PhotoRecord, is_selected: bool, thumb_dim: u32) -> UiPhotoCard {
        let (thumb, has_thumb) =
            self.thumbs.load_slint_image(p.thumb_path.as_deref(), thumb_dim);
        let exif = p.parsed_exif();
        let mut exif_parts = Vec::new();
        if let Some(fl) = exif.focal_length {
            exif_parts.push(format!("{fl:.0}mm"));
        }
        if let Some(ap) = exif.aperture {
            exif_parts.push(format!("f/{ap:.1}"));
        }
        if let Some(ss) = exif.shutter_speed {
            exif_parts.push(format!("{ss}s"));
        }
        if let Some(iso) = exif.iso {
            exif_parts.push(format!("ISO {iso}"));
        }
        let exif_summary = if exif_parts.is_empty() {
            "EXIF --".to_string()
        } else {
            exif_parts.join(" · ")
        };

        let eyes_closed = p.ear_score.map(|e| e < 0.17).unwrap_or(false);
        let is_winner = !p.is_rejected && p.rank_in_pose == Some(1) && p.xmp_rating == Some(5);

        UiPhotoCard {
            id: p.id as i32,
            pose_id: p.pose_id.unwrap_or(0) as i32,
            subject_id: p.subject_id.unwrap_or(0) as i32,
            filename: p.filename().into(),
            filepath: p.filepath.clone().into(),
            exif_summary: exif_summary.into(),
            final_score_text: p
                .final_score
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into())
                .into(),
            sharpness_text: p
                .sharpness_global
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "--".into())
                .into(),
            eyes_text: p
                .sharpness_eyes
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "--".into())
                .into(),
            exposure_text: p
                .exposure_score
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "--".into())
                .into(),
            rating: p.xmp_rating.unwrap_or(3).clamp(1, 5),
            is_winner,
            is_rejected: p.is_rejected,
            eyes_closed,
            is_selected,
            thumb,
            has_thumb,
        }
    }

    // =========================================================================
    // 5. Wire All Slint UI Callbacks
    // =========================================================================

    fn wire_callbacks(self: &Arc<Self>, window: &MainWindow) {
        {
            let c = Arc::clone(self);
            window.on_retry_model_download(move || {
                c.spawn_background_model_verification();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_open_new_shoot_modal(move || {
                c.picked_files.lock().unwrap().clear();
                c.picked_folders.lock().unwrap().clear();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_new_shoot_name("".into());
                    ui.set_new_shoot_recursive(true);
                    ui.set_show_new_shoot_modal(true);
                }
                c.update_picked_sources_ui();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_pick_raw_files(move || {
                let exts: Vec<&str> = RAW_EXTENSIONS.to_vec();
                if let Some(paths) = rfd::FileDialog::new()
                    .set_title("Select Camera RAW Files")
                    .add_filter("Camera RAW", &exts)
                    .pick_files()
                {
                    let mut guard = c.picked_files.lock().unwrap();
                    for p in paths {
                        if !guard.contains(&p) {
                            guard.push(p);
                        }
                    }
                    drop(guard);
                    c.update_picked_sources_ui();
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_pick_raw_folders(move || {
                if let Some(folders) = rfd::FileDialog::new()
                    .set_title("Select Camera RAW Folder(s)")
                    .pick_folders()
                {
                    let mut guard = c.picked_folders.lock().unwrap();
                    for d in folders {
                        if !guard.contains(&d) {
                            guard.push(d);
                        }
                    }
                    drop(guard);
                    c.update_picked_sources_ui();
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_clear_picked_sources(move || {
                c.picked_files.lock().unwrap().clear();
                c.picked_folders.lock().unwrap().clear();
                c.update_picked_sources_ui();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_create_photoshoot(move |name, recursive, start_now| {
                let files: Vec<String> = c
                    .picked_files
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|p| p.to_string_lossy().to_string())
                    .collect();
                let folders: Vec<String> = c
                    .picked_folders
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|p| p.to_string_lossy().to_string())
                    .collect();
                if files.is_empty() && folders.is_empty() {
                    return;
                }
                let sources = PhotoshootSources {
                    files,
                    folders,
                    recursive,
                };
                let base_out = c.config.lock().unwrap().out_dir.clone();
                let slug = culler_db::sanitize_folder_name(name.as_str(), "photoshoot")
                    .replace(' ', "_");
                let shoot_out = base_out.join(slug);

                if let Ok(rec) = c.db.create_photoshoot(name.as_str(), &sources, Some(&shoot_out))
                {
                    if let Some(ui) = c.ui_weak.upgrade() {
                        ui.set_show_new_shoot_modal(false);
                    }
                    c.refresh_dashboard();
                    if start_now {
                        c.launch_culling_pipeline(rec.id);
                    }
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_start_culling_photoshoot(move |id| {
                c.launch_culling_pipeline(id as i64);
            });
        }

        {
            let c = Arc::clone(self);
            window.on_open_photoshoot_explorer(move |id| {
                c.open_explorer(id as i64);
            });
        }

        {
            let c = Arc::clone(self);
            window.on_delete_photoshoot(move |id| {
                let _ = c.db.delete_photoshoot(id as i64);
                c.refresh_dashboard();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_cancel_pipeline(move || {
                if let Some(tok) = c.cancel_token.lock().unwrap().as_ref() {
                    tok.store(true, Ordering::Relaxed);
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_status_toast("Cancelling after active photo...".into());
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_back_to_dashboard(move || {
                c.refresh_dashboard();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_active_screen("dashboard".into());
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_select_category(move |cat_slug| {
                c.selected_photos.lock().unwrap().clear();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                    ui.set_selected_category(cat_slug);
                    ui.set_explorer_subview("subjects".into());
                }
                c.refresh_explorer_sidebar_and_subjects();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_select_rejected_filter(move || {
                c.selected_photos.lock().unwrap().clear();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                    ui.set_explorer_subview("rejected".into());
                }
                c.refresh_rejected_view();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_toggle_hide_rejected(move |hide| {
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_hide_rejected(hide);
                }
                c.refresh_active_explorer_view();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_toggle_export_copy(move |copy_mode| {
                c.config.lock().unwrap().export_mode = if copy_mode {
                    ExportLinkMode::Copy
                } else {
                    ExportLinkMode::HardlinkOrSymlink
                };
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_export_copy_files(copy_mode);
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_export_sync_out(move || {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let shoot_id = ui.get_current_shoot_id() as i64;
                if shoot_id <= 0 {
                    return;
                }
                let out_dir = PathBuf::from(ui.get_current_shoot_out_dir().as_str());
                ui.set_status_toast("Syncing out/ & Adobe .xmp sidecars...".into());

                let db = c.db.clone();
                let cfg = c.config.lock().unwrap().clone();
                let ctrl_done = Arc::clone(&c);
                std::thread::spawn(move || {
                    let cancel = AtomicBool::new(false);
                    let res = run_export_phase(
                        shoot_id,
                        Some(&out_dir),
                        true,
                        &db,
                        &cfg,
                        &cancel,
                        |_, _, _, _, _| {},
                    );
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ctrl_done.ui_weak.upgrade() {
                            match res {
                                Ok(st) => {
                                    ui.set_current_shoot_needs_sync(false);
                                    ui.set_status_toast(
                                        format!(
                                            "Synced {} RAWs + {} .xmp sidecars to {}",
                                            st.exported_files,
                                            st.xmp_written,
                                            out_dir.display()
                                        )
                                        .into(),
                                    );
                                }
                                Err(e) => {
                                    ui.set_status_toast(format!("Export failed: {e}").into());
                                }
                            }
                        }
                    });
                });
            });
        }

        {
            let c = Arc::clone(self);
            window.on_open_subject(move |subject_id| {
                c.selected_photos.lock().unwrap().clear();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                    ui.set_current_subject_id(subject_id);
                    ui.set_explorer_subview("poses".into());
                }
                c.refresh_current_subject_poses();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_back_to_subjects(move || {
                c.selected_photos.lock().unwrap().clear();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                    ui.set_explorer_subview("subjects".into());
                }
                c.refresh_explorer_sidebar_and_subjects();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_create_new_subject(move |name| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let shoot_id = ui.get_current_shoot_id() as i64;
                let cat = Category::from_slug(ui.get_selected_category().as_str())
                    .unwrap_or(Category::Portrait);
                if c.db.create_subject(shoot_id, cat, name.as_str()).is_ok() {
                    c.refresh_explorer_sidebar_and_subjects();
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_rename_subject(move |subject_id, new_name| {
                if c.db.rename_subject(subject_id as i64, new_name.as_str()).is_ok() {
                    c.refresh_active_explorer_view();
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_change_subject_category(move |subject_id, cat_slug| {
                if let Some(cat) = Category::from_slug(cat_slug.as_str()) {
                    if c.db.change_subject_category(subject_id as i64, cat).is_ok() {
                        c.refresh_explorer_sidebar_and_subjects();
                    }
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_request_merge_subject(move |src_id, src_name| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let shoot_id = ui.get_current_shoot_id() as i64;
                if let Ok(all_subjs) = c.db.list_subjects(shoot_id, None) {
                    let opts: Vec<UiTargetOption> = all_subjs
                        .into_iter()
                        .filter(|s| s.id != src_id as i64)
                        .map(|s| UiTargetOption {
                            id: s.id as i32,
                            label: s.name.into(),
                            sublabel: format!("{} · {} photos", s.category.as_str(), s.photo_count)
                                .into(),
                        })
                        .collect();
                    ui.set_merge_source_subject_id(src_id);
                    ui.set_merge_source_subject_name(src_name);
                    ui.set_merge_target_options(Rc::new(VecModel::from(opts)).into());
                    ui.set_show_merge_modal(true);
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_confirm_merge_subject(move |src_id, dst_id| {
                if c.db.merge_subjects(src_id as i64, dst_id as i64).is_ok() {
                    c.refresh_explorer_sidebar_and_subjects();
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_select_photo(move |photo_id, multi_toggle| {
                let pid = photo_id as i64;
                let count = {
                    let mut set = c.selected_photos.lock().unwrap();
                    if multi_toggle {
                        if set.contains(&pid) {
                            set.remove(&pid);
                        } else {
                            set.insert(pid);
                        }
                    } else {
                        set.clear();
                        set.insert(pid);
                    }
                    set.len()
                };
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(count as i32);
                }
                c.refresh_active_explorer_view();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_clear_photo_selection(move || {
                c.selected_photos.lock().unwrap().clear();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                }
                c.refresh_active_explorer_view();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_toggle_reject_single(move |photo_id| {
                let pid = photo_id as i64;
                if let Ok(Some(cur)) = c.db.get_photo_by_id(pid) {
                    let _ = c
                        .db
                        .update_photo_culling(pid, Some(!cur.is_rejected), None, false);
                    c.refresh_active_explorer_view();
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_toggle_reject_selected(move || {
                let ids: Vec<i64> = c.selected_photos.lock().unwrap().iter().copied().collect();
                for pid in ids {
                    if let Ok(Some(cur)) = c.db.get_photo_by_id(pid) {
                        let _ = c
                            .db
                            .update_photo_culling(pid, Some(!cur.is_rejected), None, false);
                    }
                }
                c.refresh_active_explorer_view();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_rate_selected(move |stars| {
                let ids: Vec<i64> = c.selected_photos.lock().unwrap().iter().copied().collect();
                for pid in ids {
                    if stars == 0 {
                        let _ = c.db.update_photo_culling(pid, None, None, true);
                    } else {
                        let _ = c.db.update_photo_culling(pid, None, Some(stars), false);
                    }
                }
                c.refresh_active_explorer_view();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_open_loupe(move |photo_id| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let pid = photo_id as i64;
                let Ok(Some(primary_rec)) = c.db.get_photo_by_id(pid) else {
                    return;
                };

                // Pick comparison candidate: another selected photo if 2+ selected, otherwise Pose Winner
                let other_selected: Option<i64> = c
                    .selected_photos
                    .lock()
                    .unwrap()
                    .iter()
                    .copied()
                    .find(|&id| id != pid);

                let mut secondary_rec: Option<PhotoRecord> =
                    other_selected.and_then(|id| c.db.get_photo_by_id(id).ok().flatten());

                if secondary_rec.is_none() {
                    if let Some(sid) = primary_rec.subject_id {
                        if let Ok(Some(detail)) = c.db.get_subject_detail(sid) {
                            if let Some(pose_row) = detail
                                .poses
                                .into_iter()
                                .find(|pw| Some(pw.pose.id) == primary_rec.pose_id)
                            {
                                secondary_rec = pose_row
                                    .photos
                                    .into_iter()
                                    .find(|cand| !cand.is_rejected && cand.id != pid);
                            }
                        }
                    }
                }

                ui.set_loupe_primary(c.photo_to_ui_card(&primary_rec, true, 1024));
                if let Some(sec) = secondary_rec {
                    ui.set_loupe_secondary(c.photo_to_ui_card(&sec, false, 1024));
                    ui.set_loupe_compare_mode(other_selected.is_some());
                } else {
                    ui.set_loupe_secondary(UiPhotoCard::default());
                    ui.set_loupe_compare_mode(false);
                }
                ui.set_show_loupe_modal(true);
            });
        }

        {
            let c = Arc::clone(self);
            window.on_toggle_loupe_compare(move || {
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_loupe_compare_mode(!ui.get_loupe_compare_mode());
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_open_move_to_pose_modal(move || {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let sid = ui.get_current_subject_id() as i64;
                if sid <= 0 {
                    return;
                }
                if let Ok(Some(detail)) = c.db.get_subject_detail(sid) {
                    let opts: Vec<UiTargetOption> = detail
                        .poses
                        .into_iter()
                        .map(|pw| UiTargetOption {
                            id: pw.pose.id as i32,
                            label: pw.pose.name.into(),
                            sublabel: format!("{} photos", pw.photos.len()).into(),
                        })
                        .collect();
                    ui.set_move_pose_options(Rc::new(VecModel::from(opts)).into());
                    ui.set_show_move_pose_modal(true);
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_confirm_move_to_pose(move |target_pose_id, create_new_pose| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let sid = ui.get_current_subject_id() as i64;
                let ids: Vec<i64> = c.selected_photos.lock().unwrap().drain().collect();
                if ids.is_empty() {
                    return;
                }
                ui.set_selected_photo_count(0);
                let _ = c.db.move_photos(
                    &ids,
                    if create_new_pose { Some(sid) } else { None },
                    if create_new_pose {
                        None
                    } else {
                        Some(target_pose_id as i64)
                    },
                    create_new_pose,
                );
                c.refresh_active_explorer_view();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_open_move_to_subject_modal(move || {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let shoot_id = ui.get_current_shoot_id() as i64;
                if let Ok(all_subjs) = c.db.list_subjects(shoot_id, None) {
                    let opts: Vec<UiTargetOption> = all_subjs
                        .into_iter()
                        .map(|s| UiTargetOption {
                            id: s.id as i32,
                            label: s.name.into(),
                            sublabel: format!("{} · {} photos", s.category.as_str(), s.photo_count)
                                .into(),
                        })
                        .collect();
                    ui.set_move_new_subject_name("".into());
                    ui.set_move_new_subject_category(ui.get_selected_category());
                    ui.set_move_subject_options(Rc::new(VecModel::from(opts)).into());
                    ui.set_show_move_subject_modal(true);
                }
            });
        }

        {
            let c = Arc::clone(self);
            window.on_confirm_move_to_subject(move |target_subject_id| {
                let ids: Vec<i64> = c.selected_photos.lock().unwrap().drain().collect();
                if ids.is_empty() {
                    return;
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                }
                let _ = c
                    .db
                    .move_photos(&ids, Some(target_subject_id as i64), None, false);
                c.refresh_active_explorer_view();
            });
        }

        {
            let c = Arc::clone(self);
            window.on_confirm_move_to_new_subject(move |new_name, cat_slug| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let shoot_id = ui.get_current_shoot_id() as i64;
                let cat = Category::from_slug(cat_slug.as_str()).unwrap_or(Category::Portrait);
                let ids: Vec<i64> = c.selected_photos.lock().unwrap().drain().collect();
                if ids.is_empty() {
                    return;
                }
                ui.set_selected_photo_count(0);
                if let Ok(new_subj) = c.db.create_subject(shoot_id, cat, new_name.as_str()) {
                    let _ = c.db.move_photos(&ids, Some(new_subj.id), None, false);
                    c.refresh_active_explorer_view();
                }
            });
        }
    }
}
