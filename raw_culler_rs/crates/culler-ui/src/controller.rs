//! Slint desktop UI controller bridging native OS pickers (`rfd`), background Tokio model
//! verifier/downloader, non-blocking 5-phase culling worker threads (`tokio::sync::mpsc` +
//! `slint::invoke_from_event_loop`), in-app drag-and-drop, keyboard navigation, undo stack,
//! destructive-action confirmations, and SQLite-persisted manual corrections & rejections.

use crate::image_loader::{ThumbnailMemoryCache, LOUPE_HIGHRES_MAX_DIM};
use crate::loupe_viz::{
    self, GuideMode, HistogramMode, LoupeBaseMode, LoupeVizConfig, PeakingSensitivity,
    WaveformMode, EAR_CLOSED_THRESHOLD,
};
use crate::{
    MainWindow, UiCategoryItem, UiPhotoCard, UiPhotoRow, UiPhotoshoot, UiPoseRow, UiSourceEntry,
    UiSubjectCard, UiSubjectRow, UiTargetOption,
};
use chrono::{DateTime, Local, Utc};
use culler_core::{
    AppConfig, Category, CullerError, ExportLinkMode, EyeLandmarksResult, PhotoRecord,
    PhotoshootSources, PipelinePhase, PipelineProgress, RAW_EXTENSIONS,
};
use culler_db::Database;
use culler_models::{ensure_models_ready_async, ModelManagerEvent, ModelsManager};
use culler_pipeline::{
    color_grade::auto_neutral_grade, graded_thumb_path, run_export_phase, run_full_pipeline,
};
use image::{imageops::FilterType, DynamicImage, GenericImageView, RgbImage, RgbaImage};
use slint::{ComponentHandle, Model, Rgba8Pixel, SharedPixelBuffer, VecModel};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use tokio::sync::mpsc;
use tracing::{error, info};

const MAX_UNDO_HISTORY: usize = 100;

#[derive(Debug, Clone)]
enum UndoEntry {
    PhotoCulling {
        label: String,
        snapshots: Vec<(i64, bool, Option<i32>)>,
    },
    MovePhotos {
        label: String,
        moves: Vec<(i64, Option<i64>, Option<i64>)>,
    },
    RenameSubject {
        subject_id: i64,
        old_name: String,
    },
    RenamePose {
        pose_id: i64,
        old_name: String,
    },
    ChangeSubjectCategory {
        subject_id: i64,
        old_category: Category,
    },
}

#[derive(Debug, Clone)]
enum PendingConfirm {
    DeletePhotoshoot {
        id: i64,
        name: String,
    },
    MergeSubjects {
        src_id: i64,
        dst_id: i64,
        src_name: String,
        dst_name: String,
    },
    DeleteSubject {
        id: i64,
        name: String,
    },
    DeletePose {
        id: i64,
        name: String,
    },
}

#[derive(Debug, Clone)]
enum DragPayload {
    Photo { id: i64 },
    Subject { id: i64, label: String },
}

/// Sticky in-session state for the Loupe Visualization Suite.
struct LoupeSessionState {
    viz_cfg: LoupeVizConfig,
    show_rail: bool,
    photo_id: i64,
    use_graded: bool,
    has_distinct_graded: bool,
    original: Option<Arc<RgbaImage>>,
    graded: Option<Arc<RgbaImage>>,
    face_mesh: Option<EyeLandmarksResult>,
    face_mesh_checked_ids: HashSet<i64>,
    face_mesh_loading: bool,
    eye_sharpness: Option<f32>,
}

impl Default for LoupeSessionState {
    fn default() -> Self {
        Self {
            viz_cfg: LoupeVizConfig::default(),
            show_rail: false,
            photo_id: 0,
            use_graded: true,
            has_distinct_graded: false,
            original: None,
            graded: None,
            face_mesh: None,
            face_mesh_checked_ids: HashSet::new(),
            face_mesh_loading: false,
            eye_sharpness: None,
        }
    }
}

struct LoupeRenderJob {
    gen: u64,
    pid: i64,
    orig: Arc<RgbaImage>,
    graded: Arc<RgbaImage>,
    use_graded: bool,
    fm: Option<EyeLandmarksResult>,
    cfg: LoupeVizConfig,
    show_rail: bool,
    gpu_split: bool,
    scopes_only: bool,
}

/// Single-thread coalescing worker for Loupe compositing & scopes.
/// New jobs overwrite the pending slot (latest-wins) so rapid split drags or
/// slider adjustments never spawn unbounded OS threads or OOM.
struct LoupeRenderWorker {
    slot: Arc<(Mutex<Option<LoupeRenderJob>>, Condvar)>,
}

impl LoupeRenderWorker {
    fn spawn(ui_weak: slint::Weak<MainWindow>, gen_ref: Arc<AtomicU64>) -> Self {
        let slot: Arc<(Mutex<Option<LoupeRenderJob>>, Condvar)> =
            Arc::new((Mutex::new(None), Condvar::new()));
        let slot_bg = Arc::clone(&slot);

        std::thread::Builder::new()
            .name("loupe-render".into())
            .spawn(move || {
                loop {
                    let job = {
                        let (lock, cvar) = &*slot_bg;
                        let mut guard = lock.lock().unwrap();
                        while guard.is_none() {
                            guard = cvar.wait(guard).unwrap();
                        }
                        guard.take().unwrap()
                    };

                    if gen_ref.load(Ordering::Relaxed) != job.gen {
                        continue;
                    }

                    let use_gpu_split = job.gpu_split;
                    let composite_opt: Option<RgbaImage> = if job.scopes_only {
                        None
                    } else if use_gpu_split {
                        None
                    } else {
                        Some(loupe_viz::render_loupe_frame(
                            &job.orig,
                            &job.graded,
                            job.use_graded,
                            job.fm.as_ref(),
                            &job.cfg,
                        ))
                    };

                    if gen_ref.load(Ordering::Relaxed) != job.gen {
                        continue;
                    }

                    let scopes = if job.show_rail {
                        let split_buf;
                        let source_for_scopes: &RgbaImage = match job.cfg.base_mode {
                            LoupeBaseMode::BeforeAfterSplit => {
                                split_buf = loupe_viz::build_split_source(
                                    &job.orig,
                                    &job.graded,
                                    job.cfg.split_ratio,
                                );
                                &split_buf
                            }
                            _ => {
                                if job.use_graded {
                                    &job.graded
                                } else {
                                    &job.orig
                                }
                            }
                        };
                        let (hist_img, hist_stats) = loupe_viz::render_histogram(
                            source_for_scopes,
                            job.cfg.histogram_mode,
                            240,
                            108,
                            job.cfg.zebra_highlight_thresh,
                            job.cfg.zebra_shadow_thresh,
                        );
                        let wave_img = loupe_viz::render_waveform(
                            source_for_scopes,
                            job.cfg.waveform_mode,
                            240,
                            108,
                        );
                        let pip_src: &RgbaImage = if job.use_graded {
                            &job.graded
                        } else {
                            &job.orig
                        };
                        let eye_pip = loupe_viz::render_eye_pip(pip_src, job.fm.as_ref(), 240, 112);
                        Some((hist_img, hist_stats, wave_img, eye_pip))
                    } else {
                        None
                    };

                    if gen_ref.load(Ordering::Relaxed) != job.gen {
                        continue;
                    }

                    let ui_w = ui_weak.clone();
                    let gen_check = Arc::clone(&gen_ref);
                    let job_gen = job.gen;
                    let pid = job.pid;
                    let orig_for_gpu = if use_gpu_split && !job.scopes_only {
                        Some(Arc::clone(&job.orig))
                    } else {
                        None
                    };
                    let graded_for_gpu = if use_gpu_split && !job.scopes_only {
                        Some(Arc::clone(&job.graded))
                    } else {
                        None
                    };
                    let scopes_only = job.scopes_only;

                    let _ = slint::invoke_from_event_loop(move || {
                        if gen_check.load(Ordering::Relaxed) != job_gen {
                            return;
                        }
                        let Some(ui) = ui_w.upgrade() else {
                            return;
                        };
                        if !ui.get_show_loupe_modal() || ui.get_loupe_primary().id as i64 != pid {
                            return;
                        }

                        if !scopes_only {
                            if use_gpu_split {
                                if let (Some(o), Some(g)) = (orig_for_gpu, graded_for_gpu) {
                                    ui.set_loupe_display_image(
                                        AppController::rgba_to_slint_image(&o),
                                    );
                                    ui.set_loupe_split_right_image(
                                        AppController::rgba_to_slint_image(&g),
                                    );
                                    ui.set_loupe_use_gpu_split(true);
                                    ui.set_loupe_has_display_image(true);
                                }
                            } else if let Some(composite) = composite_opt {
                                ui.set_loupe_use_gpu_split(false);
                                ui.set_loupe_display_image(AppController::rgba_to_slint_image(
                                    &composite,
                                ));
                                ui.set_loupe_has_display_image(true);
                            }
                        }

                        if let Some((hist_img, hist_stats, wave_img, eye_pip)) = scopes {
                            ui.set_loupe_histogram_image(AppController::rgba_to_slint_image(
                                &hist_img,
                            ));
                            ui.set_loupe_has_histogram(true);
                            ui.set_loupe_hist_hi_clip_text(
                                format!("{:.1}%", hist_stats.highlight_clip_pct).into(),
                            );
                            ui.set_loupe_hist_lo_clip_text(
                                format!("{:.1}%", hist_stats.shadow_clip_pct).into(),
                            );
                            ui.set_loupe_waveform_image(AppController::rgba_to_slint_image(
                                &wave_img,
                            ));
                            ui.set_loupe_has_waveform(true);
                            if let Some(pip) = eye_pip {
                                ui.set_loupe_eye_pip_image(AppController::rgba_to_slint_image(
                                    &pip,
                                ));
                                ui.set_loupe_has_eye_pip(true);
                            } else {
                                ui.set_loupe_has_eye_pip(false);
                            }
                        }
                    });
                }
            })
            .expect("spawn loupe-render worker thread");

        Self { slot }
    }

    fn submit(&self, job: LoupeRenderJob) {
        let (lock, cvar) = &*self.slot;
        let mut guard = lock.lock().unwrap();
        *guard = Some(job);
        cvar.notify_one();
    }
}

pub struct AppController {
    db: Database,
    config: Mutex<AppConfig>,
    models_manager: ModelsManager,
    rt_handle: tokio::runtime::Handle,
    ui_weak: slint::Weak<MainWindow>,
    thumbs: ThumbnailMemoryCache,
    picked_entries: Mutex<Vec<(PathBuf, String)>>,
    picked_folders: Mutex<Vec<PathBuf>>,
    picked_out_dir: Mutex<Option<PathBuf>>,
    selected_photos: Mutex<HashSet<i64>>,
    last_selected_photo_id: Mutex<Option<i64>>,
    focused_photo_id: Mutex<Option<i64>>,
    focused_subject_id: Mutex<Option<i64>>,
    undo_stack: Mutex<Vec<UndoEntry>>,
    pending_confirm: Mutex<Option<PendingConfirm>>,
    drag_item: Mutex<Option<DragPayload>>,
    toast_gen: Arc<AtomicU64>,
    import_thumb_gen: Arc<AtomicU64>,
    loupe_highres_gen: Arc<AtomicU64>,
    loupe_render_gen: Arc<AtomicU64>,
    loupe_worker: LoupeRenderWorker,
    loupe_state: Mutex<LoupeSessionState>,
    drag_hover_gen: Arc<AtomicU64>,
    drag_hover_cat: Mutex<String>,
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
        if window.get_grid_columns() <= 0 {
            window.set_grid_columns(4);
        }
        window.set_can_undo(false);

        let ui_weak = window.as_weak();
        let loupe_render_gen = Arc::new(AtomicU64::new(0));
        let loupe_worker = LoupeRenderWorker::spawn(ui_weak.clone(), Arc::clone(&loupe_render_gen));

        let ctrl = Arc::new(Self {
            db,
            config: Mutex::new(config),
            models_manager,
            rt_handle,
            ui_weak,
            thumbs: ThumbnailMemoryCache::new(),
            picked_entries: Mutex::new(Vec::new()),
            picked_folders: Mutex::new(Vec::new()),
            picked_out_dir: Mutex::new(None),
            selected_photos: Mutex::new(HashSet::new()),
            last_selected_photo_id: Mutex::new(None),
            focused_photo_id: Mutex::new(None),
            focused_subject_id: Mutex::new(None),
            undo_stack: Mutex::new(Vec::new()),
            pending_confirm: Mutex::new(None),
            drag_item: Mutex::new(None),
            toast_gen: Arc::new(AtomicU64::new(0)),
            import_thumb_gen: Arc::new(AtomicU64::new(0)),
            loupe_highres_gen: Arc::new(AtomicU64::new(0)),
            loupe_render_gen,
            loupe_worker,
            loupe_state: Mutex::new(LoupeSessionState::default()),
            drag_hover_gen: Arc::new(AtomicU64::new(0)),
            drag_hover_cat: Mutex::new(String::new()),
            cancel_token: Mutex::new(None),
        });

        ctrl.refresh_dashboard();
        ctrl.spawn_background_model_verification();
        ctrl.wire_callbacks(window);
        window.invoke_restore_focus();
        ctrl
    }

    // =========================================================================
    // Toast, Error Reporting, Focus & Undo Helpers
    // =========================================================================

    fn show_toast(&self, message: impl Into<String>, is_error: bool) {
        let msg = message.into();
        let gen = self.toast_gen.fetch_add(1, Ordering::Relaxed) + 1;

        if let Some(ui) = self.ui_weak.upgrade() {
            ui.set_status_toast(msg.into());
            ui.set_status_toast_is_error(is_error);
        }

        if !is_error {
            let ui_w = self.ui_weak.clone();
            let toast_gen = Arc::clone(&self.toast_gen);
            self.rt_handle.spawn(async move {
                tokio::time::sleep(std::time::Duration::from_secs(4)).await;
                if toast_gen.load(Ordering::Relaxed) == gen {
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(ui) = ui_w.upgrade() {
                            ui.set_status_toast("".into());
                            ui.set_status_toast_is_error(false);
                        }
                    });
                }
            });
        }
    }

    fn report_db_err(&self, context: &str, err: impl std::fmt::Display) {
        error!("{context}: {err}");
        self.show_toast(format!("{context}: {err}"), true);
    }

    fn restore_focus(&self) {
        if let Some(ui) = self.ui_weak.upgrade() {
            ui.invoke_restore_focus();
        }
    }

    fn push_undo(&self, entry: UndoEntry) {
        let mut stack = self.undo_stack.lock().unwrap();
        stack.push(entry);
        if stack.len() > MAX_UNDO_HISTORY {
            let overflow = stack.len() - MAX_UNDO_HISTORY;
            stack.drain(0..overflow);
        }
        let has_undo = !stack.is_empty();
        drop(stack);
        if let Some(ui) = self.ui_weak.upgrade() {
            ui.set_can_undo(has_undo);
        }
    }

    fn sync_can_undo(&self) {
        let has_undo = !self.undo_stack.lock().unwrap().is_empty();
        if let Some(ui) = self.ui_weak.upgrade() {
            ui.set_can_undo(has_undo);
        }
    }

    fn undo_last_action(&self) {
        let Some(entry) = self.undo_stack.lock().unwrap().pop() else {
            self.sync_can_undo();
            return;
        };
        self.sync_can_undo();

        match entry {
            UndoEntry::PhotoCulling { label, snapshots } => {
                let mut had_err = false;
                for (pid, was_rejected, prev_manual) in snapshots {
                    let res = match prev_manual {
                        Some(r) => self
                            .db
                            .update_photo_culling(pid, Some(was_rejected), Some(r), false),
                        None => self
                            .db
                            .update_photo_culling(pid, Some(was_rejected), None, true),
                    };
                    if let Err(e) = res {
                        self.report_db_err("Could not undo photo change", e);
                        had_err = true;
                        break;
                    }
                }
                if !had_err {
                    self.show_toast(format!("Undid {label}"), false);
                }
                self.refresh_active_explorer_view();
            }
            UndoEntry::MovePhotos { label, moves } => {
                let mut grouped: HashMap<(Option<i64>, Option<i64>), Vec<i64>> = HashMap::new();
                for (pid, prev_sid, prev_pid) in moves {
                    grouped.entry((prev_sid, prev_pid)).or_default().push(pid);
                }
                let mut had_err = false;
                for ((prev_sid, prev_pid), pids) in grouped {
                    if let Err(e) = self.db.move_photos(&pids, prev_sid, prev_pid, false) {
                        self.report_db_err("Could not undo move", e);
                        had_err = true;
                        break;
                    }
                }
                if !had_err {
                    self.show_toast(format!("Undid {label}"), false);
                }
                self.refresh_active_explorer_view();
            }
            UndoEntry::RenameSubject {
                subject_id,
                old_name,
            } => match self.db.rename_subject(subject_id, &old_name) {
                Ok(()) => {
                    self.show_toast(format!("Undid rename (restored \"{old_name}\")"), false);
                    self.refresh_active_explorer_view();
                }
                Err(e) => self.report_db_err("Could not undo rename", e),
            },
            UndoEntry::RenamePose { pose_id, old_name } => {
                match self.db.rename_pose(pose_id, &old_name) {
                    Ok(()) => {
                        self.show_toast(format!("Undid rename (restored \"{old_name}\")"), false);
                        self.refresh_current_subject_poses();
                    }
                    Err(e) => self.report_db_err("Could not undo pose/angle rename", e),
                }
            }
            UndoEntry::ChangeSubjectCategory {
                subject_id,
                old_category,
            } => match self.db.change_subject_category(subject_id, old_category) {
                Ok(()) => {
                    self.show_toast(
                        format!(
                            "Undid category change (restored {})",
                            old_category.display_label()
                        ),
                        false,
                    );
                    self.refresh_explorer_sidebar_and_subjects();
                }
                Err(e) => self.report_db_err("Could not undo category change", e),
            },
        }
        self.restore_focus();
    }

    fn clear_drag(&self) {
        *self.drag_item.lock().unwrap() = None;
        self.drag_hover_gen.fetch_add(1, Ordering::Relaxed);
        self.drag_hover_cat.lock().unwrap().clear();
        if let Some(ui) = self.ui_weak.upgrade() {
            ui.set_is_dragging(false);
            ui.set_drag_kind("".into());
            ui.set_drag_item_id(0);
            ui.set_drag_label("".into());
            ui.set_expanded_drag_category("".into());
            ui.set_expanded_drag_subjects(Rc::new(VecModel::from(Vec::<UiTargetOption>::new())).into());
        }
    }

    fn open_confirm_modal(
        &self,
        pending: PendingConfirm,
        title: &str,
        message: String,
        action_label: &str,
        is_danger: bool,
    ) {
        *self.pending_confirm.lock().unwrap() = Some(pending);
        if let Some(ui) = self.ui_weak.upgrade() {
            ui.set_confirm_title(title.into());
            ui.set_confirm_message(message.into());
            ui.set_confirm_action_label(action_label.into());
            ui.set_confirm_is_danger(is_danger);
            ui.set_show_confirm_modal(true);
        }
    }

    fn snapshot_photo_moves(&self, photo_ids: &[i64]) -> Vec<(i64, Option<i64>, Option<i64>)> {
        let mut moves = Vec::with_capacity(photo_ids.len());
        for &pid in photo_ids {
            match self.db.get_photo_by_id(pid) {
                Ok(Some(rec)) => moves.push((pid, rec.subject_id, rec.pose_id)),
                Ok(None) => {}
                Err(e) => {
                    self.report_db_err("Could not read photo before move", e);
                }
            }
        }
        moves
    }

    fn dragged_photo_ids(&self, dragged_id: i64) -> Vec<i64> {
        let sel = self.selected_photos.lock().unwrap();
        if sel.contains(&dragged_id) && !sel.is_empty() {
            let mut ids: Vec<i64> = sel.iter().copied().collect();
            ids.sort_unstable();
            ids
        } else {
            vec![dragged_id]
        }
    }

    fn effective_photo_ids(&self) -> Vec<i64> {
        if let Some(ui) = self.ui_weak.upgrade() {
            if ui.get_show_loupe_modal() {
                let lid = ui.get_loupe_primary().id as i64;
                if lid > 0 {
                    return vec![lid];
                }
            }
        }
        let sel = self.selected_photos.lock().unwrap();
        if !sel.is_empty() {
            let mut ids: Vec<i64> = sel.iter().copied().collect();
            ids.sort_unstable();
            return ids;
        }
        drop(sel);
        if let Some(fid) = *self.focused_photo_id.lock().unwrap() {
            return vec![fid];
        }
        Vec::new()
    }

    fn visible_photo_ids_in_active_view(&self) -> Vec<i64> {
        let Some(ui) = self.ui_weak.upgrade() else {
            return Vec::new();
        };
        match ui.get_explorer_subview().as_str() {
            "poses" => {
                let mut ids = Vec::new();
                for row in ui.get_pose_rows().iter() {
                    for p in row.photos.iter() {
                        ids.push(p.id as i64);
                    }
                }
                ids
            }
            "rejected" => ui
                .get_rejected_photos()
                .iter()
                .map(|p| p.id as i64)
                .collect(),
            _ => Vec::new(),
        }
    }

    fn chunk_rows<T: Clone>(items: Vec<T>, cols: usize) -> Vec<Vec<T>> {
        let step = cols.max(1);
        items.chunks(step).map(|c| c.to_vec()).collect()
    }

    fn plural_photo(count: usize) -> &'static str {
        if count == 1 {
            "photo"
        } else {
            "photos"
        }
    }

    fn plural_file(count: usize) -> &'static str {
        if count == 1 {
            "file"
        } else {
            "files"
        }
    }

    fn plural_sidecar(count: usize) -> &'static str {
        if count == 1 {
            "sidecar"
        } else {
            "sidecars"
        }
    }

    fn sharpness_band(score: f32) -> &'static str {
        if score >= 75.0 {
            "Very Sharp"
        } else if score >= 50.0 {
            "Sharp"
        } else if score >= 25.0 {
            "Soft"
        } else {
            "Blurry"
        }
    }

    fn exposure_band(score: f32) -> &'static str {
        if score >= 80.0 {
            "Balanced"
        } else if score >= 55.0 {
            "Good"
        } else if score >= 30.0 {
            "Uneven"
        } else {
            "Clipped"
        }
    }

    fn format_exif_summary(p: &PhotoRecord) -> String {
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
        if exif_parts.is_empty() {
            "EXIF --".to_string()
        } else {
            exif_parts.join(" · ")
        }
    }

    fn format_loupe_caption(p: &PhotoRecord) -> String {
        let mut parts = Vec::new();
        if let Some(s) = p.sharpness_global {
            parts.push(Self::sharpness_band(s).to_string());
        }
        let eyes_closed = p.ear_score.map(|e| e < 0.17).unwrap_or(false);
        if eyes_closed {
            parts.push("Blink".to_string());
        } else if p.sharpness_eyes.is_some() {
            parts.push("Eyes Open".to_string());
        }
        if let Some(ex) = p.exposure_score {
            parts.push(format!("{} Exposure", Self::exposure_band(ex)));
        }
        let exif = Self::format_exif_summary(p);
        if exif != "EXIF --" {
            parts.push(exif);
        }
        parts.join("  ·  ")
    }

    // =========================================================================
    // 1. Background Model Manager Status Bar
    // =========================================================================

    pub fn spawn_background_model_verification(self: &Arc<Self>) {
        let (paths, mock_mode) = {
            let cfg = self.config.lock().unwrap();
            (cfg.models.clone(), cfg.mock_models)
        };

        if let Some(ui) = self.ui_weak.upgrade() {
            ui.set_models_failed(false);
            ui.set_models_downloading(false);
            ui.set_models_status_text("Preparing smart sorting…".into());
            ui.set_models_details_text("Verifying local model files (SHA-256).".into());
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
                            ui.set_models_status_text("Preparing smart sorting…".into());
                            ui.set_models_details_text(
                                format!("Checking {index}/{total}: {filename} (SHA-256)").into(),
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
                                .map(|s| format!("{s}s left"))
                                .unwrap_or_else(|| "Calculating…".into());

                            ui.set_models_downloading(true);
                            ui.set_models_failed(false);
                            ui.set_models_progress(frac);
                            ui.set_models_status_text("Preparing smart sorting…".into());
                            ui.set_models_details_text(
                                format!("{index}/{total} · {filename} · {dl_mb:.1}/{tot_mb:.1} MB")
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
                            ui.set_models_status_text("Preparing smart sorting…".into());
                            ui.set_models_details_text(
                                format!("Verified {index}/{total}: {filename}").into(),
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
                                ui.set_models_status_text("Smart sorting ready".into());
                                ui.set_models_details_text(
                                    format!("Mock mode active ({total_models} models)").into(),
                                );
                            } else {
                                ui.set_models_status_text("Smart sorting ready".into());
                                ui.set_models_details_text(
                                    format!("All {total_models} local models verified (SHA-256)")
                                        .into(),
                                );
                            }
                        }
                        ModelManagerEvent::Failed { filename, error } => {
                            ui.set_models_ready(false);
                            ui.set_models_downloading(false);
                            ui.set_models_failed(true);
                            ui.set_models_speed_eta_text("".into());
                            ui.set_models_status_text("Smart sorting paused".into());
                            ui.set_models_details_text(format!("{filename}: {error}").into());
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
                self.report_db_err("Failed to load photoshoots", e);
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

    fn cluster_kind_singular(category: Category) -> &'static str {
        if category == Category::Portrait {
            "Pose"
        } else {
            "Angle"
        }
    }

    fn format_cluster_label(raw_name: &str, category: Category) -> String {
        let trimmed = raw_name.trim();
        let kind = Self::cluster_kind_singular(category);
        let lower = trimmed.to_ascii_lowercase();
        for prefix in [
            "duplicate_group_",
            "duplicate group ",
            "dup_group_",
            "dup_",
            "cluster_",
            "cluster ",
            "group_",
            "group ",
            "pose ",
            "angle ",
            "pose_",
            "angle_",
            "pose",
            "angle",
        ] {
            if let Some(rest) = lower.strip_prefix(prefix) {
                let num_part = rest.trim_matches(|c: char| c == ' ' || c == '_' || c == '-');
                if !num_part.is_empty() && num_part.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(n) = num_part.parse::<u32>() {
                        return format!("{kind} {n}");
                    }
                }
            }
        }
        trimmed.to_string()
    }

    fn format_subject_label(raw_name: &str) -> String {
        let trimmed = raw_name.trim();
        let lower = trimmed.to_ascii_lowercase();
        for prefix in ["subject_cluster_", "subject cluster ", "subject_", "subject "] {
            if let Some(rest) = lower.strip_prefix(prefix) {
                let num_part = rest.trim_matches(|c: char| c == ' ' || c == '_' || c == '-');
                if !num_part.is_empty() && num_part.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(n) = num_part.parse::<u32>() {
                        return format!("Subject {n}");
                    }
                }
            }
        }
        trimmed.to_string()
    }

    fn scan_raw_files(
        root: &std::path::Path,
        current: &std::path::Path,
        recursive: bool,
        out: &mut Vec<(PathBuf, String)>,
        seen: &mut HashSet<PathBuf>,
    ) {
        let Ok(read_dir) = std::fs::read_dir(current) else {
            return;
        };
        for entry in read_dir.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if recursive {
                    Self::scan_raw_files(root, &path, true, out, seen);
                }
            } else if path.is_file() {
                let is_raw = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|ext| RAW_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
                    .unwrap_or(false);
                if is_raw && seen.insert(path.clone()) {
                    let label = path
                        .strip_prefix(root)
                        .ok()
                        .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            path.file_name()
                                .and_then(|s| s.to_str())
                                .map(|s| s.to_string())
                        })
                        .unwrap_or_else(|| "RAW File".to_string());
                    out.push((path, label));
                }
            }
        }
    }

    fn rescan_picked_folders(&self, recursive: bool) {
        let folders = self.picked_folders.lock().unwrap().clone();
        let mut discovered: Vec<(PathBuf, String)> = Vec::new();
        let mut seen: HashSet<PathBuf> = HashSet::new();
        for root in &folders {
            Self::scan_raw_files(root, root, recursive, &mut discovered, &mut seen);
        }
        discovered.sort_by(|a, b| a.1.to_ascii_lowercase().cmp(&b.1.to_ascii_lowercase()));
        *self.picked_entries.lock().unwrap() = discovered;
    }

    fn sync_selection_in_place(&self) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let selected_set = self.selected_photos.lock().unwrap().clone();
        let focused_pid = *self.focused_photo_id.lock().unwrap();
        ui.set_selected_photo_count(selected_set.len() as i32);

        match ui.get_explorer_subview().as_str() {
            "poses" => {
                let pose_rows = ui.get_pose_rows();
                for row_idx in 0..pose_rows.row_count() {
                    let Some(row) = pose_rows.row_data(row_idx) else {
                        continue;
                    };
                    let photos_model = row.photos;
                    for p_idx in 0..photos_model.row_count() {
                        let Some(mut card) = photos_model.row_data(p_idx) else {
                            continue;
                        };
                        let pid = card.id as i64;
                        let new_sel = selected_set.contains(&pid);
                        let new_foc = Some(pid) == focused_pid;
                        if card.is_selected != new_sel || card.is_focused != new_foc {
                            card.is_selected = new_sel;
                            card.is_focused = new_foc;
                            photos_model.set_row_data(p_idx, card);
                        }
                    }
                }
            }
            "rejected" => {
                let rej_rows = ui.get_rejected_rows();
                for row_idx in 0..rej_rows.row_count() {
                    let Some(row) = rej_rows.row_data(row_idx) else {
                        continue;
                    };
                    let items_model = row.items;
                    for p_idx in 0..items_model.row_count() {
                        let Some(mut card) = items_model.row_data(p_idx) else {
                            continue;
                        };
                        let pid = card.id as i64;
                        let new_sel = selected_set.contains(&pid);
                        let new_foc = Some(pid) == focused_pid;
                        if card.is_selected != new_sel || card.is_focused != new_foc {
                            card.is_selected = new_sel;
                            card.is_focused = new_foc;
                            items_model.set_row_data(p_idx, card);
                        }
                    }
                }
                let flat = ui.get_rejected_photos();
                for p_idx in 0..flat.row_count() {
                    let Some(mut card) = flat.row_data(p_idx) else {
                        continue;
                    };
                    let pid = card.id as i64;
                    let new_sel = selected_set.contains(&pid);
                    let new_foc = Some(pid) == focused_pid;
                    if card.is_selected != new_sel || card.is_focused != new_foc {
                        card.is_selected = new_sel;
                        card.is_focused = new_foc;
                        flat.set_row_data(p_idx, card);
                    }
                }
            }
            _ => {}
        }
    }

    fn friendly_phase_title(phase: PipelinePhase) -> &'static str {
        match phase {
            PipelinePhase::Ingest => "Importing photos",
            PipelinePhase::Classify => "Categorizing",
            PipelinePhase::Cluster => "Grouping shots",
            PipelinePhase::Score => "Grading",
            PipelinePhase::Export => "Saving selections",
        }
    }

    fn sync_subject_focus_in_place(&self) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let focused_sid = *self.focused_subject_id.lock().unwrap();
        let subj_rows = ui.get_subject_rows();
        for row_idx in 0..subj_rows.row_count() {
            let Some(row) = subj_rows.row_data(row_idx) else {
                continue;
            };
            let items_model = row.items;
            for s_idx in 0..items_model.row_count() {
                let Some(mut card) = items_model.row_data(s_idx) else {
                    continue;
                };
                let new_foc = Some(card.id as i64) == focused_sid;
                if card.is_focused != new_foc {
                    card.is_focused = new_foc;
                    items_model.set_row_data(s_idx, card);
                }
            }
        }
        let flat = ui.get_subjects();
        for s_idx in 0..flat.row_count() {
            let Some(mut card) = flat.row_data(s_idx) else {
                continue;
            };
            let new_foc = Some(card.id as i64) == focused_sid;
            if card.is_focused != new_foc {
                card.is_focused = new_foc;
                flat.set_row_data(s_idx, card);
            }
        }
    }

    fn import_thumb_cache_path(cache_dir: &std::path::Path, raw_path: &std::path::Path) -> PathBuf {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        raw_path.to_string_lossy().hash(&mut hasher);
        let hash = hasher.finish();
        cache_dir.join(format!("{hash:016x}.jpg"))
    }

    fn spawn_import_thumbnails(self: &Arc<Self>, paths: Vec<PathBuf>) {
        let gen = self.import_thumb_gen.fetch_add(1, Ordering::Relaxed) + 1;
        if paths.is_empty() {
            return;
        }
        let cache_dir = self.config.lock().unwrap().import_thumbs_cache_dir();
        let ctrl = Arc::clone(self);
        std::thread::spawn(move || {
            for (idx, raw_path) in paths.into_iter().enumerate() {
                if ctrl.import_thumb_gen.load(Ordering::Relaxed) != gen {
                    return;
                }
                let dest = Self::import_thumb_cache_path(&cache_dir, &raw_path);
                let thumb_path_opt = if dest.exists() {
                    Some(dest)
                } else {
                    match culler_raw::extract_raw_thumbnail(&raw_path, &dest, 160) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            error!("Import preview failed for {}: {e}", raw_path.display());
                            None
                        }
                    }
                };
                if ctrl.import_thumb_gen.load(Ordering::Relaxed) != gen {
                    return;
                }
                if let Some(tp) = thumb_path_opt {
                    let tp_str = tp.to_string_lossy().to_string();
                    let ctrl_ui = Arc::clone(&ctrl);
                    let _ = slint::invoke_from_event_loop(move || {
                        if ctrl_ui.import_thumb_gen.load(Ordering::Relaxed) != gen {
                            return;
                        }
                        let Some(ui) = ctrl_ui.ui_weak.upgrade() else {
                            return;
                        };
                        let model = ui.get_new_shoot_sources();
                        if let Some(mut entry) = model.row_data(idx) {
                            let (thumb, has_thumb) =
                                ctrl_ui.thumbs.load_slint_image(Some(&tp_str), 96);
                            if has_thumb {
                                entry.thumb = thumb;
                                entry.has_thumb = true;
                                model.set_row_data(idx, entry);
                            }
                        }
                    });
                }
            }
        });
    }

    fn update_picked_sources_ui(self: &Arc<Self>) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let cache_dir = self.config.lock().unwrap().import_thumbs_cache_dir();
        let (entries_vec, paths_vec): (Vec<UiSourceEntry>, Vec<PathBuf>) = {
            let entries_guard = self.picked_entries.lock().unwrap();
            let mut ui_entries = Vec::with_capacity(entries_guard.len());
            let mut raw_paths = Vec::with_capacity(entries_guard.len());
            for (i, (path, label)) in entries_guard.iter().enumerate() {
                let cached = Self::import_thumb_cache_path(&cache_dir, path);
                let (thumb, has_thumb) = if cached.exists() {
                    let s = cached.to_string_lossy().to_string();
                    self.thumbs.load_slint_image(Some(&s), 96)
                } else {
                    (slint::Image::default(), false)
                };
                ui_entries.push(UiSourceEntry {
                    index: i as i32,
                    label: label.clone().into(),
                    thumb,
                    has_thumb,
                });
                raw_paths.push(path.clone());
            }
            (ui_entries, raw_paths)
        };
        let total = entries_vec.len();
        ui.set_new_shoot_source_count(total as i32);
        ui.set_new_shoot_sources(Rc::new(VecModel::from(entries_vec)).into());

        if ui.get_new_shoot_name().trim().is_empty() {
            let folders = self.picked_folders.lock().unwrap();
            if let Some(first_dir) = folders.first() {
                if let Some(first_name) = first_dir.file_name().and_then(|s| s.to_str()) {
                    ui.set_new_shoot_name(first_name.into());
                }
            } else if let Some(first_file) = paths_vec.first() {
                if let Some(parent_name) = first_file
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                {
                    ui.set_new_shoot_name(parent_name.into());
                }
            }
        }

        if total == 0 {
            self.import_thumb_gen.fetch_add(1, Ordering::Relaxed);
        } else {
            self.spawn_import_thumbnails(paths_vec);
        }
    }

    // =========================================================================
    // 3. Non-Blocking Pipeline Execution + AtomicBool Cancellation
    // =========================================================================

    pub fn launch_culling_pipeline(self: &Arc<Self>, photoshoot_id: i64) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        if !ui.get_models_ready() {
            self.show_toast(
                "Preparing smart sorting — please wait a moment before starting.",
                true,
            );
            return;
        }

        let shoot = match self.db.get_photoshoot(photoshoot_id) {
            Ok(Some(s)) => s,
            Ok(None) => {
                self.show_toast("Photoshoot not found.", true);
                return;
            }
            Err(e) => {
                self.report_db_err("Could not load photoshoot", e);
                return;
            }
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
        ui.set_pipeline_phase_title("Importing photos".into());
        ui.set_pipeline_progress(0.0);
        ui.set_pipeline_counter_text("0 / 0".into());
        ui.set_pipeline_current_item("Preparing...".into());
        ui.set_pipeline_elapsed_text("00:00".into());
        ui.set_active_screen("progress".into());
        self.restore_focus();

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
                    ui.set_pipeline_phase_title(Self::friendly_phase_title(ev.phase).into());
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
                    ui.set_pipeline_elapsed_text(format!("{mins:02}:{secs:02}").into());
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
                        ctrl_done.show_toast(
                            format!(
                                "Culled {} {} in {:.1}s",
                                rep.score.scored_photos,
                                Self::plural_photo(rep.score.scored_photos),
                                rep.elapsed_secs
                            ),
                            false,
                        );
                        ctrl_done.open_explorer(photoshoot_id);
                    }
                    Err(CullerError::Cancelled) => {
                        ctrl_done.show_toast("Culling cancelled.", false);
                        if let Some(ui) = ctrl_done.ui_weak.upgrade() {
                            ui.set_active_screen("dashboard".into());
                        }
                        ctrl_done.restore_focus();
                    }
                    Err(err) => {
                        error!("Pipeline failed: {err}");
                        ctrl_done.show_toast(format!("Culling failed: {err}"), true);
                        if let Some(ui) = ctrl_done.ui_weak.upgrade() {
                            ui.set_active_screen("dashboard".into());
                        }
                        ctrl_done.restore_focus();
                    }
                }
            });
        });
    }

    // =========================================================================
    // 4. 3-Level Photoshoot Explorer & Responsive Grid Rendering
    // =========================================================================

    pub fn open_explorer(&self, photoshoot_id: i64) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let shoot = match self.db.get_photoshoot(photoshoot_id) {
            Ok(Some(s)) => s,
            Ok(None) => {
                self.show_toast("Photoshoot not found.", true);
                return;
            }
            Err(e) => {
                self.report_db_err("Could not open photoshoot", e);
                return;
            }
        };

        self.selected_photos.lock().unwrap().clear();
        *self.last_selected_photo_id.lock().unwrap() = None;
        *self.focused_photo_id.lock().unwrap() = None;
        *self.focused_subject_id.lock().unwrap() = None;
        ui.set_selected_photo_count(0);
        ui.set_rename_request_subject_id(0);
        ui.set_current_shoot_id(shoot.id as i32);
        ui.set_current_shoot_name(shoot.name.into());
        ui.set_current_shoot_needs_sync(shoot.needs_sync);
        ui.set_current_shoot_out_dir(shoot.out_dir.into());

        // Auto-select the first non-empty category if available
        let mut initial_cat = Category::Portrait;
        match self.db.get_photoshoot_categories(photoshoot_id) {
            Ok(ov) => {
                if let Some(non_empty) = ov
                    .categories
                    .iter()
                    .find(|c| c.total_photo_count > 0)
                    .map(|c| c.category)
                {
                    initial_cat = non_empty;
                }
            }
            Err(e) => self.report_db_err("Could not load categories", e),
        }
        ui.set_selected_category(initial_cat.as_str().into());
        ui.set_explorer_subview("subjects".into());
        ui.set_active_screen("explorer".into());

        self.refresh_explorer_sidebar_and_subjects();
        self.restore_focus();
    }

    fn refresh_explorer_sidebar_and_subjects(&self) {
        let Some(ui) = self.ui_weak.upgrade() else {
            return;
        };
        let shoot_id = ui.get_current_shoot_id() as i64;
        if shoot_id <= 0 {
            return;
        }

        match self.db.get_photoshoot(shoot_id) {
            Ok(Some(shoot)) => ui.set_current_shoot_needs_sync(shoot.needs_sync),
            Ok(None) => {}
            Err(e) => self.report_db_err("Could not refresh photoshoot status", e),
        }

        match self.db.get_photoshoot_categories(shoot_id) {
            Ok(overview) => {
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
            Err(e) => self.report_db_err("Could not refresh categories", e),
        }

        let sel_cat =
            Category::from_slug(ui.get_selected_category().as_str()).unwrap_or(Category::Portrait);
        match self.db.list_subjects(shoot_id, Some(sel_cat)) {
            Ok(subjs) => {
                let focused_sid = {
                    let mut guard = self.focused_subject_id.lock().unwrap();
                    if let Some(cur) = *guard {
                        if !subjs.iter().any(|s| s.id == cur) {
                            *guard = subjs.first().map(|s| s.id);
                        }
                    } else if !subjs.is_empty() {
                        *guard = Some(subjs[0].id);
                    }
                    *guard
                };

                let cards: Vec<UiSubjectCard> = subjs
                    .into_iter()
                    .map(|s| {
                        let (cover_image, has_cover) =
                            self.thumbs.load_slint_image(s.cover_thumb_path.as_deref(), 360);
                        UiSubjectCard {
                            id: s.id as i32,
                            name: Self::format_subject_label(&s.name).into(),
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
                            is_focused: Some(s.id) == focused_sid,
                        }
                    })
                    .collect();

                ui.set_subjects_count(cards.len() as i32);
                ui.set_subjects(Rc::new(VecModel::from(cards.clone())).into());

                let cols = ui.get_grid_columns().max(1) as usize;
                let rows: Vec<UiSubjectRow> = Self::chunk_rows(cards, cols)
                    .into_iter()
                    .map(|chunk| UiSubjectRow {
                        items: Rc::new(VecModel::from(chunk)).into(),
                    })
                    .collect();
                ui.set_subject_rows(Rc::new(VecModel::from(rows)).into());
            }
            Err(e) => self.report_db_err("Could not load subjects", e),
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

        let detail = match self.db.get_subject_detail(subject_id) {
            Ok(Some(d)) => d,
            Ok(None) => {
                ui.set_explorer_subview("subjects".into());
                self.refresh_explorer_sidebar_and_subjects();
                return;
            }
            Err(e) => {
                self.report_db_err("Could not load subject details", e);
                return;
            }
        };

        ui.set_current_subject_name(Self::format_subject_label(&detail.subject.name).into());
        ui.set_current_subject_category(detail.subject.category.as_str().into());

        let visible_ids: Vec<i64> = detail
            .poses
            .iter()
            .flat_map(|pw| pw.photos.iter())
            .filter(|p| !hide_rej || !p.is_rejected)
            .map(|p| p.id)
            .collect();

        let focused_pid = {
            let mut guard = self.focused_photo_id.lock().unwrap();
            if let Some(cur) = *guard {
                if !visible_ids.contains(&cur) {
                    *guard = visible_ids.first().copied();
                }
            } else if let Some(&first) = visible_ids.first() {
                *guard = Some(first);
            }
            *guard
        };

        let rows: Vec<UiPoseRow> = detail
            .poses
            .into_iter()
            .filter_map(|pw| {
                // Determine winning shot in this pose (highest non-rejected rating, then final_score)
                let winner_id = pw
                    .photos
                    .iter()
                    .filter(|p| !p.is_rejected)
                    .max_by(|a, b| {
                        let ra = a.manual_rating.or(a.xmp_rating).unwrap_or(0);
                        let rb = b.manual_rating.or(b.xmp_rating).unwrap_or(0);
                        ra.cmp(&rb).then_with(|| {
                            a.final_score
                                .unwrap_or(0.0)
                                .partial_cmp(&b.final_score.unwrap_or(0.0))
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                    })
                    .map(|p| p.id);

                let cards: Vec<UiPhotoCard> = pw
                    .photos
                    .iter()
                    .filter(|p| !hide_rej || !p.is_rejected)
                    .map(|p| {
                        let mut card = self.photo_to_ui_card(
                            p,
                            selected_set.contains(&p.id),
                            Some(p.id) == focused_pid,
                            360,
                        );
                        card.is_winner = Some(p.id) == winner_id;
                        card
                    })
                    .collect();
                if cards.is_empty() && hide_rej {
                    None
                } else {
                    Some(UiPoseRow {
                        id: pw.pose.id as i32,
                        name: Self::format_cluster_label(&pw.pose.name, detail.subject.category)
                            .into(),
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
        match self.db.list_rejected_photos(shoot_id) {
            Ok(photos) => {
                let focused_pid = {
                    let mut guard = self.focused_photo_id.lock().unwrap();
                    if let Some(cur) = *guard {
                        if !photos.iter().any(|p| p.id == cur) {
                            *guard = photos.first().map(|p| p.id);
                        }
                    } else if let Some(first) = photos.first() {
                        *guard = Some(first.id);
                    }
                    *guard
                };

                let cards: Vec<UiPhotoCard> = photos
                    .iter()
                    .map(|p| {
                        self.photo_to_ui_card(
                            p,
                            selected_set.contains(&p.id),
                            Some(p.id) == focused_pid,
                            360,
                        )
                    })
                    .collect();

                ui.set_rejected_photos(Rc::new(VecModel::from(cards.clone())).into());

                let cols = ui.get_grid_columns().max(1) as usize;
                let rows: Vec<UiPhotoRow> = Self::chunk_rows(cards, cols)
                    .into_iter()
                    .map(|chunk| UiPhotoRow {
                        items: Rc::new(VecModel::from(chunk)).into(),
                    })
                    .collect();
                ui.set_rejected_rows(Rc::new(VecModel::from(rows)).into());
            }
            Err(e) => self.report_db_err("Could not load rejected photos", e),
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
            let cur_loupe = ui.get_loupe_primary();
            let primary_id = cur_loupe.id as i64;
            if primary_id > 0 {
                match self.db.get_photo_by_id(primary_id) {
                    Ok(Some(rec)) => {
                        let keep_highres = ui.get_loupe_is_highres();
                        let use_auto_grade = ui.get_loupe_auto_grade();
                        let mut card =
                            self.photo_to_ui_card_with_grade(&rec, true, true, 1024, use_auto_grade);
                        if keep_highres && cur_loupe.has_thumb {
                            card.thumb = cur_loupe.thumb;
                            card.has_thumb = true;
                        }
                        ui.set_loupe_primary(card);
                        ui.set_loupe_caption(Self::format_loupe_caption(&rec).into());
                    }
                    Ok(None) => {}
                    Err(e) => self.report_db_err("Could not refresh loupe preview", e),
                }
            }
        }
    }

    fn photo_to_ui_card(
        &self,
        p: &PhotoRecord,
        is_selected: bool,
        is_focused: bool,
        thumb_dim: u32,
    ) -> UiPhotoCard {
        let use_auto_grade = self
            .config
            .lock()
            .map(|c| c.scoring.enable_auto_neutral_grade_for_thumbs)
            .unwrap_or(true);
        self.photo_to_ui_card_with_grade(p, is_selected, is_focused, thumb_dim, use_auto_grade)
    }

    fn photo_to_ui_card_with_grade(
        &self,
        p: &PhotoRecord,
        is_selected: bool,
        is_focused: bool,
        thumb_dim: u32,
        use_auto_grade: bool,
    ) -> UiPhotoCard {
        let graded_candidate = if use_auto_grade {
            p.thumb_path
                .as_deref()
                .map(|tp| graded_thumb_path(std::path::Path::new(tp)))
                .filter(|gp| gp.is_file())
                .map(|gp| gp.to_string_lossy().to_string())
        } else {
            None
        };
        let display_path = graded_candidate.as_deref().or(p.thumb_path.as_deref());
        let (thumb, has_thumb) = self.thumbs.load_slint_image(display_path, thumb_dim);
        let exif_summary = Self::format_exif_summary(p);
        let eyes_closed = p.ear_score.map(|e| e < 0.17).unwrap_or(false);
        let is_manual_rating = p.manual_rating.is_some();
        let rating = p.manual_rating.or(p.xmp_rating).unwrap_or(0).clamp(0, 5);

        UiPhotoCard {
            id: p.id as i32,
            filename: p.filename().into(),
            exif_summary: exif_summary.into(),
            final_score_text: p
                .final_score
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into())
                .into(),
            sharpness_text: p
                .sharpness_global
                .map(|v| Self::sharpness_band(v).to_string())
                .unwrap_or_else(|| "--".into())
                .into(),
            eyes_text: if eyes_closed {
                "Blink".into()
            } else if p.sharpness_eyes.is_some() {
                "Open".into()
            } else {
                "--".into()
            },
            exposure_text: p
                .exposure_score
                .map(|v| Self::exposure_band(v).to_string())
                .unwrap_or_else(|| "--".into())
                .into(),
            highlight_clip_ratio: p.highlight_clip_ratio.unwrap_or(0.0),
            shadow_clip_ratio: p.shadow_clip_ratio.unwrap_or(0.0),
            rating,
            is_manual_rating,
            is_rejected: p.is_rejected,
            is_winner: false,
            eyes_closed,
            is_selected,
            is_focused,
            thumb,
            has_thumb,
        }
    }

    // =========================================================================
    // 4b. Loupe Visualization Suite Helpers
    // =========================================================================

    fn rgba_to_slint_image(img: &RgbaImage) -> slint::Image {
        let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(
            img.as_raw(),
            img.width(),
            img.height(),
        );
        slint::Image::from_rgba8(buf)
    }

    fn load_rgba_image(path: &std::path::Path, max_dim: u32) -> Option<RgbaImage> {
        if !path.is_file() {
            return None;
        }
        let orientation = culler_raw::read_exif_orientation(path);
        let img = culler_raw::apply_exif_orientation(image::open(path).ok()?, orientation);
        let (w, h) = img.dimensions();
        let resized = if max_dim > 0 && w.max(h) > max_dim {
            img.resize(max_dim, max_dim, FilterType::Triangle)
        } else {
            img
        };
        Some(resized.to_rgba8())
    }

    fn sync_loupe_ui_from_state(&self, ui: &MainWindow) {
        let st = self.loupe_state.lock().unwrap();
        let base_str = match st.viz_cfg.base_mode {
            LoupeBaseMode::Normal => "normal",
            LoupeBaseMode::FalseColor => "false_color",
            LoupeBaseMode::SharpnessHeatmap => "heatmap",
            LoupeBaseMode::BeforeAfterSplit => "split",
        };
        let sens_str = match st.viz_cfg.peaking_sensitivity {
            PeakingSensitivity::Low => "low",
            PeakingSensitivity::Medium => "medium",
            PeakingSensitivity::High => "high",
        };
        let guide_str = match st.viz_cfg.guide_mode {
            GuideMode::Off => "off",
            GuideMode::RuleOfThirds => "thirds",
            GuideMode::GoldenRatio => "golden",
            GuideMode::CenterCross => "cross",
            GuideMode::Diagonals => "diag",
        };
        let hist_str = match st.viz_cfg.histogram_mode {
            HistogramMode::Luma => "luma",
            HistogramMode::Rgb => "rgb",
        };
        let wave_str = match st.viz_cfg.waveform_mode {
            WaveformMode::LumaWaveform => "luma",
            WaveformMode::RgbParade => "parade",
        };

        ui.set_loupe_base_mode(base_str.into());
        ui.set_loupe_zebras_enabled(st.viz_cfg.zebras_enabled);
        ui.set_loupe_zebra_hi(st.viz_cfg.zebra_highlight_thresh as i32);
        ui.set_loupe_zebra_lo(st.viz_cfg.zebra_shadow_thresh as i32);
        ui.set_loupe_peaking_enabled(st.viz_cfg.peaking_enabled);
        ui.set_loupe_peaking_sensitivity(sens_str.into());
        ui.set_loupe_face_mesh_enabled(st.viz_cfg.face_mesh_enabled);
        ui.set_loupe_guide_mode(guide_str.into());
        ui.set_loupe_split_ratio(st.viz_cfg.split_ratio);
        ui.set_loupe_show_rail(st.show_rail);
        ui.set_loupe_histogram_mode(hist_str.into());
        ui.set_loupe_waveform_mode(wave_str.into());
        ui.set_loupe_facemesh_loading(st.face_mesh_loading);

        if let Some(ref fm) = st.face_mesh {
            if fm.face_detected {
                ui.set_loupe_face_detected(true);
                let l_ear = fm.left_ear;
                let r_ear = fm.right_ear;
                let left_closed = l_ear.map(|v| v < EAR_CLOSED_THRESHOLD).unwrap_or(false);
                let right_closed = r_ear.map(|v| v < EAR_CLOSED_THRESHOLD).unwrap_or(false);
                let closed = left_closed || right_closed;
                ui.set_loupe_eye_status_text(if closed { "Blink".into() } else { "Open".into() });
                ui.set_loupe_ear_left_text(
                    l_ear
                        .map(|_| if left_closed { "Blink" } else { "Open" })
                        .unwrap_or("--")
                        .into(),
                );
                ui.set_loupe_ear_right_text(
                    r_ear
                        .map(|_| if right_closed { "Blink" } else { "Open" })
                        .unwrap_or("--")
                        .into(),
                );
            } else {
                ui.set_loupe_face_detected(false);
                ui.set_loupe_eye_status_text("No face found".into());
                ui.set_loupe_ear_left_text("--".into());
                ui.set_loupe_ear_right_text("--".into());
            }
        } else {
            ui.set_loupe_face_detected(false);
            ui.set_loupe_eye_status_text("No face found".into());
            ui.set_loupe_ear_left_text("--".into());
            ui.set_loupe_ear_right_text("--".into());
        }
        ui.set_loupe_eye_sharpness_text(
            st.eye_sharpness
                .map(|v| Self::sharpness_band(v).to_string())
                .unwrap_or_else(|| "--".into())
                .into(),
        );
    }

    fn load_loupe_photo_buffers(self: &Arc<Self>, rec: &PhotoRecord, use_graded: bool) {
        let pid = rec.id;
        let orig_path = rec.thumb_path.as_deref().map(PathBuf::from);
        let graded_path = orig_path
            .as_deref()
            .map(graded_thumb_path)
            .filter(|p| p.is_file());
        let parsed_fm: Option<EyeLandmarksResult> = rec
            .face_mesh_json
            .as_deref()
            .and_then(|s| serde_json::from_str(s).ok());
        let eye_sharp = rec.sharpness_eyes;

        let (need_fm, load_gen) = {
            let mut st = self.loupe_state.lock().unwrap();
            st.photo_id = pid;
            st.use_graded = use_graded;
            st.has_distinct_graded = graded_path.is_some();
            st.original = None;
            st.graded = None;
            st.face_mesh = parsed_fm.clone();
            st.face_mesh_loading = false;
            st.eye_sharpness = eye_sharp;
            let need = parsed_fm.is_none() && (st.viz_cfg.face_mesh_enabled || st.show_rail);
            let gen = self.loupe_render_gen.fetch_add(1, Ordering::Relaxed) + 1;
            (need, gen)
        };

        if let Some(ui) = self.ui_weak.upgrade() {
            ui.set_loupe_has_display_image(false);
            ui.set_loupe_has_histogram(false);
            ui.set_loupe_has_waveform(false);
            ui.set_loupe_has_eye_pip(false);
            self.sync_loupe_ui_from_state(&ui);
        }

        let c_done = Arc::clone(self);
        let gen_ref = Arc::clone(&self.loupe_render_gen);
        std::thread::spawn(move || {
            let orig_img = orig_path
                .as_deref()
                .and_then(|p| Self::load_rgba_image(p, 1024))
                .map(Arc::new);
            let graded_img = graded_path
                .as_deref()
                .and_then(|p| Self::load_rgba_image(p, 1024))
                .map(Arc::new)
                .or_else(|| orig_img.clone());

            if gen_ref.load(Ordering::Relaxed) != load_gen {
                return;
            }
            {
                let mut st = c_done.loupe_state.lock().unwrap();
                if st.photo_id != pid {
                    return;
                }
                st.original = orig_img;
                st.graded = graded_img;
            }
            c_done.schedule_loupe_render();
            if need_fm {
                c_done.maybe_spawn_on_demand_facemesh(pid);
            }
        });
    }

    fn can_use_gpu_split(cfg: &LoupeVizConfig) -> bool {
        cfg.base_mode == LoupeBaseMode::BeforeAfterSplit
            && !cfg.zebras_enabled
            && !cfg.peaking_enabled
            && !cfg.face_mesh_enabled
            && cfg.guide_mode == GuideMode::Off
    }

    fn schedule_loupe_render(self: &Arc<Self>) {
        self.schedule_loupe_render_mode(false);
    }

    fn schedule_loupe_render_mode(self: &Arc<Self>, scopes_only: bool) {
        let (pid, orig, graded, use_graded, fm, cfg, show_rail) = {
            let st = self.loupe_state.lock().unwrap();
            let (Some(o), Some(g)) = (st.original.clone(), st.graded.clone()) else {
                return;
            };
            (
                st.photo_id,
                o,
                g,
                st.use_graded,
                st.face_mesh.clone(),
                st.viz_cfg.clone(),
                st.show_rail,
            )
        };

        let gpu_split = Self::can_use_gpu_split(&cfg);
        if scopes_only && (!gpu_split || !show_rail) {
            if !gpu_split {
                // Fall back to full render when pixel overlays are active.
                self.schedule_loupe_render_mode(false);
            }
            return;
        }

        let gen = self.loupe_render_gen.fetch_add(1, Ordering::Relaxed) + 1;
        self.loupe_worker.submit(LoupeRenderJob {
            gen,
            pid,
            orig,
            graded,
            use_graded,
            fm,
            cfg,
            show_rail,
            gpu_split,
            scopes_only,
        });
    }

    fn maybe_spawn_on_demand_facemesh(self: &Arc<Self>, pid: i64) {
        // Never compete with an active pipeline run for single-model RAM lease
        if self.cancel_token.lock().unwrap().is_some() {
            return;
        }
        let img_arc = {
            let mut st = self.loupe_state.lock().unwrap();
            if st.photo_id != pid
                || st.face_mesh.is_some()
                || st.face_mesh_loading
                || st.face_mesh_checked_ids.contains(&pid)
            {
                return;
            }
            let Some(img) = st.original.clone() else {
                return;
            };
            st.face_mesh_checked_ids.insert(pid);
            st.face_mesh_loading = true;
            img
        };

        if let Some(ui) = self.ui_weak.upgrade() {
            ui.set_loupe_facemesh_loading(true);
        }

        let (hint_name, highres_cached) = self
            .db
            .get_photo_by_id(pid)
            .ok()
            .flatten()
            .map(|r| {
                let hr = r
                    .thumb_path
                    .as_deref()
                    .map(|tp| culler_raw::highres_cache_path(std::path::Path::new(tp)))
                    .filter(|p| p.is_file());
                (r.filename(), hr)
            })
            .unwrap_or_default();

        let mgr = self.models_manager.clone();
        let db = self.db.clone();
        let c_done = Arc::clone(self);
        let ui_w = self.ui_weak.clone();

        std::thread::spawn(move || {
            let dyn_img = highres_cached
                .as_deref()
                .and_then(|p| Self::load_rgba_image(p, 1024))
                .map(DynamicImage::ImageRgba8)
                .unwrap_or_else(|| DynamicImage::ImageRgba8((*img_arc).clone()));
            let eye_res = match mgr.acquire_facemesh() {
                Ok(mut facemesh) => {
                    let res = facemesh.analyze_eyes(&dyn_img, &hint_name);
                    drop(facemesh); // Immediate single-model RAM lease release
                    res.ok()
                }
                Err(e) => {
                    error!("On-demand FaceMesh unavailable for photo {pid}: {e}");
                    None
                }
            };

            if let Some(ref fm) = eye_res {
                if fm.face_detected {
                    if let Ok(json) = serde_json::to_string(fm) {
                        let _ = db.update_photo_face_mesh(pid, &json);
                    }
                }
            }

            let _ = slint::invoke_from_event_loop(move || {
                let mut should_render = false;
                {
                    let mut st = c_done.loupe_state.lock().unwrap();
                    if st.photo_id == pid {
                        st.face_mesh_loading = false;
                        if let Some(fm) = eye_res {
                            if fm.face_detected {
                                st.face_mesh = Some(fm);
                            }
                        }
                        should_render = true;
                    }
                }
                if let Some(ui) = ui_w.upgrade() {
                    if ui.get_show_loupe_modal() && ui.get_loupe_primary().id as i64 == pid {
                        c_done.sync_loupe_ui_from_state(&ui);
                    }
                }
                if should_render {
                    c_done.schedule_loupe_render();
                }
            });
        });
    }

    // =========================================================================
    // 5. Wire All Slint UI Callbacks
    // =========================================================================

    fn wire_callbacks(self: &Arc<Self>, window: &MainWindow) {
        // --- Model Status & Toast ---
        {
            let c = Arc::clone(self);
            window.on_retry_model_download(move || {
                c.spawn_background_model_verification();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_dismiss_toast(move || {
                c.toast_gen.fetch_add(1, Ordering::Relaxed);
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_status_toast("".into());
                    ui.set_status_toast_is_error(false);
                }
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_undo_last_action(move || {
                c.undo_last_action();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_viewport_resized(move |cols| {
                let clamped = cols.max(1);
                if let Some(ui) = c.ui_weak.upgrade() {
                    if ui.get_grid_columns() != clamped {
                        ui.set_grid_columns(clamped);
                        if ui.get_active_screen().as_str() == "explorer" {
                            c.refresh_active_explorer_view();
                        }
                    }
                }
            });
        }

        // --- Confirmation Modal ---
        {
            let c = Arc::clone(self);
            window.on_confirm_dialog_cancel(move || {
                *c.pending_confirm.lock().unwrap() = None;
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_show_confirm_modal(false);
                }
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_confirm_dialog_accept(move || {
                let pending = c.pending_confirm.lock().unwrap().take();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_show_confirm_modal(false);
                }
                match pending {
                    Some(PendingConfirm::DeletePhotoshoot { id, name }) => {
                        match c.db.delete_photoshoot(id) {
                            Ok(_) => {
                                c.show_toast(format!("Deleted photoshoot \"{name}\""), false);
                                c.refresh_dashboard();
                            }
                            Err(e) => c.report_db_err("Could not delete photoshoot", e),
                        }
                    }
                    Some(PendingConfirm::MergeSubjects {
                        src_id,
                        dst_id,
                        src_name,
                        dst_name,
                    }) => match c.db.merge_subjects(src_id, dst_id) {
                        Ok(()) => {
                            c.show_toast(
                                format!("Merged \"{src_name}\" into \"{dst_name}\""),
                                false,
                            );
                            c.refresh_explorer_sidebar_and_subjects();
                        }
                        Err(e) => c.report_db_err("Could not merge subjects", e),
                    },
                    Some(PendingConfirm::DeleteSubject { id, name }) => {
                        match c.db.delete_subject(id) {
                            Ok(()) => {
                                c.show_toast(format!("Deleted subject \"{name}\""), false);
                                c.refresh_explorer_sidebar_and_subjects();
                            }
                            Err(e) => c.report_db_err("Could not delete subject", e),
                        }
                    }
                    Some(PendingConfirm::DeletePose { id, name }) => {
                        match c.db.delete_pose(id) {
                            Ok(()) => {
                                c.show_toast(format!("Deleted \"{name}\""), false);
                                c.refresh_current_subject_poses();
                            }
                            Err(e) => c.report_db_err("Could not delete pose/angle", e),
                        }
                    }
                    None => {}
                }
                c.restore_focus();
            });
        }

        // --- Dashboard & New Photoshoot ---
        {
            let c = Arc::clone(self);
            window.on_open_new_shoot_modal(move || {
                c.picked_entries.lock().unwrap().clear();
                c.picked_folders.lock().unwrap().clear();
                *c.picked_out_dir.lock().unwrap() = None;
                let default_out = c.config.lock().unwrap().out_dir.to_string_lossy().to_string();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_new_shoot_name("".into());
                    ui.set_new_shoot_recursive(true);
                    ui.set_new_shoot_out_dir(default_out.into());
                    ui.set_show_new_shoot_modal(true);
                }
                c.update_picked_sources_ui();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_pick_output_folder(move || {
                if let Some(folder) = rfd::FileDialog::new()
                    .set_title("Choose Output Folder")
                    .pick_folder()
                {
                    let display = folder.to_string_lossy().to_string();
                    *c.picked_out_dir.lock().unwrap() = Some(folder);
                    if let Some(ui) = c.ui_weak.upgrade() {
                        ui.set_new_shoot_out_dir(display.into());
                    }
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_set_new_shoot_recursive(move |recursive| {
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_new_shoot_recursive(recursive);
                }
                c.rescan_picked_folders(recursive);
                c.update_picked_sources_ui();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_pick_raw_sources(move || {
                if let Some(folders) = rfd::FileDialog::new()
                    .set_title("Import Folder")
                    .pick_folders()
                {
                    let mut guard = c.picked_folders.lock().unwrap();
                    for d in folders {
                        if !guard.contains(&d) {
                            guard.push(d);
                        }
                    }
                    drop(guard);
                    let recursive = c
                        .ui_weak
                        .upgrade()
                        .map(|ui| ui.get_new_shoot_recursive())
                        .unwrap_or(true);
                    c.rescan_picked_folders(recursive);
                    c.update_picked_sources_ui();
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_remove_picked_source(move |index| {
                if index < 0 {
                    return;
                }
                let idx = index as usize;
                let mut entries = c.picked_entries.lock().unwrap();
                if idx < entries.len() {
                    entries.remove(idx);
                    drop(entries);
                    c.update_picked_sources_ui();
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_clear_picked_sources(move || {
                c.picked_entries.lock().unwrap().clear();
                c.picked_folders.lock().unwrap().clear();
                c.update_picked_sources_ui();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_create_photoshoot(move |name, recursive, start_now| {
                let files: Vec<String> = c
                    .picked_entries
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(p, _)| p.to_string_lossy().to_string())
                    .collect();
                if files.is_empty() {
                    c.show_toast("Import a folder containing RAW photos first.", true);
                    return;
                }
                let folders: Vec<String> = c
                    .picked_folders
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|p| p.to_string_lossy().to_string())
                    .collect();
                let sources = PhotoshootSources {
                    files,
                    folders,
                    recursive,
                };
                let shoot_out = if let Some(custom_dir) = c.picked_out_dir.lock().unwrap().clone() {
                    custom_dir
                } else {
                    let base_out = c.config.lock().unwrap().out_dir.clone();
                    let slug = culler_db::sanitize_folder_name(name.as_str(), "photoshoot")
                        .replace(' ', "_");
                    base_out.join(slug)
                };

                match c.db.create_photoshoot(name.as_str(), &sources, Some(&shoot_out)) {
                    Ok(rec) => {
                        if let Some(ui) = c.ui_weak.upgrade() {
                            ui.set_show_new_shoot_modal(false);
                        }
                        c.refresh_dashboard();
                        if start_now {
                            c.launch_culling_pipeline(rec.id);
                        } else {
                            c.show_toast(format!("Created photoshoot \"{}\"", rec.name), false);
                            c.restore_focus();
                        }
                    }
                    Err(e) => c.report_db_err("Could not create photoshoot", e),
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
            window.on_request_delete_photoshoot(move |id, name| {
                let name_str = name.to_string();
                c.open_confirm_modal(
                    PendingConfirm::DeletePhotoshoot {
                        id: id as i64,
                        name: name_str.clone(),
                    },
                    "Delete Photoshoot?",
                    format!(
                        "Remove \"{name_str}\" from your library? Your original RAW files on disk will NOT be deleted. This action cannot be undone."
                    ),
                    "Delete",
                    true,
                );
            });
        }
        {
            let c = Arc::clone(self);
            window.on_cancel_pipeline(move || {
                if let Some(tok) = c.cancel_token.lock().unwrap().as_ref() {
                    tok.store(true, Ordering::Relaxed);
                }
                c.show_toast("Cancelling after the current photo...", false);
            });
        }
        {
            let c = Arc::clone(self);
            window.on_back_to_dashboard(move || {
                c.clear_drag();
                c.refresh_dashboard();
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_active_screen("dashboard".into());
                }
                c.restore_focus();
            });
        }

        // --- Sidebar, Export & View Toggles ---
        {
            let c = Arc::clone(self);
            window.on_select_category(move |cat_slug| {
                c.selected_photos.lock().unwrap().clear();
                *c.focused_subject_id.lock().unwrap() = None;
                *c.focused_photo_id.lock().unwrap() = None;
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                    ui.set_rename_request_subject_id(0);
                    ui.set_selected_category(cat_slug);
                    ui.set_explorer_subview("subjects".into());
                }
                c.refresh_explorer_sidebar_and_subjects();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_select_rejected_filter(move || {
                c.selected_photos.lock().unwrap().clear();
                *c.focused_photo_id.lock().unwrap() = None;
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                    ui.set_rename_request_subject_id(0);
                    ui.set_explorer_subview("rejected".into());
                }
                c.refresh_rejected_view();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_toggle_hide_rejected(move |hide| {
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_hide_rejected(hide);
                }
                c.refresh_active_explorer_view();
                c.restore_focus();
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
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_export_sync_out(move || {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                if ui.get_is_syncing_export() {
                    return;
                }
                let shoot_id = ui.get_current_shoot_id() as i64;
                if shoot_id <= 0 {
                    return;
                }
                let out_dir = PathBuf::from(ui.get_current_shoot_out_dir().as_str());
                ui.set_is_syncing_export(true);
                c.show_toast("Syncing exported folder and XMP sidecars...", false);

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
                            ui.set_is_syncing_export(false);
                            match res {
                                Ok(st) => {
                                    ui.set_current_shoot_needs_sync(false);
                                    ctrl_done.show_toast(
                                        format!(
                                            "Synced {} RAW {} and {} XMP {}",
                                            st.exported_files,
                                            Self::plural_file(st.exported_files),
                                            st.xmp_written,
                                            Self::plural_sidecar(st.xmp_written)
                                        ),
                                        false,
                                    );
                                }
                                Err(e) => {
                                    error!("Export sync failed: {e}");
                                    ctrl_done.show_toast(format!("Export failed: {e}"), true);
                                }
                            }
                        }
                    });
                });
            });
        }

        // --- Subject & Pose Actions ---
        {
            let c = Arc::clone(self);
            window.on_select_subject(move |subject_id| {
                *c.focused_subject_id.lock().unwrap() = Some(subject_id as i64);
                c.sync_subject_focus_in_place();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_request_delete_subject(move |id, name| {
                let name_str = name.to_string();
                c.open_confirm_modal(
                    PendingConfirm::DeleteSubject {
                        id: id as i64,
                        name: name_str.clone(),
                    },
                    "Delete Subject?",
                    format!(
                        "Remove subject \"{name_str}\"? Its photos will be kept uncategorized and will NOT be deleted. This action cannot be undone."
                    ),
                    "Delete",
                    true,
                );
            });
        }
        {
            let c = Arc::clone(self);
            window.on_rename_pose(move |pose_id, new_name| {
                let trimmed = new_name.trim();
                if trimmed.is_empty() {
                    c.show_toast("Name cannot be empty.", true);
                    c.restore_focus();
                    return;
                }
                let old_name = c.ui_weak.upgrade().and_then(|ui| {
                    let sid = ui.get_current_subject_id() as i64;
                    if sid <= 0 {
                        return None;
                    }
                    c.db
                        .get_subject_detail(sid)
                        .ok()
                        .flatten()
                        .and_then(|d| {
                            d.poses
                                .into_iter()
                                .find(|pw| pw.pose.id == pose_id as i64)
                                .map(|pw| pw.pose.name)
                        })
                });
                match c.db.rename_pose(pose_id as i64, trimmed) {
                    Ok(()) => {
                        if let Some(prev) = old_name {
                            if prev != trimmed {
                                c.push_undo(UndoEntry::RenamePose {
                                    pose_id: pose_id as i64,
                                    old_name: prev,
                                });
                            }
                        }
                        c.show_toast(format!("Renamed to \"{trimmed}\""), false);
                        c.refresh_current_subject_poses();
                    }
                    Err(e) => c.report_db_err("Could not rename pose/angle", e),
                }
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_request_delete_pose(move |id, name| {
                let name_str = name.to_string();
                c.open_confirm_modal(
                    PendingConfirm::DeletePose {
                        id: id as i64,
                        name: name_str.clone(),
                    },
                    "Delete Pose / Angle?",
                    format!(
                        "Remove \"{name_str}\"? Its photos will stay in this subject and will NOT be deleted. This action cannot be undone."
                    ),
                    "Delete",
                    true,
                );
            });
        }
        {
            let c = Arc::clone(self);
            window.on_open_subject(move |subject_id| {
                c.selected_photos.lock().unwrap().clear();
                *c.focused_subject_id.lock().unwrap() = Some(subject_id as i64);
                *c.focused_photo_id.lock().unwrap() = None;
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                    ui.set_rename_request_subject_id(0);
                    ui.set_current_subject_id(subject_id);
                    ui.set_explorer_subview("poses".into());
                }
                c.refresh_current_subject_poses();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_open_focused_subject(move || {
                let target = {
                    let guard = c.focused_subject_id.lock().unwrap();
                    if let Some(sid) = *guard {
                        Some(sid)
                    } else {
                        c.ui_weak
                            .upgrade()
                            .and_then(|ui| ui.get_subjects().iter().next().map(|s| s.id as i64))
                    }
                };
                if let Some(sid) = target {
                    c.selected_photos.lock().unwrap().clear();
                    *c.focused_photo_id.lock().unwrap() = None;
                    if let Some(ui) = c.ui_weak.upgrade() {
                        ui.set_selected_photo_count(0);
                        ui.set_rename_request_subject_id(0);
                        ui.set_current_subject_id(sid as i32);
                        ui.set_explorer_subview("poses".into());
                    }
                    c.refresh_current_subject_poses();
                    c.restore_focus();
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_back_to_subjects(move || {
                c.selected_photos.lock().unwrap().clear();
                *c.focused_photo_id.lock().unwrap() = None;
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(0);
                    ui.set_rename_request_subject_id(0);
                    ui.set_explorer_subview("subjects".into());
                }
                c.refresh_explorer_sidebar_and_subjects();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_request_rename_focused_subject(move || {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                if ui.get_explorer_subview().as_str() != "subjects" {
                    return;
                }
                let sid = c
                    .focused_subject_id
                    .lock()
                    .unwrap()
                    .or_else(|| ui.get_subjects().iter().next().map(|s| s.id as i64));
                if let Some(id) = sid {
                    ui.set_rename_request_subject_id(id as i32);
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_create_new_subject(move |name| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let trimmed = name.trim();
                if trimmed.is_empty() {
                    c.show_toast("Subject name cannot be empty.", true);
                    return;
                }
                let shoot_id = ui.get_current_shoot_id() as i64;
                let cat = Category::from_slug(ui.get_selected_category().as_str())
                    .unwrap_or(Category::Portrait);
                match c.db.create_subject(shoot_id, cat, trimmed) {
                    Ok(s) => {
                        *c.focused_subject_id.lock().unwrap() = Some(s.id);
                        ui.set_show_new_subject_modal(false);
                        c.show_toast(format!("Created subject \"{}\"", s.name), false);
                        c.refresh_explorer_sidebar_and_subjects();
                        c.restore_focus();
                    }
                    Err(e) => c.report_db_err("Could not create subject", e),
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_rename_subject(move |subject_id, new_name| {
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_rename_request_subject_id(0);
                }
                let trimmed = new_name.trim();
                if trimmed.is_empty() {
                    c.show_toast("Subject name cannot be empty.", true);
                    c.restore_focus();
                    return;
                }
                let old_name = c
                    .db
                    .get_subject_detail(subject_id as i64)
                    .ok()
                    .flatten()
                    .map(|d| d.subject.name);

                match c.db.rename_subject(subject_id as i64, trimmed) {
                    Ok(()) => {
                        if let Some(prev) = old_name {
                            if prev != trimmed {
                                c.push_undo(UndoEntry::RenameSubject {
                                    subject_id: subject_id as i64,
                                    old_name: prev,
                                });
                            }
                        }
                        c.show_toast(format!("Renamed to \"{trimmed}\""), false);
                        c.refresh_active_explorer_view();
                    }
                    Err(e) => c.report_db_err("Could not rename subject", e),
                }
                c.restore_focus();
            });
        }
        // --- Keyboard Navigation & Selection ---
        {
            let c = Arc::clone(self);
            window.on_nav_move(move |dir| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                if ui.get_active_screen().as_str() != "explorer" {
                    return;
                }
                let cols = ui.get_grid_columns().max(1) as usize;
                let d = dir.as_str();

                match ui.get_explorer_subview().as_str() {
                    "subjects" => {
                        let ids: Vec<i64> = ui
                            .get_subjects()
                            .iter()
                            .map(|s| s.id as i64)
                            .collect();
                        if ids.is_empty() {
                            return;
                        }
                        let cur_idx = c
                            .focused_subject_id
                            .lock()
                            .unwrap()
                            .and_then(|fid| ids.iter().position(|&id| id == fid))
                            .unwrap_or(0);
                        let next_idx = match d {
                            "left" => cur_idx.saturating_sub(1),
                            "right" => (cur_idx + 1).min(ids.len() - 1),
                            "up" => cur_idx.saturating_sub(cols),
                            "down" => (cur_idx + cols).min(ids.len() - 1),
                            _ => cur_idx,
                        };
                        *c.focused_subject_id.lock().unwrap() = Some(ids[next_idx]);
                        c.sync_subject_focus_in_place();
                    }
                    "poses" => {
                        let rows: Vec<Vec<i64>> = ui
                            .get_pose_rows()
                            .iter()
                            .map(|r| r.photos.iter().map(|p| p.id as i64).collect())
                            .filter(|r: &Vec<i64>| !r.is_empty())
                            .collect();
                        if rows.is_empty() {
                            return;
                        }
                        let cur_fid = *c.focused_photo_id.lock().unwrap();
                        let (mut ri, mut ci) = cur_fid
                            .and_then(|fid| {
                                rows.iter().enumerate().find_map(|(r, row)| {
                                    row.iter().position(|&id| id == fid).map(|c| (r, c))
                                })
                            })
                            .unwrap_or((0, 0));

                        match d {
                            "left" => {
                                if ci > 0 {
                                    ci -= 1;
                                } else if ri > 0 {
                                    ri -= 1;
                                    ci = rows[ri].len() - 1;
                                }
                            }
                            "right" => {
                                if ci + 1 < rows[ri].len() {
                                    ci += 1;
                                } else if ri + 1 < rows.len() {
                                    ri += 1;
                                    ci = 0;
                                }
                            }
                            "up" => {
                                if ri > 0 {
                                    ri -= 1;
                                    ci = ci.min(rows[ri].len() - 1);
                                }
                            }
                            "down" => {
                                if ri + 1 < rows.len() {
                                    ri += 1;
                                    ci = ci.min(rows[ri].len() - 1);
                                }
                            }
                            _ => {}
                        }
                        let next_id = rows[ri][ci];
                        *c.focused_photo_id.lock().unwrap() = Some(next_id);
                        {
                            let mut sel = c.selected_photos.lock().unwrap();
                            sel.clear();
                            sel.insert(next_id);
                        }
                        ui.set_selected_photo_count(1);
                        c.sync_selection_in_place();
                    }
                    "rejected" => {
                        let ids: Vec<i64> = ui
                            .get_rejected_photos()
                            .iter()
                            .map(|p| p.id as i64)
                            .collect();
                        if ids.is_empty() {
                            return;
                        }
                        let cur_idx = c
                            .focused_photo_id
                            .lock()
                            .unwrap()
                            .and_then(|fid| ids.iter().position(|&id| id == fid))
                            .unwrap_or(0);
                        let next_idx = match d {
                            "left" => cur_idx.saturating_sub(1),
                            "right" => (cur_idx + 1).min(ids.len() - 1),
                            "up" => cur_idx.saturating_sub(cols),
                            "down" => (cur_idx + cols).min(ids.len() - 1),
                            _ => cur_idx,
                        };
                        let next_id = ids[next_idx];
                        *c.focused_photo_id.lock().unwrap() = Some(next_id);
                        {
                            let mut sel = c.selected_photos.lock().unwrap();
                            sel.clear();
                            sel.insert(next_id);
                        }
                        ui.set_selected_photo_count(1);
                        c.sync_selection_in_place();
                    }
                    _ => {}
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_select_all_visible(move || {
                let ids = c.visible_photo_ids_in_active_view();
                if ids.is_empty() {
                    return;
                }
                let count = ids.len();
                {
                    let mut sel = c.selected_photos.lock().unwrap();
                    sel.clear();
                    sel.extend(ids);
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_selected_photo_count(count as i32);
                }
                c.show_toast(
                    format!("Selected {count} {}", Self::plural_photo(count)),
                    false,
                );
                c.refresh_active_explorer_view();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_select_photo(move |photo_id, multi_toggle| {
                let pid = photo_id as i64;
                *c.focused_photo_id.lock().unwrap() = Some(pid);
                *c.last_selected_photo_id.lock().unwrap() = Some(pid);
                {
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
                }
                // Mutate selection flags in-place so the card TouchArea is not destroyed
                // between click 1 and click 2 of a double-click.
                c.sync_selection_in_place();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_select_photo_range(move |photo_id| {
                let target_pid = photo_id as i64;
                let anchor_pid = (*c.last_selected_photo_id.lock().unwrap())
                    .or(*c.focused_photo_id.lock().unwrap())
                    .unwrap_or(target_pid);
                let visible_ids = c.visible_photo_ids_in_active_view();
                {
                    let mut set = c.selected_photos.lock().unwrap();
                    if let (Some(a_idx), Some(t_idx)) = (
                        visible_ids.iter().position(|&id| id == anchor_pid),
                        visible_ids.iter().position(|&id| id == target_pid),
                    ) {
                        let (lo, hi) = if a_idx <= t_idx {
                            (a_idx, t_idx)
                        } else {
                            (t_idx, a_idx)
                        };
                        set.clear();
                        set.extend(&visible_ids[lo..=hi]);
                    } else {
                        set.clear();
                        set.insert(target_pid);
                    }
                }
                *c.focused_photo_id.lock().unwrap() = Some(target_pid);
                c.sync_selection_in_place();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_clear_photo_selection(move || {
                c.selected_photos.lock().unwrap().clear();
                c.sync_selection_in_place();
                c.restore_focus();
            });
        }

        // --- Reject & Star Rating (with Undo) ---
        {
            let c = Arc::clone(self);
            window.on_toggle_reject_single(move |photo_id| {
                let pid = photo_id as i64;
                match c.db.get_photo_by_id(pid) {
                    Ok(Some(cur)) => {
                        let new_rej = !cur.is_rejected;
                        match c
                            .db
                            .update_photo_culling(pid, Some(new_rej), None, false)
                        {
                            Ok(_) => {
                                c.push_undo(UndoEntry::PhotoCulling {
                                    label: if new_rej {
                                        "reject".into()
                                    } else {
                                        "unreject".into()
                                    },
                                    snapshots: vec![(pid, cur.is_rejected, cur.manual_rating)],
                                });
                                c.refresh_active_explorer_view();
                            }
                            Err(e) => c.report_db_err("Could not update reject state", e),
                        }
                    }
                    Ok(None) => {}
                    Err(e) => c.report_db_err("Could not read photo", e),
                }
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_toggle_reject_selected(move || {
                let ids = c.effective_photo_ids();
                if ids.is_empty() {
                    return;
                }
                let mut snapshots = Vec::new();
                let mut had_err = false;
                for pid in &ids {
                    match c.db.get_photo_by_id(*pid) {
                        Ok(Some(cur)) => {
                            if let Err(e) = c.db.update_photo_culling(
                                *pid,
                                Some(!cur.is_rejected),
                                None,
                                false,
                            ) {
                                c.report_db_err("Could not update reject state", e);
                                had_err = true;
                                break;
                            }
                            snapshots.push((*pid, cur.is_rejected, cur.manual_rating));
                        }
                        Ok(None) => {}
                        Err(e) => {
                            c.report_db_err("Could not read photo", e);
                            had_err = true;
                            break;
                        }
                    }
                }
                if !snapshots.is_empty() {
                    let count = snapshots.len();
                    c.push_undo(UndoEntry::PhotoCulling {
                        label: format!("reject toggle ({count})"),
                        snapshots,
                    });
                    if !had_err && count > 1 {
                        c.show_toast(
                            format!("Updated {count} {}", Self::plural_photo(count)),
                            false,
                        );
                    }
                }
                c.refresh_active_explorer_view();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_rate_selected(move |stars| {
                let ids = c.effective_photo_ids();
                if ids.is_empty() {
                    return;
                }
                let mut snapshots = Vec::new();
                for pid in &ids {
                    match c.db.get_photo_by_id(*pid) {
                        Ok(Some(cur)) => {
                            let res = if stars == 0 {
                                c.db.update_photo_culling(*pid, None, None, true)
                            } else {
                                c.db.update_photo_culling(*pid, None, Some(stars), false)
                            };
                            match res {
                                Ok(_) => snapshots.push((*pid, cur.is_rejected, cur.manual_rating)),
                                Err(e) => {
                                    c.report_db_err("Could not update rating", e);
                                    break;
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            c.report_db_err("Could not read photo", e);
                            break;
                        }
                    }
                }
                if !snapshots.is_empty() {
                    let desc = if stars == 0 {
                        "auto rating reset".to_string()
                    } else {
                        format!("{stars}-star rating")
                    };
                    c.push_undo(UndoEntry::PhotoCulling {
                        label: desc,
                        snapshots,
                    });
                }
                c.refresh_active_explorer_view();
                c.restore_focus();
            });
        }

        // --- Loupe & Stepping ---
        {
            let c = Arc::clone(self);
            window.on_open_loupe(move |photo_id| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let pid = if photo_id > 0 {
                    photo_id as i64
                } else if let Some(fid) = *c.focused_photo_id.lock().unwrap() {
                    fid
                } else if let Some(&first_sel) = c.selected_photos.lock().unwrap().iter().next() {
                    first_sel
                } else if let Some(&first_vis) = c.visible_photo_ids_in_active_view().first() {
                    first_vis
                } else {
                    return;
                };

                let primary_rec = match c.db.get_photo_by_id(pid) {
                    Ok(Some(r)) => r,
                    Ok(None) => return,
                    Err(e) => {
                        c.report_db_err("Could not open Loupe", e);
                        return;
                    }
                };
                *c.focused_photo_id.lock().unwrap() = Some(pid);
                c.loupe_highres_gen.fetch_add(1, Ordering::Relaxed);
                ui.set_loupe_is_highres(false);
                let use_auto_grade = ui.get_loupe_auto_grade();
                ui.set_loupe_caption(Self::format_loupe_caption(&primary_rec).into());
                // Use warm 360px grid cache immediately; background loader swaps in 1024px/HD.
                ui.set_loupe_primary(
                    c.photo_to_ui_card_with_grade(&primary_rec, true, true, 360, use_auto_grade),
                );
                ui.set_loupe_use_gpu_split(false);
                c.sync_loupe_ui_from_state(&ui);
                ui.set_show_loupe_modal(true);
                c.load_loupe_photo_buffers(&primary_rec, use_auto_grade);
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_toggle_loupe_auto_grade(move || {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                if !ui.get_show_loupe_modal() {
                    return;
                }
                let next_grade = !ui.get_loupe_auto_grade();
                ui.set_loupe_auto_grade(next_grade);
                {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.use_graded = next_grade;
                }
                c.schedule_loupe_render();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_step(move |delta| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                if !ui.get_show_loupe_modal() {
                    return;
                }
                let ids = c.visible_photo_ids_in_active_view();
                if ids.is_empty() {
                    return;
                }
                let cur_id = ui.get_loupe_primary().id as i64;
                let cur_idx = ids.iter().position(|&id| id == cur_id).unwrap_or(0) as isize;
                let next_idx = (cur_idx + delta as isize)
                    .clamp(0, (ids.len() - 1) as isize) as usize;
                let next_id = ids[next_idx];
                if next_id == cur_id {
                    return;
                }
                match c.db.get_photo_by_id(next_id) {
                    Ok(Some(rec)) => {
                        *c.focused_photo_id.lock().unwrap() = Some(next_id);
                        *c.last_selected_photo_id.lock().unwrap() = Some(next_id);
                        {
                            let mut sel = c.selected_photos.lock().unwrap();
                            sel.clear();
                            sel.insert(next_id);
                        }
                        c.loupe_highres_gen.fetch_add(1, Ordering::Relaxed);
                        ui.set_selected_photo_count(1);
                        ui.set_loupe_is_highres(false);
                        let use_auto_grade = ui.get_loupe_auto_grade();
                        ui.set_loupe_caption(Self::format_loupe_caption(&rec).into());
                        ui.set_loupe_primary(
                            c.photo_to_ui_card_with_grade(&rec, true, true, 360, use_auto_grade),
                        );
                        ui.set_loupe_use_gpu_split(false);
                        c.sync_selection_in_place();
                        c.load_loupe_photo_buffers(&rec, use_auto_grade);
                    }
                    Ok(None) => {}
                    Err(e) => c.report_db_err("Could not load next photo", e),
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_request_loupe_highres(move |photo_id| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                if !ui.get_show_loupe_modal() || ui.get_loupe_is_highres() {
                    return;
                }
                let pid = photo_id as i64;
                if pid <= 0 || ui.get_loupe_primary().id as i64 != pid {
                    return;
                }
                let rec = match c.db.get_photo_by_id(pid) {
                    Ok(Some(r)) => r,
                    Ok(None) => return,
                    Err(e) => {
                        error!("Could not load photo {pid} for high-res Loupe preview: {e}");
                        return;
                    }
                };
                let highres_cached = rec
                    .thumb_path
                    .as_deref()
                    .map(|tp| culler_raw::highres_cache_path(std::path::Path::new(tp)))
                    .filter(|p| p.is_file());
                let raw_path = PathBuf::from(&rec.filepath);
                if highres_cached.is_none() && !raw_path.is_file() {
                    return;
                }
                let cache_dir = c.config.lock().unwrap().import_thumbs_cache_dir();
                let cache_path = Self::import_thumb_cache_path(
                    &cache_dir,
                    &raw_path.with_extension(format!(
                        "{}.hi{}",
                        raw_path
                            .extension()
                            .and_then(|e| e.to_str())
                            .unwrap_or("raw"),
                        LOUPE_HIGHRES_MAX_DIM
                    )),
                );
                let gen = c.loupe_highres_gen.fetch_add(1, Ordering::Relaxed) + 1;
                let thumbs = c.thumbs.clone();
                let ui_w = c.ui_weak.clone();
                let gen_ref = Arc::clone(&c.loupe_highres_gen);
                let c_done = Arc::clone(&c);

                std::thread::spawn(move || {
                    let hi_rgba = if let Some(ref hr_path) = highres_cached {
                        Self::load_rgba_image(hr_path, LOUPE_HIGHRES_MAX_DIM)
                    } else {
                        thumbs
                            .load_highres_preview_buffer(
                                &raw_path,
                                &cache_path,
                                LOUPE_HIGHRES_MAX_DIM,
                            )
                            .and_then(|buf| {
                                RgbaImage::from_raw(
                                    buf.width(),
                                    buf.height(),
                                    buf.as_bytes().to_vec(),
                                )
                            })
                    };
                    let Some(hi_img) = hi_rgba else {
                        return;
                    };
                    if gen_ref.load(Ordering::Relaxed) != gen {
                        return;
                    }
                    // Keep `graded` at the exact same resolution as `original` so Split View
                    // never triggers a per-frame CPU resize from 1024 -> 2400.
                    let hi_graded: Option<RgbaImage> = {
                        let need_graded = c_done
                            .loupe_state
                            .lock()
                            .unwrap()
                            .has_distinct_graded;
                        if need_graded {
                            let rgb = DynamicImage::ImageRgba8(hi_img.clone()).to_rgb8();
                            let graded_rgb: RgbImage = auto_neutral_grade(&rgb);
                            Some(DynamicImage::ImageRgb8(graded_rgb).to_rgba8())
                        } else {
                            None
                        }
                    };
                    if gen_ref.load(Ordering::Relaxed) != gen {
                        return;
                    }
                    let _ = slint::invoke_from_event_loop(move || {
                        if gen_ref.load(Ordering::Relaxed) != gen {
                            return;
                        }
                        let Some(ui) = ui_w.upgrade() else {
                            return;
                        };
                        if !ui.get_show_loupe_modal()
                            || ui.get_loupe_primary().id as i64 != pid
                        {
                            return;
                        }
                        let hi_arc = Arc::new(hi_img);
                        let graded_arc = hi_graded.map(Arc::new);
                        {
                            let mut st = c_done.loupe_state.lock().unwrap();
                            if st.photo_id == pid {
                                st.original = Some(Arc::clone(&hi_arc));
                                st.graded = match graded_arc {
                                    Some(g) => Some(g),
                                    None => Some(hi_arc),
                                };
                            }
                        }
                        ui.set_loupe_is_highres(true);
                        c_done.schedule_loupe_render();
                    });
                });
            });
        }
        // --- Loupe Visualization Suite Controls ---
        {
            let c = Arc::clone(self);
            window.on_loupe_set_base_mode(move |mode| {
                let target = match mode.as_str() {
                    "false_color" => LoupeBaseMode::FalseColor,
                    "heatmap" => LoupeBaseMode::SharpnessHeatmap,
                    "split" => LoupeBaseMode::BeforeAfterSplit,
                    _ => LoupeBaseMode::Normal,
                };
                {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.viz_cfg.base_mode = if st.viz_cfg.base_mode == target {
                        LoupeBaseMode::Normal
                    } else {
                        target
                    };
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                c.schedule_loupe_render();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_toggle_zebras(move || {
                {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.viz_cfg.zebras_enabled = !st.viz_cfg.zebras_enabled;
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                c.schedule_loupe_render();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_adjust_zebra_hi(move |delta| {
                {
                    let mut st = c.loupe_state.lock().unwrap();
                    let next = (st.viz_cfg.zebra_highlight_thresh as i32 + delta).clamp(180, 255);
                    st.viz_cfg.zebra_highlight_thresh = next as u8;
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                c.schedule_loupe_render();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_adjust_zebra_lo(move |delta| {
                {
                    let mut st = c.loupe_state.lock().unwrap();
                    let next = (st.viz_cfg.zebra_shadow_thresh as i32 + delta).clamp(0, 60);
                    st.viz_cfg.zebra_shadow_thresh = next as u8;
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                c.schedule_loupe_render();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_toggle_peaking(move || {
                {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.viz_cfg.peaking_enabled = !st.viz_cfg.peaking_enabled;
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                c.schedule_loupe_render();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_set_peaking_sensitivity(move |sens| {
                {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.viz_cfg.peaking_sensitivity = match sens.as_str() {
                        "low" => PeakingSensitivity::Low,
                        "high" => PeakingSensitivity::High,
                        _ => PeakingSensitivity::Medium,
                    };
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                c.schedule_loupe_render();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_toggle_face_mesh(move || {
                let (pid, need_fm) = {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.viz_cfg.face_mesh_enabled = !st.viz_cfg.face_mesh_enabled;
                    (st.photo_id, st.viz_cfg.face_mesh_enabled)
                };
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                if need_fm && pid > 0 {
                    c.maybe_spawn_on_demand_facemesh(pid);
                }
                c.schedule_loupe_render();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_cycle_guide(move || {
                {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.viz_cfg.guide_mode = st.viz_cfg.guide_mode.next();
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                c.schedule_loupe_render();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_set_split_ratio(move |ratio| {
                let (gpu_split, show_rail) = {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.viz_cfg.split_ratio = ratio.clamp(0.05, 0.95);
                    (Self::can_use_gpu_split(&st.viz_cfg), st.show_rail)
                };
                if gpu_split {
                    // Image split is composited natively on the GPU by Slint at 120 FPS.
                    // Only coalesce scope updates when the inspector rail is visible.
                    if show_rail {
                        c.schedule_loupe_render_mode(true);
                    }
                } else {
                    c.schedule_loupe_render_mode(false);
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_toggle_rail(move || {
                let (pid, show) = {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.show_rail = !st.show_rail;
                    (st.photo_id, st.show_rail)
                };
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                if show && pid > 0 {
                    c.maybe_spawn_on_demand_facemesh(pid);
                }
                c.schedule_loupe_render();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_toggle_histogram_mode(move || {
                {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.viz_cfg.histogram_mode = match st.viz_cfg.histogram_mode {
                        HistogramMode::Luma => HistogramMode::Rgb,
                        HistogramMode::Rgb => HistogramMode::Luma,
                    };
                }
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                c.schedule_loupe_render();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_loupe_toggle_waveform_mode(move || {
                let pid = {
                    let mut st = c.loupe_state.lock().unwrap();
                    st.viz_cfg.waveform_mode = match st.viz_cfg.waveform_mode {
                        WaveformMode::LumaWaveform => WaveformMode::RgbParade,
                        WaveformMode::RgbParade => WaveformMode::LumaWaveform,
                    };
                    // Ensure rail is visible when toggling waveform mode via shortcut
                    st.show_rail = true;
                    st.photo_id
                };
                if let Some(ui) = c.ui_weak.upgrade() {
                    c.sync_loupe_ui_from_state(&ui);
                }
                if pid > 0 {
                    c.maybe_spawn_on_demand_facemesh(pid);
                }
                c.schedule_loupe_render();
                c.restore_focus();
            });
        }
        // --- In-App Drag-and-Drop ---
        {
            let c = Arc::clone(self);
            window.on_drag_start_photo(move |id, label| {
                let lbl = label.to_string();
                let count = c.dragged_photo_ids(id as i64).len();
                let display_lbl = if count > 1 {
                    format!("{count} photos")
                } else {
                    lbl.clone()
                };
                *c.drag_item.lock().unwrap() = Some(DragPayload::Photo { id: id as i64 });
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_drag_kind("photo".into());
                    ui.set_drag_item_id(id);
                    ui.set_drag_label(display_lbl.into());
                    ui.set_is_dragging(true);
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_drag_start_subject(move |id, label| {
                let lbl = label.to_string();
                *c.drag_item.lock().unwrap() = Some(DragPayload::Subject {
                    id: id as i64,
                    label: lbl.clone(),
                });
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_drag_kind("subject".into());
                    ui.set_drag_item_id(id);
                    ui.set_drag_label(lbl.into());
                    ui.set_is_dragging(true);
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_drag_move(move |x, y| {
                if let Some(ui) = c.ui_weak.upgrade() {
                    ui.set_drag_x(x);
                    ui.set_drag_y(y);
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_drag_cancel(move || {
                c.clear_drag();
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_drop_on_pose(move |target_pose_id| {
                let payload = c.drag_item.lock().unwrap().take();
                c.clear_drag();
                let Some(DragPayload::Photo { id, .. }) = payload else {
                    return;
                };
                let ids = c.dragged_photo_ids(id);
                let moves = c.snapshot_photo_moves(&ids);
                let cat = c
                    .ui_weak
                    .upgrade()
                    .and_then(|ui| Category::from_slug(ui.get_current_subject_category().as_str()))
                    .unwrap_or(Category::Portrait);
                let kind_lc = Self::cluster_kind_singular(cat).to_ascii_lowercase();
                match c
                    .db
                    .move_photos(&ids, None, Some(target_pose_id as i64), false)
                {
                    Ok(_) => {
                        let count = ids.len();
                        c.selected_photos.lock().unwrap().clear();
                        if let Some(ui) = c.ui_weak.upgrade() {
                            ui.set_selected_photo_count(0);
                        }
                        if !moves.is_empty() {
                            c.push_undo(UndoEntry::MovePhotos {
                                label: format!("move ({count})"),
                                moves,
                            });
                        }
                        c.show_toast(
                            format!(
                                "Moved {count} {} to {kind_lc}",
                                Self::plural_photo(count)
                            ),
                            false,
                        );
                        c.refresh_active_explorer_view();
                    }
                    Err(e) => c.report_db_err(&format!("Could not move photos to {kind_lc}"), e),
                }
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_drop_on_new_pose(move || {
                let payload = c.drag_item.lock().unwrap().take();
                c.clear_drag();
                let Some(DragPayload::Photo { id, .. }) = payload else {
                    return;
                };
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let sid = ui.get_current_subject_id() as i64;
                if sid <= 0 {
                    return;
                }
                let cat = Category::from_slug(ui.get_current_subject_category().as_str())
                    .unwrap_or(Category::Portrait);
                let kind_lc = Self::cluster_kind_singular(cat).to_ascii_lowercase();
                let ids = c.dragged_photo_ids(id);
                let moves = c.snapshot_photo_moves(&ids);
                match c.db.move_photos(&ids, Some(sid), None, true) {
                    Ok(_) => {
                        let count = ids.len();
                        c.selected_photos.lock().unwrap().clear();
                        ui.set_selected_photo_count(0);
                        if !moves.is_empty() {
                            c.push_undo(UndoEntry::MovePhotos {
                                label: format!("split into new {kind_lc} ({count})"),
                                moves,
                            });
                        }
                        c.show_toast(
                            format!(
                                "Split {count} {} into a new {kind_lc}",
                                Self::plural_photo(count)
                            ),
                            false,
                        );
                        c.refresh_active_explorer_view();
                    }
                    Err(e) => c.report_db_err(&format!("Could not create new {kind_lc}"), e),
                }
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_drag_hover_category(move |cat_slug| {
                let slug = cat_slug.to_string();
                let gen = c.drag_hover_gen.fetch_add(1, Ordering::Relaxed) + 1;
                if slug.is_empty() {
                    c.drag_hover_cat.lock().unwrap().clear();
                    if let Some(ui) = c.ui_weak.upgrade() {
                        ui.set_expanded_drag_category("".into());
                        ui.set_expanded_drag_subjects(
                            Rc::new(VecModel::from(Vec::<UiTargetOption>::new())).into(),
                        );
                    }
                    return;
                }
                let is_photo_drag = matches!(
                    c.drag_item.lock().unwrap().as_ref(),
                    Some(DragPayload::Photo { .. })
                );
                if !is_photo_drag {
                    return;
                }
                *c.drag_hover_cat.lock().unwrap() = slug.clone();

                let ctrl = Arc::clone(&c);
                c.rt_handle.spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(360)).await;
                    if ctrl.drag_hover_gen.load(Ordering::Relaxed) != gen {
                        return;
                    }
                    let still_dragging_photo = matches!(
                        ctrl.drag_item.lock().unwrap().as_ref(),
                        Some(DragPayload::Photo { .. })
                    );
                    if !still_dragging_photo {
                        return;
                    }
                    let cur_cat = ctrl.drag_hover_cat.lock().unwrap().clone();
                    if cur_cat != slug {
                        return;
                    }
                    let Some(cat) = Category::from_slug(&slug) else {
                        return;
                    };
                    let ui_w = ctrl.ui_weak.clone();
                    let ctrl_ui = Arc::clone(&ctrl);
                    let _ = slint::invoke_from_event_loop(move || {
                        if ctrl_ui.drag_hover_gen.load(Ordering::Relaxed) != gen {
                            return;
                        }
                        let Some(ui) = ui_w.upgrade() else {
                            return;
                        };
                        let shoot_id = ui.get_current_shoot_id() as i64;
                        match ctrl_ui.db.list_subjects(shoot_id, Some(cat)) {
                            Ok(list) => {
                                let opts: Vec<UiTargetOption> = list
                                    .into_iter()
                                    .map(|s| UiTargetOption {
                                        id: s.id as i32,
                                        label: s.name.into(),
                                        sublabel: format!(
                                            "{} {}",
                                            s.photo_count,
                                            Self::plural_photo(s.photo_count)
                                        )
                                        .into(),
                                    })
                                    .collect();
                                ui.set_expanded_drag_category(slug.into());
                                ui.set_expanded_drag_subjects(
                                    Rc::new(VecModel::from(opts)).into(),
                                );
                            }
                            Err(e) => {
                                ctrl_ui.report_db_err("Could not expand category subjects", e);
                            }
                        }
                    });
                });
            });
        }
        {
            let c = Arc::clone(self);
            window.on_drop_on_category(move |cat_slug| {
                let payload = c.drag_item.lock().unwrap().take();
                c.clear_drag();
                let Some(cat) = Category::from_slug(cat_slug.as_str()) else {
                    c.show_toast(format!("Unknown category: {cat_slug}"), true);
                    return;
                };
                match payload {
                    Some(DragPayload::Subject { id, label }) => {
                        let old_cat = c
                            .db
                            .get_subject_detail(id)
                            .ok()
                            .flatten()
                            .map(|d| d.subject.category);
                        match c.db.change_subject_category(id, cat) {
                            Ok(()) => {
                                if let Some(prev) = old_cat {
                                    if prev != cat {
                                        c.push_undo(UndoEntry::ChangeSubjectCategory {
                                            subject_id: id,
                                            old_category: prev,
                                        });
                                    }
                                }
                                c.show_toast(
                                    format!("Moved \"{label}\" to {}", cat.display_label()),
                                    false,
                                );
                                c.refresh_explorer_sidebar_and_subjects();
                            }
                            Err(e) => c.report_db_err("Could not move subject to category", e),
                        }
                    }
                    Some(DragPayload::Photo { id, .. }) => {
                        let Some(ui) = c.ui_weak.upgrade() else {
                            return;
                        };
                        let shoot_id = ui.get_current_shoot_id() as i64;
                        let target_subj = match c.db.list_subjects(shoot_id, Some(cat)) {
                            Ok(list) => {
                                if let Some(existing) = list.into_iter().find(|s| {
                                    let lower = s.name.trim().to_ascii_lowercase();
                                    lower == "uncategorized"
                                }) {
                                    existing
                                } else {
                                    match c.db.create_subject(shoot_id, cat, "Uncategorized") {
                                        Ok(s) => s,
                                        Err(e) => {
                                            c.report_db_err(
                                                "Could not create \"Uncategorized\" subject",
                                                e,
                                            );
                                            return;
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                c.report_db_err("Could not list category subjects", e);
                                return;
                            }
                        };
                        let ids = c.dragged_photo_ids(id);
                        let moves = c.snapshot_photo_moves(&ids);
                        match c.db.move_photos(&ids, Some(target_subj.id), None, false) {
                            Ok(_) => {
                                let count = ids.len();
                                c.selected_photos.lock().unwrap().clear();
                                ui.set_selected_photo_count(0);
                                if !moves.is_empty() {
                                    c.push_undo(UndoEntry::MovePhotos {
                                        label: format!("move to {} ({count})", cat.display_label()),
                                        moves,
                                    });
                                }
                                c.show_toast(
                                    format!(
                                        "Moved {count} {} to {} ({})",
                                        Self::plural_photo(count),
                                        target_subj.name,
                                        cat.display_label()
                                    ),
                                    false,
                                );
                                c.refresh_active_explorer_view();
                            }
                            Err(e) => c.report_db_err("Could not move photos to category", e),
                        }
                    }
                    None => {}
                }
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_drop_on_subject(move |target_subject_id| {
                let payload = c.drag_item.lock().unwrap().take();
                c.clear_drag();
                let dst_id = target_subject_id as i64;
                match payload {
                    Some(DragPayload::Photo { id, .. }) => {
                        let ids = c.dragged_photo_ids(id);
                        let moves = c.snapshot_photo_moves(&ids);
                        match c.db.move_photos(&ids, Some(dst_id), None, false) {
                            Ok(_) => {
                                let count = ids.len();
                                c.selected_photos.lock().unwrap().clear();
                                if let Some(ui) = c.ui_weak.upgrade() {
                                    ui.set_selected_photo_count(0);
                                }
                                if !moves.is_empty() {
                                    c.push_undo(UndoEntry::MovePhotos {
                                        label: format!("move to subject ({count})"),
                                        moves,
                                    });
                                }
                                c.show_toast(
                                    format!(
                                        "Moved {count} {} to subject",
                                        Self::plural_photo(count)
                                    ),
                                    false,
                                );
                                c.refresh_active_explorer_view();
                            }
                            Err(e) => c.report_db_err("Could not move photos to subject", e),
                        }
                    }
                    Some(DragPayload::Subject { id, label }) => {
                        if id == dst_id {
                            return;
                        }
                        let dst_name = c
                            .db
                            .get_subject_detail(dst_id)
                            .ok()
                            .flatten()
                            .map(|d| d.subject.name)
                            .unwrap_or_else(|| format!("Subject #{dst_id}"));
                        c.open_confirm_modal(
                            PendingConfirm::MergeSubjects {
                                src_id: id,
                                dst_id,
                                src_name: label.clone(),
                                dst_name: dst_name.clone(),
                            },
                            "Merge Subjects?",
                            format!(
                                "Combine all photos and poses from \"{label}\" into \"{dst_name}\"? This action cannot be undone."
                            ),
                            "Merge",
                            false,
                        );
                    }
                    None => {}
                }
                c.restore_focus();
            });
        }

        // --- Move Modals (Fallback) ---
        {
            let c = Arc::clone(self);
            window.on_open_move_to_pose_modal(move || {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                if ui.get_explorer_subview().as_str() != "poses" {
                    return;
                }
                let sid = ui.get_current_subject_id() as i64;
                if sid <= 0 {
                    return;
                }
                match c.db.get_subject_detail(sid) {
                    Ok(Some(detail)) => {
                        let cat = detail.subject.category;
                        let opts: Vec<UiTargetOption> = detail
                            .poses
                            .into_iter()
                            .map(|pw| UiTargetOption {
                                id: pw.pose.id as i32,
                                label: Self::format_cluster_label(&pw.pose.name, cat).into(),
                                sublabel: format!(
                                    "{} {}",
                                    pw.photos.len(),
                                    Self::plural_photo(pw.photos.len())
                                )
                                .into(),
                            })
                            .collect();
                        ui.set_move_pose_options(Rc::new(VecModel::from(opts)).into());
                        ui.set_show_move_pose_modal(true);
                    }
                    Ok(None) => {}
                    Err(e) => c.report_db_err("Could not load poses/angles", e),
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
                let ids = c.effective_photo_ids();
                if ids.is_empty() {
                    return;
                }
                let moves = c.snapshot_photo_moves(&ids);
                match c.db.move_photos(
                    &ids,
                    if create_new_pose { Some(sid) } else { None },
                    if create_new_pose {
                        None
                    } else {
                        Some(target_pose_id as i64)
                    },
                    create_new_pose,
                ) {
                    Ok(_) => {
                        let count = ids.len();
                        c.selected_photos.lock().unwrap().clear();
                        ui.set_selected_photo_count(0);
                        ui.set_show_move_pose_modal(false);
                        if !moves.is_empty() {
                            c.push_undo(UndoEntry::MovePhotos {
                                label: if create_new_pose {
                                    format!("split into new pose ({count})")
                                } else {
                                    format!("move to pose ({count})")
                                },
                                moves,
                            });
                        }
                        c.refresh_active_explorer_view();
                    }
                    Err(e) => c.report_db_err("Could not move photos", e),
                }
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_open_move_to_subject_modal(move || {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let shoot_id = ui.get_current_shoot_id() as i64;
                match c.db.list_subjects(shoot_id, None) {
                    Ok(all_subjs) => {
                        let opts: Vec<UiTargetOption> = all_subjs
                            .into_iter()
                            .map(|s| UiTargetOption {
                                id: s.id as i32,
                                label: s.name.into(),
                                sublabel: format!(
                                    "{} · {} {}",
                                    s.category.display_label(),
                                    s.photo_count,
                                    Self::plural_photo(s.photo_count)
                                )
                                .into(),
                            })
                            .collect();
                        ui.set_move_new_subject_name("".into());
                        ui.set_move_new_subject_category(ui.get_selected_category());
                        ui.set_move_subject_options(Rc::new(VecModel::from(opts)).into());
                        ui.set_show_move_subject_modal(true);
                    }
                    Err(e) => c.report_db_err("Could not list subjects", e),
                }
            });
        }
        {
            let c = Arc::clone(self);
            window.on_confirm_move_to_subject(move |target_subject_id| {
                let ids = c.effective_photo_ids();
                if ids.is_empty() {
                    return;
                }
                let moves = c.snapshot_photo_moves(&ids);
                match c
                    .db
                    .move_photos(&ids, Some(target_subject_id as i64), None, false)
                {
                    Ok(_) => {
                        let count = ids.len();
                        c.selected_photos.lock().unwrap().clear();
                        if let Some(ui) = c.ui_weak.upgrade() {
                            ui.set_selected_photo_count(0);
                            ui.set_show_move_subject_modal(false);
                        }
                        if !moves.is_empty() {
                            c.push_undo(UndoEntry::MovePhotos {
                                label: format!("move to subject ({count})"),
                                moves,
                            });
                        }
                        c.refresh_active_explorer_view();
                    }
                    Err(e) => c.report_db_err("Could not move photos", e),
                }
                c.restore_focus();
            });
        }
        {
            let c = Arc::clone(self);
            window.on_confirm_move_to_new_subject(move |new_name, cat_slug| {
                let Some(ui) = c.ui_weak.upgrade() else {
                    return;
                };
                let trimmed = new_name.trim();
                if trimmed.is_empty() {
                    c.show_toast("Subject name cannot be empty.", true);
                    return;
                }
                let shoot_id = ui.get_current_shoot_id() as i64;
                let cat = Category::from_slug(cat_slug.as_str()).unwrap_or(Category::Portrait);
                let ids = c.effective_photo_ids();
                if ids.is_empty() {
                    return;
                }
                let moves = c.snapshot_photo_moves(&ids);
                match c.db.create_subject(shoot_id, cat, trimmed) {
                    Ok(new_subj) => match c.db.move_photos(&ids, Some(new_subj.id), None, false) {
                        Ok(_) => {
                            let count = ids.len();
                            c.selected_photos.lock().unwrap().clear();
                            ui.set_selected_photo_count(0);
                            ui.set_show_move_subject_modal(false);
                            if !moves.is_empty() {
                                c.push_undo(UndoEntry::MovePhotos {
                                    label: format!("move to \"{}\" ({count})", new_subj.name),
                                    moves,
                                });
                            }
                            c.show_toast(
                                format!(
                                    "Moved {count} {} to \"{}\"",
                                    Self::plural_photo(count),
                                    new_subj.name
                                ),
                                false,
                            );
                            c.refresh_active_explorer_view();
                        }
                        Err(e) => c.report_db_err("Could not move photos to new subject", e),
                    },
                    Err(e) => c.report_db_err("Could not create new subject", e),
                }
                c.restore_focus();
            });
        }
    }
}
