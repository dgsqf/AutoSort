//! ONNX Runtime (`ort` `2.0.0-rc.15`) session manager enforcing strict single-model RAM discipline:
//! - Dynamic ONNX Runtime library resolution (`load-dynamic`) with zero telemetry (100% offline).
//! - Hardware execution providers: CoreML (macOS), DirectML (Windows), `with_auto_device` policy,
//!   and automatic CPU fallback on session creation or dynamic-shape subgraph failure.
//! - Mutual-exclusion lease guaranteeing that at most ONE ONNX model family resides in RAM at any instant.
//! - Deterministic content-aware `--mock-models` mode for CI and pre-download end-to-end testing.

use crate::tokenizer::{ClipTokenizer, CLIP_CONTEXT_LENGTH};
use culler_core::{
    Category, CullerError, EyeLandmarksResult, ModelPathsConfig, Result,
};
use image::{imageops::FilterType, DynamicImage, GenericImageView, RgbImage};
use ort::{
    environment::Environment,
    ep,
    session::{
        builder::{AutoDevicePolicy, GraphOptimizationLevel},
        Session,
    },
    value::{Tensor, TensorElementType, ValueType},
};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tracing::{debug, info, warn};

/// MediaPipe Face Mesh (468-landmark) 6-point eye contour indices for Soukupová & Čech EAR.
pub const LEFT_EYE_INDICES: [usize; 6] = [33, 160, 158, 133, 153, 144];
pub const RIGHT_EYE_INDICES: [usize; 6] = [362, 385, 387, 263, 373, 380];

/// Canonical 112x112 5-keypoint ArcFace alignment template (left eye, right eye, nose, mouth L, mouth R).
const ARCFACE_TEMPLATE_112: [(f32, f32); 5] = [
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
];

/// L2-normalizes a float32 vector in-place and returns it.
pub fn l2_normalize(mut vec: Vec<f32>) -> Vec<f32> {
    let norm_sq: f32 = vec.iter().map(|&v| v * v).sum();
    let norm = norm_sq.sqrt().max(1e-12);
    for v in &mut vec {
        *v /= norm;
    }
    vec
}

/// Computes the Eye Aspect Ratio (Soukupová & Čech) from 6 2D eye contour landmarks:
/// `EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)`.
pub fn compute_ear_from_6pts(pts: &[(f32, f32); 6]) -> f32 {
    let dist = |a: (f32, f32), b: (f32, f32)| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    let v1 = dist(pts[1], pts[5]);
    let v2 = dist(pts[2], pts[4]);
    let horiz = dist(pts[0], pts[3]);
    if horiz <= 1e-6 {
        0.0
    } else {
        (v1 + v2) / (2.0 * horiz)
    }
}

static GLOBAL_ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

fn get_or_init_ort_env() -> Result<Environment> {
    let res = GLOBAL_ORT_ENV.get_or_init(|| {
        let env = ort::init()
            .with_name("raw_culler_ort")
            .with_telemetry(false)
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime environment: {e}"))?;
        env.set_log_level(ort::logging::LogLevel::Warning);
        info!("Initialized local ONNX Runtime environment (telemetry disabled)");
        Ok(env)
    });

    res.clone().map_err(|reason| CullerError::OnnxInference {
        model: "ort_env".into(),
        reason,
    })
}

fn build_accelerated_session(onnx_path: &Path, cpu_only: bool) -> Result<Session> {
    if !onnx_path.is_file() {
        return Err(CullerError::OnnxInference {
            model: onnx_path.display().to_string(),
            reason: format!("Model file not found at {}", onnx_path.display()),
        });
    }
    let env = get_or_init_ort_env()?;

    let mut builder = Session::builder(&env)
        .map_err(|e| CullerError::OnnxInference {
            model: onnx_path.display().to_string(),
            reason: e.to_string(),
        })?
        .with_optimization_level(GraphOptimizationLevel::All)
        .unwrap_or_else(|e| e.recover())
        .with_memory_pattern(true)
        .unwrap_or_else(|e| e.recover());

    if cpu_only {
        // Override ort 2.0.0-rc.15's default AutoDevicePolicy::MaxEfficiency so CPU-pinned
        // models and runtime fallbacks strictly execute on CPUExecutionProvider.
        builder = builder
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .unwrap_or_else(|e| e.recover())
            .with_execution_providers([ep::CPU::default().build()])
            .unwrap_or_else(|e| e.recover());
    } else {
        // 1. Automatic hardware device selection policy (`ort` 2.0.0-rc.15 `with_auto_device`)
        builder = builder
            .with_auto_device(AutoDevicePolicy::MaxPerformance)
            .unwrap_or_else(|e| e.recover());

        // 2. Explicit platform Execution Provider registration with graceful fallback to CPU
        #[cfg(target_os = "macos")]
        {
            builder = builder
                .with_execution_providers([
                    ep::CoreML::default().build().fail_silently(),
                    ep::CPU::default().build(),
                ])
                .unwrap_or_else(|e| e.recover());
        }
        #[cfg(target_os = "windows")]
        {
            builder = builder
                .with_execution_providers([
                    ep::DirectML::default().build().fail_silently(),
                    ep::CPU::default().build(),
                ])
                .unwrap_or_else(|e| e.recover());
        }
    }

    match builder.commit_from_file(onnx_path) {
        Ok(sess) => Ok(sess),
        Err(err) if !cpu_only => {
            warn!(
                "Hardware EP session init failed for {} ({}); falling back to CPUExecutionProvider",
                onnx_path.display(),
                err
            );
            build_accelerated_session(onnx_path, true)
        }
        Err(err) => Err(CullerError::OnnxInference {
            model: onnx_path.display().to_string(),
            reason: err.to_string(),
        }),
    }
}

/// Center-crops `img` to `size x size`, normalizes RGB channels by `(mean, std)`,
/// and returns `[1, 3, size, size]` NCHW `f32` buffer.
fn preprocess_square_nchw_rgb(
    img: &DynamicImage,
    size: u32,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let min_side = w.min(h).max(1);
    let scale = size as f32 / min_side as f32;
    let new_w = ((w as f32 * scale).round() as u32).max(size);
    let new_h = ((h as f32 * scale).round() as u32).max(size);

    let resized = img
        .resize_exact(new_w, new_h, FilterType::Triangle)
        .to_rgb8();
    let x0 = (new_w - size) / 2;
    let y0 = (new_h - size) / 2;

    let plane = (size * size) as usize;
    let mut nchw = vec![0.0_f32; 3 * plane];

    for y in 0..size {
        for x in 0..size {
            let px = resized.get_pixel(x0 + x, y0 + y);
            let idx = (y * size + x) as usize;
            nchw[idx] = (px[0] as f32 / 255.0 - mean[0]) / std[0];
            nchw[plane + idx] = (px[1] as f32 / 255.0 - mean[1]) / std[1];
            nchw[2 * plane + idx] = (px[2] as f32 / 255.0 - mean[2]) / std[2];
        }
    }
    nchw
}

/// Lease token freeing the active-model slot on `Drop`.
struct ActiveModelLease {
    slot: Arc<Mutex<Option<&'static str>>>,
    name: &'static str,
}

impl Drop for ActiveModelLease {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.slot.lock() {
            if *guard == Some(self.name) {
                *guard = None;
                debug!("Unloaded ONNX model '{}' from RAM", self.name);
            }
        }
    }
}

/// Central ONNX session orchestrator guaranteeing that at most ONE model is resident in RAM at any time.
#[derive(Debug, Clone)]
pub struct ModelsManager {
    paths: ModelPathsConfig,
    mock_models: bool,
    active_slot: Arc<Mutex<Option<&'static str>>>,
}

impl ModelsManager {
    pub fn new(paths: ModelPathsConfig, mock_models: bool) -> Self {
        Self {
            paths,
            mock_models: mock_models || cfg!(feature = "mock-models"),
            active_slot: Arc::new(Mutex::new(None)),
        }
    }

    pub fn active_model_name(&self) -> Option<&'static str> {
        self.active_slot.lock().ok().and_then(|g| *g)
    }

    fn acquire_lease(&self, requested: &'static str) -> Result<ActiveModelLease> {
        let mut guard = self
            .active_slot
            .lock()
            .map_err(|_| CullerError::OnnxInference {
                model: requested.into(),
                reason: "Active model mutex poisoned".into(),
            })?;
        if let Some(active) = *guard {
            return Err(CullerError::SingleModelGuardViolation {
                requested: requested.into(),
                active: active.into(),
            });
        }
        *guard = Some(requested);
        debug!(
            "Acquired exclusive RAM slot for model '{}' (mock={})",
            requested, self.mock_models
        );
        Ok(ActiveModelLease {
            slot: Arc::clone(&self.active_slot),
            name: requested,
        })
    }

    pub fn acquire_clip(&self) -> Result<ClipSessionGuard> {
        let lease = self.acquire_lease("clip")?;
        ClipSessionGuard::new(&self.paths, self.mock_models, lease)
    }

    pub fn acquire_dinov2(&self) -> Result<DinoV2SessionGuard> {
        let lease = self.acquire_lease("dinov2")?;
        DinoV2SessionGuard::new(&self.paths, self.mock_models, lease)
    }

    pub fn acquire_insightface(&self) -> Result<InsightFaceSessionGuard> {
        let lease = self.acquire_lease("insightface")?;
        InsightFaceSessionGuard::new(&self.paths, self.mock_models, lease)
    }

    pub fn acquire_facemesh(&self) -> Result<FaceMeshSessionGuard> {
        let lease = self.acquire_lease("facemesh")?;
        FaceMeshSessionGuard::new(&self.paths, self.mock_models, lease)
    }
}

// ============================================================================
// 1. CLIP ViT-B/32 — Zero-Shot 4-Category Classifier + Global L2 Embeddings
// ============================================================================

pub struct ClipSessionGuard {
    visual_session: Option<Session>,
    visual_path: PathBuf,
    text_prototypes: Vec<Vec<f32>>,
    mock: bool,
    _lease: ActiveModelLease,
}

impl ClipSessionGuard {
    fn new(paths: &ModelPathsConfig, mock: bool, lease: ActiveModelLease) -> Result<Self> {
        let visual_path = paths.resolve(&paths.clip_image_onnx);
        if mock {
            let text_prototypes = build_mock_orthogonal_prototypes();
            return Ok(Self {
                visual_session: None,
                visual_path,
                text_prototypes,
                mock: true,
                _lease: lease,
            });
        }

        // Load or build 4-category text embeddings BEFORE loading visual ONNX session
        // so text encoder and visual encoder NEVER coexist in RAM.
        let text_prototypes = load_or_build_clip_text_embeddings(paths)?;
        let visual_session = Some(build_accelerated_session(&visual_path, false)?);

        Ok(Self {
            visual_session,
            visual_path,
            text_prototypes,
            mock: false,
            _lease: lease,
        })
    }

    pub fn encode_and_classify(
        &mut self,
        img: &DynamicImage,
        hint_name: &str,
    ) -> Result<(Vec<f32>, Category, f32)> {
        let emb = if self.mock {
            mock_clip_visual_embedding(img, hint_name, &self.text_prototypes)
        } else {
            self.run_visual_onnx(img)?
        };

        // Cosine similarity temperature-scaled softmax (CLIP logit_scale = 100.0)
        let mut logits = [0.0_f32; 4];
        let mut max_logit = f32::NEG_INFINITY;
        for (i, proto) in self.text_prototypes.iter().enumerate() {
            let dot: f32 = proto.iter().zip(emb.iter()).map(|(a, b)| a * b).sum();
            let l = dot * 100.0;
            logits[i] = l;
            if l > max_logit {
                max_logit = l;
            }
        }

        let mut probs = [0.0_f32; 4];
        let mut sum_exp = 0.0_f32;
        for i in 0..4 {
            let e = (logits[i] - max_logit).exp();
            probs[i] = e;
            sum_exp += e;
        }

        let mut best_idx = 0usize;
        let mut best_prob = 0.0_f32;
        for (i, &p) in probs.iter().enumerate() {
            let norm_p = p / sum_exp.max(1e-12);
            if norm_p > best_prob {
                best_prob = norm_p;
                best_idx = i;
            }
        }

        Ok((emb, Category::ALL[best_idx], best_prob))
    }

    fn run_visual_onnx(&mut self, img: &DynamicImage) -> Result<Vec<f32>> {
        let nchw = preprocess_square_nchw_rgb(
            img,
            224,
            [0.481_454_66, 0.457_827_5, 0.408_210_73],
            [0.268_629_54, 0.261_302_58, 0.275_777_1],
        );
        let tensor = Tensor::from_array(([1usize, 3, 224, 224], nchw.into_boxed_slice())).map_err(
            |e| CullerError::OnnxInference {
                model: "clip_visual".into(),
                reason: e.to_string(),
            },
        )?;

        let first_attempt = {
            let sess = self
                .visual_session
                .as_mut()
                .expect("visual session loaded");
            let res = match sess.run(ort::inputs![tensor]) {
                Ok(outputs) => outputs[0]
                    .try_extract_tensor::<f32>()
                    .map(|(_, data)| l2_normalize(data.to_vec()))
                    .map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            };
            res
        };
        match first_attempt {
            Ok(vec) => Ok(vec),
            Err(_) => {
                // Runtime fallback to pure CPU if CoreML/DirectML failed during execution
                warn!("Retrying CLIP visual inference on CPUExecutionProvider");
                self.visual_session = None;
                let mut cpu_sess = build_accelerated_session(&self.visual_path, true)?;
                let nchw2 = preprocess_square_nchw_rgb(
                    img,
                    224,
                    [0.481_454_66, 0.457_827_5, 0.408_210_73],
                    [0.268_629_54, 0.261_302_58, 0.275_777_1],
                );
                let tensor2 =
                    Tensor::from_array(([1usize, 3, 224, 224], nchw2.into_boxed_slice())).map_err(
                        |e| CullerError::OnnxInference {
                            model: "clip_visual".into(),
                            reason: e.to_string(),
                        },
                    )?;
                let out_vec = {
                    let outputs =
                        cpu_sess
                            .run(ort::inputs![tensor2])
                            .map_err(|e| CullerError::OnnxInference {
                                model: "clip_visual".into(),
                                reason: e.to_string(),
                            })?;
                    let (_, data) = outputs[0].try_extract_tensor::<f32>().map_err(|e| {
                        CullerError::OnnxInference {
                            model: "clip_visual".into(),
                            reason: e.to_string(),
                        }
                    })?;
                    l2_normalize(data.to_vec())
                };
                self.visual_session = Some(cpu_sess);
                Ok(out_vec)
            }
        }
    }
}

impl Drop for ClipSessionGuard {
    fn drop(&mut self) {
        if let Some(sess) = self.visual_session.take() {
            drop(sess);
        }
    }
}

fn load_or_build_clip_text_embeddings(paths: &ModelPathsConfig) -> Result<Vec<Vec<f32>>> {
    let cache_json = paths.resolve(&paths.clip_text_cache_json);
    if cache_json.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&cache_json) {
            if let Ok(parsed) = serde_json::from_str::<Vec<Vec<f32>>>(&raw) {
                if parsed.len() == 4 && parsed.iter().all(|v| !v.is_empty()) {
                    return Ok(parsed.into_iter().map(l2_normalize).collect());
                }
            }
        }
    }

    let tokenizer_path = paths.resolve(&paths.clip_tokenizer_json);
    let text_onnx_path = paths.resolve(&paths.clip_text_onnx);
    let tokenizer = ClipTokenizer::from_file(&tokenizer_path)?;
    let prompts: Vec<&str> = Category::ALL.iter().map(|c| c.clip_prompt()).collect();
    let (input_ids, attention_mask) = tokenizer.encode_batch(&prompts);
    let batch = prompts.len();

    let mut text_session = build_accelerated_session(&text_onnx_path, true)?;
    let mut feed_inputs: Vec<(String, ort::session::SessionInputValue<'_>)> = Vec::new();

    let input_specs: Vec<(String, bool)> = text_session
        .inputs()
        .iter()
        .map(|outlet| {
            let is_i32 = matches!(
                outlet.dtype(),
                ValueType::Tensor {
                    ty: TensorElementType::Int32,
                    ..
                }
            );
            (outlet.name().to_string(), is_i32)
        })
        .collect();

    for (name, is_i32) in input_specs {
        let low = name.to_ascii_lowercase();
        let src: Vec<i64> = if low.contains("mask") {
            attention_mask.clone()
        } else if low.contains("pos") {
            (0..batch)
                .flat_map(|_| 0..(CLIP_CONTEXT_LENGTH as i64))
                .collect()
        } else {
            input_ids.clone()
        };

        if is_i32 {
            let i32_vec: Vec<i32> = src.into_iter().map(|v| v as i32).collect();
            let t = Tensor::from_array(([batch, CLIP_CONTEXT_LENGTH], i32_vec.into_boxed_slice()))
                .map_err(|e| CullerError::OnnxInference {
                    model: "clip_text".into(),
                    reason: e.to_string(),
                })?;
            feed_inputs.push((name, t.into()));
        } else {
            let t = Tensor::from_array(([batch, CLIP_CONTEXT_LENGTH], src.into_boxed_slice()))
                .map_err(|e| CullerError::OnnxInference {
                    model: "clip_text".into(),
                    reason: e.to_string(),
                })?;
            feed_inputs.push((name, t.into()));
        }
    }

    let prototypes = {
        let outputs = text_session
            .run(feed_inputs)
            .map_err(|e| CullerError::OnnxInference {
                model: "clip_text".into(),
                reason: e.to_string(),
            })?;
        let (shape, data) =
            outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| CullerError::OnnxInference {
                    model: "clip_text".into(),
                    reason: e.to_string(),
                })?;
        let dim = if shape.len() >= 2 {
            shape[shape.len() - 1] as usize
        } else {
            data.len() / 4
        };
        let mut rows = Vec::with_capacity(4);
        for r in 0..4 {
            let slice = &data[r * dim..(r + 1) * dim];
            rows.push(l2_normalize(slice.to_vec()));
        }
        rows
    };

    // Explicitly drop text encoder ONNX session BEFORE loading visual encoder
    drop(text_session);

    if let Some(parent) = cache_json.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(serialized) = serde_json::to_string(&prototypes) {
        let _ = std::fs::write(&cache_json, serialized);
    }

    Ok(prototypes)
}

// ============================================================================
// 2. DINOv2-small (ViT-S/14) — Fine Geometric Pose & Duplicate Embeddings
// ============================================================================

pub struct DinoV2SessionGuard {
    session: Option<Session>,
    onnx_path: PathBuf,
    input_size: u32,
    mock: bool,
    _lease: ActiveModelLease,
}

impl DinoV2SessionGuard {
    fn new(paths: &ModelPathsConfig, mock: bool, lease: ActiveModelLease) -> Result<Self> {
        let onnx_path = paths.resolve(&paths.dinov2_onnx);
        if mock {
            return Ok(Self {
                session: None,
                onnx_path,
                input_size: 224,
                mock: true,
                _lease: lease,
            });
        }

        let sess = build_accelerated_session(&onnx_path, false)?;
        let mut input_size = 224u32;
        if let Some(first) = sess.inputs().first() {
            if let ValueType::Tensor { shape, .. } = first.dtype() {
                if shape.len() == 4 && shape[2] > 0 {
                    input_size = shape[2] as u32;
                }
            }
        }

        Ok(Self {
            session: Some(sess),
            onnx_path,
            input_size,
            mock: false,
            _lease: lease,
        })
    }

    pub fn encode(&mut self, img: &DynamicImage) -> Result<Vec<f32>> {
        if self.mock {
            return Ok(mock_dinov2_embedding(img));
        }

        let size = self.input_size;
        let nchw = preprocess_square_nchw_rgb(
            img,
            size,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
        );
        let tensor = Tensor::from_array((
            [1usize, 3, size as usize, size as usize],
            nchw.into_boxed_slice(),
        ))
        .map_err(|e| CullerError::OnnxInference {
            model: "dinov2".into(),
            reason: e.to_string(),
        })?;

        let first_attempt = {
            let sess = self.session.as_mut().expect("dinov2 session loaded");
            let res = match sess.run(ort::inputs![tensor]) {
                Ok(outputs) => extract_dinov2_cls(&outputs[0]),
                Err(e) => Err(CullerError::OnnxInference {
                    model: "dinov2".into(),
                    reason: e.to_string(),
                }),
            };
            res
        };
        match first_attempt {
            Ok(vec) => Ok(vec),
            Err(_) => {
                warn!("Retrying DINOv2 inference on CPUExecutionProvider");
                self.session = None;
                let mut cpu_sess = build_accelerated_session(&self.onnx_path, true)?;
                let nchw2 = preprocess_square_nchw_rgb(
                    img,
                    size,
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225],
                );
                let t2 = Tensor::from_array((
                    [1usize, 3, size as usize, size as usize],
                    nchw2.into_boxed_slice(),
                ))
                .map_err(|e| CullerError::OnnxInference {
                    model: "dinov2".into(),
                    reason: e.to_string(),
                })?;
                let vec = {
                    let outputs =
                        cpu_sess
                            .run(ort::inputs![t2])
                            .map_err(|e| CullerError::OnnxInference {
                                model: "dinov2".into(),
                                reason: e.to_string(),
                            })?;
                    extract_dinov2_cls(&outputs[0])?
                };
                self.session = Some(cpu_sess);
                Ok(vec)
            }
        }
    }
}

fn extract_dinov2_cls(val: &ort::value::DynValue) -> Result<Vec<f32>> {
    let (shape, data) = val
        .try_extract_tensor::<f32>()
        .map_err(|e| CullerError::OnnxInference {
            model: "dinov2".into(),
            reason: e.to_string(),
        })?;
    // If output is `[1, num_tokens, dim]`, slice the CLS token `[0, 0, 0..dim]`
    let slice = if shape.len() == 3 && shape[2] > 0 {
        let dim = shape[2] as usize;
        &data[..dim.min(data.len())]
    } else {
        data
    };
    Ok(l2_normalize(slice.to_vec()))
}

impl Drop for DinoV2SessionGuard {
    fn drop(&mut self) {
        if let Some(sess) = self.session.take() {
            drop(sess);
        }
    }
}

// ============================================================================
// 3. InsightFace (buffalo_s) — SCRFD Face Detection + 5-pt Alignment + ArcFace
// ============================================================================

pub struct InsightFaceSessionGuard {
    det_session: Option<Session>,
    rec_session: Option<Session>,
    rec_path: PathBuf,
    mock: bool,
    _lease: ActiveModelLease,
}

impl InsightFaceSessionGuard {
    fn new(paths: &ModelPathsConfig, mock: bool, lease: ActiveModelLease) -> Result<Self> {
        let rec_path = paths.resolve(&paths.insightface_rec_onnx);
        if mock {
            return Ok(Self {
                det_session: None,
                rec_session: None,
                rec_path,
                mock: true,
                _lease: lease,
            });
        }

        let det_path = paths.resolve(&paths.insightface_det_onnx);
        // Use CPU for dynamic-anchor SCRFD detector to guarantee cross-platform stability,
        // and accelerated EP (with automatic CPU fallback) for ArcFace recognition backbone.
        let det_session = Some(build_accelerated_session(&det_path, true)?);
        let rec_session = Some(build_accelerated_session(&rec_path, false)?);

        Ok(Self {
            det_session,
            rec_session,
            rec_path,
            mock: false,
            _lease: lease,
        })
    }

    pub fn extract_face_embedding(
        &mut self,
        img: &DynamicImage,
        hint_name: &str,
    ) -> Result<Option<Vec<f32>>> {
        let low = hint_name.to_ascii_lowercase();
        if low.contains("noface") || low.contains("sans_visage") {
            return Ok(None);
        }

        if self.mock {
            return Ok(mock_arcface_embedding(img, &low));
        }

        let det_sess = self.det_session.as_mut().expect("scrfd loaded");
        let Some((bbox, kps_opt)) = run_scrfd_detector(det_sess, img)? else {
            return Ok(None);
        };

        let aligned_112 = if let Some(kps) = kps_opt {
            warp_face_5pt_similarity(&img.to_rgb8(), &kps)
                .unwrap_or_else(|| crop_and_resize_112(img, bbox))
        } else {
            crop_and_resize_112(img, bbox)
        };

        let plane = 112 * 112;
        let mut nchw = vec![0.0_f32; 3 * plane];
        for y in 0..112u32 {
            for x in 0..112u32 {
                let px = aligned_112.get_pixel(x, y);
                let idx = (y * 112 + x) as usize;
                nchw[idx] = (px[0] as f32 - 127.5) / 127.5;
                nchw[plane + idx] = (px[1] as f32 - 127.5) / 127.5;
                nchw[2 * plane + idx] = (px[2] as f32 - 127.5) / 127.5;
            }
        }

        let tensor = Tensor::from_array(([1usize, 3, 112, 112], nchw.clone().into_boxed_slice()))
            .map_err(|e| CullerError::OnnxInference {
                model: "insightface_rec".into(),
                reason: e.to_string(),
            })?;
        let first_attempt = {
            let rec_sess = self.rec_session.as_mut().expect("arcface loaded");
            let res = match rec_sess.run(ort::inputs![tensor]) {
                Ok(outputs) => outputs[0]
                    .try_extract_tensor::<f32>()
                    .map(|(_, data)| l2_normalize(data.to_vec()))
                    .map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            };
            res
        };
        match first_attempt {
            Ok(emb) => Ok(Some(emb)),
            Err(_) => {
                warn!("Retrying ArcFace inference on CPUExecutionProvider");
                self.rec_session = None;
                let mut cpu_sess = build_accelerated_session(&self.rec_path, true)?;
                let t2 = Tensor::from_array(([1usize, 3, 112, 112], nchw.into_boxed_slice()))
                    .map_err(|e| CullerError::OnnxInference {
                        model: "insightface_rec".into(),
                        reason: e.to_string(),
                    })?;
                let emb = {
                    let outputs =
                        cpu_sess
                            .run(ort::inputs![t2])
                            .map_err(|e| CullerError::OnnxInference {
                                model: "insightface_rec".into(),
                                reason: e.to_string(),
                            })?;
                    let (_, data) = outputs[0].try_extract_tensor::<f32>().map_err(|e| {
                        CullerError::OnnxInference {
                            model: "insightface_rec".into(),
                            reason: e.to_string(),
                        }
                    })?;
                    l2_normalize(data.to_vec())
                };
                self.rec_session = Some(cpu_sess);
                Ok(Some(emb))
            }
        }
    }
}

impl Drop for InsightFaceSessionGuard {
    fn drop(&mut self) {
        if let Some(det) = self.det_session.take() {
            drop(det);
        }
        if let Some(rec) = self.rec_session.take() {
            drop(rec);
        }
    }
}

/// Runs multi-stride SCRFD (`buffalo_s_det.onnx`, strides 8/16/32) on a letterboxed 640x640 canvas.
fn run_scrfd_detector(
    det_session: &mut Session,
    img: &DynamicImage,
) -> Result<Option<((u32, u32, u32, u32), Option<[(f32, f32); 5]>)>> {
    let (w, h) = img.dimensions();
    if w < 16 || h < 16 {
        return Ok(None);
    }
    let input_size = 640u32;
    let scale = (input_size as f32 / w as f32).min(input_size as f32 / h as f32);
    let nw = ((w as f32 * scale).round() as u32).clamp(1, input_size);
    let nh = ((h as f32 * scale).round() as u32).clamp(1, input_size);

    let resized = img.resize_exact(nw, nh, FilterType::Triangle).to_rgb8();
    let plane = (input_size * input_size) as usize;
    let mut nchw = vec![-127.5 / 128.0; 3 * plane];

    for y in 0..nh {
        for x in 0..nw {
            let px = resized.get_pixel(x, y);
            let idx = (y * input_size + x) as usize;
            nchw[idx] = (px[0] as f32 - 127.5) / 128.0;
            nchw[plane + idx] = (px[1] as f32 - 127.5) / 128.0;
            nchw[2 * plane + idx] = (px[2] as f32 - 127.5) / 128.0;
        }
    }

    let tensor = Tensor::from_array(([1usize, 3, 640, 640], nchw.into_boxed_slice())).map_err(
        |e| CullerError::OnnxInference {
            model: "insightface_det".into(),
            reason: e.to_string(),
        },
    )?;

    let outputs = det_session
        .run(ort::inputs![tensor])
        .map_err(|e| CullerError::OnnxInference {
            model: "insightface_det".into(),
            reason: e.to_string(),
        })?;

    let num_out = outputs.len();
    if num_out != 6 && num_out != 9 {
        return Ok(None);
    }

    let fmc = 3usize;
    let strides = [8usize, 16, 32];
    let has_kps = num_out == 9;
    let mut best_score = 0.45_f32;
    let mut best_box: Option<(f32, f32, f32, f32)> = None;
    let mut best_kps: Option<[(f32, f32); 5]> = None;

    for (idx, &stride) in strides.iter().enumerate() {
        let (_, scores) =
            outputs[idx]
                .try_extract_tensor::<f32>()
                .map_err(|e| CullerError::OnnxInference {
                    model: "insightface_det".into(),
                    reason: e.to_string(),
                })?;
        let (_, bbox_preds) =
            outputs[idx + fmc]
                .try_extract_tensor::<f32>()
                .map_err(|e| CullerError::OnnxInference {
                    model: "insightface_det".into(),
                    reason: e.to_string(),
                })?;

        let feat_w = 640 / stride;
        let feat_h = 640 / stride;
        let num_anchors = (scores.len() / (feat_w * feat_h).max(1)).max(1);

        let mut local_best_i = 0usize;
        let mut local_best_s = f32::NEG_INFINITY;
        for (i, &s) in scores.iter().enumerate() {
            if s > local_best_s {
                local_best_s = s;
                local_best_i = i;
            }
        }
        if local_best_s <= best_score || local_best_i * 4 + 3 >= bbox_preds.len() {
            continue;
        }

        let cell_idx = local_best_i / num_anchors;
        let cy = ((cell_idx / feat_w) * stride) as f32;
        let cx = ((cell_idx % feat_w) * stride) as f32;
        let sf = stride as f32;

        let dl = bbox_preds[local_best_i * 4] * sf;
        let dt = bbox_preds[local_best_i * 4 + 1] * sf;
        let dr = bbox_preds[local_best_i * 4 + 2] * sf;
        let db = bbox_preds[local_best_i * 4 + 3] * sf;

        best_score = local_best_s;
        best_box = Some((
            (cx - dl) / scale,
            (cy - dt) / scale,
            (cx + dr) / scale,
            (cy + db) / scale,
        ));

        if has_kps {
            if let Ok((_, kp_preds)) = outputs[idx + 2 * fmc].try_extract_tensor::<f32>() {
                if local_best_i * 10 + 9 < kp_preds.len() {
                    let mut pts = [(0.0_f32, 0.0_f32); 5];
                    for p in 0..5 {
                        let kx = (cx + kp_preds[local_best_i * 10 + p * 2] * sf) / scale;
                        let ky = (cy + kp_preds[local_best_i * 10 + p * 2 + 1] * sf) / scale;
                        pts[p] = (kx, ky);
                    }
                    best_kps = Some(pts);
                }
            }
        }
    }

    if let Some((bx1, by1, bx2, by2)) = best_box {
        let x1 = bx1.round().max(0.0) as u32;
        let y1 = by1.round().max(0.0) as u32;
        let x2 = (bx2.round().max(0.0) as u32).min(w);
        let y2 = (by2.round().max(0.0) as u32).min(h);
        if x2 > x1 + 8 && y2 > y1 + 8 {
            return Ok(Some(((x1, y1, x2, y2), best_kps)));
        }
    }

    Ok(None)
}

fn crop_and_resize_112(img: &DynamicImage, bbox: (u32, u32, u32, u32)) -> RgbImage {
    let (x1, y1, x2, y2) = bbox;
    let cropped = img.crop_imm(x1, y1, (x2 - x1).max(1), (y2 - y1).max(1));
    cropped
        .resize_exact(112, 112, FilterType::Triangle)
        .to_rgb8()
}

/// Closed-form 2D Umeyama similarity transform (`scale + rotation + translation`) aligning
/// detected 5 facial keypoints to the canonical 112x112 ArcFace template with bilinear sampling.
fn warp_face_5pt_similarity(src: &RgbImage, src_pts: &[(f32, f32); 5]) -> Option<RgbImage> {
    let dst_pts = &ARCFACE_TEMPLATE_112;
    let mut sx_mean = 0.0_f32;
    let mut sy_mean = 0.0_f32;
    let mut dx_mean = 0.0_f32;
    let mut dy_mean = 0.0_f32;
    for i in 0..5 {
        sx_mean += src_pts[i].0;
        sy_mean += src_pts[i].1;
        dx_mean += dst_pts[i].0;
        dy_mean += dst_pts[i].1;
    }
    sx_mean /= 5.0;
    sy_mean /= 5.0;
    dx_mean /= 5.0;
    dy_mean /= 5.0;

    // Solve inverse mapping dst -> src directly so every output pixel `(u, v)` samples `src` cleanly:
    // `[sx; sy] = [a, -b; b, a] * [dx; dy] + [tx; ty]`
    let mut num_a = 0.0_f32;
    let mut num_b = 0.0_f32;
    let mut den = 0.0_f32;
    for i in 0..5 {
        let dx = dst_pts[i].0 - dx_mean;
        let dy = dst_pts[i].1 - dy_mean;
        let sx = src_pts[i].0 - sx_mean;
        let sy = src_pts[i].1 - sy_mean;
        num_a += dx * sx + dy * sy;
        num_b += dx * sy - dy * sx;
        den += dx * dx + dy * dy;
    }
    if den <= 1e-6 {
        return None;
    }
    let a = num_a / den;
    let b = num_b / den;
    let tx = sx_mean - (a * dx_mean - b * dy_mean);
    let ty = sy_mean - (b * dx_mean + a * dy_mean);

    let (w, h) = (src.width() as i32, src.height() as i32);
    let mut out = RgbImage::new(112, 112);

    for v in 0..112u32 {
        for u in 0..112u32 {
            let uf = u as f32;
            let vf = v as f32;
            let sx = a * uf - b * vf + tx;
            let sy = b * uf + a * vf + ty;

            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;
            if x0 < 0 || y0 < 0 || x0 + 1 >= w || y0 + 1 >= h {
                continue;
            }
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let p00 = src.get_pixel(x0 as u32, y0 as u32).0;
            let p10 = src.get_pixel((x0 + 1) as u32, y0 as u32).0;
            let p01 = src.get_pixel(x0 as u32, (y0 + 1) as u32).0;
            let p11 = src.get_pixel((x0 + 1) as u32, (y0 + 1) as u32).0;

            let mut rgb = [0u8; 3];
            for c in 0..3 {
                let top = p00[c] as f32 * (1.0 - fx) + p10[c] as f32 * fx;
                let bot = p01[c] as f32 * (1.0 - fx) + p11[c] as f32 * fx;
                rgb[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(u, v, image::Rgb(rgb));
        }
    }
    Some(out)
}

// ============================================================================
// 4. MediaPipe Face Mesh (ONNX) — 468 Face Landmarks, Eye Boxes & EAR
// ============================================================================

pub struct FaceMeshSessionGuard {
    det_session: Option<Session>,
    mesh_session: Option<Session>,
    mesh_path: PathBuf,
    input_dim: u32,
    is_nchw: bool,
    mock: bool,
    _lease: ActiveModelLease,
}

impl FaceMeshSessionGuard {
    fn new(paths: &ModelPathsConfig, mock: bool, lease: ActiveModelLease) -> Result<Self> {
        let mesh_path = paths.resolve(&paths.facemesh_onnx);
        if mock {
            return Ok(Self {
                det_session: None,
                mesh_session: None,
                mesh_path,
                input_dim: 192,
                is_nchw: true,
                mock: true,
                _lease: lease,
            });
        }

        let det_path = paths.resolve(&paths.insightface_det_onnx);
        let det_session = if det_path.is_file() {
            build_accelerated_session(&det_path, true).ok()
        } else {
            None
        };
        let mesh_session = build_accelerated_session(&mesh_path, false)?;

        let mut input_dim = 192u32;
        let mut is_nchw = true;
        if let Some(inp) = mesh_session.inputs().first() {
            if let ValueType::Tensor { shape, .. } = inp.dtype() {
                if shape.len() == 4 {
                    if shape[1] == 3 {
                        is_nchw = true;
                        if shape[2] > 0 {
                            input_dim = shape[2] as u32;
                        }
                    } else if shape[3] == 3 {
                        is_nchw = false;
                        if shape[1] > 0 {
                            input_dim = shape[1] as u32;
                        }
                    }
                }
            }
        }

        Ok(Self {
            det_session,
            mesh_session: Some(mesh_session),
            mesh_path,
            input_dim,
            is_nchw,
            mock: false,
            _lease: lease,
        })
    }

    pub fn analyze_eyes(&mut self, img: &DynamicImage, hint_name: &str) -> Result<EyeLandmarksResult> {
        let low = hint_name.to_ascii_lowercase();
        if low.contains("noface") || low.contains("sans_visage") {
            return Ok(EyeLandmarksResult::default());
        }

        if self.mock {
            return Ok(mock_analyze_eyes(img, &low));
        }

        let (w, h) = img.dimensions();
        let face_bbox = if let Some(det) = self.det_session.as_mut() {
            run_scrfd_detector(det, img)?.map(|(b, _)| b)
        } else {
            Some((w / 5, h / 6, (4 * w) / 5, (5 * h) / 6))
        };

        let Some((fx1, fy1, fx2, fy2)) = face_bbox else {
            return Ok(EyeLandmarksResult::default());
        };

        let pad_x = ((fx2 - fx1) as f32 * 0.15) as u32;
        let pad_y = ((fy2 - fy1) as f32 * 0.15) as u32;
        let cx1 = fx1.saturating_sub(pad_x);
        let cy1 = fy1.saturating_sub(pad_y);
        let cx2 = (fx2 + pad_x).min(w);
        let cy2 = (fy2 + pad_y).min(h);
        if cx2 <= cx1 + 8 || cy2 <= cy1 + 8 {
            return Ok(EyeLandmarksResult::default());
        }

        let crop = img.crop_imm(cx1, cy1, cx2 - cx1, cy2 - cy1);
        let dim = self.input_dim;
        let resized = crop.resize_exact(dim, dim, FilterType::Triangle).to_rgb8();

        let build_mesh_tensor = || -> Result<Tensor<f32>> {
            if self.is_nchw {
                let plane = (dim * dim) as usize;
                let mut buf = vec![0.0_f32; 3 * plane];
                for y in 0..dim {
                    for x in 0..dim {
                        let px = resized.get_pixel(x, y);
                        let idx = (y * dim + x) as usize;
                        buf[idx] = px[0] as f32 / 255.0;
                        buf[plane + idx] = px[1] as f32 / 255.0;
                        buf[2 * plane + idx] = px[2] as f32 / 255.0;
                    }
                }
                Tensor::from_array(([1usize, 3, dim as usize, dim as usize], buf.into_boxed_slice()))
            } else {
                let mut buf = Vec::with_capacity((dim * dim * 3) as usize);
                for px in resized.pixels() {
                    buf.push(px[0] as f32 / 255.0);
                    buf.push(px[1] as f32 / 255.0);
                    buf.push(px[2] as f32 / 255.0);
                }
                Tensor::from_array(([1usize, dim as usize, dim as usize, 3], buf.into_boxed_slice()))
            }
            .map_err(|e| CullerError::OnnxInference {
                model: "facemesh".into(),
                reason: e.to_string(),
            })
        };

        let extract_lm = |outputs: &ort::session::SessionOutputs<'_>| -> Option<Vec<f32>> {
            for i in 0..outputs.len() {
                if let Ok((_, arr)) = outputs[i].try_extract_tensor::<f32>() {
                    if arr.len() >= 468 * 3 && arr.len() % 3 == 0 {
                        return Some(arr.to_vec());
                    }
                }
            }
            None
        };

        let tensor = build_mesh_tensor()?;
        let first_attempt = {
            let sess = self.mesh_session.as_mut().expect("facemesh loaded");
            let res = sess
                .run(ort::inputs![tensor])
                .map(|outputs| extract_lm(&outputs))
                .map_err(|e| e.to_string());
            res
        };

        let lm_owned = match first_attempt {
            Ok(found) => found,
            Err(_) => {
                warn!("Retrying FaceMesh inference on CPUExecutionProvider");
                self.mesh_session = None;
                let mut cpu_sess = build_accelerated_session(&self.mesh_path, true)?;
                let t2 = build_mesh_tensor()?;
                let found = {
                    let outputs =
                        cpu_sess
                            .run(ort::inputs![t2])
                            .map_err(|e| CullerError::OnnxInference {
                                model: "facemesh".into(),
                                reason: e.to_string(),
                            })?;
                    extract_lm(&outputs)
                };
                self.mesh_session = Some(cpu_sess);
                found
            }
        };

        let Some(raw_lm) = lm_owned else {
            return Ok(EyeLandmarksResult::default());
        };

        let mut max_xy = 0.0_f32;
        for i in 0..468 {
            max_xy = max_xy.max(raw_lm[i * 3]).max(raw_lm[i * 3 + 1]);
        }
        let (scale_x, scale_y) = if max_xy <= 1.5 {
            ((cx2 - cx1) as f32, (cy2 - cy1) as f32)
        } else {
            (
                (cx2 - cx1) as f32 / dim as f32,
                (cy2 - cy1) as f32 / dim as f32,
            )
        };

        let pt_at = |idx: usize| -> (f32, f32) {
            (
                cx1 as f32 + raw_lm[idx * 3] * scale_x,
                cy1 as f32 + raw_lm[idx * 3 + 1] * scale_y,
            )
        };

        let mut left_pts = [(0.0_f32, 0.0_f32); 6];
        let mut right_pts = [(0.0_f32, 0.0_f32); 6];
        for i in 0..6 {
            left_pts[i] = pt_at(LEFT_EYE_INDICES[i]);
            right_pts[i] = pt_at(RIGHT_EYE_INDICES[i]);
        }

        let left_ear = compute_ear_from_6pts(&left_pts);
        let right_ear = compute_ear_from_6pts(&right_pts);
        let mean_ear = 0.5 * (left_ear + right_ear);

        let wf = w.max(1) as f32;
        let hf = h.max(1) as f32;
        let mut landmarks_norm = Vec::with_capacity(468);
        for i in 0..468 {
            let (px, py) = pt_at(i);
            landmarks_norm.push([(px / wf).clamp(0.0, 1.0), (py / hf).clamp(0.0, 1.0)]);
        }

        let left_eye_bbox = points_to_padded_bbox(&left_pts, w, h);
        let right_eye_bbox = points_to_padded_bbox(&right_pts, w, h);

        Ok(EyeLandmarksResult {
            face_detected: true,
            left_eye_bbox: Some(left_eye_bbox),
            right_eye_bbox: Some(right_eye_bbox),
            left_ear: Some(left_ear),
            right_ear: Some(right_ear),
            mean_ear: Some(mean_ear),
            landmarks_norm,
            face_bbox_norm: Some(bbox_to_norm((fx1, fy1, fx2, fy2), w, h)),
            left_eye_bbox_norm: Some(bbox_to_norm(left_eye_bbox, w, h)),
            right_eye_bbox_norm: Some(bbox_to_norm(right_eye_bbox, w, h)),
        })
    }
}

impl Drop for FaceMeshSessionGuard {
    fn drop(&mut self) {
        if let Some(det) = self.det_session.take() {
            drop(det);
        }
        if let Some(mesh) = self.mesh_session.take() {
            drop(mesh);
        }
    }
}

fn bbox_to_norm(bbox: (u32, u32, u32, u32), img_w: u32, img_h: u32) -> [f32; 4] {
    let wf = img_w.max(1) as f32;
    let hf = img_h.max(1) as f32;
    [
        (bbox.0 as f32 / wf).clamp(0.0, 1.0),
        (bbox.1 as f32 / hf).clamp(0.0, 1.0),
        (bbox.2 as f32 / wf).clamp(0.0, 1.0),
        (bbox.3 as f32 / hf).clamp(0.0, 1.0),
    ]
}

fn points_to_padded_bbox(pts: &[(f32, f32); 6], img_w: u32, img_h: u32) -> (u32, u32, u32, u32) {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x, y) in pts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let bw = (max_x - min_x).max(8.0);
    let bh = (max_y - min_y).max(8.0);
    let pad_x = bw * 0.45;
    let pad_y = bh * 0.85;
    let x1 = (min_x - pad_x).round().max(0.0) as u32;
    let y1 = (min_y - pad_y).round().max(0.0) as u32;
    let x2 = ((max_x + pad_x).round().max(0.0) as u32).min(img_w).max(x1 + 2);
    let y2 = ((max_y + pad_y).round().max(0.0) as u32).min(img_h).max(y1 + 2);
    (x1, y1, x2, y2)
}

// ============================================================================
// Deterministic Content-Aware `--mock-models` Implementations
// ============================================================================

fn deterministic_unit_vec(seed_tag: &str, dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(dim);
    let mut counter = 0u32;
    while out.len() < dim {
        let mut h = Sha256::new();
        h.update(seed_tag.as_bytes());
        h.update(counter.to_le_bytes());
        let digest = h.finalize();
        for chunk in digest.chunks_exact(4) {
            if out.len() >= dim {
                break;
            }
            let u = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let val = (u as f64 / u32::MAX as f64) * 2.0 - 1.0;
            out.push(val as f32);
        }
        counter += 1;
    }
    l2_normalize(out)
}

fn build_mock_orthogonal_prototypes() -> Vec<Vec<f32>> {
    // Gram-Schmidt orthogonalization over 4 deterministic 512-D basis vectors
    let mut basis: Vec<Vec<f32>> = (0..4)
        .map(|i| deterministic_unit_vec(&format!("clip_cat_proto_{i}"), 512))
        .collect();
    for i in 0..4 {
        for j in 0..i {
            let dot: f32 = basis[i]
                .iter()
                .zip(basis[j].iter())
                .map(|(a, b)| a * b)
                .sum();
            let bj = basis[j].clone();
            for (v, &b) in basis[i].iter_mut().zip(bj.iter()) {
                *v -= dot * b;
            }
        }
        basis[i] = l2_normalize(std::mem::take(&mut basis[i]));
    }
    basis
}

fn mock_clip_visual_embedding(
    img: &DynamicImage,
    hint_name: &str,
    prototypes: &[Vec<f32>],
) -> Vec<f32> {
    let low = hint_name.to_ascii_lowercase();
    let small = img.resize_exact(16, 16, FilterType::Triangle).to_rgb8();

    let cat_idx = if ["portrait", "face", "model", "person", "headshot"]
        .iter()
        .any(|k| low.contains(k))
    {
        0
    } else if ["landscape", "mountain", "nature", "sea"]
        .iter()
        .any(|k| low.contains(k))
    {
        1
    } else if ["animal", "wildlife", "bird", "cat", "dog", "fox"]
        .iter()
        .any(|k| low.contains(k))
    {
        2
    } else if ["other", "object", "misc"]
        .iter()
        .any(|k| low.contains(k))
    {
        3
    } else {
        let mut sum_r = 0.0_f32;
        let mut sum_g = 0.0_f32;
        let mut sum_b = 0.0_f32;
        let mut sum_sq = 0.0_f32;
        let n = (16 * 16) as f32;
        for px in small.pixels() {
            let (r, g, b) = (
                px[0] as f32 / 255.0,
                px[1] as f32 / 255.0,
                px[2] as f32 / 255.0,
            );
            sum_r += r;
            sum_g += g;
            sum_b += b;
            let lum = 0.299 * r + 0.587 * g + 0.114 * b;
            sum_sq += lum * lum;
        }
        let (mr, mg, mb) = (sum_r / n, sum_g / n, sum_b / n);
        let ml = 0.299 * mr + 0.587 * mg + 0.114 * mb;
        let std_lum = (sum_sq / n - ml * ml).max(0.0).sqrt();

        if mr > mg * 1.12 && mr > mb * 1.20 {
            0
        } else if mb > mr * 1.12 || mg > mr * 1.12 {
            1
        } else if std_lum > 0.24 {
            2
        } else {
            3
        }
    };

    let raw_bytes = small.as_raw();
    let mut vis = vec![0.0_f32; 512];
    for (i, &byte_val) in raw_bytes.iter().enumerate() {
        let centered = (byte_val as f32 / 255.0) - 0.5;
        let slot1 = (i * 7 + 13) % 512;
        let slot2 = (i * 31 + 97) % 512;
        vis[slot1] += centered;
        vis[slot2] -= centered * 0.5;
    }
    let vis_norm = l2_normalize(vis);
    let proto = &prototypes[cat_idx];
    let combined: Vec<f32> = proto
        .iter()
        .zip(vis_norm.iter())
        .map(|(p, v)| 0.62 * p + 0.38 * v)
        .collect();
    l2_normalize(combined)
}

fn mock_dinov2_embedding(img: &DynamicImage) -> Vec<f32> {
    let gray = img.resize_exact(24, 16, FilterType::Triangle).to_luma8();
    let mut vec = Vec::with_capacity(384);
    for px in gray.pixels() {
        vec.push(px[0] as f32 / 255.0);
    }
    l2_normalize(vec)
}

fn mock_arcface_embedding(img: &DynamicImage, low_name: &str) -> Option<Vec<f32>> {
    let (w, h) = img.dimensions();
    if w < 16 || h < 16 {
        return None;
    }
    let crop = img.crop_imm(w / 4, h / 5, w / 2, (3 * h) / 5);
    let small = crop.resize_exact(16, 16, FilterType::Triangle).to_rgb8();

    // Reject uniform blank frames
    let mean = small.as_raw().iter().map(|&v| v as f32).sum::<f32>() / small.as_raw().len() as f32;
    let var = small
        .as_raw()
        .iter()
        .map(|&v| (v as f32 - mean).powi(2))
        .sum::<f32>()
        / small.as_raw().len() as f32;
    if var.sqrt() < 3.0 {
        return None;
    }

    let mut vis = vec![0.0_f32; 512];
    for (i, &b) in small.as_raw().iter().enumerate() {
        vis[(i * 11 + 5) % 512] += (b as f32 / 255.0) - 0.5;
    }
    let vis_emb = l2_normalize(vis);

    for tok in low_name.replace('-', "_").split('_') {
        if (tok.starts_with("person")
            || tok.starts_with("model")
            || tok.starts_with("faceid")
            || tok.starts_with("id"))
            && tok.len() > 2
        {
            let id_vec = deterministic_unit_vec(tok, 512);
            let merged: Vec<f32> = id_vec
                .iter()
                .zip(vis_emb.iter())
                .map(|(a, b)| 0.75 * a + 0.25 * b)
                .collect();
            return Some(l2_normalize(merged));
        }
    }

    Some(vis_emb)
}

fn mock_analyze_eyes(img: &DynamicImage, low_name: &str) -> EyeLandmarksResult {
    let (w, h) = img.dimensions();
    if w < 24 || h < 24 {
        return EyeLandmarksResult::default();
    }
    let (fx1, fy1, fx2, fy2) = (w / 4, h / 5, (3 * w) / 4, (4 * h) / 5);
    let fw = (fx2 - fx1).max(20);
    let fh = (fy2 - fy1).max(20);

    let left_bbox = (
        fx1 + (0.16 * fw as f32) as u32,
        fy1 + (0.28 * fh as f32) as u32,
        (fx1 + (0.44 * fw as f32) as u32).min(w),
        (fy1 + (0.48 * fh as f32) as u32).min(h),
    );
    let right_bbox = (
        fx1 + (0.56 * fw as f32) as u32,
        fy1 + (0.28 * fh as f32) as u32,
        (fx1 + (0.84 * fw as f32) as u32).min(w),
        (fy1 + (0.48 * fh as f32) as u32).min(h),
    );

    let ear = if ["blink", "closed", "ferme", "yeux_fermes"]
        .iter()
        .any(|k| low_name.contains(k))
    {
        0.11
    } else if ["open", "ouvert"].iter().any(|k| low_name.contains(k)) {
        0.29
    } else {
        0.27
    };

    let face_bbox_norm = bbox_to_norm((fx1, fy1, fx2, fy2), w, h);
    let left_eye_bbox_norm = bbox_to_norm(left_bbox, w, h);
    let right_eye_bbox_norm = bbox_to_norm(right_bbox, w, h);

    // Build deterministic normalized face contour, eyebrows, eyes, nose, and mouth landmarks
    let [fnx1, fny1, fnx2, fny2] = face_bbox_norm;
    let fcx = 0.5 * (fnx1 + fnx2);
    let fcy = 0.5 * (fny1 + fny2);
    let frx = 0.48 * (fnx2 - fnx1);
    let fry = 0.49 * (fny2 - fny1);
    let mut landmarks_norm = Vec::with_capacity(64);

    // Face oval (24 pts)
    for i in 0..24 {
        let angle = (i as f32 / 24.0) * std::f32::consts::TAU;
        landmarks_norm.push([
            (fcx + frx * angle.cos()).clamp(0.0, 1.0),
            (fcy + fry * angle.sin()).clamp(0.0, 1.0),
        ]);
    }

    // Eye contours (8 pts each, vertical opening reflects EAR)
    let eye_open_scale = (ear / 0.27_f32).clamp(0.25, 1.2);
    for eye_box in [left_eye_bbox_norm, right_eye_bbox_norm] {
        let ecx = 0.5 * (eye_box[0] + eye_box[2]);
        let ecy = 0.5 * (eye_box[1] + eye_box[3]);
        let erx = 0.36 * (eye_box[2] - eye_box[0]);
        let ery = 0.26 * (eye_box[3] - eye_box[1]) * eye_open_scale;
        for i in 0..8 {
            let angle = (i as f32 / 8.0) * std::f32::consts::TAU;
            landmarks_norm.push([
                (ecx + erx * angle.cos()).clamp(0.0, 1.0),
                (ecy + ery * angle.sin()).clamp(0.0, 1.0),
            ]);
        }
        // Eyebrow arc (5 pts)
        let brow_y = eye_box[1] - 0.18 * (eye_box[3] - eye_box[1]);
        for i in 0..5 {
            let t = i as f32 / 4.0;
            let bx = eye_box[0] + (eye_box[2] - eye_box[0]) * (0.1 + 0.8 * t);
            let arch = (std::f32::consts::PI * t).sin() * 0.03 * (fny2 - fny1);
            landmarks_norm.push([bx.clamp(0.0, 1.0), (brow_y - arch).clamp(0.0, 1.0)]);
        }
    }

    // Nose bridge and base (5 pts)
    let nose_top_y = fny1 + 0.36 * (fny2 - fny1);
    let nose_tip_y = fny1 + 0.62 * (fny2 - fny1);
    for i in 0..3 {
        let t = i as f32 / 2.0;
        landmarks_norm.push([fcx, (nose_top_y + (nose_tip_y - nose_top_y) * t).clamp(0.0, 1.0)]);
    }
    let nw = 0.08 * (fnx2 - fnx1);
    landmarks_norm.push([(fcx - nw).clamp(0.0, 1.0), (nose_tip_y + 0.02 * (fny2 - fny1)).clamp(0.0, 1.0)]);
    landmarks_norm.push([(fcx + nw).clamp(0.0, 1.0), (nose_tip_y + 0.02 * (fny2 - fny1)).clamp(0.0, 1.0)]);

    // Mouth contour (10 pts)
    let mcy = fny1 + 0.76 * (fny2 - fny1);
    let mrx = 0.22 * (fnx2 - fnx1);
    let mry = 0.05 * (fny2 - fny1);
    for i in 0..10 {
        let angle = (i as f32 / 10.0) * std::f32::consts::TAU;
        landmarks_norm.push([
            (fcx + mrx * angle.cos()).clamp(0.0, 1.0),
            (mcy + mry * angle.sin()).clamp(0.0, 1.0),
        ]);
    }

    EyeLandmarksResult {
        face_detected: true,
        left_eye_bbox: Some(left_bbox),
        right_eye_bbox: Some(right_bbox),
        left_ear: Some(ear),
        right_ear: Some(ear),
        mean_ear: Some(ear),
        landmarks_norm,
        face_bbox_norm: Some(face_bbox_norm),
        left_eye_bbox_norm: Some(left_eye_bbox_norm),
        right_eye_bbox_norm: Some(right_eye_bbox_norm),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_single_model_ram_guard_enforces_exclusivity() {
        let mgr = ModelsManager::new(ModelPathsConfig::default(), true);
        let clip_guard = mgr.acquire_clip().unwrap();
        assert_eq!(mgr.active_model_name(), Some("clip"));

        // Attempting to load DINOv2 while CLIP is still resident MUST fail
        let second = mgr.acquire_dinov2();
        assert!(matches!(
            second,
            Err(CullerError::SingleModelGuardViolation { .. })
        ));

        // Explicit drop releases the RAM slot immediately
        drop(clip_guard);
        assert_eq!(mgr.active_model_name(), None);

        let dino_guard = mgr.acquire_dinov2().unwrap();
        assert_eq!(mgr.active_model_name(), Some("dinov2"));
        drop(dino_guard);
    }

    #[test]
    fn test_ear_formula() {
        let open_eye = [
            (0.0, 0.0),
            (3.0, 2.5),
            (7.0, 2.5),
            (10.0, 0.0),
            (7.0, -2.5),
            (3.0, -2.5),
        ];
        let closed_eye = [
            (0.0, 0.0),
            (3.0, 0.4),
            (7.0, 0.4),
            (10.0, 0.0),
            (7.0, -0.4),
            (3.0, -0.4),
        ];
        assert!(compute_ear_from_6pts(&open_eye) > 0.40);
        assert!(compute_ear_from_6pts(&closed_eye) < 0.10);
    }
}
