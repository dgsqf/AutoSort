//! Phase 3 — Cluster Subjects & Poses (`cluster.rs`):
//! 1. Subject level: Pure-Rust HDBSCAN/DBSCAN density clustering + complete-linkage cohesion guard
//!    per category on L2 CLIP embeddings augmented with EXIF timestamp proximity -> `subject_01`, `subject_02`, `uncategorized`.
//! 2. Portrait refinement: Loads InsightFace (`buffalo_s`), extracts 512-D ArcFace identity embeddings
//!    ONLY on `portrait` photos, explicitly `drop(session)`, and refines portrait `subject_cluster_id`s.
//! 3. Pose / Quasi-duplicate level: Loads `DINOv2-small`, computes 384-D geometric embeddings + 64-bit DCT `pHash`
//!    ONLY on subjects with `>= 2` photos, explicitly `drop(session)`, and groups matching photos
//!    (high cosine similarity + low Hamming distance + short EXIF time delta) into pose groups.

use crate::color_grade::auto_neutral_grade;
use culler_core::{
    AppConfig, Category, ClusteringConfig, CullerError, PhotoRecord, PhotoStatus, PipelinePhase,
    Result, UNCLASSIFIED_CLUSTER_LABEL,
};
use culler_db::Database;
use culler_models::ModelsManager;
use image::{imageops::FilterType, DynamicImage};
use std::collections::{HashMap, VecDeque};
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Default)]
pub struct ClusterStats {
    pub total_photos: usize,
    pub subject_clusters: usize,
    pub noise_photos: usize,
    pub portraits_refined: usize,
    pub dinov2_encoded: usize,
    pub multi_photo_pose_groups: usize,
}

/// Computes a 64-bit DCT perceptual hash (`pHash`, 16 lowercase hex chars) matching `imagehash.phash`:
/// 1. Resize grayscale thumbnail to `32x32`
/// 2. Separable 2D Type-II DCT -> extract top-left `8x8` low-frequency block
/// 3. Threshold all 64 coefficients against the median of the 63 AC coefficients (excluding DC `[0, 0]`).
pub fn compute_phash_hex(img: &DynamicImage) -> String {
    let gray = img.resize_exact(32, 32, FilterType::Triangle).to_luma8();
    let mut pix = [[0.0_f32; 32]; 32];
    for y in 0..32 {
        for x in 0..32 {
            pix[y][x] = gray.get_pixel(x as u32, y as u32)[0] as f32;
        }
    }

    // Precompute 8x32 DCT-II basis matrix
    let mut cos_table = [[0.0_f32; 32]; 8];
    for u in 0..8 {
        for x in 0..32 {
            cos_table[u][x] = (((2 * x + 1) as f32 * u as f32 * PI) / 64.0).cos();
        }
    }

    // Row pass: 32 rows -> first 8 frequencies
    let mut row_dct = [[0.0_f32; 8]; 32];
    for y in 0..32 {
        for u in 0..8 {
            let mut sum = 0.0_f32;
            for x in 0..32 {
                sum += pix[y][x] * cos_table[u][x];
            }
            row_dct[y][u] = sum;
        }
    }

    // Column pass: first 8 vertical frequencies -> 8x8 low-frequency DCT block
    let mut dct_8x8 = [0.0_f32; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0_f32;
            for y in 0..32 {
                sum += row_dct[y][u] * cos_table[v][y];
            }
            dct_8x8[v * 8 + u] = sum;
        }
    }

    let mut ac_coeffs: Vec<f32> = dct_8x8[1..].to_vec();
    ac_coeffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = ac_coeffs[ac_coeffs.len() / 2];

    let mut bits: u64 = 0;
    for &c in &dct_8x8 {
        bits = (bits << 1) | if c > median { 1 } else { 0 };
    }
    format!("{bits:016x}")
}

/// Returns the Hamming distance (`0..=64`) between two 16-char hexadecimal `pHash` strings.
pub fn phash_hamming_distance(hex_a: Option<&str>, hex_b: Option<&str>) -> u32 {
    let (Some(a), Some(b)) = (hex_a, hex_b) else {
        return 64;
    };
    let (Ok(va), Ok(vb)) = (u64::from_str_radix(a, 16), u64::from_str_radix(b, 16)) else {
        return 64;
    };
    (va ^ vb).count_ones()
}

fn pairwise_euclidean_dist_sq(features: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let n = features.len();
    let mut dist_sq = vec![vec![0.0_f32; n]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d2: f32 = features[i]
                .iter()
                .zip(features[j].iter())
                .map(|(a, b)| {
                    let diff = a - b;
                    diff * diff
                })
                .sum();
            let clamped = d2.max(0.0);
            dist_sq[i][j] = clamped;
            dist_sq[j][i] = clamped;
        }
    }
    dist_sq
}

/// Complete-linkage hierarchical clustering preventing transitive chaining (`A~B, B~C => A~C`):
/// two clusters merge if and only if EVERY cross-pair `(u, v)` satisfies `valid_pair[u][v]`.
pub fn complete_linkage_groups(
    n: usize,
    valid_pair: &[Vec<bool>],
    sim_matrix: &[Vec<f32>],
) -> Vec<Vec<usize>> {
    if n == 0 {
        return Vec::new();
    }
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();

    while clusters.len() > 1 {
        let mut best_score = f32::NEG_INFINITY;
        let mut best_pair: Option<(usize, usize)> = None;

        for i in 0..clusters.len() {
            for j in (i + 1)..clusters.len() {
                let mut all_valid = true;
                let mut min_sim = f32::INFINITY;
                'outer: for &u in &clusters[i] {
                    for &v in &clusters[j] {
                        if !valid_pair[u][v] {
                            all_valid = false;
                            break 'outer;
                        }
                        min_sim = min_sim.min(sim_matrix[u][v]);
                    }
                }
                if all_valid && min_sim > best_score {
                    best_score = min_sim;
                    best_pair = Some((i, j));
                }
            }
        }

        let Some((i, j)) = best_pair else {
            break;
        };
        let mut cj = clusters.remove(j);
        clusters[i].append(&mut cj);
    }

    clusters
}

/// Pure-Rust HDBSCAN/DBSCAN density clustering over mutual-reachability & epsilon-core graph
/// followed by a complete-linkage maximum-diameter cohesion guard (`subject_max_euclidean_distance`).
pub fn run_density_clustering(features: &[Vec<f32>], cfg: &ClusteringConfig) -> Vec<i32> {
    let n = features.len();
    if n < cfg.min_cluster_size {
        return vec![-1; n];
    }

    let eff_min_samples = cfg.min_samples.min(n).max(2);
    let eps = cfg.subject_max_euclidean_distance;
    let eps_sq = eps * eps;
    let dist_sq = pairwise_euclidean_dist_sq(features);

    // 1. Core distances `core_k(x)` (k = eff_min_samples) for HDBSCAN mutual reachability
    let mut core_dist_sq = vec![0.0_f32; n];
    for i in 0..n {
        let mut row = dist_sq[i].clone();
        row.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        core_dist_sq[i] = row[eff_min_samples - 1];
    }

    // Mutual reachability distance squared: `max(core_sq[i], core_sq[j], dist_sq[i][j])`
    // Extract density-connected components bounded by `eps_sq` (equivalent to HDBSCAN flat cut at `eps`
    // with automatic fallback to epsilon-DBSCAN on small homogeneous 2..5 photo scenes).
    let mut raw_labels = dbscan_on_matrix(&dist_sq, &core_dist_sq, eps_sq, eff_min_samples, true);
    if !raw_labels.iter().any(|&l| l >= 0) {
        raw_labels = dbscan_on_matrix(&dist_sq, &core_dist_sq, eps_sq, eff_min_samples, false);
    }

    // 2. Enforce cluster diameter cohesion (anti-chaining complete-linkage refinement)
    enforce_cluster_cohesion(&dist_sq, &raw_labels, eps_sq, cfg.min_cluster_size)
}

fn dbscan_on_matrix(
    dist_sq: &[Vec<f32>],
    core_dist_sq: &[f32],
    eps_sq: f32,
    min_samples: usize,
    use_mutual_reachability: bool,
) -> Vec<i32> {
    let n = dist_sq.len();
    let edge_ok = |i: usize, j: usize| -> bool {
        if i == j {
            return true;
        }
        let d2 = if use_mutual_reachability {
            dist_sq[i][j].max(core_dist_sq[i]).max(core_dist_sq[j])
        } else {
            dist_sq[i][j]
        };
        d2 <= eps_sq
    };

    let mut is_core = vec![false; n];
    for i in 0..n {
        let cnt = (0..n).filter(|&j| edge_ok(i, j)).count();
        is_core[i] = cnt >= min_samples;
    }

    let mut labels = vec![-1_i32; n];
    let mut visited = vec![false; n];
    let mut next_cluster = 0_i32;

    for i in 0..n {
        if visited[i] || !is_core[i] {
            continue;
        }
        visited[i] = true;
        labels[i] = next_cluster;
        let mut queue = VecDeque::new();
        for j in 0..n {
            if edge_ok(i, j) {
                queue.push_back(j);
            }
        }

        while let Some(curr) = queue.pop_front() {
            if !visited[curr] {
                visited[curr] = true;
                if is_core[curr] {
                    for ext in 0..n {
                        if !visited[ext] && edge_ok(curr, ext) {
                            queue.push_back(ext);
                        }
                    }
                }
            }
            if labels[curr] == -1 {
                labels[curr] = next_cluster;
            }
        }
        next_cluster += 1;
    }

    labels
}

fn enforce_cluster_cohesion(
    dist_sq: &[Vec<f32>],
    labels: &[i32],
    max_dist_sq: f32,
    min_cluster_size: usize,
) -> Vec<i32> {
    let n = labels.len();
    let mut refined = vec![-1_i32; n];
    let mut by_lbl: HashMap<i32, Vec<usize>> = HashMap::new();
    for (idx, &lbl) in labels.iter().enumerate() {
        if lbl >= 0 {
            by_lbl.entry(lbl).or_default().push(idx);
        }
    }

    let mut sorted_lbls: Vec<i32> = by_lbl.keys().copied().collect();
    sorted_lbls.sort();

    let mut next_id = 0_i32;
    for lbl in sorted_lbls {
        let members = &by_lbl[&lbl];
        if members.len() < min_cluster_size {
            continue;
        }
        let m = members.len();
        let mut max_sub = 0.0_f32;
        for i in 0..m {
            for j in (i + 1)..m {
                max_sub = max_sub.max(dist_sq[members[i]][members[j]]);
            }
        }

        if max_sub <= max_dist_sq {
            for &idx in members {
                refined[idx] = next_id;
            }
            next_id += 1;
            continue;
        }

        let mut valid = vec![vec![false; m]; m];
        let mut sim = vec![vec![0.0_f32; m]; m];
        for i in 0..m {
            valid[i][i] = true;
            for j in (i + 1)..m {
                let d2 = dist_sq[members[i]][members[j]];
                let ok = d2 <= max_dist_sq;
                valid[i][j] = ok;
                valid[j][i] = ok;
                sim[i][j] = -d2;
                sim[j][i] = -d2;
            }
        }

        for grp in complete_linkage_groups(m, &valid, &sim) {
            if grp.len() >= min_cluster_size {
                for sub_i in grp {
                    refined[members[sub_i]] = next_id;
                }
                next_id += 1;
            }
        }
    }

    refined
}

fn build_subject_features<'a>(
    photos: &'a [&'a PhotoRecord],
    clip_map: &HashMap<i64, Vec<f32>>,
    cfg: &ClusteringConfig,
) -> (Vec<&'a PhotoRecord>, Vec<Vec<f32>>) {
    let valid_photos: Vec<&PhotoRecord> = photos
        .iter()
        .copied()
        .filter(|p| clip_map.contains_key(&p.id))
        .collect();
    if valid_photos.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let ts: Vec<f64> = valid_photos
        .iter()
        .map(|p| p.captured_at.unwrap_or(0.0))
        .collect();
    let t_min = ts.iter().copied().fold(f64::INFINITY, f64::min);
    let t_max = ts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let has_span = (t_max - t_min) > 0.0 && cfg.temporal_window_seconds > 0.0;

    let mut features = Vec::with_capacity(valid_photos.len());
    for (idx, p) in valid_photos.iter().enumerate() {
        let mut vec = clip_map[&p.id].clone();
        let t_feat = if has_span {
            let rel = (ts[idx] - t_min) / cfg.temporal_window_seconds;
            (rel.asinh() as f32) * cfg.temporal_feature_weight
        } else {
            0.0
        };
        vec.push(t_feat);
        features.push(vec);
    }

    (valid_photos, features)
}

fn refine_portraits_with_arcface(
    portraits: &[&PhotoRecord],
    initial_labels: &HashMap<i64, String>,
    arcface_map: &HashMap<i64, Vec<f32>>,
    cfg: &ClusteringConfig,
) -> HashMap<i64, String> {
    let with_face: Vec<&PhotoRecord> = portraits
        .iter()
        .copied()
        .filter(|p| arcface_map.contains_key(&p.id))
        .collect();
    let without_face: Vec<&PhotoRecord> = portraits
        .iter()
        .copied()
        .filter(|p| !arcface_map.contains_key(&p.id))
        .collect();

    if with_face.is_empty() {
        return initial_labels.clone();
    }

    let n = with_face.len();
    let mut valid_pair = vec![vec![false; n]; n];
    let mut sim_matrix = vec![vec![0.0_f32; n]; n];
    for i in 0..n {
        valid_pair[i][i] = true;
        sim_matrix[i][i] = 1.0;
        let vi = &arcface_map[&with_face[i].id];
        for j in (i + 1)..n {
            let vj = &arcface_map[&with_face[j].id];
            let cos: f32 = vi.iter().zip(vj.iter()).map(|(a, b)| a * b).sum();
            sim_matrix[i][j] = cos;
            sim_matrix[j][i] = cos;
            if cos >= cfg.arcface_cosine_threshold {
                valid_pair[i][j] = true;
                valid_pair[j][i] = true;
            }
        }
    }

    let mut comps = complete_linkage_groups(n, &valid_pair, &sim_matrix);
    comps.sort_by(|a, b| {
        let ta = a
            .iter()
            .map(|&i| with_face[i].captured_at.unwrap_or(0.0))
            .fold(f64::INFINITY, f64::min);
        let tb = b
            .iter()
            .map(|&i| with_face[i].captured_at.unwrap_or(0.0))
            .fold(f64::INFINITY, f64::min);
        ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut refined = HashMap::with_capacity(portraits.len());
    let mut cluster_counter = 0usize;

    for comp in comps {
        if comp.len() >= cfg.min_cluster_size {
            cluster_counter += 1;
            let lbl = format!("subject_{cluster_counter:02}");
            for idx in comp {
                refined.insert(with_face[idx].id, lbl.clone());
            }
        } else {
            refined.insert(with_face[comp[0]].id, UNCLASSIFIED_CLUSTER_LABEL.to_string());
        }
    }

    let mut noface_by_init: HashMap<String, Vec<&PhotoRecord>> = HashMap::new();
    for p in without_face {
        let key = initial_labels
            .get(&p.id)
            .cloned()
            .unwrap_or_else(|| UNCLASSIFIED_CLUSTER_LABEL.to_string());
        noface_by_init.entry(key).or_default().push(p);
    }

    let mut keys: Vec<String> = noface_by_init.keys().cloned().collect();
    keys.sort();
    for k in keys {
        let grp = &noface_by_init[&k];
        if k != UNCLASSIFIED_CLUSTER_LABEL && grp.len() >= cfg.min_cluster_size {
            cluster_counter += 1;
            let lbl = format!("subject_{cluster_counter:02}");
            for p in grp {
                refined.insert(p.id, lbl.clone());
            }
        } else {
            for p in grp {
                refined.insert(p.id, UNCLASSIFIED_CLUSTER_LABEL.to_string());
            }
        }
    }

    refined
}

pub fn run_cluster_phase(
    photoshoot_id: i64,
    db: &Database,
    models_manager: &ModelsManager,
    config: &AppConfig,
    cancel_token: &AtomicBool,
    mut on_progress: impl FnMut(PipelinePhase, usize, usize, &str, Option<String>),
) -> Result<ClusterStats> {
    let mut stats = ClusterStats::default();
    let photos = db.list_photos(
        photoshoot_id,
        Some(&[
            PhotoStatus::Classified,
            PhotoStatus::Clustered,
            PhotoStatus::Scored,
            PhotoStatus::Exported,
        ]),
        true,
    )?;
    if photos.is_empty() {
        return Ok(stats);
    }

    stats.total_photos = photos.len();
    let all_ids: Vec<i64> = photos.iter().map(|p| p.id).collect();
    let clip_map = db.get_embeddings_map(&all_ids, "clip")?;

    let mut by_category: HashMap<Category, Vec<&PhotoRecord>> = HashMap::new();
    for p in &photos {
        let cat = p.photo_type.unwrap_or(Category::Other);
        by_category.entry(cat).or_default().push(p);
    }

    // -------------------------------------------------------------------------
    // Step 3.1: Subject-level HDBSCAN/DBSCAN per category (0 ONNX models in RAM)
    // -------------------------------------------------------------------------
    let mut subject_assignments: HashMap<i64, String> = HashMap::with_capacity(photos.len());

    for cat in Category::ALL {
        let Some(cat_photos) = by_category.get(&cat) else {
            continue;
        };
        let (valid_photos, features) =
            build_subject_features(cat_photos, &clip_map, &config.clustering);
        let raw_labels = run_density_clustering(&features, &config.clustering);

        let mut label_members: HashMap<i32, Vec<&PhotoRecord>> = HashMap::new();
        for (&p, &lbl) in valid_photos.iter().zip(raw_labels.iter()) {
            if lbl >= 0 {
                label_members.entry(lbl).or_default().push(p);
            }
        }

        let mut positive_lbls: Vec<i32> = label_members.keys().copied().collect();
        positive_lbls.sort_by(|a, b| {
            let ta = label_members[a]
                .iter()
                .map(|m| m.captured_at.unwrap_or(0.0))
                .fold(f64::INFINITY, f64::min);
            let tb = label_members[b]
                .iter()
                .map(|m| m.captured_at.unwrap_or(0.0))
                .fold(f64::INFINITY, f64::min);
            ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
        });

        let remap: HashMap<i32, String> = positive_lbls
            .into_iter()
            .enumerate()
            .map(|(i, old)| (old, format!("subject_{:02}", i + 1)))
            .collect();

        for (&p, &lbl) in valid_photos.iter().zip(raw_labels.iter()) {
            let assigned = if lbl < 0 {
                UNCLASSIFIED_CLUSTER_LABEL.to_string()
            } else {
                remap[&lbl].clone()
            };
            subject_assignments.insert(p.id, assigned);
        }
        for p in cat_photos {
            subject_assignments
                .entry(p.id)
                .or_insert_with(|| UNCLASSIFIED_CLUSTER_LABEL.to_string());
        }
    }

    // -------------------------------------------------------------------------
    // Step 3.2: Portrait identity refinement via InsightFace (`buffalo_s`)
    // -------------------------------------------------------------------------
    if let Some(portraits) = by_category.get(&Category::Portrait) {
        let portrait_ids: Vec<i64> = portraits.iter().map(|p| p.id).collect();
        let mut arcface_map = db.get_embeddings_map(&portrait_ids, "arcface")?;
        let missing: Vec<&PhotoRecord> = portraits
            .iter()
            .copied()
            .filter(|p| !arcface_map.contains_key(&p.id))
            .collect();

        if !missing.is_empty() {
            let mut new_rows: Vec<(i64, &str, Vec<f32>)> = Vec::new();
            {
                let mut insightface = models_manager.acquire_insightface()?;
                for (idx, p) in missing.iter().enumerate() {
                    if cancel_token.load(Ordering::Relaxed) {
                        drop(insightface);
                        return Err(CullerError::Cancelled);
                    }
                    let raw_name = p.filename();
                    on_progress(
                        PipelinePhase::Cluster,
                        idx + 1,
                        missing.len(),
                        &format!("InsightFace: {raw_name}"),
                        None,
                    );
                    if let Some(tp) = p.thumb_path.as_deref() {
                        if let Ok(img) = image::open(tp) {
                            if let Some(face_emb) =
                                insightface.extract_face_embedding(&img, &raw_name)?
                            {
                                arcface_map.insert(p.id, face_emb.clone());
                                new_rows.push((p.id, "arcface", face_emb));
                            }
                        }
                    }
                }
                // Explicitly release InsightFace ONNX sessions from RAM
                drop(insightface);
            }
            db.save_embeddings_batch(&new_rows)?;
        }

        let refined = refine_portraits_with_arcface(
            portraits,
            &subject_assignments,
            &arcface_map,
            &config.clustering,
        );
        stats.portraits_refined = arcface_map.len();
        subject_assignments.extend(refined);
    }

    // -------------------------------------------------------------------------
    // Step 3.3: Pose / Quasi-duplicate level via DINOv2-small + 64-bit DCT pHash
    // Run DINOv2 ONLY on subject groups containing >= 2 photos!
    // -------------------------------------------------------------------------
    let mut clusters_map: HashMap<(Category, String), Vec<&PhotoRecord>> = HashMap::new();
    for p in &photos {
        let cat = p.photo_type.unwrap_or(Category::Other);
        let subj = subject_assignments
            .get(&p.id)
            .cloned()
            .unwrap_or_else(|| UNCLASSIFIED_CLUSTER_LABEL.to_string());
        if subj == UNCLASSIFIED_CLUSTER_LABEL {
            stats.noise_photos += 1;
        }
        clusters_map.entry((cat, subj)).or_default().push(p);
    }
    stats.subject_clusters = clusters_map
        .keys()
        .filter(|(_, s)| s != UNCLASSIFIED_CLUSTER_LABEL)
        .count();

    let mut phash_map: HashMap<i64, Option<String>> = HashMap::with_capacity(photos.len());
    for p in &photos {
        if let Some(existing_ph) = &p.phash {
            phash_map.insert(p.id, Some(existing_ph.clone()));
        } else if let Some(tp) = p.thumb_path.as_deref() {
            let ph = image::open(tp)
                .ok()
                .map(|im| compute_phash_hex(&im));
            phash_map.insert(p.id, ph);
        } else {
            phash_map.insert(p.id, None);
        }
    }

    let candidate_photos: Vec<&PhotoRecord> = clusters_map
        .iter()
        .filter(|((_, subj), members)| subj != UNCLASSIFIED_CLUSTER_LABEL && members.len() >= 2)
        .flat_map(|(_, members)| members.iter().copied())
        .collect();

    let mut dinov2_map: HashMap<i64, Vec<f32>> = HashMap::new();
    if !candidate_photos.is_empty() {
        let cand_ids: Vec<i64> = candidate_photos.iter().map(|p| p.id).collect();
        dinov2_map = db.get_embeddings_map(&cand_ids, "dinov2")?;
        let missing_dino: Vec<&PhotoRecord> = candidate_photos
            .into_iter()
            .filter(|p| !dinov2_map.contains_key(&p.id))
            .collect();

        if !missing_dino.is_empty() {
            let mut new_dino_rows: Vec<(i64, &str, Vec<f32>)> = Vec::new();
            {
                let mut dinov2 = models_manager.acquire_dinov2()?;
                for (idx, p) in missing_dino.iter().enumerate() {
                    if cancel_token.load(Ordering::Relaxed) {
                        drop(dinov2);
                        return Err(CullerError::Cancelled);
                    }
                    let raw_name = p.filename();
                    on_progress(
                        PipelinePhase::Cluster,
                        idx + 1,
                        missing_dino.len(),
                        &format!("DINOv2: {raw_name}"),
                        None,
                    );
                    if let Some(tp) = p.thumb_path.as_deref() {
                        if let Ok(img) = image::open(tp) {
                            let img = if config.scoring.enable_auto_neutral_grade_for_embeddings {
                                DynamicImage::ImageRgb8(auto_neutral_grade(&img.to_rgb8()))
                            } else {
                                img
                            };
                            let emb = dinov2.encode(&img)?;
                            dinov2_map.insert(p.id, emb.clone());
                            new_dino_rows.push((p.id, "dinov2", emb));
                            stats.dinov2_encoded += 1;
                        }
                    }
                }
                // Explicitly release DINOv2 ONNX session from RAM
                drop(dinov2);
            }
            db.save_embeddings_batch(&new_dino_rows)?;
        }
    }

    let ccfg = &config.clustering;
    let mut duplicate_assignments: HashMap<i64, String> = HashMap::with_capacity(photos.len());

    let mut cluster_keys: Vec<(Category, String)> = clusters_map.keys().cloned().collect();
    cluster_keys.sort_by(|a, b| (a.0.as_str(), &a.1).cmp(&(b.0.as_str(), &b.1)));

    for (cat, subj) in cluster_keys {
        let members = &clusters_map[&(cat, subj.clone())];
        if subj == UNCLASSIFIED_CLUSTER_LABEL || members.len() < 2 {
            for p in members {
                duplicate_assignments
                    .insert(p.id, format!("{}_{}_single_{:04}", cat.as_str(), subj, p.id));
            }
            continue;
        }

        let n = members.len();
        let mut valid_pair = vec![vec![false; n]; n];
        let mut sim_matrix = vec![vec![0.0_f32; n]; n];

        for i in 0..n {
            valid_pair[i][i] = true;
            sim_matrix[i][i] = 1.0;
            let Some(vi) = dinov2_map.get(&members[i].id) else {
                continue;
            };
            for j in (i + 1)..n {
                let Some(vj) = dinov2_map.get(&members[j].id) else {
                    continue;
                };
                let cos_sim: f32 = vi.iter().zip(vj.iter()).map(|(a, b)| a * b).sum();
                let hamming = phash_hamming_distance(
                    phash_map.get(&members[i].id).and_then(|o| o.as_deref()),
                    phash_map.get(&members[j].id).and_then(|o| o.as_deref()),
                );
                let time_ok = match (members[i].captured_at, members[j].captured_at) {
                    (Some(ta), Some(tb)) => (ta - tb).abs() <= ccfg.burst_max_time_delta_seconds,
                    _ => true,
                };

                sim_matrix[i][j] = cos_sim;
                sim_matrix[j][i] = cos_sim;
                if cos_sim >= ccfg.dinov2_cosine_threshold
                    && hamming <= ccfg.phash_max_hamming_distance
                    && time_ok
                {
                    valid_pair[i][j] = true;
                    valid_pair[j][i] = true;
                }
            }
        }

        let mut comps = complete_linkage_groups(n, &valid_pair, &sim_matrix);
        comps.sort_by(|a, b| {
            let ta = a
                .iter()
                .map(|&i| members[i].captured_at.unwrap_or(0.0))
                .fold(f64::INFINITY, f64::min);
            let tb = b
                .iter()
                .map(|&i| members[i].captured_at.unwrap_or(0.0))
                .fold(f64::INFINITY, f64::min);
            ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
        });

        for (grp_idx, comp) in comps.into_iter().enumerate() {
            let grp_id = format!("{}_{}_pose_{:02}", cat.as_str(), subj, grp_idx + 1);
            if comp.len() >= 2 {
                stats.multi_photo_pose_groups += 1;
            }
            for m_idx in comp {
                duplicate_assignments.insert(members[m_idx].id, grp_id.clone());
            }
        }
    }

    let updates: Vec<(i64, String, String, Option<String>)> = photos
        .iter()
        .map(|p| {
            (
                p.id,
                subject_assignments[&p.id].clone(),
                duplicate_assignments[&p.id].clone(),
                phash_map.get(&p.id).cloned().flatten(),
            )
        })
        .collect();

    db.update_clusters_batch(&updates)?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_density_clustering_separates_distinct_subjects() {
        let cfg = ClusteringConfig::default();
        // Two tight clusters far apart + 1 outlier noise point
        let features = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.99, 0.05, 0.0, 0.01],
            vec![0.0, 1.0, 0.0, 0.5],
            vec![0.04, 0.99, 0.0, 0.52],
            vec![0.0, 0.0, 1.0, 2.0],
        ];
        let labels = run_density_clustering(&features, &cfg);
        assert_eq!(labels[0], labels[1]);
        assert!(labels[0] >= 0);
        assert_eq!(labels[2], labels[3]);
        assert!(labels[2] >= 0);
        assert_ne!(labels[0], labels[2]);
        assert_eq!(labels[4], -1);
    }

    #[test]
    fn test_phash_identical_vs_inverted() {
        let mut img_a = image::RgbImage::new(64, 64);
        let mut img_b = image::RgbImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let v = if x < 32 { 220u8 } else { 30u8 };
                img_a.put_pixel(x, y, image::Rgb([v, v, v]));
                img_b.put_pixel(x, y, image::Rgb([255 - v, 255 - v, 255 - v]));
            }
        }
        let ha = compute_phash_hex(&DynamicImage::ImageRgb8(img_a.clone()));
        let ha2 = compute_phash_hex(&DynamicImage::ImageRgb8(img_a));
        let hb = compute_phash_hex(&DynamicImage::ImageRgb8(img_b));
        assert_eq!(phash_hamming_distance(Some(&ha), Some(&ha2)), 0);
        assert!(phash_hamming_distance(Some(&ha), Some(&hb)) >= 16);
    }
}
