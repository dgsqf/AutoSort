//! SQLite persistence layer (`rusqlite`) + IEEE-754 `f32` BLOB embedding serialization,
//! relational `photoshoots` / `subjects` / `poses` / `photos` / `embeddings` tables,
//! and automatic pose-winner & cover-photo re-election on manual edits/rejections.

use chrono::Utc;
use culler_core::{
    Category, CategoryCountSummary, CullerError, ExifMetadata, PhotoRecord, PhotoStatus,
    PhotoshootCategoriesOverview, PhotoshootRecord, PhotoshootSources, PhotoshootStatus,
    PoseRecord, PoseWithPhotos, Result, SubjectDetailView, SubjectRecord,
    UNCLASSIFIED_CLUSTER_LABEL,
};
use rusqlite::{params, params_from_iter, Connection, OptionalExtension, Row, Transaction};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

const SCHEMA_SQL: &str = r#"
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS photoshoots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at REAL NOT NULL,
    source_paths_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'draft',
    cover_photo_id INTEGER,
    out_dir TEXT NOT NULL DEFAULT './out',
    needs_sync INTEGER NOT NULL DEFAULT 0,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS subjects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photoshoot_id INTEGER NOT NULL,
    cluster_key TEXT NOT NULL,
    category TEXT NOT NULL,
    name TEXT NOT NULL,
    cover_photo_id INTEGER,
    sort_order INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (photoshoot_id) REFERENCES photoshoots(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_subjects_photoshoot_cat ON subjects(photoshoot_id, category);

CREATE TABLE IF NOT EXISTS poses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photoshoot_id INTEGER NOT NULL,
    subject_id INTEGER NOT NULL,
    group_key TEXT NOT NULL,
    name TEXT NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (photoshoot_id) REFERENCES photoshoots(id) ON DELETE CASCADE,
    FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_poses_subject ON poses(subject_id, sort_order);

CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photoshoot_id INTEGER NOT NULL,
    subject_id INTEGER,
    pose_id INTEGER,
    filepath TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    captured_at REAL,
    exif_json TEXT NOT NULL DEFAULT '{}',
    thumb_path TEXT,
    photo_type TEXT,
    type_confidence REAL,
    subject_cluster_id TEXT,
    duplicate_group_id TEXT,
    phash TEXT,
    sharpness_global REAL,
    sharpness_eyes REAL,
    ear_score REAL,
    exposure_score REAL,
    highlight_clip_ratio REAL DEFAULT 0.0,
    shadow_clip_ratio REAL DEFAULT 0.0,
    final_score REAL,
    rank_in_pose INTEGER,
    xmp_rating INTEGER,
    manual_rating INTEGER,
    is_rejected INTEGER NOT NULL DEFAULT 0,
    face_mesh_json TEXT,
    status TEXT NOT NULL DEFAULT 'ingested',
    UNIQUE(photoshoot_id, filepath),
    FOREIGN KEY (photoshoot_id) REFERENCES photoshoots(id) ON DELETE CASCADE,
    FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE SET NULL,
    FOREIGN KEY (pose_id) REFERENCES poses(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_photos_file_hash ON photos(file_hash);
CREATE INDEX IF NOT EXISTS idx_photos_status ON photos(photoshoot_id, status);
CREATE INDEX IF NOT EXISTS idx_photos_photoshoot_cat ON photos(photoshoot_id, photo_type, is_rejected);
CREATE INDEX IF NOT EXISTS idx_photos_subject_id ON photos(subject_id);
CREATE INDEX IF NOT EXISTS idx_photos_pose_id ON photos(pose_id);

CREATE TABLE IF NOT EXISTS embeddings (
    photo_id INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    vector BLOB NOT NULL,
    dim INTEGER NOT NULL,
    PRIMARY KEY (photo_id, model_name),
    FOREIGN KEY (photo_id) REFERENCES photos(id) ON DELETE CASCADE
);
"#;

/// Serializes an `f32` embedding slice into little-endian bytes for SQLite `BLOB` storage.
pub fn serialize_f32_vector(vec: &[f32]) -> (Vec<u8>, usize) {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    (bytes, vec.len())
}

/// Deserializes a little-endian `f32` SQLite `BLOB` back into `Vec<f32>` with dimension validation.
pub fn deserialize_f32_vector(blob: &[u8], expected_dim: Option<usize>) -> Result<Vec<f32>> {
    if blob.len() % 4 != 0 {
        return Err(CullerError::Database(format!(
            "Corrupt embedding BLOB byte length {} (not divisible by 4)",
            blob.len()
        )));
    }
    let dim = blob.len() / 4;
    if let Some(expected) = expected_dim {
        if dim != expected {
            return Err(CullerError::Database(format!(
                "Embedding dimension mismatch: expected {expected}, got {dim}"
            )));
        }
    }
    let mut out = Vec::with_capacity(dim);
    for chunk in blob.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Sanitizes an editable subject/pose name into a safe cross-platform directory name.
pub fn sanitize_folder_name(name: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.trim().chars() {
        if matches!(
            ch,
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' | '\0'..='\x1f'
        ) {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    let trimmed = out.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn humanize_cluster_key(cluster_key: &str) -> String {
    if cluster_key == UNCLASSIFIED_CLUSTER_LABEL {
        return "Uncategorized".to_string();
    }
    if let Some(rest) = cluster_key.strip_prefix("subject_") {
        if let Ok(num) = rest.parse::<u32>() {
            return format!("Subject {num}");
        }
    }
    cluster_key.replace('_', " ")
}

fn db_err(e: rusqlite::Error) -> CullerError {
    CullerError::Database(e.to_string())
}

#[derive(Debug, Clone)]
pub struct ScoreUpdateRow {
    pub photo_id: i64,
    pub sharpness_global: f32,
    pub sharpness_eyes: Option<f32>,
    pub ear_score: Option<f32>,
    pub exposure_score: f32,
    pub highlight_clip_ratio: f32,
    pub shadow_clip_ratio: f32,
    pub final_score: f32,
    pub rank_in_pose: i32,
    pub xmp_rating: i32,
    pub face_mesh_json: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Database {
    db_path: PathBuf,
}

impl Database {
    /// Opens or creates the SQLite database at `db_path` and runs all schema migrations.
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let db = Self { db_path };
        db.init_schema()?;
        Ok(db)
    }

    pub fn path(&self) -> &Path {
        &self.db_path
    }

    fn connect(&self) -> Result<Connection> {
        let conn = Connection::open(&self.db_path).map_err(db_err)?;
        conn.busy_timeout(std::time::Duration::from_secs(30))
            .map_err(db_err)?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")
            .map_err(db_err)?;
        Ok(conn)
    }

    pub fn init_schema(&self) -> Result<()> {
        let conn = self.connect()?;
        conn.execute_batch(SCHEMA_SQL).map_err(db_err)?;

        // Soft additive column checks for forward-compatible schema evolution
        let existing_photo_cols: HashSet<String> = {
            let mut stmt = conn
                .prepare("PRAGMA table_info(photos)")
                .map_err(db_err)?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(1))
                .map_err(db_err)?;
            rows.filter_map(|r| r.ok()).collect()
        };

        let migrations = [
            ("thumb_path", "ALTER TABLE photos ADD COLUMN thumb_path TEXT;"),
            ("manual_rating", "ALTER TABLE photos ADD COLUMN manual_rating INTEGER;"),
            (
                "is_rejected",
                "ALTER TABLE photos ADD COLUMN is_rejected INTEGER NOT NULL DEFAULT 0;",
            ),
            (
                "rank_in_pose",
                "ALTER TABLE photos ADD COLUMN rank_in_pose INTEGER;",
            ),
            (
                "highlight_clip_ratio",
                "ALTER TABLE photos ADD COLUMN highlight_clip_ratio REAL DEFAULT 0.0;",
            ),
            (
                "shadow_clip_ratio",
                "ALTER TABLE photos ADD COLUMN shadow_clip_ratio REAL DEFAULT 0.0;",
            ),
            (
                "face_mesh_json",
                "ALTER TABLE photos ADD COLUMN face_mesh_json TEXT;",
            ),
        ];

        for (col, ddl) in migrations {
            if !existing_photo_cols.contains(col) {
                conn.execute_batch(ddl).map_err(db_err)?;
            }
        }

        let existing_shoot_cols: HashSet<String> = {
            let mut stmt = conn
                .prepare("PRAGMA table_info(photoshoots)")
                .map_err(db_err)?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(1))
                .map_err(db_err)?;
            rows.filter_map(|r| r.ok()).collect()
        };
        if !existing_shoot_cols.contains("source_paths_json")
            && existing_shoot_cols.contains("sources_json")
        {
            conn.execute_batch(
                "ALTER TABLE photoshoots ADD COLUMN source_paths_json TEXT NOT NULL DEFAULT '{}';
                 UPDATE photoshoots SET source_paths_json = sources_json;",
            )
            .map_err(db_err)?;
        }

        Ok(())
    }

    // =========================================================================
    // Photoshoots CRUD
    // =========================================================================

    pub fn create_photoshoot(
        &self,
        name: &str,
        sources: &PhotoshootSources,
        out_dir: Option<&Path>,
    ) -> Result<PhotoshootRecord> {
        let now = Utc::now().timestamp_millis() as f64 / 1000.0;
        let clean_name = if name.trim().is_empty() {
            format!("Photoshoot {}", Utc::now().format("%Y-%m-%d %H:%M"))
        } else {
            name.trim().to_string()
        };
        let slug = sanitize_folder_name(&clean_name, "photoshoot").replace(' ', "_");
        let resolved_out = out_dir
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| culler_core::default_app_data_dir().join("out").join(&slug).to_string_lossy().to_string());
        let source_json = serde_json::to_string(sources)?;

        let conn = self.connect()?;
        conn.execute(
            "INSERT INTO photoshoots (name, created_at, source_paths_json, status, out_dir, needs_sync)
             VALUES (?1, ?2, ?3, 'draft', ?4, 0)",
            params![clean_name, now, source_json, resolved_out],
        )
        .map_err(db_err)?;
        let id = conn.last_insert_rowid();
        self.get_photoshoot(id)?.ok_or_else(|| {
            CullerError::Database(format!("Failed to load created photoshoot {id}"))
        })
    }

    pub fn get_photoshoot(&self, photoshoot_id: i64) -> Result<Option<PhotoshootRecord>> {
        let conn = self.connect()?;
        conn.query_row(
            "SELECT ps.id, ps.name, ps.created_at, ps.source_paths_json, ps.status,
                    ps.cover_photo_id, cp.thumb_path AS cover_thumb_path,
                    ps.out_dir, ps.needs_sync, ps.last_error,
                    COUNT(p.id) AS photo_count,
                    COALESCE(SUM(CASE WHEN p.is_rejected = 1 THEN 1 ELSE 0 END), 0) AS rejected_count
             FROM photoshoots ps
             LEFT JOIN photos cp ON cp.id = ps.cover_photo_id
             LEFT JOIN photos p ON p.photoshoot_id = ps.id
             WHERE ps.id = ?1
             GROUP BY ps.id",
            params![photoshoot_id],
            Self::map_photoshoot_row,
        )
        .optional()
        .map_err(db_err)
    }

    pub fn list_photoshoots(&self) -> Result<Vec<PhotoshootRecord>> {
        let conn = self.connect()?;
        let mut stmt = conn
            .prepare(
                "SELECT ps.id, ps.name, ps.created_at, ps.source_paths_json, ps.status,
                        ps.cover_photo_id, cp.thumb_path AS cover_thumb_path,
                        ps.out_dir, ps.needs_sync, ps.last_error,
                        COUNT(p.id) AS photo_count,
                        COALESCE(SUM(CASE WHEN p.is_rejected = 1 THEN 1 ELSE 0 END), 0) AS rejected_count
                 FROM photoshoots ps
                 LEFT JOIN photos cp ON cp.id = ps.cover_photo_id
                 LEFT JOIN photos p ON p.photoshoot_id = ps.id
                 GROUP BY ps.id
                 ORDER BY ps.created_at DESC, ps.id DESC",
            )
            .map_err(db_err)?;
        let rows = stmt
            .query_map([], Self::map_photoshoot_row)
            .map_err(db_err)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(db_err)
    }

    pub fn delete_photoshoot(&self, photoshoot_id: i64) -> Result<bool> {
        let conn = self.connect()?;
        let n = conn
            .execute(
                "DELETE FROM photoshoots WHERE id = ?1",
                params![photoshoot_id],
            )
            .map_err(db_err)?;
        Ok(n > 0)
    }

    pub fn update_photoshoot_status(
        &self,
        photoshoot_id: i64,
        status: PhotoshootStatus,
        last_error: Option<&str>,
        needs_sync: Option<bool>,
    ) -> Result<()> {
        let conn = self.connect()?;
        if let Some(sync_flag) = needs_sync {
            conn.execute(
                "UPDATE photoshoots SET status = ?1, last_error = ?2, needs_sync = ?3 WHERE id = ?4",
                params![
                    status.as_str(),
                    last_error,
                    if sync_flag { 1 } else { 0 },
                    photoshoot_id
                ],
            )
            .map_err(db_err)?;
        } else {
            conn.execute(
                "UPDATE photoshoots SET status = ?1, last_error = ?2 WHERE id = ?3",
                params![status.as_str(), last_error, photoshoot_id],
            )
            .map_err(db_err)?;
        }
        Ok(())
    }

    fn map_photoshoot_row(row: &Row<'_>) -> rusqlite::Result<PhotoshootRecord> {
        let status_s: String = row.get("status")?;
        let needs_sync_i: i64 = row.get("needs_sync")?;
        let count_i: i64 = row.get("photo_count")?;
        let rej_i: i64 = row.get("rejected_count")?;
        Ok(PhotoshootRecord {
            id: row.get("id")?,
            name: row.get("name")?,
            created_at: row.get("created_at")?,
            source_paths_json: row.get("source_paths_json")?,
            status: PhotoshootStatus::from_slug(&status_s),
            cover_photo_id: row.get("cover_photo_id")?,
            cover_thumb_path: row.get("cover_thumb_path")?,
            out_dir: row.get("out_dir")?,
            needs_sync: needs_sync_i != 0,
            last_error: row.get("last_error")?,
            photo_count: count_i.max(0) as usize,
            rejected_count: rej_i.max(0) as usize,
        })
    }

    // =========================================================================
    // Photos & Pipeline Batch Persistence
    // =========================================================================

    pub fn get_photo_by_filepath(
        &self,
        photoshoot_id: i64,
        filepath: &str,
    ) -> Result<Option<PhotoRecord>> {
        let conn = self.connect()?;
        conn.query_row(
            "SELECT p.*, s.name AS subject_name, po.name AS pose_name
             FROM photos p
             LEFT JOIN subjects s ON s.id = p.subject_id
             LEFT JOIN poses po ON po.id = p.pose_id
             WHERE p.photoshoot_id = ?1 AND p.filepath = ?2",
            params![photoshoot_id, filepath],
            Self::map_photo_row,
        )
        .optional()
        .map_err(db_err)
    }

    pub fn get_photo_by_id(&self, photo_id: i64) -> Result<Option<PhotoRecord>> {
        let conn = self.connect()?;
        conn.query_row(
            "SELECT p.*, s.name AS subject_name, po.name AS pose_name
             FROM photos p
             LEFT JOIN subjects s ON s.id = p.subject_id
             LEFT JOIN poses po ON po.id = p.pose_id
             WHERE p.id = ?1",
            params![photo_id],
            Self::map_photo_row,
        )
        .optional()
        .map_err(db_err)
    }

    /// Inserts or updates a photo during Phase 1 (Ingest).
    /// Returns `(photo_id, is_newly_ingested)`.
    pub fn upsert_ingested_photo(
        &self,
        photoshoot_id: i64,
        filepath: &str,
        file_hash: &str,
        captured_at: Option<f64>,
        exif: &ExifMetadata,
        thumb_path: Option<&str>,
    ) -> Result<(i64, bool)> {
        let exif_json = serde_json::to_string(exif)?;
        let conn = self.connect()?;

        let existing: Option<(i64, String, Option<String>)> = conn
            .query_row(
                "SELECT id, file_hash, thumb_path FROM photos WHERE photoshoot_id = ?1 AND filepath = ?2",
                params![photoshoot_id, filepath],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_err(db_err)?;

        if let Some((existing_id, old_hash, old_thumb)) = existing {
            if old_hash == file_hash {
                if thumb_path.is_some() && old_thumb.as_deref() != thumb_path {
                    conn.execute(
                        "UPDATE photos SET thumb_path = ?1 WHERE id = ?2",
                        params![thumb_path, existing_id],
                    )
                    .map_err(db_err)?;
                }
                return Ok((existing_id, false));
            }

            conn.execute("DELETE FROM embeddings WHERE photo_id = ?1", params![existing_id])
                .map_err(db_err)?;
            conn.execute(
                "UPDATE photos
                 SET subject_id = NULL,
                     pose_id = NULL,
                     file_hash = ?1,
                     captured_at = ?2,
                     exif_json = ?3,
                     thumb_path = ?4,
                     photo_type = NULL,
                     type_confidence = NULL,
                     subject_cluster_id = NULL,
                     duplicate_group_id = NULL,
                     phash = NULL,
                     sharpness_global = NULL,
                     sharpness_eyes = NULL,
                     ear_score = NULL,
                     exposure_score = NULL,
                     highlight_clip_ratio = 0.0,
                     shadow_clip_ratio = 0.0,
                     final_score = NULL,
                     rank_in_pose = NULL,
                     xmp_rating = NULL,
                     manual_rating = NULL,
                     is_rejected = 0,
                     face_mesh_json = NULL,
                     status = 'ingested'
                 WHERE id = ?5",
                params![file_hash, captured_at, exif_json, thumb_path, existing_id],
            )
            .map_err(db_err)?;
            return Ok((existing_id, true));
        }

        conn.execute(
            "INSERT INTO photos (
                photoshoot_id, filepath, file_hash, captured_at, exif_json, thumb_path, status
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'ingested')",
            params![
                photoshoot_id,
                filepath,
                file_hash,
                captured_at,
                exif_json,
                thumb_path
            ],
        )
        .map_err(db_err)?;
        Ok((conn.last_insert_rowid(), true))
    }

    pub fn list_photos(
        &self,
        photoshoot_id: i64,
        statuses: Option<&[PhotoStatus]>,
        include_rejected: bool,
    ) -> Result<Vec<PhotoRecord>> {
        let mut clauses = vec!["p.photoshoot_id = ?".to_string()];
        let mut values: Vec<rusqlite::types::Value> = vec![photoshoot_id.into()];

        if let Some(st) = statuses {
            if !st.is_empty() {
                let ph = std::iter::repeat("?")
                    .take(st.len())
                    .collect::<Vec<_>>()
                    .join(",");
                clauses.push(format!("p.status IN ({ph})"));
                for s in st {
                    values.push(s.as_str().to_string().into());
                }
            }
        }
        if !include_rejected {
            clauses.push("p.is_rejected = 0".to_string());
        }

        let sql = format!(
            "SELECT p.*, s.name AS subject_name, po.name AS pose_name
             FROM photos p
             LEFT JOIN subjects s ON s.id = p.subject_id
             LEFT JOIN poses po ON po.id = p.pose_id
             WHERE {}
             ORDER BY COALESCE(p.captured_at, 0.0) ASC, p.filepath ASC",
            clauses.join(" AND ")
        );

        let conn = self.connect()?;
        let mut stmt = conn.prepare(&sql).map_err(db_err)?;
        let rows = stmt
            .query_map(params_from_iter(values), Self::map_photo_row)
            .map_err(db_err)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(db_err)
    }

    pub fn save_embeddings_batch(&self, items: &[(i64, &str, Vec<f32>)]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO embeddings (photo_id, model_name, vector, dim)
                     VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT(photo_id, model_name) DO UPDATE SET
                         vector = excluded.vector,
                         dim = excluded.dim",
                )
                .map_err(db_err)?;
            for (photo_id, model_name, vec) in items {
                let (blob, dim) = serialize_f32_vector(vec);
                stmt.execute(params![photo_id, model_name, blob, dim as i64])
                    .map_err(db_err)?;
            }
        }
        tx.commit().map_err(db_err)
    }

    pub fn get_embeddings_map(
        &self,
        photo_ids: &[i64],
        model_name: &str,
    ) -> Result<HashMap<i64, Vec<f32>>> {
        if photo_ids.is_empty() {
            return Ok(HashMap::new());
        }
        let placeholders = std::iter::repeat("?")
            .take(photo_ids.len())
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT photo_id, vector, dim FROM embeddings
             WHERE photo_id IN ({placeholders}) AND model_name = ?"
        );
        let mut params_vec: Vec<rusqlite::types::Value> =
            photo_ids.iter().copied().map(Into::into).collect();
        params_vec.push(model_name.to_string().into());

        let conn = self.connect()?;
        let mut stmt = conn.prepare(&sql).map_err(db_err)?;
        let mut rows = stmt.query(params_from_iter(params_vec)).map_err(db_err)?;
        let mut out = HashMap::with_capacity(photo_ids.len());
        while let Some(row) = rows.next().map_err(db_err)? {
            let pid: i64 = row.get(0).map_err(db_err)?;
            let blob: Vec<u8> = row.get(1).map_err(db_err)?;
            let dim: i64 = row.get(2).map_err(db_err)?;
            let vec = deserialize_f32_vector(&blob, Some(dim as usize))?;
            out.insert(pid, vec);
        }
        Ok(out)
    }

    pub fn update_classifications_batch(&self, updates: &[(i64, Category, f32)]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        {
            let mut stmt = tx
                .prepare(
                    "UPDATE photos
                     SET photo_type = ?1,
                         type_confidence = ?2,
                         status = 'classified'
                     WHERE id = ?3",
                )
                .map_err(db_err)?;
            for (photo_id, cat, conf) in updates {
                stmt.execute(params![cat.as_str(), conf, photo_id])
                    .map_err(db_err)?;
            }
        }
        tx.commit().map_err(db_err)
    }

    pub fn update_clusters_batch(
        &self,
        updates: &[(i64, String, String, Option<String>)],
    ) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        {
            let mut stmt = tx
                .prepare(
                    "UPDATE photos
                     SET subject_cluster_id = ?1,
                         duplicate_group_id = ?2,
                         phash = COALESCE(?3, phash),
                         status = 'clustered'
                     WHERE id = ?4",
                )
                .map_err(db_err)?;
            for (photo_id, subj_cluster, dup_group, phash) in updates {
                stmt.execute(params![subj_cluster, dup_group, phash, photo_id])
                    .map_err(db_err)?;
            }
        }
        tx.commit().map_err(db_err)
    }

    pub fn update_scores_batch(&self, updates: &[ScoreUpdateRow]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        {
            let mut stmt = tx
                .prepare(
                    "UPDATE photos
                     SET sharpness_global = ?1,
                         sharpness_eyes = ?2,
                         ear_score = ?3,
                         exposure_score = ?4,
                         highlight_clip_ratio = ?5,
                         shadow_clip_ratio = ?6,
                         final_score = ?7,
                         rank_in_pose = ?8,
                         xmp_rating = COALESCE(manual_rating, ?9),
                         face_mesh_json = COALESCE(?10, face_mesh_json),
                         status = 'scored'
                     WHERE id = ?11",
                )
                .map_err(db_err)?;
            for u in updates {
                stmt.execute(params![
                    u.sharpness_global,
                    u.sharpness_eyes,
                    u.ear_score,
                    u.exposure_score,
                    u.highlight_clip_ratio,
                    u.shadow_clip_ratio,
                    u.final_score,
                    u.rank_in_pose,
                    u.xmp_rating,
                    u.face_mesh_json,
                    u.photo_id
                ])
                .map_err(db_err)?;
            }
        }
        tx.commit().map_err(db_err)
    }

    /// Caches serialized `EyeLandmarksResult` JSON on a photo for on-demand Loupe overlays.
    pub fn update_photo_face_mesh(&self, photo_id: i64, face_mesh_json: &str) -> Result<()> {
        let conn = self.connect()?;
        conn.execute(
            "UPDATE photos SET face_mesh_json = ?1 WHERE id = ?2",
            params![face_mesh_json, photo_id],
        )
        .map_err(db_err)?;
        Ok(())
    }

    pub fn mark_exported_batch(&self, photoshoot_id: i64, photo_ids: &[i64]) -> Result<()> {
        if photo_ids.is_empty() {
            return Ok(());
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        {
            let mut stmt = tx
                .prepare("UPDATE photos SET status = 'exported' WHERE id = ?1")
                .map_err(db_err)?;
            for &pid in photo_ids {
                stmt.execute(params![pid]).map_err(db_err)?;
            }
            tx.execute(
                "UPDATE photoshoots SET needs_sync = 0 WHERE id = ?1",
                params![photoshoot_id],
            )
            .map_err(db_err)?;
        }
        tx.commit().map_err(db_err)
    }

    // =========================================================================
    // Relational Sync & Winner/Cover Re-Election
    // =========================================================================

    /// Builds/refreshes `subjects` and `poses` rows from the pipeline's `photo_type`,
    /// `subject_cluster_id`, and `duplicate_group_id` columns, preserving user-edited
    /// subject names and recomputing all non-rejected pose winners & cover thumbnails.
    pub fn sync_photoshoot_structure_from_pipeline(&self, photoshoot_id: i64) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;

        let existing_names: HashMap<(String, String), String> = {
            let mut stmt = tx
                .prepare(
                    "SELECT category, cluster_key, name FROM subjects WHERE photoshoot_id = ?1",
                )
                .map_err(db_err)?;
            let rows = stmt
                .query_map(params![photoshoot_id], |r| {
                    Ok((
                        (r.get::<_, String>(0)?, r.get::<_, String>(1)?),
                        r.get::<_, String>(2)?,
                    ))
                })
                .map_err(db_err)?;
            rows.filter_map(|r| r.ok()).collect()
        };

        tx.execute(
            "UPDATE photos SET subject_id = NULL, pose_id = NULL WHERE photoshoot_id = ?1",
            params![photoshoot_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "DELETE FROM poses WHERE photoshoot_id = ?1",
            params![photoshoot_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "DELETE FROM subjects WHERE photoshoot_id = ?1",
            params![photoshoot_id],
        )
        .map_err(db_err)?;

        let photo_rows: Vec<(i64, String, String, String)> = {
            let mut stmt = tx
                .prepare(
                    "SELECT id,
                            COALESCE(photo_type, 'other'),
                            COALESCE(subject_cluster_id, 'uncategorized'),
                            COALESCE(duplicate_group_id, '')
                     FROM photos
                     WHERE photoshoot_id = ?1
                     ORDER BY COALESCE(captured_at, 0.0) ASC, filepath ASC",
                )
                .map_err(db_err)?;
            let rows = stmt
                .query_map(params![photoshoot_id], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
                })
                .map_err(db_err)?;
            rows.collect::<std::result::Result<Vec<_>, _>>()
                .map_err(db_err)?
        };

        if photo_rows.is_empty() {
            tx.execute(
                "UPDATE photoshoots SET cover_photo_id = NULL WHERE id = ?1",
                params![photoshoot_id],
            )
            .map_err(db_err)?;
            return tx.commit().map_err(db_err);
        }

        let mut subject_id_map: HashMap<(String, String), i64> = HashMap::new();
        let mut sort_idx: i64 = 0;

        for (_, raw_cat, ckey, _) in &photo_rows {
            let cat = Category::from_slug(raw_cat)
                .unwrap_or(Category::Other)
                .as_str()
                .to_string();
            let key = (cat.clone(), ckey.clone());
            if !subject_id_map.contains_key(&key) {
                sort_idx += 1;
                let order_val = if ckey == UNCLASSIFIED_CLUSTER_LABEL {
                    9999
                } else {
                    sort_idx
                };
                let disp_name = existing_names
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| humanize_cluster_key(ckey));
                tx.execute(
                    "INSERT INTO subjects (photoshoot_id, cluster_key, category, name, sort_order)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![photoshoot_id, ckey, cat, disp_name, order_val],
                )
                .map_err(db_err)?;
                subject_id_map.insert(key, tx.last_insert_rowid());
            }
        }

        let mut pose_id_map: HashMap<(i64, String), i64> = HashMap::new();
        let mut pose_counts_per_subj: HashMap<i64, i64> = HashMap::new();

        for (pid, raw_cat, ckey, raw_gkey) in &photo_rows {
            let cat = Category::from_slug(raw_cat)
                .unwrap_or(Category::Other)
                .as_str()
                .to_string();
            let sid = subject_id_map[&(cat.clone(), ckey.clone())];
            let gkey = if raw_gkey.is_empty() {
                format!("{cat}_{ckey}_single_{pid:04}")
            } else {
                raw_gkey.clone()
            };

            let poid = if let Some(&existing_poid) = pose_id_map.get(&(sid, gkey.clone())) {
                existing_poid
            } else {
                let next_p = pose_counts_per_subj.get(&sid).copied().unwrap_or(0) + 1;
                pose_counts_per_subj.insert(sid, next_p);
                let pname = format!("{} {next_p}", cluster_prefix_for_category(&cat));
                tx.execute(
                    "INSERT INTO poses (photoshoot_id, subject_id, group_key, name, sort_order)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![photoshoot_id, sid, gkey, pname, next_p],
                )
                .map_err(db_err)?;
                let id = tx.last_insert_rowid();
                pose_id_map.insert((sid, gkey), id);
                id
            };

            tx.execute(
                "UPDATE photos SET subject_id = ?1, pose_id = ?2 WHERE id = ?3",
                params![sid, poid, pid],
            )
            .map_err(db_err)?;
        }

        let all_sids: Vec<i64> = subject_id_map.values().copied().collect();
        let all_poids: Vec<i64> = pose_id_map.values().copied().collect();
        Self::recompute_rankings_and_covers_in_tx(
            &tx,
            photoshoot_id,
            Some(&all_sids),
            Some(&all_poids),
        )?;

        tx.commit().map_err(db_err)
    }

    /// Atomically recomputes:
    /// 1. Pose winners (`rank_in_pose` + automatic 5-star promotion of highest-scoring non-rejected photo)
    /// 2. `subjects.cover_photo_id` (highest-rated, highest-scoring non-rejected photo)
    /// 3. `photoshoots.cover_photo_id` (highest-rated, highest-scoring non-rejected photo)
    fn recompute_rankings_and_covers_in_tx(
        tx: &Transaction<'_>,
        photoshoot_id: i64,
        subject_ids: Option<&[i64]>,
        pose_ids: Option<&[i64]>,
    ) -> Result<()> {
        let target_poses: Vec<i64> = match pose_ids {
            Some(ids) => ids.to_vec(),
            None => {
                let mut stmt = tx
                    .prepare("SELECT id FROM poses WHERE photoshoot_id = ?1")
                    .map_err(db_err)?;
                let rows = stmt
                    .query_map(params![photoshoot_id], |r| r.get(0))
                    .map_err(db_err)?;
                rows.collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(db_err)?
            }
        };

        for pose_id in target_poses {
            let rows: Vec<(i64, f32, f32, Option<f32>, Option<i32>, bool)> = {
                let mut stmt = tx
                    .prepare(
                        "SELECT id,
                                COALESCE(final_score, 0.0),
                                COALESCE(sharpness_global, 0.0),
                                ear_score,
                                manual_rating,
                                is_rejected
                         FROM photos
                         WHERE pose_id = ?1
                         ORDER BY is_rejected ASC,
                                  COALESCE(final_score, 0.0) DESC,
                                  COALESCE(sharpness_global, 0.0) DESC,
                                  id ASC",
                    )
                    .map_err(db_err)?;
                let mapped = stmt
                    .query_map(params![pose_id], |r| {
                        let rej_i: i64 = r.get(5)?;
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            rej_i != 0,
                        ))
                    })
                    .map_err(db_err)?;
                mapped
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(db_err)?
            };

            if rows.is_empty() {
                continue;
            }

            let active_count = rows.iter().filter(|r| !r.5).count();
            let best_active_score = rows
                .iter()
                .find(|r| !r.5)
                .map(|r| r.1)
                .unwrap_or(0.0);

            let mut rank_counter: i32 = 0;
            for (pid, fscore, sglobal, ear, manual, rejected) in rows {
                if rejected {
                    let eff_rating = manual.unwrap_or(1);
                    tx.execute(
                        "UPDATE photos SET rank_in_pose = NULL, xmp_rating = ?1 WHERE id = ?2",
                        params![eff_rating, pid],
                    )
                    .map_err(db_err)?;
                    continue;
                }

                rank_counter += 1;
                let eff_rating = if let Some(m) = manual {
                    m
                } else {
                    let eyes_closed = ear.map(|e| e < 0.17).unwrap_or(false);
                    let is_blurry =
                        (fscore > 0.0 && fscore < 32.0) || (sglobal > 0.0 && sglobal < 18.0);
                    if active_count >= 2 {
                        if rank_counter == 1 {
                            5
                        } else if eyes_closed || is_blurry {
                            1
                        } else if best_active_score > 0.0
                            && (fscore / best_active_score) < 0.55
                        {
                            1
                        } else {
                            3
                        }
                    } else if eyes_closed || is_blurry {
                        1
                    } else {
                        5
                    }
                };

                tx.execute(
                    "UPDATE photos SET rank_in_pose = ?1, xmp_rating = ?2 WHERE id = ?3",
                    params![rank_counter, eff_rating, pid],
                )
                .map_err(db_err)?;
            }
        }

        let target_subjects: Vec<i64> = match subject_ids {
            Some(ids) => ids.to_vec(),
            None => {
                let mut stmt = tx
                    .prepare("SELECT id FROM subjects WHERE photoshoot_id = ?1")
                    .map_err(db_err)?;
                let rows = stmt
                    .query_map(params![photoshoot_id], |r| r.get(0))
                    .map_err(db_err)?;
                rows.collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(db_err)?
            }
        };

        for sid in target_subjects {
            let cover_id: Option<i64> = tx
                .query_row(
                    "SELECT id FROM photos
                     WHERE subject_id = ?1 AND is_rejected = 0
                     ORDER BY COALESCE(xmp_rating, 0) DESC,
                              COALESCE(final_score, 0.0) DESC,
                              id ASC
                     LIMIT 1",
                    params![sid],
                    |r| r.get(0),
                )
                .optional()
                .map_err(db_err)?;
            tx.execute(
                "UPDATE subjects SET cover_photo_id = ?1 WHERE id = ?2",
                params![cover_id, sid],
            )
            .map_err(db_err)?;
        }

        let shoot_cover_id: Option<i64> = tx
            .query_row(
                "SELECT id FROM photos
                 WHERE photoshoot_id = ?1 AND is_rejected = 0
                 ORDER BY COALESCE(xmp_rating, 0) DESC,
                          COALESCE(final_score, 0.0) DESC,
                          id ASC
                 LIMIT 1",
                params![photoshoot_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(db_err)?;
        tx.execute(
            "UPDATE photoshoots SET cover_photo_id = ?1 WHERE id = ?2",
            params![shoot_cover_id, photoshoot_id],
        )
        .map_err(db_err)?;

        Ok(())
    }

    // =========================================================================
    // 3-Level Explorer Queries (Categories -> Subjects -> Pose Rows)
    // =========================================================================

    pub fn get_photoshoot_categories(
        &self,
        photoshoot_id: i64,
    ) -> Result<PhotoshootCategoriesOverview> {
        let conn = self.connect()?;

        let mut photo_counts: HashMap<String, (usize, usize)> = HashMap::new();
        {
            let mut stmt = conn
                .prepare(
                    "SELECT COALESCE(photo_type, 'other') AS cat,
                            COALESCE(SUM(CASE WHEN is_rejected = 0 THEN 1 ELSE 0 END), 0) AS active_cnt,
                            COUNT(*) AS total_cnt
                     FROM photos
                     WHERE photoshoot_id = ?1
                     GROUP BY COALESCE(photo_type, 'other')",
                )
                .map_err(db_err)?;
            let mut rows = stmt.query(params![photoshoot_id]).map_err(db_err)?;
            while let Some(r) = rows.next().map_err(db_err)? {
                let k: String = r.get(0).map_err(db_err)?;
                let act: i64 = r.get(1).map_err(db_err)?;
                let tot: i64 = r.get(2).map_err(db_err)?;
                photo_counts.insert(k, (act.max(0) as usize, tot.max(0) as usize));
            }
        }

        let mut subj_counts: HashMap<String, usize> = HashMap::new();
        {
            let mut stmt = conn
                .prepare(
                    "SELECT category, COUNT(DISTINCT id) FROM subjects
                     WHERE photoshoot_id = ?1 GROUP BY category",
                )
                .map_err(db_err)?;
            let mut rows = stmt.query(params![photoshoot_id]).map_err(db_err)?;
            while let Some(r) = rows.next().map_err(db_err)? {
                let k: String = r.get(0).map_err(db_err)?;
                let cnt: i64 = r.get(1).map_err(db_err)?;
                subj_counts.insert(k, cnt.max(0) as usize);
            }
        }

        let rej_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM photos WHERE photoshoot_id = ?1 AND is_rejected = 1",
                params![photoshoot_id],
                |r| r.get(0),
            )
            .map_err(db_err)?;

        let mut categories = Vec::with_capacity(Category::ALL.len());
        let mut total_active = 0usize;
        for cat in Category::ALL {
            let (act, tot) = photo_counts.get(cat.as_str()).copied().unwrap_or((0, 0));
            let sc = subj_counts.get(cat.as_str()).copied().unwrap_or(0);
            total_active += act;
            categories.push(CategoryCountSummary {
                category: cat,
                active_photo_count: act,
                total_photo_count: tot,
                subject_count: sc,
            });
        }

        Ok(PhotoshootCategoriesOverview {
            photoshoot_id,
            categories,
            rejected_count: rej_count.max(0) as usize,
            active_photo_count: total_active,
        })
    }

    pub fn list_subjects(
        &self,
        photoshoot_id: i64,
        category: Option<Category>,
    ) -> Result<Vec<SubjectRecord>> {
        let conn = self.connect()?;
        let base_sql = "
            SELECT s.id, s.photoshoot_id, s.cluster_key, s.category, s.name,
                   s.cover_photo_id, cp.thumb_path AS cover_thumb_path, s.sort_order,
                   COUNT(p.id) AS total_photo_count,
                   COALESCE(SUM(CASE WHEN p.is_rejected = 0 THEN 1 ELSE 0 END), 0) AS photo_count,
                   COALESCE(SUM(CASE WHEN p.is_rejected = 1 THEN 1 ELSE 0 END), 0) AS rejected_count,
                   MAX(CASE WHEN p.is_rejected = 0 THEN p.final_score ELSE NULL END) AS top_score,
                   (SELECT COUNT(*) FROM poses po WHERE po.subject_id = s.id) AS pose_count
            FROM subjects s
            LEFT JOIN photos cp ON cp.id = s.cover_photo_id
            LEFT JOIN photos p ON p.subject_id = s.id
        ";

        if let Some(cat) = category {
            let sql = format!(
                "{base_sql} WHERE s.photoshoot_id = ?1 AND s.category = ?2
                 GROUP BY s.id ORDER BY s.sort_order ASC, s.id ASC"
            );
            let mut stmt = conn.prepare(&sql).map_err(db_err)?;
            let rows = stmt
                .query_map(params![photoshoot_id, cat.as_str()], Self::map_subject_row)
                .map_err(db_err)?;
            rows.collect::<std::result::Result<Vec<_>, _>>()
                .map_err(db_err)
        } else {
            let sql = format!(
                "{base_sql} WHERE s.photoshoot_id = ?1
                 GROUP BY s.id ORDER BY s.sort_order ASC, s.id ASC"
            );
            let mut stmt = conn.prepare(&sql).map_err(db_err)?;
            let rows = stmt
                .query_map(params![photoshoot_id], Self::map_subject_row)
                .map_err(db_err)?;
            rows.collect::<std::result::Result<Vec<_>, _>>()
                .map_err(db_err)
        }
    }

    pub fn get_subject_detail(&self, subject_id: i64) -> Result<Option<SubjectDetailView>> {
        let conn = self.connect()?;
        let subject: Option<SubjectRecord> = conn
            .query_row(
                "SELECT s.id, s.photoshoot_id, s.cluster_key, s.category, s.name,
                        s.cover_photo_id, cp.thumb_path AS cover_thumb_path, s.sort_order,
                        COUNT(p.id) AS total_photo_count,
                        COALESCE(SUM(CASE WHEN p.is_rejected = 0 THEN 1 ELSE 0 END), 0) AS photo_count,
                        COALESCE(SUM(CASE WHEN p.is_rejected = 1 THEN 1 ELSE 0 END), 0) AS rejected_count,
                        MAX(CASE WHEN p.is_rejected = 0 THEN p.final_score ELSE NULL END) AS top_score,
                        (SELECT COUNT(*) FROM poses po WHERE po.subject_id = s.id) AS pose_count
                 FROM subjects s
                 LEFT JOIN photos cp ON cp.id = s.cover_photo_id
                 LEFT JOIN photos p ON p.subject_id = s.id
                 WHERE s.id = ?1
                 GROUP BY s.id",
                params![subject_id],
                Self::map_subject_row,
            )
            .optional()
            .map_err(db_err)?;

        let Some(subject) = subject else {
            return Ok(None);
        };

        let pose_rows: Vec<PoseRecord> = {
            let mut stmt = conn
                .prepare(
                    "SELECT id, photoshoot_id, subject_id, group_key, name, sort_order
                     FROM poses WHERE subject_id = ?1 ORDER BY sort_order ASC, id ASC",
                )
                .map_err(db_err)?;
            let mapped = stmt
                .query_map(params![subject_id], |r| {
                    Ok(PoseRecord {
                        id: r.get(0)?,
                        photoshoot_id: r.get(1)?,
                        subject_id: r.get(2)?,
                        group_key: r.get(3)?,
                        name: r.get(4)?,
                        sort_order: r.get(5)?,
                    })
                })
                .map_err(db_err)?;
            mapped
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(db_err)?
        };

        let photos: Vec<PhotoRecord> = {
            let mut stmt = conn
                .prepare(
                    "SELECT p.*, s.name AS subject_name, po.name AS pose_name
                     FROM photos p
                     LEFT JOIN subjects s ON s.id = p.subject_id
                     LEFT JOIN poses po ON po.id = p.pose_id
                     WHERE p.subject_id = ?1
                     ORDER BY p.is_rejected ASC,
                              COALESCE(p.final_score, 0.0) DESC,
                              COALESCE(p.sharpness_global, 0.0) DESC,
                              p.id ASC",
                )
                .map_err(db_err)?;
            let mapped = stmt
                .query_map(params![subject_id], Self::map_photo_row)
                .map_err(db_err)?;
            mapped
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(db_err)?
        };

        let mut by_pose: HashMap<i64, Vec<PhotoRecord>> = HashMap::new();
        for p in photos {
            if let Some(poid) = p.pose_id {
                by_pose.entry(poid).or_default().push(p);
            }
        }

        let poses = pose_rows
            .into_iter()
            .map(|pose| {
                let items = by_pose.remove(&pose.id).unwrap_or_default();
                PoseWithPhotos {
                    pose,
                    photos: items,
                }
            })
            .collect();

        Ok(Some(SubjectDetailView { subject, poses }))
    }

    pub fn list_rejected_photos(&self, photoshoot_id: i64) -> Result<Vec<PhotoRecord>> {
        let conn = self.connect()?;
        let mut stmt = conn
            .prepare(
                "SELECT p.*, s.name AS subject_name, po.name AS pose_name
                 FROM photos p
                 LEFT JOIN subjects s ON s.id = p.subject_id
                 LEFT JOIN poses po ON po.id = p.pose_id
                 WHERE p.photoshoot_id = ?1 AND p.is_rejected = 1
                 ORDER BY COALESCE(p.final_score, 0.0) DESC, p.id ASC",
            )
            .map_err(db_err)?;
        let rows = stmt
            .query_map(params![photoshoot_id], Self::map_photo_row)
            .map_err(db_err)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(db_err)
    }

    // =========================================================================
    // Interactive UI Manual Corrections & Rejections (Persisted immediately)
    // =========================================================================

    pub fn create_subject(
        &self,
        photoshoot_id: i64,
        category: Category,
        name: &str,
    ) -> Result<SubjectRecord> {
        let clean_name = if name.trim().is_empty() {
            "New Subject".to_string()
        } else {
            name.trim().to_string()
        };
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        let max_order: i64 = tx
            .query_row(
                "SELECT COALESCE(MAX(sort_order), 0) FROM subjects
                 WHERE photoshoot_id = ?1 AND sort_order < 9000",
                params![photoshoot_id],
                |r| r.get(0),
            )
            .map_err(db_err)?;
        let ckey = format!("manual_{}", Utc::now().timestamp_millis());
        tx.execute(
            "INSERT INTO subjects (photoshoot_id, cluster_key, category, name, sort_order)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                photoshoot_id,
                ckey,
                category.as_str(),
                clean_name,
                max_order + 1
            ],
        )
        .map_err(db_err)?;
        let sid = tx.last_insert_rowid();
        let init_pose_name = format!("{} 1", cluster_prefix_for_category(category.as_str()));
        tx.execute(
            "INSERT INTO poses (photoshoot_id, subject_id, group_key, name, sort_order)
             VALUES (?1, ?2, ?3, ?4, 1)",
            params![photoshoot_id, sid, format!("{ckey}_pose_1"), init_pose_name],
        )
        .map_err(db_err)?;
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![photoshoot_id],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)?;

        self.list_subjects(photoshoot_id, None)?
            .into_iter()
            .find(|s| s.id == sid)
            .ok_or_else(|| CullerError::Database("Created subject not found".into()))
    }

    pub fn rename_subject(&self, subject_id: i64, new_name: &str) -> Result<()> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err(CullerError::InvalidInput(
                "Subject name cannot be empty".into(),
            ));
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        let (shoot_id, ckey): (i64, String) = tx
            .query_row(
                "SELECT photoshoot_id, cluster_key FROM subjects WHERE id = ?1",
                params![subject_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .map_err(db_err)?;
        let slug = sanitize_folder_name(trimmed, &ckey);
        tx.execute(
            "UPDATE subjects SET name = ?1 WHERE id = ?2",
            params![trimmed, subject_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "UPDATE photos SET subject_cluster_id = ?1 WHERE subject_id = ?2",
            params![slug, subject_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![shoot_id],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)
    }

    /// Deletes a subject and its poses non-destructively: any photos assigned to the
    /// subject have `subject_id` and `pose_id` cleared (`NULL`) rather than being deleted.
    pub fn delete_subject(&self, subject_id: i64) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        let shoot_id: i64 = tx
            .query_row(
                "SELECT photoshoot_id FROM subjects WHERE id = ?1",
                params![subject_id],
                |r| r.get(0),
            )
            .map_err(db_err)?;
        tx.execute(
            "UPDATE photos SET subject_id = NULL, pose_id = NULL WHERE subject_id = ?1",
            params![subject_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "DELETE FROM poses WHERE subject_id = ?1",
            params![subject_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "DELETE FROM subjects WHERE id = ?1",
            params![subject_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![shoot_id],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)
    }

    pub fn change_subject_category(&self, subject_id: i64, new_category: Category) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        let shoot_id: i64 = tx
            .query_row(
                "SELECT photoshoot_id FROM subjects WHERE id = ?1",
                params![subject_id],
                |r| r.get(0),
            )
            .map_err(db_err)?;
        tx.execute(
            "UPDATE subjects SET category = ?1 WHERE id = ?2",
            params![new_category.as_str(), subject_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "UPDATE photos SET photo_type = ?1 WHERE subject_id = ?2",
            params![new_category.as_str(), subject_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![shoot_id],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)
    }

    pub fn merge_subjects(&self, source_subject_id: i64, target_subject_id: i64) -> Result<()> {
        if source_subject_id == target_subject_id {
            return Err(CullerError::InvalidInput(
                "Cannot merge a subject into itself".into(),
            ));
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        let src_shoot: i64 = tx
            .query_row(
                "SELECT photoshoot_id FROM subjects WHERE id = ?1",
                params![source_subject_id],
                |r| r.get(0),
            )
            .map_err(db_err)?;
        let (dst_shoot, dst_cat, dst_name, dst_ckey): (i64, String, String, String) = tx
            .query_row(
                "SELECT photoshoot_id, category, name, cluster_key FROM subjects WHERE id = ?1",
                params![target_subject_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .map_err(db_err)?;
        if src_shoot != dst_shoot {
            return Err(CullerError::InvalidInput(
                "Subjects belong to different photoshoots".into(),
            ));
        }

        let max_pose_order: i64 = tx
            .query_row(
                "SELECT COALESCE(MAX(sort_order), 0) FROM poses WHERE subject_id = ?1",
                params![target_subject_id],
                |r| r.get(0),
            )
            .map_err(db_err)?;

        let src_poses: Vec<i64> = {
            let mut stmt = tx
                .prepare(
                    "SELECT id FROM poses WHERE subject_id = ?1 ORDER BY sort_order ASC, id ASC",
                )
                .map_err(db_err)?;
            let rows = stmt
                .query_map(params![source_subject_id], |r| r.get(0))
                .map_err(db_err)?;
            rows.collect::<std::result::Result<Vec<_>, _>>()
                .map_err(db_err)?
        };

        let pose_prefix = cluster_prefix_for_category(&dst_cat);
        for (idx, poid) in src_poses.iter().enumerate() {
            let new_order = max_pose_order + (idx as i64) + 1;
            tx.execute(
                "UPDATE poses SET subject_id = ?1, sort_order = ?2 WHERE id = ?3",
                params![target_subject_id, new_order, poid],
            )
            .map_err(db_err)?;
        }

        let dst_slug = sanitize_folder_name(&dst_name, &dst_ckey);
        tx.execute(
            "UPDATE photos SET subject_id = ?1, photo_type = ?2, subject_cluster_id = ?3
             WHERE subject_id = ?4",
            params![target_subject_id, dst_cat, dst_slug, source_subject_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "DELETE FROM subjects WHERE id = ?1",
            params![source_subject_id],
        )
        .map_err(db_err)?;

        let target_poses: Vec<i64> = {
            let mut stmt = tx
                .prepare(
                    "SELECT id FROM poses WHERE subject_id = ?1 ORDER BY sort_order ASC, id ASC",
                )
                .map_err(db_err)?;
            let rows = stmt
                .query_map(params![target_subject_id], |r| r.get(0))
                .map_err(db_err)?;
            rows.collect::<std::result::Result<Vec<_>, _>>()
                .map_err(db_err)?
        };

        for (idx, poid) in target_poses.iter().enumerate() {
            let seq = (idx as i64) + 1;
            tx.execute(
                "UPDATE poses SET name = ?1, sort_order = ?2 WHERE id = ?3",
                params![format!("{pose_prefix} {seq}"), seq, poid],
            )
            .map_err(db_err)?;
        }

        Self::recompute_rankings_and_covers_in_tx(
            &tx,
            dst_shoot,
            Some(&[target_subject_id]),
            Some(&target_poses),
        )?;
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![dst_shoot],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)
    }

    pub fn create_pose(&self, subject_id: i64, name: Option<&str>) -> Result<PoseRecord> {
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        let (shoot_id, cat, ckey): (i64, String, String) = tx
            .query_row(
                "SELECT photoshoot_id, category, cluster_key FROM subjects WHERE id = ?1",
                params![subject_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .map_err(db_err)?;
        let max_order: i64 = tx
            .query_row(
                "SELECT COALESCE(MAX(sort_order), 0) FROM poses WHERE subject_id = ?1",
                params![subject_id],
                |r| r.get(0),
            )
            .map_err(db_err)?;
        let next_order = max_order + 1;
        let pose_name = name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("{} {next_order}", cluster_prefix_for_category(&cat)));
        let gkey = format!(
            "{ckey}_manual_pose_{}_{next_order}",
            Utc::now().timestamp_millis()
        );

        tx.execute(
            "INSERT INTO poses (photoshoot_id, subject_id, group_key, name, sort_order)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![shoot_id, subject_id, gkey, pose_name, next_order],
        )
        .map_err(db_err)?;
        let pose_id = tx.last_insert_rowid();
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![shoot_id],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)?;

        Ok(PoseRecord {
            id: pose_id,
            photoshoot_id: shoot_id,
            subject_id,
            group_key: gkey,
            name: pose_name,
            sort_order: next_order,
        })
    }

    /// Renames a pose/angle row.
    pub fn rename_pose(&self, pose_id: i64, new_name: &str) -> Result<()> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err(CullerError::InvalidInput(
                "Pose name cannot be empty".into(),
            ));
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        let shoot_id: i64 = tx
            .query_row(
                "SELECT photoshoot_id FROM poses WHERE id = ?1",
                params![pose_id],
                |r| r.get(0),
            )
            .map_err(db_err)?;
        tx.execute(
            "UPDATE poses SET name = ?1 WHERE id = ?2",
            params![trimmed, pose_id],
        )
        .map_err(db_err)?;
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![shoot_id],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)
    }

    /// Deletes a pose/angle row non-destructively: photos inside that pose keep their
    /// `subject_id` and have `pose_id` cleared (`NULL`), and subject cover/rankings are updated.
    pub fn delete_pose(&self, pose_id: i64) -> Result<()> {
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;
        let (shoot_id, subject_id): (i64, i64) = tx
            .query_row(
                "SELECT photoshoot_id, subject_id FROM poses WHERE id = ?1",
                params![pose_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .map_err(db_err)?;
        tx.execute(
            "UPDATE photos SET pose_id = NULL WHERE pose_id = ?1",
            params![pose_id],
        )
        .map_err(db_err)?;
        tx.execute("DELETE FROM poses WHERE id = ?1", params![pose_id])
            .map_err(db_err)?;
        Self::recompute_rankings_and_covers_in_tx(&tx, shoot_id, Some(&[subject_id]), None)?;
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![shoot_id],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)
    }

    /// Moves one or more photos to an existing pose, a new pose inside a target subject,
    /// or an existing/new subject across categories, then triggers winner & cover re-election.
    pub fn move_photos(
        &self,
        photo_ids: &[i64],
        target_subject_id: Option<i64>,
        target_pose_id: Option<i64>,
        create_new_pose: bool,
    ) -> Result<(i64, i64)> {
        if photo_ids.is_empty() {
            return Err(CullerError::InvalidInput("No photos selected".into()));
        }
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;

        let placeholders = std::iter::repeat("?")
            .take(photo_ids.len())
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT id, photoshoot_id, subject_id, pose_id FROM photos WHERE id IN ({placeholders})"
        );
        let mut affected_subjects: HashSet<i64> = HashSet::new();
        let mut affected_poses: HashSet<i64> = HashSet::new();
        let mut shoot_id_opt: Option<i64> = None;

        {
            let mut stmt = tx.prepare(&sql).map_err(db_err)?;
            let mut rows = stmt
                .query(params_from_iter(photo_ids.iter().copied()))
                .map_err(db_err)?;
            while let Some(r) = rows.next().map_err(db_err)? {
                let sh: i64 = r.get(1).map_err(db_err)?;
                shoot_id_opt = Some(sh);
                if let Some(s) = r.get::<_, Option<i64>>(2).map_err(db_err)? {
                    affected_subjects.insert(s);
                }
                if let Some(p) = r.get::<_, Option<i64>>(3).map_err(db_err)? {
                    affected_poses.insert(p);
                }
            }
        }

        let shoot_id = shoot_id_opt
            .ok_or_else(|| CullerError::InvalidInput("Selected photos not found".into()))?;

        let (resolved_subject_id, resolved_pose_id, pose_gkey) =
            if let (Some(poid), false) = (target_pose_id, create_new_pose) {
                tx.query_row(
                    "SELECT subject_id, id, group_key FROM poses WHERE id = ?1",
                    params![poid],
                    |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, String>(2)?)),
                )
                .map_err(db_err)?
            } else if let Some(sid) = target_subject_id {
                let empty_pose: Option<(i64, String)> = if !create_new_pose {
                    tx.query_row(
                        "SELECT po.id, po.group_key
                         FROM poses po
                         LEFT JOIN photos p ON p.pose_id = po.id
                         WHERE po.subject_id = ?1
                         GROUP BY po.id
                         HAVING COUNT(p.id) = 0
                         ORDER BY po.sort_order ASC
                         LIMIT 1",
                        params![sid],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()
                    .map_err(db_err)?
                } else {
                    None
                };

                if let Some((poid, gk)) = empty_pose {
                    (sid, poid, gk)
                } else {
                    let max_order: i64 = tx
                        .query_row(
                            "SELECT COALESCE(MAX(sort_order), 0) FROM poses WHERE subject_id = ?1",
                            params![sid],
                            |r| r.get(0),
                        )
                        .map_err(db_err)?;
                    let next_order = max_order + 1;
                    let gk = format!(
                        "subj_{sid}_pose_{}_{next_order}",
                        Utc::now().timestamp_millis()
                    );
                    let target_cat: String = tx
                        .query_row(
                            "SELECT category FROM subjects WHERE id = ?1",
                            params![sid],
                            |r| r.get(0),
                        )
                        .map_err(db_err)?;
                    let pose_label = format!("{} {next_order}", cluster_prefix_for_category(&target_cat));
                    tx.execute(
                        "INSERT INTO poses (photoshoot_id, subject_id, group_key, name, sort_order)
                         VALUES (?1, ?2, ?3, ?4, ?5)",
                        params![shoot_id, sid, gk, pose_label, next_order],
                    )
                    .map_err(db_err)?;
                    (sid, tx.last_insert_rowid(), gk)
                }
            } else {
                return Err(CullerError::InvalidInput(
                    "Either target_pose_id or target_subject_id must be specified".into(),
                ));
            };

        let (dst_cat, dst_name, dst_ckey): (String, String, String) = tx
            .query_row(
                "SELECT category, name, cluster_key FROM subjects WHERE id = ?1",
                params![resolved_subject_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .map_err(db_err)?;
        let dst_slug = sanitize_folder_name(&dst_name, &dst_ckey);

        {
            let mut stmt = tx
                .prepare(
                    "UPDATE photos
                     SET subject_id = ?1,
                         pose_id = ?2,
                         photo_type = ?3,
                         subject_cluster_id = ?4,
                         duplicate_group_id = ?5
                     WHERE id = ?6",
                )
                .map_err(db_err)?;
            for &pid in photo_ids {
                stmt.execute(params![
                    resolved_subject_id,
                    resolved_pose_id,
                    dst_cat,
                    dst_slug,
                    pose_gkey,
                    pid
                ])
                .map_err(db_err)?;
            }
        }

        affected_subjects.insert(resolved_subject_id);
        affected_poses.insert(resolved_pose_id);

        // Clean up vacated poses if the parent subject still has other poses
        let vacated_candidates: Vec<i64> = affected_poses.iter().copied().collect();
        for p_id in vacated_candidates {
            if p_id == resolved_pose_id {
                continue;
            }
            let rem: i64 = tx
                .query_row(
                    "SELECT COUNT(*) FROM photos WHERE pose_id = ?1",
                    params![p_id],
                    |r| r.get(0),
                )
                .map_err(db_err)?;
            if rem == 0 {
                if let Some(parent_sid) = tx
                    .query_row(
                        "SELECT subject_id FROM poses WHERE id = ?1",
                        params![p_id],
                        |r| r.get::<_, i64>(0),
                    )
                    .optional()
                    .map_err(db_err)?
                {
                    let sibling_cnt: i64 = tx
                        .query_row(
                            "SELECT COUNT(*) FROM poses WHERE subject_id = ?1",
                            params![parent_sid],
                            |r| r.get(0),
                        )
                        .map_err(db_err)?;
                    if sibling_cnt > 1 {
                        tx.execute("DELETE FROM poses WHERE id = ?1", params![p_id])
                            .map_err(db_err)?;
                        affected_poses.remove(&p_id);
                    }
                }
            }
        }

        let s_vec: Vec<i64> = affected_subjects.into_iter().collect();
        let p_vec: Vec<i64> = affected_poses.into_iter().collect();
        Self::recompute_rankings_and_covers_in_tx(&tx, shoot_id, Some(&s_vec), Some(&p_vec))?;
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![shoot_id],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)?;

        Ok((resolved_subject_id, resolved_pose_id))
    }

    /// Updates rejection status (`X` key) or manual star rating (`1..=5` keys) and immediately
    /// triggers pose winner & subject/photoshoot cover re-election.
    pub fn update_photo_culling(
        &self,
        photo_id: i64,
        is_rejected: Option<bool>,
        manual_rating: Option<i32>,
        clear_manual_rating: bool,
    ) -> Result<Option<PhotoRecord>> {
        let mut conn = self.connect()?;
        let tx = conn.transaction().map_err(db_err)?;

        let row: Option<(i64, Option<i64>, Option<i64>, bool, Option<i32>)> = tx
            .query_row(
                "SELECT photoshoot_id, subject_id, pose_id, is_rejected, manual_rating
                 FROM photos WHERE id = ?1",
                params![photo_id],
                |r| {
                    let rej_i: i64 = r.get(3)?;
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, rej_i != 0, r.get(4)?))
                },
            )
            .optional()
            .map_err(db_err)?;

        let Some((shoot_id, sid, pid, cur_rej, cur_manual)) = row else {
            return Ok(None);
        };

        let new_rej = is_rejected.unwrap_or(cur_rej);
        let new_manual = if clear_manual_rating {
            None
        } else if let Some(r) = manual_rating {
            Some(r.clamp(1, 5))
        } else {
            cur_manual
        };

        tx.execute(
            "UPDATE photos
             SET is_rejected = ?1,
                 manual_rating = ?2,
                 xmp_rating = COALESCE(?2, xmp_rating)
             WHERE id = ?3",
            params![if new_rej { 1 } else { 0 }, new_manual, photo_id],
        )
        .map_err(db_err)?;

        let sids: Vec<i64> = sid.into_iter().collect();
        let pids: Vec<i64> = pid.into_iter().collect();
        Self::recompute_rankings_and_covers_in_tx(&tx, shoot_id, Some(&sids), Some(&pids))?;
        tx.execute(
            "UPDATE photoshoots SET needs_sync = 1 WHERE id = ?1",
            params![shoot_id],
        )
        .map_err(db_err)?;
        tx.commit().map_err(db_err)?;

        self.get_photo_by_id(photo_id)
    }

    fn map_subject_row(row: &Row<'_>) -> rusqlite::Result<SubjectRecord> {
        let cat_s: String = row.get("category")?;
        let tot_i: i64 = row.get("total_photo_count")?;
        let act_i: i64 = row.get("photo_count")?;
        let rej_i: i64 = row.get("rejected_count")?;
        let pose_i: i64 = row.get("pose_count")?;
        Ok(SubjectRecord {
            id: row.get("id")?,
            photoshoot_id: row.get("photoshoot_id")?,
            cluster_key: row.get("cluster_key")?,
            category: Category::from_slug(&cat_s).unwrap_or(Category::Other),
            name: row.get("name")?,
            cover_photo_id: row.get("cover_photo_id")?,
            cover_thumb_path: row.get("cover_thumb_path")?,
            sort_order: row.get("sort_order")?,
            photo_count: act_i.max(0) as usize,
            total_photo_count: tot_i.max(0) as usize,
            rejected_count: rej_i.max(0) as usize,
            pose_count: pose_i.max(0) as usize,
            top_score: row.get("top_score")?,
        })
    }

    fn map_photo_row(row: &Row<'_>) -> rusqlite::Result<PhotoRecord> {
        let cat_opt: Option<String> = row.get("photo_type")?;
        let status_s: String = row.get("status")?;
        let rej_i: i64 = row.get("is_rejected")?;
        Ok(PhotoRecord {
            id: row.get("id")?,
            photoshoot_id: row.get("photoshoot_id")?,
            subject_id: row.get("subject_id")?,
            pose_id: row.get("pose_id")?,
            filepath: row.get("filepath")?,
            file_hash: row.get("file_hash")?,
            captured_at: row.get("captured_at")?,
            exif_json: row.get("exif_json")?,
            thumb_path: row.get("thumb_path")?,
            photo_type: cat_opt.as_deref().and_then(Category::from_slug),
            type_confidence: row.get("type_confidence")?,
            subject_cluster_id: row.get("subject_cluster_id")?,
            duplicate_group_id: row.get("duplicate_group_id")?,
            phash: row.get("phash")?,
            sharpness_global: row.get("sharpness_global")?,
            sharpness_eyes: row.get("sharpness_eyes")?,
            ear_score: row.get("ear_score")?,
            exposure_score: row.get("exposure_score")?,
            highlight_clip_ratio: row.get("highlight_clip_ratio").ok().flatten(),
            shadow_clip_ratio: row.get("shadow_clip_ratio").ok().flatten(),
            final_score: row.get("final_score")?,
            rank_in_pose: row.get("rank_in_pose")?,
            xmp_rating: row.get("xmp_rating")?,
            manual_rating: row.get("manual_rating")?,
            is_rejected: rej_i != 0,
            status: PhotoStatus::from_slug(&status_s),
            subject_name: row.get("subject_name").ok().flatten(),
            pose_name: row.get("pose_name").ok().flatten(),
            face_mesh_json: row.get("face_mesh_json").ok().flatten(),
        })
    }
}

fn cluster_prefix_for_category(category_slug: &str) -> &'static str {
    if Category::from_slug(category_slug) == Some(Category::Portrait) {
        "Pose"
    } else {
        "Angle"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_f32_vector_blob_roundtrip() {
        let original = vec![-0.42_f32, 0.0, 0.123_456, 1.0, std::f32::consts::PI];
        let (blob, dim) = serialize_f32_vector(&original);
        assert_eq!(dim, 5);
        assert_eq!(blob.len(), 20);
        let decoded = deserialize_f32_vector(&blob, Some(5)).unwrap();
        assert_eq!(decoded, original);
        assert!(deserialize_f32_vector(&blob, Some(4)).is_err());
    }

    #[test]
    fn test_schema_migrations_and_rejection_winner_reelection() {
        let dir = tempdir().unwrap();
        let db = Database::open(dir.path().join("test.sqlite3")).unwrap();

        let shoot = db
            .create_photoshoot(
                "Wedding Shoot",
                &PhotoshootSources {
                    files: vec![],
                    folders: vec!["/tmp/raws".into()],
                    recursive: true,
                },
                None,
            )
            .unwrap();

        let (p1, _) = db
            .upsert_ingested_photo(
                shoot.id,
                "/tmp/raws/IMG_0001.CR3",
                "hash1",
                Some(1_700_000_001.0),
                &ExifMetadata::default(),
                Some("/tmp/cache/h1.jpg"),
            )
            .unwrap();
        let (p2, _) = db
            .upsert_ingested_photo(
                shoot.id,
                "/tmp/raws/IMG_0002.CR3",
                "hash2",
                Some(1_700_000_002.0),
                &ExifMetadata::default(),
                Some("/tmp/cache/h2.jpg"),
            )
            .unwrap();

        db.update_classifications_batch(&[
            (p1, Category::Portrait, 0.96),
            (p2, Category::Portrait, 0.94),
        ])
        .unwrap();

        db.update_clusters_batch(&[
            (
                p1,
                "subject_01".into(),
                "portrait_subject_01_dup_01".into(),
                Some("aaaa0000aaaa0000".into()),
            ),
            (
                p2,
                "subject_01".into(),
                "portrait_subject_01_dup_01".into(),
                Some("aaaa0000aaaa0001".into()),
            ),
        ])
        .unwrap();

        db.update_scores_batch(&[
            ScoreUpdateRow {
                photo_id: p1,
                sharpness_global: 92.0,
                sharpness_eyes: Some(95.0),
                ear_score: Some(0.28),
                exposure_score: 88.0,
                highlight_clip_ratio: 0.01,
                shadow_clip_ratio: 0.02,
                final_score: 91.5,
                rank_in_pose: 1,
                xmp_rating: 5,
                face_mesh_json: Some("{\"face_detected\":true}".into()),
            },
            ScoreUpdateRow {
                photo_id: p2,
                sharpness_global: 80.0,
                sharpness_eyes: Some(82.0),
                ear_score: Some(0.27),
                exposure_score: 85.0,
                highlight_clip_ratio: 0.03,
                shadow_clip_ratio: 0.04,
                final_score: 81.0,
                rank_in_pose: 2,
                xmp_rating: 3,
                face_mesh_json: None,
            },
        ])
        .unwrap();

        db.sync_photoshoot_structure_from_pipeline(shoot.id)
            .unwrap();

        let subjects = db.list_subjects(shoot.id, Some(Category::Portrait)).unwrap();
        assert_eq!(subjects.len(), 1);
        assert_eq!(subjects[0].cover_photo_id, Some(p1));

        // Reject p1 -> p2 must automatically become pose winner (5 stars, rank 1) & subject cover!
        db.update_photo_culling(p1, Some(true), None, false)
            .unwrap();

        let updated_p2 = db.get_photo_by_id(p2).unwrap().unwrap();
        assert_eq!(updated_p2.rank_in_pose, Some(1));
        assert_eq!(updated_p2.xmp_rating, Some(5));

        let subjects_after = db.list_subjects(shoot.id, Some(Category::Portrait)).unwrap();
        assert_eq!(subjects_after[0].cover_photo_id, Some(p2));

        let shoot_after = db.get_photoshoot(shoot.id).unwrap().unwrap();
        assert_eq!(shoot_after.cover_photo_id, Some(p2));
        assert!(shoot_after.needs_sync);
    }

    #[test]
    fn test_pose_and_angle_naming_and_merge_renumbering() {
        let dir = tempdir().unwrap();
        let db = Database::open(dir.path().join("merge_test.sqlite3")).unwrap();
        let shoot = db
            .create_photoshoot(
                "Merge Test",
                &PhotoshootSources {
                    files: vec![],
                    folders: vec![],
                    recursive: false,
                },
                None,
            )
            .unwrap();

        // Portrait subjects: Pose 1, Pose 2, ...
        let s1 = db.create_subject(shoot.id, Category::Portrait, "Alice").unwrap();
        let s2 = db.create_subject(shoot.id, Category::Portrait, "Bob").unwrap();
        db.create_pose(s1.id, None).unwrap();

        let s1_detail = db.get_subject_detail(s1.id).unwrap().unwrap();
        let s1_names: Vec<&str> = s1_detail.poses.iter().map(|p| p.pose.name.as_str()).collect();
        assert_eq!(s1_names, vec!["Pose 1", "Pose 2"]);

        db.merge_subjects(s2.id, s1.id).unwrap();
        let merged = db.get_subject_detail(s1.id).unwrap().unwrap();
        let merged_names: Vec<&str> = merged.poses.iter().map(|p| p.pose.name.as_str()).collect();
        assert_eq!(merged_names, vec!["Pose 1", "Pose 2", "Pose 3"]);

        // Landscape subjects: Angle 1, Angle 2, ...
        let l1 = db.create_subject(shoot.id, Category::Landscape, "Mountain").unwrap();
        let l2 = db.create_subject(shoot.id, Category::Landscape, "Lake").unwrap();
        db.merge_subjects(l2.id, l1.id).unwrap();
        let merged_land = db.get_subject_detail(l1.id).unwrap().unwrap();
        let land_names: Vec<&str> = merged_land
            .poses
            .iter()
            .map(|p| p.pose.name.as_str())
            .collect();
        assert_eq!(land_names, vec!["Angle 1", "Angle 2"]);
    }

    #[test]
    fn test_rename_delete_pose_and_delete_subject() {
        let dir = tempdir().unwrap();
        let db = Database::open(dir.path().join("crud_test.sqlite3")).unwrap();
        let shoot = db
            .create_photoshoot(
                "CRUD Test",
                &PhotoshootSources {
                    files: vec![],
                    folders: vec![],
                    recursive: false,
                },
                None,
            )
            .unwrap();

        let s1 = db.create_subject(shoot.id, Category::Portrait, "Alice").unwrap();
        let p_extra = db.create_pose(s1.id, None).unwrap();
        let (ph_id, _) = db
            .upsert_ingested_photo(
                shoot.id,
                "/tmp/IMG_1.ARW",
                "h1",
                None,
                &ExifMetadata::default(),
                None,
            )
            .unwrap();
        db.move_photos(&[ph_id], Some(s1.id), Some(p_extra.id), false)
            .unwrap();

        // Rename pose
        db.rename_pose(p_extra.id, "Side Profile").unwrap();
        let detail = db.get_subject_detail(s1.id).unwrap().unwrap();
        assert!(detail.poses.iter().any(|p| p.pose.name == "Side Profile"));

        // Delete pose (non-destructive: photo keeps subject_id, pose_id becomes NULL)
        db.delete_pose(p_extra.id).unwrap();
        let detail_after_pose = db.get_subject_detail(s1.id).unwrap().unwrap();
        assert!(!detail_after_pose
            .poses
            .iter()
            .any(|p| p.pose.id == p_extra.id));

        // Delete subject (non-destructive: photo still exists)
        db.delete_subject(s1.id).unwrap();
        assert!(db.get_subject_detail(s1.id).unwrap().is_none());
        assert!(db.get_photo_by_id(ph_id).unwrap().is_some());
    }
}
