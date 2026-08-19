//! Rust reference store/index/retrieval used by the native host.
//!
//! The persistent format intentionally mirrors the Python oracle: append-only
//! JSONL traces plus the existing `mmem.db` sidecar for sessions and curation
//! status.  This lets both runtimes read the same data during migration and
//! makes a Rust host restart lossless.

use crate::hierarchy_index::{HierarchyNodeHit, HierarchyNodeRecord, TantivyHierarchyIndex};
use crate::lexical::TantivyLexicalIndex;
use crate::qdrant_dense::QdrantDenseIndex;
use crate::retrieval;
use crate::timing;
use crate::worker::WorkerClient;
use chrono::{SecondsFormat, Utc};
use fs4::fs_std::FileExt;
use memmap2::Mmap;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};
use uuid::Uuid;

const DENSE_INDEX_VERSION: u8 = 2;
const DENSE_NORMALIZATION: &str = "l2";
const DENSE_VECTOR_MAGIC: &[u8; 8] = b"MMEMVEC1";
const DENSE_IDS_MAGIC: &[u8; 8] = b"MMEMIDS1";
const DENSE_BINARY_VERSION: u32 = 1;
const DENSE_VECTOR_HEADER_LEN: usize = 8 + 4 + 4 + 8;
const DENSE_IDS_HEADER_LEN: usize = 8 + 4 + 8;
const STALE_SNAPSHOT: &str = "dense snapshot became stale while building";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceUnit {
    pub id: String,
    pub session_id: String,
    pub project: String,
    pub timestamp: String,
    pub content: String,
    #[serde(default = "default_observation")]
    pub hook_type: String,
    #[serde(default = "default_observation")]
    pub source_type: String,
    #[serde(default)]
    pub metadata: Value,
    #[serde(default)]
    pub seq: Option<i64>,
    #[serde(skip)]
    pub status: String,
    #[serde(skip)]
    pub superseded_by: Option<String>,
    #[serde(skip)]
    pub invalidated_reason: Option<String>,
}

#[derive(Debug, Clone)]
struct DenseIndex {
    version: u8,
    model_identity: String,
    dimension: usize,
    normalization: String,
    content_generation: GenerationSnapshot,
    vectors: HashMap<String, Vec<f32>>,
    ids: Vec<String>,
    id_to_row: HashMap<String, usize>,
    mapped: Option<Arc<MappedDense>>,
    ann: Option<Arc<QdrantDenseIndex>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseKernel {
    ScalarF32,
    Avx2,
}

#[derive(Debug, Clone)]
struct DenseScores {
    values: Vec<f32>,
    present: Vec<bool>,
    sparse: Option<HashMap<usize, f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DenseManifest {
    version: u8,
    model_identity: String,
    dimension: usize,
    normalization: String,
    #[serde(default)]
    content_generation: GenerationSnapshot,
    vector_count: usize,
    vectors_file: String,
    ids_file: String,
    vectors_bytes: u64,
    ids_bytes: u64,
    vectors_sha256: String,
    ids_sha256: String,
}

#[derive(Debug, Clone)]
struct MappedDense {
    mmap: Arc<Mmap>,
    vector_offset: usize,
    vector_count: usize,
    dimension: usize,
}

impl DenseIndex {
    fn rebuild_row_index(&mut self) {
        if self.mapped.is_some() {
            return;
        }
        self.ids = self.vectors.keys().cloned().collect();
        self.ids.sort_unstable();
        self.id_to_row = self
            .ids
            .iter()
            .enumerate()
            .map(|(row, id)| (id.clone(), row))
            .collect();
    }

    fn vector_count(&self) -> usize {
        self.mapped
            .as_ref()
            .map_or_else(|| self.vectors.len(), |_| self.ids.len())
    }

    fn contains_id(&self, id: &str) -> bool {
        if self.mapped.is_some() {
            self.id_to_row.contains_key(id)
        } else {
            self.vectors.contains_key(id)
        }
    }

    fn ids_complete(&self, current_ids: &HashSet<String>) -> bool {
        self.vector_count() == current_ids.len()
            && current_ids.iter().all(|id| self.contains_id(id))
    }

    fn vectors_valid(&self) -> bool {
        self.mapped.as_ref().is_some_and(|mapped| {
            mapped.vector_count == self.ids.len() && mapped.dimension == self.dimension
        }) || self
            .vectors
            .values()
            .all(|vector| vector.len() == self.dimension && is_l2_normalized(vector))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn score(&self, id: &str, query: &[f32]) -> Option<f64> {
        if let Some(vector) = self.vectors.get(id) {
            return Some(cosine(query, vector));
        }
        let mapped = self.mapped.as_ref()?;
        let row = *self.id_to_row.get(id)?;
        self.score_mapped_row_f32(mapped, row, query, DenseKernel::ScalarF32)
            .map(f64::from)
    }

    fn score_all_f32(&self, query: &[f32], kernel: DenseKernel) -> Vec<f32> {
        let mut scores = vec![0.0; self.vector_count()];
        if let Some(mapped) = self.mapped.as_ref() {
            // The artifact is written in row order. Scoring rows sequentially
            // keeps the OS/page-cache path linear instead of following the
            // trace-order ID lookup into random mmap pages for every query.
            self.score_mapped_scalar(mapped, query, &mut scores, kernel);
        } else {
            for (row, id) in self.ids.iter().enumerate() {
                if let Some(vector) = self.vectors.get(id) {
                    scores[row] = cosine_f32(query, vector, kernel);
                }
            }
            if self.ids.is_empty() {
                for (row, vector) in self.vectors.values().enumerate() {
                    scores[row] = cosine_f32(query, vector, kernel);
                }
            }
        }
        scores
    }

    fn score_rows_f32(&self, query: &[f32], rows: &[usize], kernel: DenseKernel) -> Vec<f32> {
        rows.iter()
            .map(|row| {
                self.mapped
                    .as_ref()
                    .and_then(|mapped| self.score_mapped_row_f32(mapped, *row, query, kernel))
                    .or_else(|| {
                        self.ids
                            .get(*row)
                            .and_then(|id| self.vectors.get(id))
                            .map(|vector| cosine_f32(query, vector, kernel))
                    })
                    .unwrap_or(0.0)
            })
            .collect()
    }

    fn score_mapped_scalar(
        &self,
        mapped: &MappedDense,
        query: &[f32],
        scores: &mut [f32],
        kernel: DenseKernel,
    ) {
        for row in 0..scores.len() {
            scores[row] = self
                .score_mapped_row_f32(mapped, row, query, kernel)
                .unwrap_or(0.0);
        }
    }

    fn score_mapped_row_f32(
        &self,
        mapped: &MappedDense,
        row: usize,
        query: &[f32],
        kernel: DenseKernel,
    ) -> Option<f32> {
        if row >= mapped.vector_count || query.len() != mapped.dimension {
            return None;
        }
        let start = mapped.vector_offset.checked_add(
            row.checked_mul(mapped.dimension)?
                .checked_mul(std::mem::size_of::<f32>())?,
        )?;
        let byte_len = mapped.dimension.checked_mul(std::mem::size_of::<f32>())?;
        let end = start.checked_add(byte_len)?;
        let _bytes = mapped.mmap.get(start..end)?;
        #[cfg(target_endian = "little")]
        {
            // The binary contract is little-endian f32 and mmap offsets are
            // four-byte aligned. Decode the row once as a typed slice so the
            // hot score loop does not rebuild/check a byte slice per value.
            let vector = unsafe {
                std::slice::from_raw_parts(
                    mapped.mmap.as_ptr().add(start).cast::<f32>(),
                    mapped.dimension,
                )
            };
            Some(cosine_f32(query, vector, kernel))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let bytes = _bytes;
            let mut dot = 0.0_f32;
            for (index, value) in query.iter().enumerate() {
                let offset = index * std::mem::size_of::<f32>();
                let vector_value =
                    f32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?);
                dot += *value * vector_value;
            }
            Some(dot)
        }
    }

    fn materialize_vectors(&mut self) -> Result<(), String> {
        let Some(mapped) = self.mapped.take() else {
            return Ok(());
        };
        let mut vectors = HashMap::with_capacity(self.ids.len());
        for (row, id) in self.ids.iter().enumerate() {
            let start = mapped
                .vector_offset
                .checked_add(
                    row.checked_mul(mapped.dimension)
                        .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                        .ok_or_else(|| "dense vector row offset overflow".to_owned())?,
                )
                .ok_or_else(|| "dense vector offset overflow".to_owned())?;
            let byte_len = mapped
                .dimension
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| "dense vector byte length overflow".to_owned())?;
            let end = start
                .checked_add(byte_len)
                .ok_or_else(|| "dense vector end overflow".to_owned())?;
            let bytes = mapped
                .mmap
                .get(start..end)
                .ok_or_else(|| "dense vector file is truncated".to_owned())?;
            let mut vector = Vec::with_capacity(mapped.dimension);
            for chunk in bytes.chunks_exact(std::mem::size_of::<f32>()) {
                vector.push(f32::from_le_bytes(
                    chunk
                        .try_into()
                        .map_err(|_| "decode dense vector bytes".to_owned())?,
                ));
            }
            vectors.insert(id.clone(), vector);
        }
        self.vectors = vectors;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct NativeStore {
    pub root: PathBuf,
    units_cache: Arc<Mutex<HashMap<Option<String>, Arc<LoadedProject>>>>,
    units_cache_order: Arc<Mutex<Vec<Option<String>>>>,
    dense_cache: Arc<Mutex<HashMap<String, Arc<DenseIndex>>>>,
    dense_cache_order: Arc<Mutex<Vec<String>>>,
    dense_build_lock: Arc<Mutex<()>>,
    cache_limit: usize,
}

#[derive(Debug, Clone)]
struct ScoredUnit {
    unit: TraceUnit,
    score: f64,
    supersedes: Option<String>,
    supersedes_reason: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct ScoredPosition {
    position: usize,
    score: f32,
}

#[derive(Debug, Clone)]
struct LoadedProject {
    signature: StoreSignature,
    generation: GenerationSnapshot,
    content_generation: GenerationSnapshot,
    units: Vec<TraceUnit>,
    unit_positions: HashMap<String, usize>,
    lexical: LexicalIndex,
    hierarchy: Arc<retrieval::Hierarchy>,
    hierarchy_search: Option<Arc<TantivyHierarchyIndex>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct GenerationSnapshot(Vec<(String, i64)>);

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HierarchyArtifact {
    content_generation: GenerationSnapshot,
    unit_ids: Vec<String>,
    hierarchy: retrieval::Hierarchy,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StoreSignature {
    database: Option<FileSignature>,
    traces: Vec<FileSignature>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileSignature {
    path: PathBuf,
    length: u64,
    modified: Option<SystemTime>,
}

#[derive(Debug, Clone)]
struct LexicalIndex {
    terms: HashMap<String, usize>,
    term_frequencies: Vec<HashMap<usize, u32>>,
    document_lengths: Vec<u32>,
    idf: Vec<f32>,
    avg_len: f32,
    persistent: Option<Arc<TantivyLexicalIndex>>,
}

impl LexicalIndex {
    fn empty() -> Self {
        Self {
            terms: HashMap::new(),
            term_frequencies: Vec::new(),
            document_lengths: Vec::new(),
            idf: Vec::new(),
            avg_len: 0.0,
            persistent: None,
        }
    }

    fn build(units: &[TraceUnit]) -> Self {
        let mut terms = HashMap::new();
        let mut term_frequencies = Vec::with_capacity(units.len());
        let mut document_lengths = Vec::with_capacity(units.len());
        let mut document_frequency = Vec::new();

        for unit in units {
            let mut frequencies = HashMap::new();
            for token in tokenize(&unit.content) {
                let term_id = if let Some(term_id) = terms.get(&token) {
                    *term_id
                } else {
                    let term_id = document_frequency.len();
                    terms.insert(token, term_id);
                    document_frequency.push(0);
                    term_id
                };
                *frequencies.entry(term_id).or_insert(0) += 1;
            }
            for term_id in frequencies.keys() {
                document_frequency[*term_id] += 1;
            }
            document_lengths.push(frequencies.values().sum());
            term_frequencies.push(frequencies);
        }

        let n = term_frequencies.len() as f32;
        let avg_len = document_lengths.iter().sum::<u32>() as f32 / n.max(1.0);
        let mut idf = Vec::with_capacity(document_frequency.len());
        for frequency in document_frequency {
            let df = frequency as f32;
            idf.push(((n - df + 0.5) / (df + 0.5)).ln());
        }
        let average_idf = if idf.is_empty() {
            0.0
        } else {
            idf.iter().sum::<f32>() / idf.len() as f32
        };
        for value in &mut idf {
            if *value < 0.0 {
                *value = 0.25 * average_idf;
            }
        }

        Self {
            terms,
            term_frequencies,
            document_lengths,
            idf,
            avg_len,
            persistent: None,
        }
    }

    fn with_persistent(mut self, persistent: TantivyLexicalIndex) -> Self {
        self.persistent = Some(Arc::new(persistent));
        self
    }
}

#[cfg(not(windows))]
fn atomic_replace(temp: &Path, destination: &Path) -> std::io::Result<()> {
    fs::rename(temp, destination)
}

#[cfg(windows)]
fn atomic_replace(temp: &Path, destination: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };

    let temp_wide: Vec<u16> = temp.as_os_str().encode_wide().chain([0]).collect();
    let destination_wide: Vec<u16> = destination.as_os_str().encode_wide().chain([0]).collect();
    let replaced = unsafe {
        MoveFileExW(
            temp_wide.as_ptr(),
            destination_wide.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if replaced == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(unix)]
fn sync_parent_directory(path: &Path) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    File::open(parent)?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent_directory(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

struct DenseWriterGuard {
    file: File,
}

impl DenseWriterGuard {
    fn acquire(path: PathBuf) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| format!("create dense lock directory: {err}"))?;
        }
        let timeout = std::env::var("MMEM_DENSE_LOCK_TIMEOUT_SECS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(180);
        let deadline = std::time::Instant::now() + Duration::from_secs(timeout);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)
            .map_err(|err| format!("open dense writer lock: {err}"))?;
        loop {
            match file.try_lock_exclusive() {
                Ok(true) => return Ok(Self { file }),
                Ok(false) => {}
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(err) => return Err(format!("acquire dense writer lock: {err}")),
            }
            if std::time::Instant::now() >= deadline {
                return Err(format!(
                    "timed out waiting for dense writer lock after {timeout}s: {}",
                    path.display()
                ));
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
}

impl Drop for DenseWriterGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

impl NativeStore {
    pub fn from_env() -> Result<Self, String> {
        let raw = std::env::var("MMEM_DATA_DIR").unwrap_or_else(|_| ".mmem-data".to_owned());
        let path = PathBuf::from(raw);
        let root = if path.is_absolute() {
            path
        } else {
            std::env::current_dir()
                .map_err(|err| format!("resolve MMEM_DATA_DIR: {err}"))?
                .join(path)
        };
        Self::new(root)
    }

    pub fn new(root: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(&root).map_err(|err| format!("create native data root: {err}"))?;
        let store = Self {
            root,
            units_cache: Arc::new(Mutex::new(HashMap::new())),
            units_cache_order: Arc::new(Mutex::new(Vec::new())),
            dense_cache: Arc::new(Mutex::new(HashMap::new())),
            dense_cache_order: Arc::new(Mutex::new(Vec::new())),
            dense_build_lock: Arc::new(Mutex::new(())),
            cache_limit: std::env::var("MMEM_NATIVE_MAX_CACHED_PROJECTS")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|value| *value > 0)
                .unwrap_or(4),
        };
        store.with_connection(|conn| {
            conn.execute_batch(
                "
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT NOT NULL,
                    project TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    observation_count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (session_id, project)
                );
                CREATE TABLE IF NOT EXISTS unit_status (
                    observation_id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    superseded_by TEXT,
                    invalidated_at TEXT,
                    invalidated_reason TEXT,
                    invalidated_by TEXT
                );
                CREATE TABLE IF NOT EXISTS observation_projection (
                    observation_id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    content TEXT NOT NULL,
                    hook_type TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    metadata TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS observation_projection_project_order
                    ON observation_projection(project, session_id, seq, timestamp, observation_id);
                CREATE TABLE IF NOT EXISTS projection_trace_state (
                    project TEXT NOT NULL,
                    trace_path TEXT NOT NULL,
                    byte_offset INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (project, trace_path)
                );
                CREATE TABLE IF NOT EXISTS lexical_index_state (
                    index_name TEXT PRIMARY KEY,
                    last_projection_rowid INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS qdrant_dense_membership (
                    project TEXT NOT NULL,
                    observation_id TEXT NOT NULL,
                    PRIMARY KEY (project, observation_id)
                );
                CREATE TABLE IF NOT EXISTS qdrant_dense_state (
                    project TEXT PRIMARY KEY,
                    model_identity TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    normalization TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dense_incremental_state (
                    project TEXT NOT NULL,
                    observation_id TEXT NOT NULL,
                    byte_offset INTEGER NOT NULL,
                    byte_len INTEGER NOT NULL,
                    model_identity TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    PRIMARY KEY (project, observation_id)
                );
                CREATE TABLE IF NOT EXISTS hierarchy_index_state (
                    project TEXT PRIMARY KEY,
                    last_content_generation INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS hierarchy_node_membership (
                    project TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    PRIMARY KEY (project, node_id)
                );
                CREATE TABLE IF NOT EXISTS hierarchy_node_projection (
                    project TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    PRIMARY KEY (project, node_id)
                );
                CREATE TABLE IF NOT EXISTS hierarchy_session_tail (
                    project TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    last_observation_id TEXT NOT NULL,
                    last_seq INTEGER NOT NULL,
                    last_timestamp TEXT NOT NULL,
                    PRIMARY KEY (project, session_id)
                );
                CREATE TABLE IF NOT EXISTS hierarchy_span_member (
                    project TEXT NOT NULL,
                    span_id TEXT NOT NULL,
                    member_id TEXT NOT NULL,
                    PRIMARY KEY (project, span_id, member_id)
                );
                CREATE TABLE IF NOT EXISTS project_generation (
                    project TEXT PRIMARY KEY,
                    generation INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS project_content_generation (
                    project TEXT PRIMARY KEY,
                    generation INTEGER NOT NULL DEFAULT 0
                );
                ",
            )
            .map_err(|err| format!("initialize native store: {err}"))
        })?;
        Ok(store)
    }

    pub fn observe(
        &self,
        content: String,
        session_id: String,
        project: String,
        hook_type: String,
        source_type: String,
        metadata: Value,
    ) -> Result<String, String> {
        let project = project_slug(&project);
        let id = Uuid::new_v4().simple().to_string();
        let mut unit = TraceUnit {
            id: id.clone(),
            session_id,
            project,
            timestamp: now_iso(),
            content,
            hook_type,
            source_type,
            metadata: if metadata.is_object() {
                metadata
            } else {
                json!({})
            },
            seq: None,
            status: "active".to_owned(),
            superseded_by: None,
            invalidated_reason: None,
        };
        self.append(&mut unit)?;
        Ok(id)
    }

    pub fn save(
        &self,
        content: String,
        session_id: String,
        project: String,
        memory_type: String,
        concepts: String,
        files: String,
        supersedes: String,
        supersedes_reason: String,
    ) -> Result<String, String> {
        let metadata = json!({
            "memory_type": memory_type,
            "concepts": split_csv(&concepts),
            "files": split_csv(&files),
            "weight": 2.0,
        });
        let project = project_slug(&project);
        let id = self.observe(
            content,
            if session_id.is_empty() {
                "manual".to_owned()
            } else {
                session_id.clone()
            },
            project.clone(),
            "memory_save".to_owned(),
            "curated".to_owned(),
            metadata,
        )?;
        let old = supersedes.trim();
        if !old.is_empty() {
            let reason = if supersedes_reason.trim().is_empty() {
                format!("superseded by newer save {id}")
            } else {
                supersedes_reason.trim().to_owned()
            };
            self.set_status(old, &project, "superseded", Some(&id), &reason, &session_id)?;
        }
        Ok(id)
    }

    fn append(&self, unit: &mut TraceUnit) -> Result<(), String> {
        let trace_path = self.trace_path(&unit.project, &unit.session_id);
        if let Some(parent) = trace_path.parent() {
            fs::create_dir_all(parent).map_err(|err| format!("create trace directory: {err}"))?;
        }
        let mut conn = self.connection()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| format!("begin trace append: {err}"))?;
        tx.execute(
            "INSERT OR IGNORE INTO sessions (session_id, project, started_at, observation_count) VALUES (?1, ?2, ?3, 0)",
            params![unit.session_id, unit.project, unit.timestamp],
        )
        .map_err(|err| format!("ensure trace session: {err}"))?;
        let seq: i64 = tx
            .query_row(
                "SELECT observation_count FROM sessions WHERE session_id = ?1 AND project = ?2",
                params![unit.session_id, unit.project],
                |row| row.get(0),
            )
            .map_err(|err| format!("read trace sequence: {err}"))?;
        unit.seq = Some(seq);
        let trace_json = json!({
            "id": unit.id,
            "session_id": unit.session_id,
            "project": unit.project,
            "timestamp": unit.timestamp,
            "content": unit.content,
            "hook_type": unit.hook_type,
            "source_type": unit.source_type,
            "metadata": unit.metadata,
            "seq": unit.seq,
        });
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&trace_path)
            .map_err(|err| format!("open trace file: {err}"))?;
        serde_json::to_writer(&mut file, &trace_json)
            .map_err(|err| format!("encode trace unit: {err}"))?;
        file.write_all(b"\n")
            .map_err(|err| format!("append trace unit: {err}"))?;
        tx.execute(
            "UPDATE sessions SET observation_count = observation_count + 1 WHERE session_id = ?1 AND project = ?2",
            params![unit.session_id, unit.project],
        )
        .map_err(|err| format!("update trace sequence: {err}"))?;
        let metadata = serde_json::to_string(&unit.metadata)
            .map_err(|err| format!("encode projection metadata: {err}"))?;
        tx.execute(
            "INSERT OR REPLACE INTO observation_projection
             (observation_id, project, session_id, seq, timestamp, content, hook_type, source_type, metadata)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                unit.id,
                unit.project,
                unit.session_id,
                unit.seq.unwrap_or(seq),
                unit.timestamp,
                unit.content,
                unit.hook_type,
                unit.source_type,
                metadata,
            ],
        )
        .map_err(|err| format!("write observation projection: {err}"))?;
        tx.execute(
            "INSERT INTO project_generation (project, generation) VALUES (?1, 1)
             ON CONFLICT(project) DO UPDATE SET generation = generation + 1",
            params![unit.project],
        )
        .map_err(|err| format!("update project generation: {err}"))?;
        tx.execute(
            "INSERT INTO project_content_generation (project, generation) VALUES (?1, 1)
             ON CONFLICT(project) DO UPDATE SET generation = generation + 1",
            params![unit.project],
        )
        .map_err(|err| format!("update project content generation: {err}"))?;
        tx.commit()
            .map_err(|err| format!("commit trace append: {err}"))?;
        self.invalidate_project_cache(&unit.project);
        Ok(())
    }

    pub fn invalidate(
        &self,
        observation_id: &str,
        reason: &str,
        superseded_by: &str,
        session_id: &str,
    ) -> Result<(), String> {
        if reason.trim().is_empty() {
            return Err("reason is required to invalidate a unit".to_owned());
        }
        let project = self
            .find_project(observation_id)?
            .ok_or_else(|| format!("unknown observation_id: {observation_id}"))?;
        let status = if superseded_by.trim().is_empty() {
            "invalid"
        } else {
            "superseded"
        };
        self.set_status(
            observation_id,
            &project,
            status,
            (!superseded_by.trim().is_empty()).then_some(superseded_by.trim()),
            reason,
            session_id,
        )
    }

    pub fn reactivate(
        &self,
        observation_id: &str,
        session_id: &str,
        reason: &str,
    ) -> Result<(), String> {
        let project = self
            .find_project(observation_id)?
            .ok_or_else(|| format!("unknown observation_id: {observation_id}"))?;
        let mut conn = self.connection()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| format!("begin reactivate: {err}"))?;
        let old: Option<String> = tx
            .query_row(
                "SELECT invalidated_reason FROM unit_status WHERE observation_id = ?1",
                params![observation_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| format!("read curation status: {err}"))?;
        let note = format!("REACTIVATED {} by {}: {}", now_iso(), session_id, reason);
        let merged = match old.filter(|value| !value.is_empty()) {
            Some(value) => format!("{value} | {note}"),
            None => note,
        };
        tx.execute(
            "UPDATE unit_status SET status = 'active', superseded_by = NULL, invalidated_reason = ?1 WHERE observation_id = ?2",
            params![merged, observation_id],
        )
        .map_err(|err| format!("reactivate unit: {err}"))?;
        tx.execute(
            "INSERT INTO project_generation (project, generation) VALUES (?1, 1)
             ON CONFLICT(project) DO UPDATE SET generation = generation + 1",
            params![project],
        )
        .map_err(|err| format!("update project generation: {err}"))?;
        tx.commit()
            .map_err(|err| format!("commit reactivate: {err}"))?;
        self.invalidate_all_project_caches();
        Ok(())
    }

    fn set_status(
        &self,
        observation_id: &str,
        project: &str,
        status: &str,
        superseded_by: Option<&str>,
        reason: &str,
        invalidated_by: &str,
    ) -> Result<(), String> {
        if !matches!(status, "active" | "superseded" | "invalid") {
            return Err(format!("invalid status: {status}"));
        }
        if status != "active" && reason.trim().is_empty() {
            return Err("reason is required when changing status away from active".to_owned());
        }
        let mut conn = self.connection()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| format!("begin status update: {err}"))?;
        tx.execute(
            "INSERT INTO unit_status (observation_id, project, status, superseded_by, invalidated_at, invalidated_reason, invalidated_by)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(observation_id) DO UPDATE SET project=excluded.project, status=excluded.status,
             superseded_by=excluded.superseded_by, invalidated_at=excluded.invalidated_at,
             invalidated_reason=excluded.invalidated_reason, invalidated_by=excluded.invalidated_by",
            params![observation_id, project, status, superseded_by, now_iso(), reason, invalidated_by],
        )
        .map_err(|err| format!("set curation status: {err}"))?;
        tx.execute(
            "INSERT INTO project_generation (project, generation) VALUES (?1, 1)
             ON CONFLICT(project) DO UPDATE SET generation = generation + 1",
            params![project],
        )
        .map_err(|err| format!("update project generation: {err}"))?;
        tx.commit()
            .map_err(|err| format!("commit status update: {err}"))?;
        self.invalidate_project_cache(project);
        Ok(())
    }

    pub fn sessions(&self, project: &str) -> Result<String, String> {
        let conn = self.connection()?;
        let mut stmt = if project.is_empty() {
            conn.prepare("SELECT session_id, project, started_at, ended_at, observation_count FROM sessions WHERE session_id != '' ORDER BY started_at DESC")
        } else {
            conn.prepare("SELECT session_id, project, started_at, ended_at, observation_count FROM sessions WHERE project = ?1 AND session_id != '' ORDER BY started_at DESC")
        }
        .map_err(|err| format!("prepare sessions: {err}"))?;
        let rows = if project.is_empty() {
            stmt.query_map([], session_json)
        } else {
            stmt.query_map(params![project_slug(project)], session_json)
        }
        .map_err(|err| format!("read sessions: {err}"))?;
        let mut output = Vec::new();
        for row in rows {
            output.push(row.map_err(|err| format!("decode session: {err}"))?);
        }
        serde_json::to_string_pretty(&output).map_err(|err| format!("encode sessions: {err}"))
    }

    pub fn recall(
        &self,
        query: &str,
        project: &str,
        limit: usize,
        format: &str,
        include_invalid: bool,
        include_meta: bool,
        worker: Option<&mut WorkerClient>,
    ) -> Result<String, String> {
        let project_filter = if project.is_empty() {
            None
        } else {
            Some(project_slug(project))
        };
        if env_flag("MMEM_NATIVE_CANDIDATE_MODE") {
            if let Some(project) = project_filter.as_deref() {
                return self.recall_candidate(
                    query,
                    project,
                    limit,
                    format,
                    include_invalid,
                    include_meta,
                    worker,
                );
            }
        }
        let mut worker = worker;
        for attempt in 0..3 {
            let load_started = std::time::Instant::now();
            let loaded = self.load_project(project_filter.as_deref())?;
            timing::log(
                "store.load_project",
                load_started,
                json!({
                    "project": project_filter,
                    "attempt": attempt,
                    "units": loaded.units.len(),
                }),
            );
            match self.recall_loaded(
                query,
                project_filter.as_deref(),
                &loaded,
                limit,
                format,
                include_invalid,
                include_meta,
                worker.as_deref_mut(),
            ) {
                Err(err) if err == STALE_SNAPSHOT => continue,
                result => return result,
            }
        }
        Err("store changed repeatedly while recalling".to_owned())
    }

    fn recall_candidate(
        &self,
        query: &str,
        project: &str,
        limit: usize,
        format: &str,
        include_invalid: bool,
        include_meta: bool,
        mut worker: Option<&mut WorkerClient>,
    ) -> Result<String, String> {
        let query_vector = if use_qdrant_dense() {
            worker
                .as_deref_mut()
                .map(|worker| embed_query_vector(worker, query))
                .transpose()?
        } else {
            None
        };
        self.ensure_candidate_indexes(
            project,
            worker.as_deref_mut(),
            query_vector.as_ref().map(Vec::len),
        )?;
        let lexical_index = self.build_lexical_index(&[])?;
        let persistent = lexical_index.persistent.as_ref().ok_or_else(|| {
            "candidate mode requires persistent Tantivy lexical backend".to_owned()
        })?;
        let lexical_base = env_usize("MMEM_NATIVE_LEXICAL_CANDIDATES", 256).max(1);
        let lexical_hard_max = env_usize("MMEM_NATIVE_LEXICAL_MAX", 2048).max(lexical_base);
        let mut lexical_hits = persistent.search_scores(query, lexical_base, Some(project))?;
        let mut candidate_ids = lexical_hits
            .iter()
            .map(|(id, _)| id.clone())
            .collect::<HashSet<_>>();
        let hierarchy_index = TantivyHierarchyIndex::open(
            &self.project_dir(project).join("rust_hierarchy_index-v2"),
        )?;
        let hierarchy_base = env_usize("MMEM_NATIVE_HIERARCHY_CANDIDATES", 64).max(1);
        let hierarchy_hard_max = env_usize("MMEM_NATIVE_HIERARCHY_MAX", 512).max(hierarchy_base);
        let mut hierarchy_hits = hierarchy_index.search(query, hierarchy_base)?;
        let hierarchy_member_cap = env_usize("MMEM_NATIVE_HIERARCHY_MEMBER_CAP", 32);
        let hierarchy_total_cap = env_usize("MMEM_NATIVE_HIERARCHY_TOTAL_CAP", 512);
        let mut hierarchy_members = 0;
        for hit in &hierarchy_hits {
            for member in hit.members.iter().take(hierarchy_member_cap) {
                if hierarchy_members >= hierarchy_total_cap {
                    break;
                }
                candidate_ids.insert(member.clone());
                hierarchy_members += 1;
            }
            if hierarchy_members >= hierarchy_total_cap {
                break;
            }
        }

        let mut dense_scores = HashMap::new();
        let mut dense_hits = Vec::new();
        let dense_base = env_usize("MMEM_DENSE_QDRANT_LIMIT", 512).max(1);
        let dense_hard_max = env_usize("MMEM_DENSE_QDRANT_MAX", 4096).max(dense_base);
        if use_qdrant_dense() {
            if let Some(worker) = worker.as_deref_mut() {
                let model_identity = worker.model_identity().to_owned();
                let query_vector = query_vector
                    .as_ref()
                    .ok_or_else(|| "Qdrant candidate mode requires a worker".to_owned())?;
                let qdrant_path = self.project_dir(project).join("rust_qdrant_dense");
                if qdrant_path.join("edge_config.json").exists() {
                    let ann = QdrantDenseIndex::open_existing(&qdrant_path)?;
                    dense_hits = ann.search(query_vector, dense_base)?;
                    candidate_ids.extend(dense_hits.iter().map(|(id, _)| id.clone()));
                    dense_scores = exact_dense_candidate_scores(
                        &self.project_dir(project),
                        &model_identity,
                        query_vector.len(),
                        query_vector,
                        &dense_hits,
                    )?;
                }
            }
        }
        let mut span_members = self.load_candidate_span_members(
            project,
            &candidate_ids,
            env_usize("MMEM_NATIVE_SPAN_MEMBER_CAP", 32),
            env_usize("MMEM_NATIVE_SPAN_TOTAL_CAP", 512),
        )?;
        for members in span_members.values() {
            candidate_ids.extend(members.iter().cloned());
        }

        let profile = retrieval::build_query_profile(query);
        let date_cues = profile
            .temporal_cues
            .iter()
            .filter(|cue| is_iso_date_only_cue(cue))
            .collect::<Vec<_>>();
        let subject = profile.subject.to_lowercase();
        let lexical_positive_ids = lexical_hits
            .iter()
            .filter(|(_, score)| *score > 0.0)
            .map(|(id, _)| id.as_str())
            .collect::<HashSet<_>>();
        let hierarchy_positive_ids = hierarchy_hits
            .iter()
            .filter(|hit| hit.score > 0.0)
            .flat_map(|hit| hit.members.iter().map(String::as_str))
            .collect::<HashSet<_>>();
        let dense_positive_ids = dense_scores
            .iter()
            .filter(|(_, score)| **score > 0.0)
            .map(|(id, _)| id.as_str())
            .collect::<HashSet<_>>();
        let mut units = self.load_candidate_units(project, &candidate_ids)?;
        if !include_invalid {
            for _ in 0..8 {
                let replacement_ids = units
                    .iter()
                    .filter(|unit| unit.status == "superseded")
                    .filter_map(|unit| unit.superseded_by.clone())
                    .filter(|replacement| !candidate_ids.contains(replacement))
                    .collect::<HashSet<_>>();
                if replacement_ids.is_empty() {
                    break;
                }
                candidate_ids.extend(replacement_ids);
                units = self.load_candidate_units(project, &candidate_ids)?;
            }
        }
        let eligible_count = units
            .iter()
            .filter(|unit| {
                (include_invalid || unit.status == "active")
                    && (include_meta || !is_meta_observation(&unit.content))
                    && (date_cues.is_empty()
                        || date_cues
                            .iter()
                            .any(|cue| timestamp_matches_date(&unit.timestamp, cue)))
                    && (lexical_positive_ids.contains(unit.id.as_str())
                        || hierarchy_positive_ids.contains(unit.id.as_str())
                        || dense_positive_ids.contains(unit.id.as_str())
                        || (!subject.is_empty() && unit.content.to_lowercase().contains(&subject))
                        || (profile.answer_type == "number"
                            && unit.content.chars().any(|ch| ch.is_ascii_digit()))
                        || (profile.answer_type == "path"
                            && (unit.content.contains('/') || unit.content.contains('\\')))
                        || (profile.answer_type == "temporal"
                            && profile
                                .temporal_cues
                                .iter()
                                .any(|cue| unit.timestamp.to_lowercase().contains(cue))))
            })
            .count();
        if eligible_count < limit {
            if lexical_hits.len() < lexical_hard_max {
                let expanded = persistent.search_scores(query, lexical_hard_max, Some(project))?;
                for hit in expanded {
                    candidate_ids.insert(hit.0.clone());
                    lexical_hits.push(hit);
                }
            }
            if hierarchy_hits.len() < hierarchy_hard_max {
                hierarchy_hits = hierarchy_index.search(query, hierarchy_hard_max)?;
                let mut hierarchy_members = 0;
                for hit in &hierarchy_hits {
                    for member in hit.members.iter().take(hierarchy_member_cap) {
                        if hierarchy_members >= hierarchy_total_cap {
                            break;
                        }
                        candidate_ids.insert(member.clone());
                        hierarchy_members += 1;
                    }
                    if hierarchy_members >= hierarchy_total_cap {
                        break;
                    }
                }
            }
            if use_qdrant_dense() {
                if let Some(worker) = worker.as_deref_mut() {
                    let model_identity = worker.model_identity().to_owned();
                    let query_vector = query_vector
                        .as_ref()
                        .ok_or_else(|| "Qdrant candidate mode requires a worker".to_owned())?;
                    let qdrant_path = self.project_dir(project).join("rust_qdrant_dense");
                    if qdrant_path.join("edge_config.json").exists() {
                        let ann = QdrantDenseIndex::open_existing(&qdrant_path)?;
                        if dense_hits.len() < dense_hard_max {
                            dense_hits = ann.search(query_vector, dense_hard_max)?;
                            candidate_ids.extend(dense_hits.iter().map(|(id, _)| id.clone()));
                            dense_scores = exact_dense_candidate_scores(
                                &self.project_dir(project),
                                &model_identity,
                                query_vector.len(),
                                query_vector,
                                &dense_hits,
                            )?;
                        }
                    }
                }
            }
            let expanded_span_members = self.load_candidate_span_members(
                project,
                &candidate_ids,
                env_usize("MMEM_NATIVE_SPAN_MEMBER_CAP", 32),
                env_usize("MMEM_NATIVE_SPAN_TOTAL_CAP", 512),
            )?;
            for (seed, members) in expanded_span_members {
                let entry = span_members.entry(seed).or_default();
                for member in members {
                    candidate_ids.insert(member.clone());
                    if !entry.contains(&member) {
                        entry.push(member);
                    }
                }
            }
            units = self.load_candidate_units(project, &candidate_ids)?;
            if !include_invalid {
                for _ in 0..8 {
                    let replacement_ids = units
                        .iter()
                        .filter(|unit| unit.status == "superseded")
                        .filter_map(|unit| unit.superseded_by.clone())
                        .filter(|replacement| !candidate_ids.contains(replacement))
                        .collect::<HashSet<_>>();
                    if replacement_ids.is_empty() {
                        break;
                    }
                    candidate_ids.extend(replacement_ids);
                    units = self.load_candidate_units(project, &candidate_ids)?;
                }
            }
        }
        if candidate_ids.is_empty() {
            return Ok("No matching observations found.".to_owned());
        }
        let lexical_scores = lexical_hits.into_iter().collect::<HashMap<_, _>>();
        let mut hierarchy_scores = HashMap::new();
        for hit in hierarchy_hits {
            for member in hit.members {
                hierarchy_scores
                    .entry(member)
                    .and_modify(|score| *score = f32::max(*score, hit.score))
                    .or_insert(hit.score);
            }
        }
        let lexical_scores = normalize_sparse_scores(&lexical_scores);
        let dense_scores = normalize_sparse_scores(&dense_scores);
        let hierarchy_scores = normalize_sparse_scores(&hierarchy_scores);
        let mut replacement_scores = HashMap::<String, (f32, String, Option<String>)>::new();
        let unit_links = units
            .iter()
            .map(|unit| {
                (
                    unit.id.clone(),
                    (unit.status.clone(), unit.superseded_by.clone()),
                )
            })
            .collect::<HashMap<_, _>>();
        let mut final_replacements = HashMap::new();
        for unit in &units {
            if unit.status != "superseded" {
                continue;
            }
            let mut current = unit.id.clone();
            for _ in 0..8 {
                let Some((status, Some(next))) = unit_links.get(&current) else {
                    break;
                };
                current = next.clone();
                if status != "superseded" {
                    break;
                }
            }
            if unit_links
                .get(&current)
                .is_some_and(|(status, _)| status == "active")
            {
                final_replacements.insert(unit.id.clone(), current);
            }
        }
        let best_active_lexical = units
            .iter()
            .filter(|unit| {
                unit.status == "active" && (include_meta || !is_meta_observation(&unit.content))
            })
            .filter_map(|unit| lexical_scores.get(&unit.id).copied())
            .fold(0.0, f32::max);
        let candidate_units = units.clone();
        units.sort_by_key(|unit| if unit.status == "superseded" { 0 } else { 1 });
        let mut hits = units
            .into_iter()
            .filter(|unit| {
                if !include_invalid && unit.status != "active" && unit.status != "superseded" {
                    return false;
                }
                if !include_meta && is_meta_observation(&unit.content) {
                    return false;
                }
                date_cues.is_empty()
                    || date_cues
                        .iter()
                        .any(|cue| timestamp_matches_date(&unit.timestamp, cue))
            })
            .filter_map(|unit| {
                let lexical = lexical_scores.get(&unit.id).copied().unwrap_or(0.0);
                let dense = dense_scores.get(&unit.id).copied().unwrap_or(0.0);
                let hierarchy = hierarchy_scores.get(&unit.id).copied().unwrap_or(0.0);
                let combined = env_f32("MMEM_COMBINED_LEXICAL_WEIGHT", 0.55) * lexical
                    + env_f32("MMEM_COMBINED_DENSE_WEIGHT", 0.45) * dense;
                let primary_rho = env_f32("MMEM_RHO", 0.3);
                let view = if retrieval::route_query(&profile) == "local" {
                    primary_rho * hierarchy + (1.0 - primary_rho) * combined
                } else {
                    primary_rho * combined + (1.0 - primary_rho) * hierarchy
                };
                let lexical_rho = if retrieval::route_query(&profile) == "local" {
                    env_f32("MMEM_LEXICAL_RHO_LOCAL", 0.72)
                } else {
                    env_f32("MMEM_LEXICAL_RHO_RELATIONAL", 0.55)
                };
                let mut score = lexical_rho * combined + (1.0 - lexical_rho) * view;
                let lowered = unit.content.to_lowercase();
                if !subject.is_empty() && lowered.contains(&subject) {
                    score += 0.05;
                }
                if profile.answer_type == "number"
                    && unit.content.chars().any(|ch| ch.is_ascii_digit())
                {
                    score += 0.03;
                }
                if profile.answer_type == "path"
                    && (unit.content.contains('/') || unit.content.contains('\\'))
                {
                    score += 0.03;
                }
                if profile.answer_type == "temporal"
                    && profile
                        .temporal_cues
                        .iter()
                        .any(|cue| unit.timestamp.to_lowercase().contains(cue))
                {
                    score += 0.05;
                }
                if unit.status == "superseded" && !include_invalid {
                    if lexical > best_active_lexical {
                        if let Some(replacement) = final_replacements.get(&unit.id) {
                            let marker = (score, unit.id.clone(), unit.invalidated_reason.clone());
                            replacement_scores
                                .entry(replacement.clone())
                                .and_modify(|existing| {
                                    if marker.0 > existing.0 {
                                        *existing = marker.clone();
                                    }
                                })
                                .or_insert(marker);
                        }
                    }
                    return None;
                }
                let marker = replacement_scores.remove(&unit.id);
                if let Some((replacement_score, old_id, reason)) = marker {
                    score = score.max(replacement_score);
                    if score <= 0.0 {
                        return None;
                    }
                    return Some(ScoredUnit {
                        unit,
                        score: f64::from(score),
                        supersedes: Some(old_id),
                        supersedes_reason: reason,
                    });
                }
                if score <= 0.0 {
                    return None;
                }
                Some(ScoredUnit {
                    unit,
                    score: f64::from(score),
                    supersedes: None,
                    supersedes_reason: None,
                })
            })
            .collect::<Vec<_>>();
        if !profile.identifiers.is_empty() {
            let mut lexical_floor_ids = lexical_scores
                .iter()
                .filter_map(|(id, score)| (*score > 0.0).then_some((id, *score)))
                .collect::<Vec<_>>();
            lexical_floor_ids.sort_by(|left, right| {
                right.1.total_cmp(&left.1).then_with(|| left.0.cmp(right.0))
            });
            lexical_floor_ids.truncate(limit.max(1));
            let max_lexical = lexical_floor_ids
                .iter()
                .map(|(_, score)| *score)
                .fold(1.0, f32::max);
            let max_score = hits.iter().map(|hit| hit.score as f32).fold(1.0, f32::max);
            for hit in &mut hits {
                if let Some((_, lexical)) = lexical_floor_ids
                    .iter()
                    .find(|(id, _)| id.as_str() == hit.unit.id)
                {
                    hit.score = hit
                        .score
                        .max(f64::from(max_score * (*lexical / max_lexical) * 0.97));
                }
            }
        }
        let mut top_indices = (0..hits.len()).collect::<Vec<_>>();
        top_indices.sort_by(|left, right| hits[*right].score.total_cmp(&hits[*left].score));
        top_indices.truncate(limit.min(5).max(1));
        let span_factor = env_f32("MMEM_SPAN_FACTOR", 0.25);
        let mut closure_bonus = HashMap::<String, f64>::new();
        for index in top_indices {
            let seed_id = &hits[index].unit.id;
            if let Some(members) = span_members.get(seed_id) {
                for member in members {
                    closure_bonus
                        .entry(member.clone())
                        .and_modify(|bonus| {
                            *bonus = bonus.max(hits[index].score * f64::from(span_factor))
                        })
                        .or_insert(hits[index].score * f64::from(span_factor));
                }
            }
        }
        for hit in &mut hits {
            if let Some(bonus) = closure_bonus.get(&hit.unit.id) {
                hit.score = hit.score.max(*bonus);
            }
        }
        let hit_ids = hits
            .iter()
            .map(|hit| hit.unit.id.clone())
            .collect::<HashSet<_>>();
        for unit in candidate_units {
            if hit_ids.contains(&unit.id) {
                continue;
            }
            let Some(bonus) = closure_bonus.get(&unit.id).copied() else {
                continue;
            };
            if bonus <= 0.0
                || (!include_invalid && unit.status != "active")
                || (!include_meta && is_meta_observation(&unit.content))
                || (!date_cues.is_empty()
                    && !date_cues
                        .iter()
                        .any(|cue| timestamp_matches_date(&unit.timestamp, cue)))
            {
                continue;
            }
            hits.push(ScoredUnit {
                unit,
                score: bonus,
                supersedes: None,
                supersedes_reason: None,
            });
        }
        if !profile.identifiers.is_empty() {
            let max_score = hits.iter().map(|hit| hit.score as f32).fold(1.0, f32::max);
            let max_lexical = lexical_scores.values().copied().fold(1.0, f32::max);
            for hit in &mut hits {
                if let Some(lexical) = lexical_scores.get(&hit.unit.id) {
                    hit.score = hit
                        .score
                        .max(f64::from(max_score * (*lexical / max_lexical) * 0.97));
                }
            }
        }
        hits.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| {
                    lexical_scores
                        .get(&right.unit.id)
                        .copied()
                        .unwrap_or(0.0)
                        .total_cmp(&lexical_scores.get(&left.unit.id).copied().unwrap_or(0.0))
                })
                .then_with(|| left.unit.id.cmp(&right.unit.id))
        });
        hits.truncate(limit.max(1));
        let payload = hits
            .into_iter()
            .map(|hit| {
                json!({
                    "observation_id": hit.unit.id,
                    "score": hit.score,
                    "session_id": hit.unit.session_id,
                    "project": hit.unit.project,
                    "timestamp": hit.unit.timestamp,
                    "hook_type": hit.unit.hook_type,
                    "source_type": hit.unit.source_type,
                    "content": hit.unit.content,
                    "metadata": hit.unit.metadata,
                    "supersedes": hit.supersedes,
                    "supersedes_reason": hit.supersedes_reason,
                })
            })
            .collect();
        Ok(format_values(payload, format))
    }

    fn ensure_candidate_indexes(
        &self,
        project: &str,
        mut worker: Option<&mut WorkerClient>,
        expected_dimension: Option<usize>,
    ) -> Result<(), String> {
        self.ensure_projection_backfilled(Some(project))?;
        let content_generation = self.project_content_generation(Some(project))?;
        let generation = generation_number(&content_generation);
        let key = project;
        let hierarchy_path = self.project_dir(project).join("rust_hierarchy_index-v2");
        let hierarchy_ready = hierarchy_path.join("meta.json").exists()
            && self.with_connection(|conn| {
            let state: Option<i64> = conn
                .query_row(
                    "SELECT last_content_generation FROM hierarchy_index_state WHERE project = ?1",
                    params![key],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| format!("read candidate hierarchy state: {err}"))?;
            let tail_stale: bool = conn
                .query_row(
                    "SELECT EXISTS(
                       SELECT 1 FROM observation_projection p
                       LEFT JOIN hierarchy_session_tail t
                         ON t.project = ?1 AND t.session_id = p.session_id
                       WHERE p.project = ?1
                         AND p.seq = (
                           SELECT MAX(p2.seq) FROM observation_projection p2
                           WHERE p2.project = p.project AND p2.session_id = p.session_id
                         )
                         AND (t.last_observation_id IS NULL OR t.last_observation_id <> p.observation_id)
                     )",
                    params![key],
                    |row| row.get(0),
                )
                .map_err(|err| format!("read candidate hierarchy tail: {err}"))?;
            Ok(state == Some(generation) && !tail_stale)
        })?;
        if !hierarchy_ready {
            let units = self.load_units_uncached(Some(project))?;
            let hierarchy =
                self.load_or_build_hierarchy(Some(project), &units, &content_generation)?;
            self.sync_hierarchy_index(Some(project), &hierarchy, &units, &content_generation)?;
        }
        if use_qdrant_dense() {
            if let Some(worker) = worker.as_deref_mut() {
                self.sync_qdrant_candidate(project, worker, expected_dimension)?;
            }
        }
        Ok(())
    }

    fn sync_qdrant_candidate(
        &self,
        project: &str,
        worker: &mut WorkerClient,
        expected_dimension: Option<usize>,
    ) -> Result<(), String> {
        let model_identity = worker.model_identity().to_owned();
        let current_dimension = if let Some(dimension) = expected_dimension {
            dimension
        } else {
            let probe = worker.embed(vec!["__mmem_dense_dimension_probe__".to_owned()])?;
            if !probe.ok {
                return Err(probe
                    .error
                    .unwrap_or_else(|| "dense dimension probe failed".to_owned()));
            }
            probe
                .dimension
                .or_else(|| {
                    probe
                        .payload
                        .get("vectors")
                        .and_then(|vectors| vectors.get(0))
                        .and_then(Value::as_array)
                        .map(Vec::len)
                })
                .unwrap_or(0)
        };
        if current_dimension == 0 {
            return Err("dense dimension probe returned zero dimension".to_owned());
        }
        let state = self.with_connection(|conn| {
            conn.query_row(
                "SELECT model_identity, dimension, normalization
                 FROM qdrant_dense_state WHERE project = ?1",
                params![project],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, usize>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()
            .map_err(|err| format!("read candidate Qdrant state: {err}"))
        })?;
        let contract_matches = state
            .as_ref()
            .is_some_and(|(model, dimension, normalization)| {
                model == &model_identity
                    && *dimension == current_dimension
                    && normalization == DENSE_NORMALIZATION
            });
        let qdrant_path = self.project_dir(project).join("rust_qdrant_dense");
        if !contract_matches {
            if qdrant_path.exists() {
                fs::remove_dir_all(&qdrant_path)
                    .map_err(|err| format!("reset candidate Qdrant shard: {err}"))?;
            }
            self.with_connection(|conn| {
                conn.execute(
                    "DELETE FROM qdrant_dense_membership WHERE project = ?1",
                    params![project],
                )
                .map_err(|err| format!("reset candidate Qdrant membership: {err}"))?;
                conn.execute(
                    "DELETE FROM dense_incremental_state WHERE project = ?1",
                    params![project],
                )
                .map_err(|err| format!("reset incremental dense state: {err}"))?;
                Ok(())
            })?;
            let incremental_path = self.project_dir(project).join("rust_dense_incremental.bin");
            if incremental_path.exists() {
                fs::remove_file(&incremental_path)
                    .map_err(|err| format!("reset incremental dense vectors: {err}"))?;
            }
        }
        let pending = self.with_connection(|conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT p.observation_id, p.content
                     FROM observation_projection p
                     LEFT JOIN qdrant_dense_membership m
                       ON m.project = p.project AND m.observation_id = p.observation_id
                     WHERE p.project = ?1 AND m.observation_id IS NULL
                     ORDER BY p.rowid",
                )
                .map_err(|err| format!("prepare candidate Qdrant rows: {err}"))?;
            let rows = stmt
                .query_map(params![project], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })
                .map_err(|err| format!("read candidate Qdrant rows: {err}"))?;
            rows.collect::<Result<Vec<_>, _>>()
                .map_err(|err| format!("decode candidate Qdrant rows: {err}"))
        })?;
        if pending.is_empty() {
            return Ok(());
        }
        let mut ann = None;
        let mut dimension = current_dimension;
        let mut inserted = Vec::new();
        let mut incremental_locations = Vec::new();
        for chunk in pending.chunks(32) {
            let response =
                worker.embed(chunk.iter().map(|(_, content)| content.clone()).collect())?;
            if !response.ok {
                return Err(response
                    .error
                    .unwrap_or_else(|| "candidate dense indexing failed".to_owned()));
            }
            let vectors: Vec<Vec<f32>> = serde_json::from_value(
                response
                    .payload
                    .get("vectors")
                    .cloned()
                    .unwrap_or(Value::Null),
            )
            .map_err(|err| format!("decode candidate dense vectors: {err}"))?;
            if vectors.len() != chunk.len() {
                return Err("candidate dense vector count mismatch".to_owned());
            }
            dimension = response
                .dimension
                .unwrap_or_else(|| vectors.first().map_or(0, Vec::len));
            if dimension == 0
                || vectors
                    .iter()
                    .any(|vector| vector.len() != dimension || !is_l2_normalized(vector))
            {
                return Err("candidate dense vector contract mismatch".to_owned());
            }
            if ann.is_none() {
                ann = Some(QdrantDenseIndex::open(&qdrant_path, dimension)?);
            }
            incremental_locations.extend(append_incremental_dense_rows(
                &self.project_dir(project).join("rust_dense_incremental.bin"),
                &model_identity,
                dimension,
                chunk
                    .iter()
                    .zip(vectors.iter())
                    .map(|((id, _), vector)| (id.clone(), vector.clone())),
            )?);
            ann.as_ref()
                .expect("candidate Qdrant index initialized")
                .upsert(chunk.iter().zip(vectors).map(|((id, _), vector)| {
                    inserted.push(id.clone());
                    (id.clone(), vector)
                }))?;
        }
        let mut conn = self.connection()?;
        {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|err| format!("begin candidate Qdrant state: {err}"))?;
            for id in &inserted {
                tx.execute(
                    "INSERT OR IGNORE INTO qdrant_dense_membership (project, observation_id)
                     VALUES (?1, ?2)",
                    params![project, id],
                )
                .map_err(|err| format!("write candidate Qdrant membership: {err}"))?;
            }
            for (id, offset, byte_len) in &incremental_locations {
                tx.execute(
                    "INSERT INTO dense_incremental_state
                     (project, observation_id, byte_offset, byte_len, model_identity, dimension)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                     ON CONFLICT(project, observation_id) DO UPDATE SET
                       byte_offset = excluded.byte_offset,
                       byte_len = excluded.byte_len,
                       model_identity = excluded.model_identity,
                       dimension = excluded.dimension",
                    params![
                        project,
                        id,
                        offset,
                        byte_len,
                        model_identity,
                        dimension as i64
                    ],
                )
                .map_err(|err| format!("write incremental dense state: {err}"))?;
            }
            tx.execute(
                "INSERT INTO qdrant_dense_state (project, model_identity, dimension, normalization)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(project) DO UPDATE SET
                   model_identity = excluded.model_identity,
                   dimension = excluded.dimension,
                   normalization = excluded.normalization",
                params![
                    project,
                    model_identity,
                    dimension as i64,
                    DENSE_NORMALIZATION
                ],
            )
            .map_err(|err| format!("write candidate Qdrant state: {err}"))?;
            tx.commit()
                .map_err(|err| format!("commit candidate Qdrant state: {err}"))?;
        }
        Ok(())
    }

    fn recall_loaded(
        &self,
        query: &str,
        project: Option<&str>,
        loaded: &LoadedProject,
        limit: usize,
        format: &str,
        include_invalid: bool,
        include_meta: bool,
        mut worker: Option<&mut WorkerClient>,
    ) -> Result<String, String> {
        let units = &loaded.units;
        let total_started = std::time::Instant::now();
        let lexical_started = std::time::Instant::now();
        let lexical = lexical_scores_with_index(query, project, units, &loaded.lexical)?;
        let lexical_ms = lexical_started.elapsed().as_secs_f64() * 1000.0;
        let candidate_mode = env_flag("MMEM_NATIVE_CANDIDATE_MODE");
        let dense_candidate_positions = if candidate_mode {
            None
        } else {
            dense_candidate_positions(&lexical, units)
        };
        let dense_started = std::time::Instant::now();
        let dense = if candidate_mode && !use_qdrant_dense() {
            None
        } else if let Some(worker) = worker.as_deref_mut() {
            Some(self.dense_scores(
                query,
                project,
                loaded,
                worker,
                dense_candidate_positions.as_deref(),
            )?)
        } else {
            None
        };
        let dense_ms = dense_started.elapsed().as_secs_f64() * 1000.0;
        let fusion_started = std::time::Instant::now();
        let candidate_set = if candidate_mode {
            let mut candidates = lexical
                .iter()
                .enumerate()
                .filter_map(|(position, score)| (*score > 0.0).then_some(position))
                .collect::<HashSet<_>>();
            if let Some(dense) = dense.as_ref() {
                if let Some(sparse) = dense.sparse.as_ref() {
                    candidates.extend(sparse.keys().copied());
                } else {
                    candidates.extend(
                        dense
                            .present
                            .iter()
                            .enumerate()
                            .filter_map(|(position, present)| (*present).then_some(position)),
                    );
                }
            }
            if let Some(hierarchy_search) = loaded.hierarchy_search.as_ref() {
                let hierarchy_limit = env_usize("MMEM_NATIVE_HIERARCHY_CANDIDATES", 64);
                if let Ok(hits) = hierarchy_search.search(query, hierarchy_limit) {
                    candidates.extend(hierarchy_candidate_positions(
                        &hits,
                        &loaded.hierarchy,
                        units,
                    ));
                }
            }
            Some(candidates)
        } else {
            None
        };
        let lexical_seed = if project.is_some() {
            let seed_limit = if candidate_mode {
                env_usize("MMEM_NATIVE_LEXICAL_CANDIDATES", 256)
            } else {
                limit.max(1).saturating_mul(2).max(10)
            };
            lexical_seed_vector(&lexical, units, seed_limit)
        } else {
            lexical.clone()
        };
        let combined_seed = fuse_score_vectors(&lexical_seed, dense.as_ref());
        let scoped = project.map(|_| {
            retrieval::scoped_retrieval_with_candidates(
                query,
                units,
                &loaded.hierarchy,
                &lexical_seed,
                &combined_seed,
                limit,
                include_invalid,
                include_meta,
                candidate_set.as_ref(),
            )
        });
        let scores = scoped
            .as_ref()
            .map(|retrieval| retrieval.scores.clone())
            .unwrap_or_else(|| combined_seed.clone());
        let mut ranked: Vec<ScoredPosition> = units
            .iter()
            .enumerate()
            .filter_map(|(position, unit)| {
                if candidate_mode
                    && !candidate_set
                        .as_ref()
                        .is_some_and(|candidates| candidates.contains(&position))
                {
                    return None;
                }
                if !include_invalid && unit.status != "active" {
                    return None;
                }
                if !include_meta && is_meta_observation(&unit.content) {
                    return None;
                }
                let score = scores.get(position).copied().unwrap_or(0.0);
                if score <= 0.0 {
                    return None;
                }
                Some(ScoredPosition { position, score })
            })
            .collect();

        let replacement = if !include_invalid {
            let superseded = units
                .iter()
                .enumerate()
                .filter(|(position, unit)| {
                    unit.status == "superseded"
                        && (!candidate_mode
                            || candidate_set
                                .as_ref()
                                .is_some_and(|candidates| candidates.contains(position)))
                        && (include_meta || !is_meta_observation(&unit.content))
                })
                .filter_map(|(position, unit)| {
                    lexical_seed
                        .get(position)
                        .copied()
                        .filter(|score| *score > 0.0)
                        .map(|score| (position, unit, score))
                })
                .max_by(|left, right| left.2.total_cmp(&right.2));
            let active = units
                .iter()
                .enumerate()
                .filter(|(position, unit)| {
                    unit.status == "active"
                        && (!candidate_mode
                            || candidate_set
                                .as_ref()
                                .is_some_and(|candidates| candidates.contains(position)))
                        && (include_meta || !is_meta_observation(&unit.content))
                })
                .filter_map(|(position, _)| lexical_seed.get(position).copied())
                .filter(|score| *score > 0.0)
                .max_by(f32::total_cmp);
            superseded.and_then(|(position, old, old_score)| {
                if active.is_none_or(|score| old_score > score) {
                    let replacement_position =
                        resolve_superseded_position(&old.id, units, &loaded.unit_positions)?;
                    if !include_meta && is_meta_observation(&units[replacement_position].content) {
                        return None;
                    }
                    Some(ScoredUnit {
                        unit: units[replacement_position].clone(),
                        score: f64::from(old_score),
                        supersedes: Some(units[position].id.clone()),
                        supersedes_reason: units[position].invalidated_reason.clone(),
                    })
                } else {
                    None
                }
            })
        } else {
            None
        };

        let ranked_output = if let Some(replacement) = replacement {
            vec![replacement]
        } else {
            let requested_limit = limit.max(1);
            if ranked.len() > requested_limit {
                let kth = requested_limit - 1;
                ranked.select_nth_unstable_by(kth, |left, right| {
                    compare_scored_positions(left, right, units)
                });
                ranked.truncate(requested_limit);
            }
            ranked.sort_unstable_by(|left, right| compare_scored_positions(left, right, units));
            ranked
                .into_iter()
                .map(|candidate| ScoredUnit {
                    unit: units[candidate.position].clone(),
                    score: f64::from(candidate.score),
                    supersedes: None,
                    supersedes_reason: None,
                })
                .collect()
        };
        let fusion_rank_ms = fusion_started.elapsed().as_secs_f64() * 1000.0;
        let format_started = std::time::Instant::now();
        let result = format_hits(&ranked_output, format)?;
        timing::log(
            "store.recall_stages",
            total_started,
            json!({
                "project": project,
                "units": units.len(),
                "lexical_candidates": lexical.iter().filter(|score| **score > 0.0).count(),
                "dense_candidates": dense
                    .as_ref()
                    .map_or(0, |scores| scores.present.iter().filter(|present| **present).count()),
                "dense_kernel": dense_kernel_name(),
                "returned": ranked_output.len(),
                "route": scoped.as_ref().map(|retrieval| retrieval.route.as_str()),
                "hierarchy": scoped
                    .as_ref()
                    .map(|retrieval| json!(retrieval.hierarchy)),
                "lexical_bm25_ms": lexical_ms,
                "dense_path_ms": dense_ms,
                "fusion_rank_ms": fusion_rank_ms,
                "format_ms": format_started.elapsed().as_secs_f64() * 1000.0,
            }),
        );
        Ok(result)
    }

    pub fn smart_search(
        &self,
        query: &str,
        project: &str,
        limit: usize,
        expand_ids: &str,
        format: &str,
        include_invalid: bool,
        include_meta: bool,
        worker: Option<&mut WorkerClient>,
    ) -> Result<String, String> {
        let project_filter = if project.is_empty() {
            None
        } else {
            Some(project_slug(project))
        };
        let mut worker = worker;
        for _ in 0..3 {
            let loaded = self.load_project(project_filter.as_deref())?;
            let mut output = match self.recall_loaded(
                query,
                project_filter.as_deref(),
                &loaded,
                limit,
                "full",
                include_invalid,
                include_meta,
                worker.as_deref_mut(),
            ) {
                Err(err) if err == STALE_SNAPSHOT => continue,
                result => result?,
            };
            if !expand_ids.trim().is_empty() && !project.is_empty() {
                let units = &loaded.units;
                let mut existing: HashSet<String> = serde_json::from_str::<Value>(&output)
                    .ok()
                    .and_then(|value| value.as_array().cloned())
                    .unwrap_or_default()
                    .iter()
                    .filter_map(|item| {
                        item.get("observation_id")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                    })
                    .collect();
                let mut hits: Vec<Value> = serde_json::from_str(&output).unwrap_or_default();
                for wanted in expand_ids
                    .split(',')
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                {
                    if existing.contains(wanted) {
                        continue;
                    }
                    if let Some(unit) = units.iter().find(|unit| unit.id == wanted) {
                        if !include_meta && is_meta_observation(&unit.content) {
                            continue;
                        }
                        if !include_invalid && unit.status == "invalid" {
                            return Err(format!(
                                "observation {wanted} is invalid; pass include_invalid=1 to inspect it"
                            ));
                        }
                        if !include_invalid && unit.status == "superseded" {
                            let replacement_position = resolve_superseded_position(
                                &unit.id,
                                units,
                                &loaded.unit_positions,
                            )
                            .ok_or_else(|| {
                                format!(
                                    "observation {wanted} is superseded but has no live replacement"
                                )
                            })?;
                            let replacement = &units[replacement_position];
                            if !include_meta && is_meta_observation(&replacement.content) {
                                continue;
                            }
                            if existing.insert(replacement.id.clone()) {
                                hits.push(json!({
                                    "observation_id": replacement.id,
                                    "score": 0.0,
                                    "session_id": replacement.session_id,
                                    "project": replacement.project,
                                    "timestamp": replacement.timestamp,
                                    "hook_type": replacement.hook_type,
                                    "source_type": replacement.source_type,
                                    "content": replacement.content,
                                    "metadata": replacement.metadata,
                                    "supersedes": unit.id,
                                    "supersedes_reason": unit.invalidated_reason,
                                }));
                            }
                            continue;
                        }
                        if existing.insert(unit.id.clone()) {
                            hits.push(json!({
                                "observation_id": unit.id,
                                "score": 0.0,
                                "session_id": unit.session_id,
                                "project": unit.project,
                                "timestamp": unit.timestamp,
                                "hook_type": unit.hook_type,
                                "source_type": unit.source_type,
                                "content": unit.content,
                                "metadata": unit.metadata,
                                "supersedes": Value::Null,
                                "supersedes_reason": Value::Null,
                            }));
                        }
                    }
                }
                output = format_values(hits, format);
            } else if format != "full" && output != "No matching observations found." {
                if let Ok(hits) = serde_json::from_str::<Vec<Value>>(&output) {
                    output = format_values(hits, format);
                }
            }
            return Ok(output);
        }
        Err("store changed repeatedly while searching".to_owned())
    }

    pub fn explain(&self, project: &str, query: &str) -> Result<String, String> {
        let project_filter = if project.is_empty() {
            None
        } else {
            Some(project_slug(project))
        };
        let loaded = self.load_project(project_filter.as_deref())?;
        let units = &loaded.units;
        let lexical =
            lexical_scores_with_index(query, project_filter.as_deref(), units, &loaded.lexical)?;
        let lexical_seed = lexical_seed_vector(&lexical, units, 20);
        let scoped = retrieval::scoped_retrieval(
            query,
            units,
            &loaded.hierarchy,
            &lexical_seed,
            &lexical_seed,
            10,
            false,
            false,
        );
        let dense_indexed = project_filter
            .as_deref()
            .map(|name| {
                self.read_latest_dense_index(name)
                    .map(|index| index.vector_count())
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        let payload = json!({
            "backend": "rust-native",
            "query": query,
            "project": project_filter,
            "units": units.len(),
            "dense_indexed": dense_indexed,
            "retrieval": "bm25 + optional dense fusion + hierarchy-only calibration",
            "profile": scoped.profile,
            "route": scoped.route,
            "hierarchy": scoped.hierarchy,
            "hierarchy_top": score_preview(&scoped.hierarchy_scores, units),
            "fused_top": score_preview(&scoped.scores, units),
            "status": status_summary(&units),
        });
        serde_json::to_string_pretty(&payload).map_err(|err| format!("encode explanation: {err}"))
    }

    pub fn rebuild_index(&self, project: &str, worker: &mut WorkerClient) -> Result<Value, String> {
        let project = project_slug(project);
        let probe = worker.embed(vec!["__mmem_dense_dimension_probe__".to_owned()])?;
        if !probe.ok {
            return Err(probe
                .error
                .unwrap_or_else(|| "dense dimension probe failed".to_owned()));
        }
        let probe_vector: Vec<f32> = serde_json::from_value(
            probe
                .payload
                .get("vectors")
                .and_then(|value| value.get(0))
                .cloned()
                .unwrap_or(Value::Null),
        )
        .map_err(|err| format!("decode dense dimension probe: {err}"))?;
        if probe_vector.is_empty() || !is_l2_normalized(&probe_vector) {
            return Err("dense dimension probe returned an invalid vector".to_owned());
        }
        let expected_dimension = probe_vector.len();
        for _ in 0..3 {
            let loaded = self.load_project(Some(&project))?;
            match self.ensure_dense_index(&project, &loaded, worker, Some(expected_dimension)) {
                Ok(index) => {
                    return Ok(json!({
                        "project": project,
                        "units": loaded.units.len(),
                        "dense_indexed": index.vector_count(),
                        "dimension": index.dimension,
                        "backend": "rust-native-openvino",
                    }));
                }
                Err(err) if err == STALE_SNAPSHOT => continue,
                Err(err) => return Err(err),
            }
        }
        Err("store changed repeatedly while rebuilding dense index".to_owned())
    }

    fn dense_scores(
        &self,
        query: &str,
        project: Option<&str>,
        loaded: &LoadedProject,
        worker: &mut WorkerClient,
        candidate_positions: Option<&[usize]>,
    ) -> Result<DenseScores, String> {
        let units = &loaded.units;
        if query.trim().is_empty() || units.is_empty() {
            return Ok(DenseScores {
                values: vec![0.0; units.len()],
                present: vec![false; units.len()],
                sparse: None,
            });
        }
        let Some(project) = project else {
            return Ok(DenseScores {
                values: vec![0.0; units.len()],
                present: vec![false; units.len()],
                sparse: None,
            });
        };
        let dense_started = std::time::Instant::now();
        let embed_started = std::time::Instant::now();
        let response = worker.embed(vec![query.to_owned()])?;
        let embed_ms = embed_started.elapsed().as_secs_f64() * 1000.0;
        if !response.ok {
            return Err(response
                .error
                .unwrap_or_else(|| "dense query failed".to_owned()));
        }
        let query_vector: Vec<f32> = serde_json::from_value(
            response
                .payload
                .get("vectors")
                .and_then(|value| value.get(0))
                .cloned()
                .unwrap_or(Value::Null),
        )
        .map_err(|err| format!("decode dense query: {err}"))?;
        if !is_l2_normalized(&query_vector) {
            return Err(format!(
                "dense query vector contract mismatch: expected normalized dimension, got {}",
                query_vector.len()
            ));
        }
        let ensure_started = std::time::Instant::now();
        let index = self.ensure_dense_index(project, loaded, worker, Some(query_vector.len()))?;
        let ensure_ms = ensure_started.elapsed().as_secs_f64() * 1000.0;
        if index.dimension != query_vector.len() {
            return Err(format!(
                "dense query vector contract mismatch: expected dimension {}, got {}",
                index.dimension,
                query_vector.len()
            ));
        }
        let score_started = std::time::Instant::now();
        let kernel = dense_kernel();
        let (row_scores, selected_positions): (Vec<f32>, Option<Vec<usize>>) =
            if use_qdrant_dense() && candidate_positions.is_none() {
                let limit = env_usize("MMEM_DENSE_QDRANT_LIMIT", 512).max(1);
                let ann = index
                    .ann
                    .as_ref()
                    .ok_or_else(|| "Qdrant dense backend was not attached".to_owned())?;
                let hits = ann.search(&query_vector, limit)?;
                let mut selected_positions = Vec::with_capacity(hits.len());
                let mut row_scores = Vec::with_capacity(hits.len());
                for (observation_id, score) in hits {
                    if let Some(position) = loaded.unit_positions.get(&observation_id) {
                        selected_positions.push(*position);
                        row_scores.push(score);
                    }
                }
                (row_scores, Some(selected_positions))
            } else if let Some(candidate_positions) = candidate_positions {
                let selected_positions: Vec<usize> = candidate_positions
                    .iter()
                    .filter_map(|position| {
                        let position = *position;
                        units
                            .get(position)
                            .is_some_and(|unit| index.id_to_row.contains_key(&unit.id))
                            .then_some(position)
                    })
                    .collect();
                let rows: Vec<usize> = selected_positions
                    .iter()
                    .filter_map(|position| {
                        units
                            .get(*position)
                            .and_then(|unit| index.id_to_row.get(&unit.id).copied())
                    })
                    .collect();
                (
                    index.score_rows_f32(&query_vector, &rows, kernel),
                    Some(selected_positions),
                )
            } else {
                (index.score_all_f32(&query_vector, kernel), None)
            };
        let sparse_mode = env_flag("MMEM_NATIVE_CANDIDATE_MODE")
            && use_qdrant_dense()
            && candidate_positions.is_none();
        let mut values = if sparse_mode {
            Vec::new()
        } else {
            vec![0.0; units.len()]
        };
        let mut present = if sparse_mode {
            Vec::new()
        } else {
            vec![false; units.len()]
        };
        let mut sparse = if sparse_mode {
            Some(HashMap::with_capacity(row_scores.len()))
        } else {
            None
        };
        if let Some(candidate_positions) = selected_positions {
            for (index, position) in candidate_positions.iter().enumerate() {
                if let Some(score) = row_scores.get(index) {
                    if let Some(sparse) = sparse.as_mut() {
                        sparse.insert(*position, *score);
                    } else {
                        values[*position] = *score;
                        present[*position] = true;
                    }
                }
            }
        } else {
            for (row, id) in index.ids.iter().enumerate() {
                if let Some(position) = loaded.unit_positions.get(id) {
                    if let Some(score) = row_scores.get(row) {
                        if let Some(sparse) = sparse.as_mut() {
                            sparse.insert(*position, *score);
                        } else {
                            values[*position] = *score;
                            present[*position] = true;
                        }
                    }
                }
            }
        }
        timing::log(
            "store.dense_stages",
            dense_started,
            json!({
                "project": project,
                "vector_count": index.vector_count(),
                "dimension": index.dimension,
                "mapped": index.mapped.is_some(),
                "kernel": dense_kernel_name(),
                "query_embedding_and_decode_ms": embed_ms,
                "ensure_index_ms": ensure_ms,
                "score_all_ms": score_started.elapsed().as_secs_f64() * 1000.0,
                "scores": sparse
                    .as_ref()
                    .map_or_else(|| present.iter().filter(|value| **value).count(), HashMap::len),
            }),
        );
        Ok(DenseScores {
            values,
            present,
            sparse,
        })
    }

    fn ensure_dense_index(
        &self,
        project: &str,
        loaded: &LoadedProject,
        worker: &mut WorkerClient,
        expected_dimension: Option<usize>,
    ) -> Result<Arc<DenseIndex>, String> {
        let units = &loaded.units;
        let expected_identity = worker.model_identity().to_owned();
        let current_ids: HashSet<String> = units.iter().map(|unit| unit.id.clone()).collect();
        if let Some(cached) = self.cached_dense_index(
            project,
            &loaded.content_generation,
            &expected_identity,
            &current_ids,
            expected_dimension,
        )? {
            return Ok(cached);
        }
        let _local_build_guard = self
            .dense_build_lock
            .lock()
            .map_err(|_| "lock dense build".to_owned())?;
        let _writer_guard = match DenseWriterGuard::acquire(
            self.project_dir(project).join("rust_dense_index.lock"),
        ) {
            Ok(guard) => guard,
            Err(err) => {
                self.ensure_snapshot_current(project, loaded)?;
                if let Some(cached) = self.read_compatible_dense_index(
                    project,
                    loaded,
                    &expected_identity,
                    expected_dimension,
                )? {
                    if cached.model_identity == expected_identity
                        && cached.ids_complete(&current_ids)
                        && expected_dimension.is_none_or(|dimension| cached.dimension == dimension)
                    {
                        let mut cached = cached;
                        cached.content_generation = loaded.content_generation.clone();
                        self.attach_qdrant_dense(project, &mut cached)?;
                        let cached = Arc::new(cached);
                        self.dense_cache
                            .lock()
                            .map_err(|_| "lock dense cache".to_owned())?
                            .insert(project.to_owned(), Arc::clone(&cached));
                        self.touch_dense_cache(project);
                        return Ok(cached);
                    }
                }
                return Err(err);
            }
        };
        if let Some(cached) = self.cached_dense_index(
            project,
            &loaded.content_generation,
            &expected_identity,
            &current_ids,
            expected_dimension,
        )? {
            return Ok(cached);
        }
        self.ensure_snapshot_current(project, loaded)?;

        let mut changed = false;
        let mut index = match self.read_compatible_dense_index(
            project,
            loaded,
            &expected_identity,
            expected_dimension,
        )? {
            Some(mut index)
                if index.version == DENSE_INDEX_VERSION
                    && index.model_identity == expected_identity
                    && index.normalization == DENSE_NORMALIZATION
                    && expected_dimension.is_none_or(|dimension| index.dimension == dimension)
                    && (index.dimension == 0 || index.vectors_valid()) =>
            {
                if index.content_generation == loaded.content_generation
                    && index.ids_complete(&current_ids)
                {
                    self.attach_qdrant_dense(project, &mut index)?;
                    let index = Arc::new(index);
                    self.dense_cache
                        .lock()
                        .map_err(|_| "lock dense cache".to_owned())?
                        .insert(project.to_owned(), Arc::clone(&index));
                    self.touch_dense_cache(project);
                    return Ok(index);
                }
                index.materialize_vectors()?;
                index
            }
            _ => {
                changed = true;
                DenseIndex {
                    version: DENSE_INDEX_VERSION,
                    model_identity: expected_identity,
                    dimension: 0,
                    normalization: DENSE_NORMALIZATION.to_owned(),
                    content_generation: loaded.content_generation.clone(),
                    vectors: HashMap::new(),
                    ids: Vec::new(),
                    id_to_row: HashMap::new(),
                    mapped: None,
                    ann: None,
                }
            }
        };
        if index.content_generation != loaded.content_generation {
            index.content_generation = loaded.content_generation.clone();
            changed = true;
        }
        let previous_len = index.vectors.len();
        index.vectors.retain(|id, _| current_ids.contains(id));
        changed |= previous_len != index.vectors.len();
        let missing: Vec<&TraceUnit> = units
            .iter()
            .filter(|unit| !index.vectors.contains_key(&unit.id))
            .collect();
        for chunk in missing.chunks(32) {
            let response = worker.embed(chunk.iter().map(|unit| unit.content.clone()).collect())?;
            if !response.ok {
                return Err(response
                    .error
                    .unwrap_or_else(|| "dense index update failed".to_owned()));
            }
            let vectors: Vec<Vec<f32>> = serde_json::from_value(
                response
                    .payload
                    .get("vectors")
                    .cloned()
                    .unwrap_or(Value::Null),
            )
            .map_err(|err| format!("decode dense index vectors: {err}"))?;
            if vectors.len() != chunk.len() {
                return Err("dense worker returned a vector count mismatch".to_owned());
            }
            let dimension = response
                .dimension
                .unwrap_or_else(|| vectors.first().map_or(0, Vec::len));
            if expected_dimension.is_some_and(|expected| expected != dimension) {
                return Err(format!(
                    "dense worker dimension mismatch: expected {}, got {}",
                    expected_dimension.unwrap_or(0),
                    dimension
                ));
            }
            if dimension == 0
                || vectors
                    .iter()
                    .any(|vector| vector.len() != dimension || !is_l2_normalized(vector))
            {
                return Err(
                    "dense worker returned vectors outside the normalized dimension contract"
                        .to_owned(),
                );
            }
            if index.dimension != 0 && index.dimension != dimension {
                return Err(format!(
                    "dense index dimension changed from {} to {}",
                    index.dimension, dimension
                ));
            }
            index.dimension = dimension;
            for (unit, vector) in chunk.iter().zip(vectors) {
                index.vectors.insert(unit.id.clone(), vector);
            }
            changed = true;
        }
        index.rebuild_row_index();
        self.ensure_snapshot_current(project, loaded)?;
        let index = if changed {
            let manifest_path = self.write_dense_index(project, &index)?;
            let manifest: DenseManifest = serde_json::from_slice(
                &fs::read(&manifest_path)
                    .map_err(|err| format!("read published dense manifest: {err}"))?,
            )
            .map_err(|err| format!("decode published dense manifest: {err}"))?;
            if prefer_mapped_dense() {
                self.load_mapped_dense_index(&self.project_dir(project), &manifest)?
            } else {
                index
            }
        } else {
            index
        };
        let mut index = index;
        self.attach_qdrant_dense(project, &mut index)?;
        let index = Arc::new(index);
        self.dense_cache
            .lock()
            .map_err(|_| "lock dense cache".to_owned())?
            .insert(project.to_owned(), Arc::clone(&index));
        self.touch_dense_cache(project);
        Ok(index)
    }

    fn attach_qdrant_dense(&self, project: &str, index: &mut DenseIndex) -> Result<(), String> {
        if !use_qdrant_dense() || index.ann.is_some() {
            return Ok(());
        }
        let qdrant_path = self.project_dir(project).join("rust_qdrant_dense");
        let conn = self.connection()?;
        let state = conn
            .query_row(
                "SELECT model_identity, dimension, normalization
                 FROM qdrant_dense_state WHERE project = ?1",
                params![project],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, usize>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()
            .map_err(|err| format!("read Qdrant dense state: {err}"))?;
        let contract_matches = state
            .as_ref()
            .is_some_and(|(model, dimension, normalization)| {
                model == &index.model_identity
                    && *dimension == index.dimension
                    && normalization == &index.normalization
            });
        drop(conn);
        if !contract_matches {
            if qdrant_path.exists() {
                fs::remove_dir_all(&qdrant_path)
                    .map_err(|err| format!("reset Qdrant dense shard: {err}"))?;
            }
            let conn = self.connection()?;
            conn.execute(
                "DELETE FROM qdrant_dense_membership WHERE project = ?1",
                params![project],
            )
            .map_err(|err| format!("reset Qdrant membership: {err}"))?;
            conn.execute(
                "DELETE FROM dense_incremental_state WHERE project = ?1",
                params![project],
            )
            .map_err(|err| format!("reset incremental dense state: {err}"))?;
            let incremental_path = self.project_dir(project).join("rust_dense_incremental.bin");
            if incremental_path.exists() {
                fs::remove_file(incremental_path)
                    .map_err(|err| format!("reset incremental dense vectors: {err}"))?;
            }
        }
        let ann = QdrantDenseIndex::open(&qdrant_path, index.dimension)?;
        let conn = self.connection()?;
        let mut stmt = conn
            .prepare(
                "SELECT observation_id FROM qdrant_dense_membership
                 WHERE project = ?1",
            )
            .map_err(|err| format!("prepare Qdrant membership: {err}"))?;
        let existing = stmt
            .query_map(params![project], |row| row.get::<_, String>(0))
            .map_err(|err| format!("read Qdrant membership: {err}"))?
            .collect::<Result<HashSet<_>, _>>()
            .map_err(|err| format!("decode Qdrant membership: {err}"))?;
        drop(stmt);
        drop(conn);
        let current = index.ids.iter().cloned().collect::<HashSet<_>>();
        let additions = current.difference(&existing).cloned().collect::<Vec<_>>();
        let removals = existing.difference(&current).cloned().collect::<Vec<_>>();
        if !additions.is_empty() {
            if additions.iter().any(|id| !index.vectors.contains_key(id)) {
                index.materialize_vectors()?;
            }
            ann.upsert(additions.iter().filter_map(|id| {
                index
                    .vectors
                    .get(id)
                    .map(|vector| (id.clone(), vector.clone()))
            }))?;
        }
        ann.delete(removals.iter().cloned())?;
        if (!additions.is_empty() || !removals.is_empty()) && env_flag("MMEM_QDRANT_OPTIMIZE") {
            ann.optimize()?;
        }
        if !additions.is_empty() || !removals.is_empty() || !contract_matches {
            let mut conn = self.connection()?;
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|err| format!("begin Qdrant membership update: {err}"))?;
            for id in &removals {
                tx.execute(
                    "DELETE FROM qdrant_dense_membership WHERE project = ?1 AND observation_id = ?2",
                    params![project, id],
                )
                .map_err(|err| format!("delete Qdrant membership: {err}"))?;
            }
            for id in &additions {
                tx.execute(
                    "INSERT OR IGNORE INTO qdrant_dense_membership (project, observation_id)
                     VALUES (?1, ?2)",
                    params![project, id],
                )
                .map_err(|err| format!("insert Qdrant membership: {err}"))?;
            }
            tx.execute(
                "INSERT INTO qdrant_dense_state (project, model_identity, dimension, normalization)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(project) DO UPDATE SET
                   model_identity = excluded.model_identity,
                   dimension = excluded.dimension,
                   normalization = excluded.normalization",
                params![
                    project,
                    index.model_identity,
                    index.dimension as i64,
                    index.normalization
                ],
            )
            .map_err(|err| format!("write Qdrant dense state: {err}"))?;
            tx.commit()
                .map_err(|err| format!("commit Qdrant membership: {err}"))?;
        }
        index.ann = Some(Arc::new(ann));
        Ok(())
    }

    fn cached_dense_index(
        &self,
        project: &str,
        content_generation: &GenerationSnapshot,
        expected_identity: &str,
        current_ids: &HashSet<String>,
        expected_dimension: Option<usize>,
    ) -> Result<Option<Arc<DenseIndex>>, String> {
        let cached = self
            .dense_cache
            .lock()
            .map_err(|_| "lock dense cache".to_owned())?
            .get(project)
            .filter(|index| {
                index.version == DENSE_INDEX_VERSION
                    && index.content_generation == *content_generation
                    && index.model_identity == expected_identity
                    && index.normalization == DENSE_NORMALIZATION
                    && expected_dimension.is_none_or(|dimension| index.dimension == dimension)
                    && index.ids_complete(current_ids)
                    && (!use_qdrant_dense() || index.ann.is_some())
            })
            .cloned();
        if cached.is_some() {
            self.touch_dense_cache(project);
        }
        Ok(cached)
    }

    fn ensure_snapshot_current(&self, project: &str, loaded: &LoadedProject) -> Result<(), String> {
        if self.project_generation(Some(project))? != loaded.generation
            || self.project_content_generation(Some(project))? != loaded.content_generation
            || self.store_signature(Some(project))? != loaded.signature
        {
            return Err(STALE_SNAPSHOT.to_owned());
        }
        Ok(())
    }

    fn read_compatible_dense_index(
        &self,
        project: &str,
        loaded: &LoadedProject,
        expected_identity: &str,
        expected_dimension: Option<usize>,
    ) -> Result<Option<DenseIndex>, String> {
        let dir = self.project_dir(project);
        if !dir.exists() {
            return Ok(None);
        }
        let current_generation = generation_number(&loaded.content_generation);
        let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
            .map_err(|err| format!("read dense index directory: {err}"))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| is_dense_manifest(path))
            .collect();
        paths.sort_by(|left, right| {
            dense_file_generation(right)
                .cmp(&dense_file_generation(left))
                .then_with(|| right.cmp(left))
        });
        for path in paths {
            let bytes = match fs::read(&path) {
                Ok(bytes) => bytes,
                Err(_) => continue,
            };
            let manifest: DenseManifest = match serde_json::from_slice(&bytes) {
                Ok(manifest) => manifest,
                Err(_) => continue,
            };
            let index_generation = generation_number(&manifest.content_generation);
            if !manifest.content_generation.0.is_empty() && index_generation > current_generation {
                continue;
            }
            if manifest.version == DENSE_INDEX_VERSION
                && manifest.model_identity == expected_identity
                && manifest.normalization == DENSE_NORMALIZATION
                && expected_dimension.is_none_or(|dimension| manifest.dimension == dimension)
            {
                if let Ok(mut index) = self.load_mapped_dense_index(&dir, &manifest) {
                    if !prefer_mapped_dense() && index.materialize_vectors().is_err() {
                        continue;
                    }
                    return Ok(Some(index));
                }
            }
        }
        Ok(None)
    }

    fn read_latest_dense_index(&self, project: &str) -> Result<DenseIndex, String> {
        let dir = self.project_dir(project);
        let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
            .map_err(|err| format!("read dense index directory: {err}"))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| is_dense_manifest(path))
            .collect();
        paths.sort_by(|left, right| {
            dense_file_generation(right)
                .cmp(&dense_file_generation(left))
                .then_with(|| right.cmp(left))
        });
        for path in paths {
            let bytes = fs::read(&path).map_err(|err| format!("read dense index: {err}"))?;
            if let Ok(manifest) = serde_json::from_slice::<DenseManifest>(&bytes) {
                if let Ok(mut index) = self.load_mapped_dense_index(&dir, &manifest) {
                    if !prefer_mapped_dense() {
                        index.materialize_vectors()?;
                    }
                    return Ok(index);
                }
            }
        }
        Err("no readable dense index".to_owned())
    }

    fn write_dense_index(&self, project: &str, index: &DenseIndex) -> Result<PathBuf, String> {
        let dir = self.project_dir(project);
        fs::create_dir_all(&dir).map_err(|err| format!("create dense index directory: {err}"))?;
        let contract =
            dense_contract_key(&index.model_identity, &index.normalization, index.dimension);
        let artifact = Uuid::new_v4().simple().to_string();
        let generation = generation_number(&index.content_generation);
        let vectors_name = format!("rust_dense_vectors.g{generation}.m{contract}.a{artifact}.bin");
        let ids_name = format!("rust_dense_ids.g{generation}.m{contract}.a{artifact}.bin");
        let manifest_name = format!("rust_dense_index.g{generation}.m{contract}.a{artifact}.json");

        let mut ids: Vec<String> = index.vectors.keys().cloned().collect();
        ids.sort();
        if ids.iter().any(|id| {
            index.vectors[id].len() != index.dimension || !is_l2_normalized(&index.vectors[id])
        }) {
            return Err("dense index contains a vector outside its dimension contract".to_owned());
        }
        let vector_bytes = encode_dense_vectors(index.dimension, &ids, &index.vectors)?;
        let ids_bytes = encode_dense_ids(&ids)?;
        let vectors_path = dir.join(&vectors_name);
        let ids_path = dir.join(&ids_name);
        publish_bytes(&vectors_path, &vector_bytes)?;
        publish_bytes(&ids_path, &ids_bytes)?;
        let manifest = DenseManifest {
            version: index.version,
            model_identity: index.model_identity.clone(),
            dimension: index.dimension,
            normalization: index.normalization.clone(),
            content_generation: index.content_generation.clone(),
            vector_count: ids.len(),
            vectors_file: vectors_name,
            ids_file: ids_name,
            vectors_bytes: vector_bytes.len() as u64,
            ids_bytes: ids_bytes.len() as u64,
            vectors_sha256: sha256_bytes(&vector_bytes),
            ids_sha256: sha256_bytes(&ids_bytes),
        };
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|err| format!("encode dense manifest: {err}"))?;
        let manifest_path = dir.join(&manifest_name);
        publish_bytes(&manifest_path, &manifest_bytes)?;
        self.prune_dense_artifacts(project, &contract, &manifest_path)?;
        Ok(manifest_path)
    }

    fn prune_dense_artifacts(
        &self,
        project: &str,
        contract: &str,
        keep: &Path,
    ) -> Result<(), String> {
        let dir = self.project_dir(project);
        let marker = format!(".m{contract}.a");
        let mut artifacts: Vec<(i64, PathBuf)> = fs::read_dir(&dir)
            .map_err(|err| format!("read dense artifacts for pruning: {err}"))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter_map(|path| {
                let name = path.file_name()?.to_str()?;
                if !is_dense_manifest(&path) || !name.contains(&marker) {
                    return None;
                }
                Some((dense_file_generation(&path), path))
            })
            .collect();
        artifacts.sort_by(|left, right| right.0.cmp(&left.0));
        let mut retained: Vec<PathBuf> = vec![keep.to_owned()];
        retained.extend(
            artifacts
                .iter()
                .map(|(_, path)| path)
                .filter(|path| *path != keep)
                .take(1)
                .cloned(),
        );
        let mut retained_files = HashSet::new();
        for path in &retained {
            if let Ok(bytes) = fs::read(path) {
                if let Ok(manifest) = serde_json::from_slice::<DenseManifest>(&bytes) {
                    retained_files.insert(manifest.vectors_file);
                    retained_files.insert(manifest.ids_file);
                }
            }
        }
        for (_, path) in artifacts
            .into_iter()
            .filter(|(_, path)| !retained.iter().any(|retained_path| retained_path == path))
        {
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(manifest) = serde_json::from_slice::<DenseManifest>(&bytes) {
                    if let Some(path) = safe_existing_artifact_path(&dir, &manifest.vectors_file) {
                        let _ = fs::remove_file(path);
                    }
                    if let Some(path) = safe_existing_artifact_path(&dir, &manifest.ids_file) {
                        let _ = fs::remove_file(path);
                    }
                }
            }
            let _ = fs::remove_file(path);
        }
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
                    continue;
                };
                if name.contains(&marker)
                    && (name.starts_with("rust_dense_vectors.g")
                        || name.starts_with("rust_dense_ids.g"))
                    && !retained_files.contains(name)
                {
                    let _ = fs::remove_file(path);
                }
            }
        }
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|value| value.to_str()) == Some("part") {
                    let _ = fs::remove_file(path);
                }
            }
        }
        Ok(())
    }

    fn load_mapped_dense_index(
        &self,
        dir: &Path,
        manifest: &DenseManifest,
    ) -> Result<DenseIndex, String> {
        if manifest.version != DENSE_INDEX_VERSION
            || manifest.normalization != DENSE_NORMALIZATION
            || !safe_artifact_name(&manifest.vectors_file)
            || !safe_artifact_name(&manifest.ids_file)
        {
            return Err("dense manifest contract mismatch".to_owned());
        }
        let vectors_path = safe_existing_artifact_path(dir, &manifest.vectors_file)
            .ok_or_else(|| "dense vector artifact path escapes project directory".to_owned())?;
        let ids_path = safe_existing_artifact_path(dir, &manifest.ids_file)
            .ok_or_else(|| "dense ID artifact path escapes project directory".to_owned())?;
        let vectors_metadata =
            fs::metadata(&vectors_path).map_err(|err| format!("stat dense vectors: {err}"))?;
        let ids_metadata =
            fs::metadata(&ids_path).map_err(|err| format!("stat dense ids: {err}"))?;
        if vectors_metadata.len() != manifest.vectors_bytes
            || ids_metadata.len() != manifest.ids_bytes
        {
            return Err("dense artifact size mismatch".to_owned());
        }
        if sha256_file(&vectors_path)? != manifest.vectors_sha256
            || sha256_file(&ids_path)? != manifest.ids_sha256
        {
            return Err("dense artifact checksum mismatch".to_owned());
        }
        let ids_bytes = fs::read(&ids_path).map_err(|err| format!("read dense ids: {err}"))?;
        let ids = decode_dense_ids(&ids_bytes, manifest.vector_count)?;
        let id_to_row = ids
            .iter()
            .enumerate()
            .map(|(row, id)| (id.clone(), row))
            .collect::<HashMap<_, _>>();
        let file = File::open(&vectors_path).map_err(|err| format!("open dense vectors: {err}"))?;
        let mmap =
            unsafe { Mmap::map(&file) }.map_err(|err| format!("mmap dense vectors: {err}"))?;
        let expected_bytes = DENSE_VECTOR_HEADER_LEN
            .checked_add(
                manifest
                    .vector_count
                    .checked_mul(manifest.dimension)
                    .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                    .ok_or_else(|| "dense vector size overflow".to_owned())?,
            )
            .ok_or_else(|| "dense vector header size overflow".to_owned())?;
        if mmap.len() != expected_bytes {
            return Err("dense vector header/size mismatch".to_owned());
        }
        decode_dense_vector_header(&mmap, manifest.dimension, manifest.vector_count)?;
        Ok(DenseIndex {
            version: manifest.version,
            model_identity: manifest.model_identity.clone(),
            dimension: manifest.dimension,
            normalization: manifest.normalization.clone(),
            content_generation: manifest.content_generation.clone(),
            vectors: HashMap::new(),
            ids,
            id_to_row,
            mapped: Some(Arc::new(MappedDense {
                mmap: Arc::new(mmap),
                vector_offset: DENSE_VECTOR_HEADER_LEN,
                vector_count: manifest.vector_count,
                dimension: manifest.dimension,
            })),
            ann: None,
        })
    }

    fn load_project(&self, project: Option<&str>) -> Result<Arc<LoadedProject>, String> {
        let key = project.map(str::to_owned);
        for _ in 0..3 {
            let generation = self.project_generation(project)?;
            let content_generation = self.project_content_generation(project)?;
            let signature = self.store_signature(project)?;
            let cached = self
                .units_cache
                .lock()
                .map_err(|_| "lock units cache".to_owned())?
                .get(&key)
                .filter(|cached| {
                    cached.generation == generation
                        && cached.content_generation == content_generation
                        && cached.signature == signature
                })
                .cloned();
            if let Some(cached) = cached {
                self.touch_units_cache(&key);
                return Ok(Arc::clone(&cached));
            }

            let units = self.load_units_uncached(project)?;
            let lexical = self.build_lexical_index(&units)?;
            let final_generation = self.project_generation(project)?;
            let final_content_generation = self.project_content_generation(project)?;
            let final_signature = self.store_signature(project)?;
            if generation != final_generation
                || content_generation != final_content_generation
                || signature != final_signature
            {
                continue;
            }
            let hierarchy =
                self.load_or_build_hierarchy(project, &units, &final_content_generation)?;
            let hierarchy_search =
                self.sync_hierarchy_index(project, &hierarchy, &units, &final_content_generation)?;
            let loaded = Arc::new(LoadedProject {
                signature: final_signature,
                generation: final_generation,
                content_generation: final_content_generation.clone(),
                unit_positions: units
                    .iter()
                    .enumerate()
                    .map(|(position, unit)| (unit.id.clone(), position))
                    .collect(),
                lexical,
                hierarchy: Arc::new(hierarchy),
                hierarchy_search,
                units,
            });
            self.units_cache
                .lock()
                .map_err(|_| "lock units cache".to_owned())?
                .insert(key.clone(), Arc::clone(&loaded));
            self.touch_units_cache(&key);
            return Ok(loaded);
        }
        Err("store changed repeatedly while building a resident snapshot".to_owned())
    }

    fn load_units(&self, project: Option<&str>) -> Result<Vec<TraceUnit>, String> {
        Ok(self.load_project(project)?.units.clone())
    }

    fn load_candidate_units(
        &self,
        project: &str,
        ids: &HashSet<String>,
    ) -> Result<Vec<TraceUnit>, String> {
        let conn = self.connection()?;
        let mut output = Vec::with_capacity(ids.len());
        let mut stmt = conn
            .prepare(
                "SELECT observation_id, project, session_id, seq, timestamp, content,
                        hook_type, source_type, metadata
                 FROM observation_projection
                 WHERE project = ?1 AND observation_id = ?2",
            )
            .map_err(|err| format!("prepare candidate projection rows: {err}"))?;
        for id in ids {
            let Some(mut unit) = stmt
                .query_row(params![project, id], |row| {
                    let metadata: String = row.get(8)?;
                    Ok(TraceUnit {
                        id: row.get(0)?,
                        project: row.get(1)?,
                        session_id: row.get(2)?,
                        seq: Some(row.get(3)?),
                        timestamp: row.get(4)?,
                        content: row.get(5)?,
                        hook_type: row.get(6)?,
                        source_type: row.get(7)?,
                        metadata: serde_json::from_str(&metadata).unwrap_or_else(|_| json!({})),
                        status: "active".to_owned(),
                        superseded_by: None,
                        invalidated_reason: None,
                    })
                })
                .optional()
                .map_err(|err| format!("read candidate projection row: {err}"))?
            else {
                continue;
            };
            if let Some(status) = conn
                .query_row(
                    "SELECT status, superseded_by, invalidated_reason
                     FROM unit_status WHERE observation_id = ?1 AND project = ?2",
                    params![unit.id, project],
                    |row| {
                        Ok(StatusRow {
                            status: row.get(0)?,
                            superseded_by: row.get(1)?,
                            invalidated_reason: row.get(2)?,
                        })
                    },
                )
                .optional()
                .map_err(|err| format!("read candidate status: {err}"))?
            {
                unit.status = status.status;
                unit.superseded_by = status.superseded_by;
                unit.invalidated_reason = status.invalidated_reason;
            }
            output.push(unit);
        }
        Ok(output)
    }

    fn load_candidate_span_members(
        &self,
        project: &str,
        seeds: &HashSet<String>,
        per_seed_limit: usize,
        total_limit: usize,
    ) -> Result<HashMap<String, Vec<String>>, String> {
        let conn = self.connection()?;
        let mut stmt = conn
            .prepare(
                "SELECT members.span_id, members.member_id
                 FROM hierarchy_span_member seeds
                 JOIN hierarchy_span_member members
                   ON members.project = seeds.project AND members.span_id = seeds.span_id
                 WHERE seeds.project = ?1 AND seeds.member_id = ?2
                 ORDER BY members.span_id, members.member_id LIMIT ?3",
            )
            .map_err(|err| format!("prepare candidate span members: {err}"))?;
        let mut output = HashMap::new();
        let mut total = 0;
        for seed in seeds {
            if total >= total_limit {
                break;
            }
            let rows = stmt
                .query_map(params![project, seed, per_seed_limit as i64], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })
                .map_err(|err| format!("read candidate span members: {err}"))?;
            for row in rows {
                let (span_id, member_id) =
                    row.map_err(|err| format!("decode candidate span member: {err}"))?;
                output
                    .entry(seed.clone())
                    .or_insert_with(Vec::new)
                    .push(member_id);
                let _ = span_id;
                total += 1;
                if total >= total_limit {
                    break;
                }
            }
        }
        Ok(output)
    }

    fn load_or_build_hierarchy(
        &self,
        project: Option<&str>,
        units: &[TraceUnit],
        content_generation: &GenerationSnapshot,
    ) -> Result<retrieval::Hierarchy, String> {
        let path = project
            .map(|project| self.project_dir(project).join("rust_hierarchy.json"))
            .unwrap_or_else(|| self.root.join("indexes").join("rust_hierarchy.json"));
        let current_unit_ids = units.iter().map(|unit| unit.id.clone()).collect::<Vec<_>>();
        if let Ok(bytes) = fs::read(&path) {
            if let Ok(artifact) = serde_json::from_slice::<HierarchyArtifact>(&bytes) {
                let positions_valid = artifact
                    .hierarchy
                    .turns
                    .iter()
                    .flat_map(|turn| turn.positions.iter())
                    .all(|position| *position < units.len())
                    && artifact
                        .hierarchy
                        .windows
                        .iter()
                        .flat_map(|window| window.positions.iter())
                        .all(|position| *position < units.len())
                    && artifact
                        .hierarchy
                        .episodes
                        .iter()
                        .flat_map(|episode| episode.positions.iter())
                        .all(|position| *position < units.len())
                    && artifact
                        .hierarchy
                        .local_spans
                        .values()
                        .flat_map(|positions| positions.iter())
                        .all(|position| *position < units.len());
                if artifact.content_generation == *content_generation
                    && positions_valid
                    && artifact.unit_ids == current_unit_ids
                {
                    return Ok(artifact.hierarchy);
                }
                let hierarchy = if artifact.unit_ids.is_empty() {
                    retrieval::build_hierarchy(units)
                } else {
                    incremental_hierarchy(&artifact, units)
                };
                if artifact.unit_ids.is_empty() {
                    self.write_hierarchy_artifact(&path, content_generation, units, &hierarchy)?;
                }
                self.persist_hierarchy_session_tails(project, units)?;
                return Ok(hierarchy);
            }
        }
        let hierarchy = retrieval::build_hierarchy(units);
        self.write_hierarchy_artifact(&path, content_generation, units, &hierarchy)?;
        self.persist_hierarchy_session_tails(project, units)?;
        Ok(hierarchy)
    }

    fn persist_hierarchy_session_tails(
        &self,
        project: Option<&str>,
        units: &[TraceUnit],
    ) -> Result<(), String> {
        let key = project.unwrap_or("__all__");
        let mut tails = HashMap::<String, &TraceUnit>::new();
        for unit in units {
            tails
                .entry(unit.session_id.clone())
                .and_modify(|tail| {
                    if (unit.seq, &unit.timestamp, &unit.id) > (tail.seq, &tail.timestamp, &tail.id)
                    {
                        *tail = unit;
                    }
                })
                .or_insert(unit);
        }
        let mut conn = self.connection()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| format!("begin hierarchy tail state: {err}"))?;
        for (session_id, tail) in tails {
            tx.execute(
                "INSERT INTO hierarchy_session_tail
                 (project, session_id, last_observation_id, last_seq, last_timestamp)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(project, session_id) DO UPDATE SET
                   last_observation_id = excluded.last_observation_id,
                   last_seq = excluded.last_seq,
                   last_timestamp = excluded.last_timestamp",
                params![
                    key,
                    session_id,
                    tail.id,
                    tail.seq.unwrap_or(0),
                    tail.timestamp
                ],
            )
            .map_err(|err| format!("write hierarchy tail state: {err}"))?;
        }
        tx.commit()
            .map_err(|err| format!("commit hierarchy tail state: {err}"))?;
        Ok(())
    }

    fn write_hierarchy_artifact(
        &self,
        path: &Path,
        content_generation: &GenerationSnapshot,
        units: &[TraceUnit],
        hierarchy: &retrieval::Hierarchy,
    ) -> Result<(), String> {
        let artifact = HierarchyArtifact {
            content_generation: content_generation.clone(),
            unit_ids: units.iter().map(|unit| unit.id.clone()).collect(),
            hierarchy: hierarchy.clone(),
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|err| format!("create hierarchy directory: {err}"))?;
        }
        let temp = path.with_extension(format!("tmp.{}", Uuid::new_v4().simple()));
        let bytes = serde_json::to_vec(&artifact)
            .map_err(|err| format!("encode hierarchy artifact: {err}"))?;
        fs::write(&temp, bytes).map_err(|err| format!("write hierarchy artifact: {err}"))?;
        atomic_replace(&temp, path).map_err(|err| format!("publish hierarchy artifact: {err}"))?;
        Ok(())
    }

    fn sync_hierarchy_index(
        &self,
        project: Option<&str>,
        hierarchy: &retrieval::Hierarchy,
        units: &[TraceUnit],
        content_generation: &GenerationSnapshot,
    ) -> Result<Option<Arc<TantivyHierarchyIndex>>, String> {
        if std::env::var("MMEM_HIERARCHY_BACKEND")
            .ok()
            .is_some_and(|value| value.eq_ignore_ascii_case("legacy"))
        {
            return Ok(None);
        }
        let key = project.unwrap_or("__all__");
        let path = project
            .map(|project| self.project_dir(project).join("rust_hierarchy_index-v2"))
            .unwrap_or_else(|| self.root.join("indexes").join("rust_hierarchy_index-v2"));
        let index = TantivyHierarchyIndex::open(&path)?;
        let generation = generation_number(content_generation);
        let conn = self.connection()?;
        let last_generation: i64 = conn
            .query_row(
                "SELECT last_content_generation FROM hierarchy_index_state WHERE project = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| format!("read hierarchy index state: {err}"))?
            .unwrap_or(-1);
        let mut stmt = conn
            .prepare(
                "SELECT node_id, content_hash FROM hierarchy_node_projection
                 WHERE project = ?1",
            )
            .map_err(|err| format!("prepare hierarchy projection: {err}"))?;
        let mut existing = stmt
            .query_map(params![key], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|err| format!("read hierarchy projection: {err}"))?
            .collect::<Result<HashMap<_, _>, _>>()
            .map_err(|err| format!("decode hierarchy projection: {err}"))?;
        drop(stmt);
        let mut membership_stmt = conn
            .prepare(
                "SELECT node_id FROM hierarchy_node_membership
                 WHERE project = ?1",
            )
            .map_err(|err| format!("prepare hierarchy membership: {err}"))?;
        let membership = membership_stmt
            .query_map(params![key], |row| row.get::<_, String>(0))
            .map_err(|err| format!("read hierarchy membership: {err}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|err| format!("decode hierarchy membership: {err}"))?;
        for node_id in membership {
            existing.entry(node_id).or_default();
        }
        drop(membership_stmt);
        drop(conn);
        let records = hierarchy_node_records(hierarchy, units);
        let current = records
            .iter()
            .map(|record| (record.id.clone(), sha256_bytes(record.content.as_bytes())))
            .collect::<HashMap<_, _>>();
        let removed = existing
            .keys()
            .filter(|node_id| !current.contains_key(*node_id))
            .cloned()
            .collect::<Vec<_>>();
        let rebuild = !path.join("meta.json").exists();
        let changed_records = records
            .iter()
            .filter(|record| {
                rebuild
                    || existing
                        .get(&record.id)
                        .is_none_or(|hash| hash != &sha256_bytes(record.content.as_bytes()))
            })
            .cloned()
            .collect::<Vec<_>>();
        if !changed_records.is_empty() || !removed.is_empty() {
            index.sync(&changed_records, &removed)?;
            let mut conn = self.connection()?;
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(|err| format!("begin hierarchy membership update: {err}"))?;
            for node_id in &removed {
                tx.execute(
                    "DELETE FROM hierarchy_node_membership WHERE project = ?1 AND node_id = ?2",
                    params![key, node_id],
                )
                .map_err(|err| format!("delete hierarchy membership: {err}"))?;
                tx.execute(
                    "DELETE FROM hierarchy_node_projection WHERE project = ?1 AND node_id = ?2",
                    params![key, node_id],
                )
                .map_err(|err| format!("delete hierarchy projection: {err}"))?;
                tx.execute(
                    "DELETE FROM hierarchy_span_member WHERE project = ?1 AND span_id = ?2",
                    params![key, node_id],
                )
                .map_err(|err| format!("delete hierarchy span members: {err}"))?;
            }
            for (node_id, content_hash) in &current {
                tx.execute(
                    "INSERT OR IGNORE INTO hierarchy_node_membership (project, node_id)
                     VALUES (?1, ?2)",
                    params![key, node_id],
                )
                .map_err(|err| format!("insert hierarchy membership: {err}"))?;
                tx.execute(
                    "INSERT INTO hierarchy_node_projection (project, node_id, content_hash)
                     VALUES (?1, ?2, ?3)
                     ON CONFLICT(project, node_id)
                     DO UPDATE SET content_hash = excluded.content_hash",
                    params![key, node_id, content_hash],
                )
                .map_err(|err| format!("write hierarchy projection: {err}"))?;
            }
            for record in records
                .iter()
                .filter(|record| record.id.starts_with("span:"))
            {
                tx.execute(
                    "DELETE FROM hierarchy_span_member WHERE project = ?1 AND span_id = ?2",
                    params![key, record.id],
                )
                .map_err(|err| format!("refresh hierarchy span members: {err}"))?;
                for member_id in &record.members {
                    tx.execute(
                        "INSERT OR IGNORE INTO hierarchy_span_member
                         (project, span_id, member_id) VALUES (?1, ?2, ?3)",
                        params![key, record.id, member_id],
                    )
                    .map_err(|err| format!("write hierarchy span member: {err}"))?;
                }
            }
            tx.execute(
                "INSERT INTO hierarchy_index_state (project, last_content_generation)
                 VALUES (?1, ?2)
                 ON CONFLICT(project) DO UPDATE SET last_content_generation = excluded.last_content_generation",
                params![key, generation],
            )
            .map_err(|err| format!("write hierarchy index state: {err}"))?;
            tx.commit()
                .map_err(|err| format!("commit hierarchy index state: {err}"))?;
        } else if last_generation != generation {
            let conn = self.connection()?;
            conn.execute(
                "INSERT INTO hierarchy_index_state (project, last_content_generation)
                 VALUES (?1, ?2)
                 ON CONFLICT(project) DO UPDATE SET last_content_generation = excluded.last_content_generation",
                params![key, generation],
            )
            .map_err(|err| format!("write hierarchy index state: {err}"))?;
        }
        Ok(Some(Arc::new(index)))
    }

    fn build_lexical_index(&self, units: &[TraceUnit]) -> Result<LexicalIndex, String> {
        let backend = std::env::var("MMEM_LEXICAL_BACKEND")
            .unwrap_or_else(|_| "tantivy".to_owned())
            .to_lowercase();
        if backend == "legacy" {
            return Ok(LexicalIndex::build(units));
        }
        // The Tantivy artifact is global so project-scoped and unscoped
        // queries share one BM25 corpus. Backfill every project before using
        // the global projection rowid watermark; otherwise loading project B
        // after project A could skip rows whose rowids are lower than A's.
        self.ensure_projection_backfilled(None)?;
        let path = self.root.join("indexes").join("lexical-v2");
        let index = TantivyLexicalIndex::open(&path)?;
        const INDEX_NAME: &str = "default-v2";
        let conn = self.connection()?;
        let last_rowid: i64 = conn
            .query_row(
                "SELECT last_projection_rowid FROM lexical_index_state WHERE index_name = ?1",
                params![INDEX_NAME],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| format!("read lexical index state: {err}"))?
            .unwrap_or(0);
        let mut stmt = conn
            .prepare(
                "SELECT rowid, observation_id, project, content
                 FROM observation_projection
                 WHERE rowid > ?1
                 ORDER BY rowid",
            )
            .map_err(|err| format!("prepare lexical projection rows: {err}"))?;
        let rows = stmt
            .query_map(params![last_rowid], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })
            .map_err(|err| format!("read lexical projection rows: {err}"))?;
        let mut pending = Vec::new();
        for row in rows {
            let (rowid, observation_id, project, content) =
                row.map_err(|err| format!("decode lexical projection row: {err}"))?;
            pending.push((rowid, observation_id, project, content));
        }
        drop(stmt);
        drop(conn);
        if let Some(max_rowid) = pending.last().map(|row| row.0) {
            index.add_rows(pending.iter().map(|(_, observation_id, project, content)| {
                (observation_id.clone(), project.clone(), content.clone())
            }))?;
            let conn = self.connection()?;
            conn.execute(
                "INSERT INTO lexical_index_state (index_name, last_projection_rowid)
                 VALUES (?1, ?2)
                 ON CONFLICT(index_name) DO UPDATE SET last_projection_rowid = excluded.last_projection_rowid",
                params![INDEX_NAME, max_rowid],
            )
            .map_err(|err| format!("write lexical index state: {err}"))?;
        }
        Ok(LexicalIndex::empty().with_persistent(index))
    }

    fn ensure_projection_backfilled(&self, project: Option<&str>) -> Result<(), String> {
        let projects_root = self.root.join("projects");
        if !projects_root.exists() {
            return Ok(());
        }
        let mut project_dirs: Vec<PathBuf> = fs::read_dir(&projects_root)
            .map_err(|err| format!("read projects: {err}"))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_dir())
            .filter(|path| {
                project.map_or(true, |wanted| {
                    path.file_name().and_then(|name| name.to_str()) == Some(wanted)
                })
            })
            .collect();
        project_dirs.sort();
        let mut conn = self.connection()?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| format!("begin projection backfill: {err}"))?;
        for project_dir in project_dirs {
            let Some(project_name) = project_dir.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            let traces = project_dir.join("traces");
            if !traces.exists() {
                continue;
            }
            let mut files: Vec<PathBuf> = fs::read_dir(&traces)
                .map_err(|err| format!("read traces for projection backfill: {err}"))?
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("jsonl"))
                .collect();
            files.sort();
            for file in files {
                let trace_name = file
                    .file_name()
                    .and_then(|name| name.to_str())
                    .ok_or_else(|| "trace file has no UTF-8 filename".to_owned())?;
                let stored_offset: i64 = tx
                    .query_row(
                        "SELECT byte_offset FROM projection_trace_state
                         WHERE project = ?1 AND trace_path = ?2",
                        params![project_name, trace_name],
                        |row| row.get(0),
                    )
                    .optional()
                    .map_err(|err| format!("read projection trace state: {err}"))?
                    .unwrap_or(0);
                let file_len = fs::metadata(&file)
                    .map_err(|err| format!("stat trace for projection: {err}"))?
                    .len();
                let start_offset = if stored_offset >= 0 && stored_offset as u64 <= file_len {
                    stored_offset as u64
                } else {
                    0
                };
                let mut reader = BufReader::new(
                    File::open(&file).map_err(|err| format!("open trace for projection: {err}"))?,
                );
                reader
                    .seek(SeekFrom::Start(start_offset))
                    .map_err(|err| format!("seek trace for projection: {err}"))?;
                let mut offset = start_offset;
                let mut line = String::new();
                loop {
                    line.clear();
                    let bytes = reader
                        .read_line(&mut line)
                        .map_err(|err| format!("read trace for projection: {err}"))?;
                    if bytes == 0 {
                        break;
                    }
                    let next_offset = offset + bytes as u64;
                    if !line.ends_with('\n') {
                        break;
                    }
                    offset = next_offset;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let unit: TraceUnit = serde_json::from_str(line.trim_end())
                        .map_err(|err| format!("decode trace for projection: {err}"))?;
                    let seq = if let Some(seq) = unit.seq {
                        seq
                    } else {
                        tx.query_row(
                            "SELECT COALESCE(MAX(seq) + 1, 0) FROM observation_projection
                             WHERE project = ?1 AND session_id = ?2",
                            params![unit.project, unit.session_id],
                            |row| row.get(0),
                        )
                        .map_err(|err| format!("allocate projection sequence: {err}"))?
                    };
                    let metadata = serde_json::to_string(&unit.metadata)
                        .map_err(|err| format!("encode backfill metadata: {err}"))?;
                    tx.execute(
                        "INSERT OR IGNORE INTO observation_projection
                         (observation_id, project, session_id, seq, timestamp, content, hook_type, source_type, metadata)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                        params![
                            unit.id,
                            unit.project,
                            unit.session_id,
                            seq,
                            unit.timestamp,
                            unit.content,
                            unit.hook_type,
                            unit.source_type,
                            metadata,
                        ],
                    )
                    .map_err(|err| format!("backfill observation projection: {err}"))?;
                }
                tx.execute(
                    "INSERT INTO projection_trace_state (project, trace_path, byte_offset)
                     VALUES (?1, ?2, ?3)
                     ON CONFLICT(project, trace_path)
                     DO UPDATE SET byte_offset = excluded.byte_offset",
                    params![project_name, trace_name, offset as i64],
                )
                .map_err(|err| format!("write projection trace state: {err}"))?;
            }
        }
        tx.commit()
            .map_err(|err| format!("commit projection backfill: {err}"))?;
        Ok(())
    }

    fn load_units_uncached(&self, project: Option<&str>) -> Result<Vec<TraceUnit>, String> {
        self.ensure_projection_backfilled(project)?;
        let mut units = Vec::new();
        let statuses = self.statuses()?;
        let conn = self.connection()?;
        let mut stmt = conn
            .prepare(
                "SELECT observation_id, project, session_id, seq, timestamp, content,
                        hook_type, source_type, metadata
                 FROM observation_projection
                 WHERE (?1 IS NULL OR project = ?1)
                 ORDER BY project, session_id, seq, timestamp, observation_id",
            )
            .map_err(|err| format!("prepare observation projection: {err}"))?;
        let rows = stmt
            .query_map(params![project], |row| {
                let metadata: String = row.get(8)?;
                Ok(TraceUnit {
                    id: row.get(0)?,
                    project: row.get(1)?,
                    session_id: row.get(2)?,
                    seq: Some(row.get(3)?),
                    timestamp: row.get(4)?,
                    content: row.get(5)?,
                    hook_type: row.get(6)?,
                    source_type: row.get(7)?,
                    metadata: serde_json::from_str(&metadata).unwrap_or_else(|_| json!({})),
                    status: "active".to_owned(),
                    superseded_by: None,
                    invalidated_reason: None,
                })
            })
            .map_err(|err| format!("read observation projection: {err}"))?;
        for row in rows {
            let mut unit = row.map_err(|err| format!("decode observation projection: {err}"))?;
            if let Some(status) = statuses.get(&unit.id) {
                unit.status = status.status.clone();
                unit.superseded_by = status.superseded_by.clone();
                unit.invalidated_reason = status.invalidated_reason.clone();
            }
            units.push(unit);
        }
        Ok(units)
    }

    fn store_signature(&self, project: Option<&str>) -> Result<StoreSignature, String> {
        let database = file_signature(&self.root.join("mmem.db"))?;
        let projects_root = self.root.join("projects");
        if !projects_root.exists() {
            return Ok(StoreSignature {
                database,
                traces: Vec::new(),
            });
        }

        let mut project_dirs: Vec<PathBuf> = fs::read_dir(&projects_root)
            .map_err(|err| format!("read projects for signature: {err}"))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_dir())
            .filter(|path| {
                project.map_or(true, |wanted| {
                    path.file_name().and_then(|name| name.to_str()) == Some(wanted)
                })
            })
            .collect();
        project_dirs.sort();

        let mut traces = Vec::new();
        for project_dir in project_dirs {
            let trace_dir = project_dir.join("traces");
            if !trace_dir.exists() {
                continue;
            }
            let mut files: Vec<PathBuf> = fs::read_dir(&trace_dir)
                .map_err(|err| format!("read traces for signature: {err}"))?
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("jsonl"))
                .collect();
            files.sort();
            for path in files {
                if let Some(signature) = file_signature(&path)? {
                    traces.push(signature);
                }
            }
        }
        Ok(StoreSignature { database, traces })
    }

    fn project_generation(&self, project: Option<&str>) -> Result<GenerationSnapshot, String> {
        let conn = self.connection()?;
        let mut stmt = conn
            .prepare("SELECT project, generation FROM project_generation ORDER BY project")
            .map_err(|err| format!("prepare project generations: {err}"))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })
            .map_err(|err| format!("read project generation: {err}"))?;
        let mut generations = Vec::new();
        for row in rows {
            let row = row.map_err(|err| format!("decode project generation: {err}"))?;
            if project.is_none_or(|wanted| wanted == row.0) {
                generations.push(row);
            }
        }
        if let Some(project) = project {
            if generations.is_empty() {
                generations.push((project.to_owned(), 0));
            }
        }
        Ok(GenerationSnapshot(generations))
    }

    fn project_content_generation(
        &self,
        project: Option<&str>,
    ) -> Result<GenerationSnapshot, String> {
        let conn = self.connection()?;
        let mut stmt = conn
            .prepare("SELECT project, generation FROM project_content_generation ORDER BY project")
            .map_err(|err| format!("prepare project content generations: {err}"))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })
            .map_err(|err| format!("read project content generation: {err}"))?;
        let mut generations = Vec::new();
        for row in rows {
            let row = row.map_err(|err| format!("decode project content generation: {err}"))?;
            if project.is_none_or(|wanted| wanted == row.0) {
                generations.push(row);
            }
        }
        if let Some(project) = project {
            if generations.is_empty() {
                generations.push((project.to_owned(), 0));
            }
        }
        Ok(GenerationSnapshot(generations))
    }

    fn invalidate_project_cache(&self, project: &str) {
        if let Ok(mut cache) = self.units_cache.lock() {
            cache.remove(&Some(project.to_owned()));
            cache.remove(&None);
        }
        if let Ok(mut order) = self.units_cache_order.lock() {
            order.retain(|key| key.as_deref() != Some(project) && key.is_some());
        }
    }

    fn invalidate_all_project_caches(&self) {
        if let Ok(mut cache) = self.units_cache.lock() {
            cache.clear();
        }
        if let Ok(mut order) = self.units_cache_order.lock() {
            order.clear();
        }
    }

    fn touch_units_cache(&self, key: &Option<String>) {
        let Ok(mut order) = self.units_cache_order.lock() else {
            return;
        };
        order.retain(|current| current != key);
        order.push(key.clone());
        while order.len() > self.cache_limit {
            let evicted = order.remove(0);
            if let Ok(mut cache) = self.units_cache.lock() {
                cache.remove(&evicted);
            }
        }
    }

    fn touch_dense_cache(&self, project: &str) {
        let Ok(mut order) = self.dense_cache_order.lock() else {
            return;
        };
        order.retain(|current| current != project);
        order.push(project.to_owned());
        while order.len() > self.cache_limit {
            let evicted = order.remove(0);
            if let Ok(mut cache) = self.dense_cache.lock() {
                cache.remove(&evicted);
            }
        }
    }

    fn statuses(&self) -> Result<HashMap<String, StatusRow>, String> {
        let conn = self.connection()?;
        let mut stmt = conn
            .prepare(
                "SELECT observation_id, status, superseded_by, invalidated_reason FROM unit_status",
            )
            .map_err(|err| format!("prepare statuses: {err}"))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    StatusRow {
                        status: row.get(1)?,
                        superseded_by: row.get(2)?,
                        invalidated_reason: row.get(3)?,
                    },
                ))
            })
            .map_err(|err| format!("read statuses: {err}"))?;
        let mut output = HashMap::new();
        for row in rows {
            let (id, status) = row.map_err(|err| format!("decode status: {err}"))?;
            output.insert(id, status);
        }
        Ok(output)
    }

    fn find_project(&self, observation_id: &str) -> Result<Option<String>, String> {
        Ok(self
            .load_units(None)?
            .into_iter()
            .find(|unit| unit.id == observation_id)
            .map(|unit| unit.project))
    }

    fn connection(&self) -> Result<Connection, String> {
        let path = self.root.join("mmem.db");
        let conn = Connection::open(path).map_err(|err| format!("open native db: {err}"))?;
        conn.busy_timeout(std::time::Duration::from_secs(30))
            .map_err(|err| format!("set native db timeout: {err}"))?;
        Ok(conn)
    }

    fn with_connection<T>(
        &self,
        action: impl FnOnce(&Connection) -> Result<T, String>,
    ) -> Result<T, String> {
        let path = self.root.join("mmem.db");
        let conn = Connection::open(path).map_err(|err| format!("open native db: {err}"))?;
        conn.busy_timeout(std::time::Duration::from_secs(30))
            .map_err(|err| format!("set native db timeout: {err}"))?;
        action(&conn)
    }

    fn project_dir(&self, project: &str) -> PathBuf {
        self.root.join("projects").join(safe_component(project))
    }

    fn trace_path(&self, project: &str, session_id: &str) -> PathBuf {
        let session = if session_id.is_empty() {
            "no-session"
        } else {
            session_id
        };
        self.project_dir(project)
            .join("traces")
            .join(format!("{}.jsonl", safe_component(session)))
    }
}

#[derive(Debug, Clone)]
struct StatusRow {
    status: String,
    superseded_by: Option<String>,
    invalidated_reason: Option<String>,
}

fn file_signature(path: &PathBuf) -> Result<Option<FileSignature>, String> {
    match fs::metadata(path) {
        Ok(metadata) => Ok(Some(FileSignature {
            path: path.clone(),
            length: metadata.len(),
            modified: metadata.modified().ok(),
        })),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("stat {}: {err}", path.display())),
    }
}

fn generation_number(generation: &GenerationSnapshot) -> i64 {
    generation.0.first().map(|(_, value)| *value).unwrap_or(0)
}

fn dense_file_generation(path: &Path) -> i64 {
    path.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("rust_dense_index.g"))
        .and_then(|name| name.split_once(".m").map(|(generation, _)| generation))
        .or_else(|| {
            path.file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix("rust_dense_index.g"))
                .and_then(|name| name.strip_suffix(".json"))
        })
        .and_then(|value| value.parse::<i64>().ok())
        .unwrap_or(-1)
}

fn dense_contract_key(model_identity: &str, normalization: &str, dimension: usize) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in format!(
        "{}\0{}\0{}\0{}",
        DENSE_INDEX_VERSION, model_identity, normalization, dimension
    )
    .bytes()
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn is_dense_manifest(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            name.starts_with("rust_dense_index.g") && name.contains(".m") && name.ends_with(".json")
        })
}

fn safe_artifact_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && Path::new(name).file_name().and_then(|value| value.to_str()) == Some(name)
}

fn safe_existing_artifact_path(dir: &Path, name: &str) -> Option<PathBuf> {
    if !safe_artifact_name(name) {
        return None;
    }
    let root = fs::canonicalize(dir).ok()?;
    let candidate = root.join(name);
    let resolved = fs::canonicalize(&candidate).ok()?;
    (resolved.parent() == Some(root.as_path())).then_some(candidate)
}

fn prefer_mapped_dense() -> bool {
    std::env::var("MMEM_NATIVE_DENSE_STORAGE")
        .map(|value| value.trim().to_ascii_lowercase() != "heap")
        .unwrap_or(true)
}

fn publish_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let temp = path.with_file_name(format!(
        "{}.{}.part",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("dense-artifact"),
        Uuid::new_v4().simple()
    ));
    let result = (|| {
        let mut file =
            File::create(&temp).map_err(|err| format!("create dense artifact temp: {err}"))?;
        file.write_all(bytes)
            .map_err(|err| format!("write dense artifact temp: {err}"))?;
        file.sync_all()
            .map_err(|err| format!("flush dense artifact temp: {err}"))?;
        atomic_replace(&temp, path).map_err(|err| format!("publish dense artifact: {err}"))?;
        sync_parent_directory(path).map_err(|err| format!("sync dense artifact directory: {err}"))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn encode_dense_vectors(
    dimension: usize,
    ids: &[String],
    vectors: &HashMap<String, Vec<f32>>,
) -> Result<Vec<u8>, String> {
    let dimension =
        u32::try_from(dimension).map_err(|_| "dense dimension exceeds u32".to_owned())?;
    let count =
        u64::try_from(ids.len()).map_err(|_| "dense vector count exceeds u64".to_owned())?;
    let bytes_per_vector = usize::try_from(dimension)
        .ok()
        .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| "dense vector byte length overflow".to_owned())?;
    let capacity = DENSE_VECTOR_HEADER_LEN
        .checked_add(
            bytes_per_vector
                .checked_mul(ids.len())
                .ok_or_else(|| "dense vector file size overflow".to_owned())?,
        )
        .ok_or_else(|| "dense vector file size overflow".to_owned())?;
    let mut bytes = Vec::with_capacity(capacity);
    bytes.extend_from_slice(DENSE_VECTOR_MAGIC);
    bytes.extend_from_slice(&DENSE_BINARY_VERSION.to_le_bytes());
    bytes.extend_from_slice(&dimension.to_le_bytes());
    bytes.extend_from_slice(&count.to_le_bytes());
    for id in ids {
        for value in vectors
            .get(id)
            .ok_or_else(|| format!("dense vector missing for id {id}"))?
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

fn encode_dense_ids(ids: &[String]) -> Result<Vec<u8>, String> {
    let count = u64::try_from(ids.len()).map_err(|_| "dense id count exceeds u64".to_owned())?;
    let mut bytes = Vec::with_capacity(DENSE_IDS_HEADER_LEN);
    bytes.extend_from_slice(DENSE_IDS_MAGIC);
    bytes.extend_from_slice(&DENSE_BINARY_VERSION.to_le_bytes());
    bytes.extend_from_slice(&count.to_le_bytes());
    for id in ids {
        let raw = id.as_bytes();
        let length = u32::try_from(raw.len()).map_err(|_| "dense id exceeds u32".to_owned())?;
        bytes.extend_from_slice(&length.to_le_bytes());
        bytes.extend_from_slice(raw);
    }
    Ok(bytes)
}

fn decode_dense_vector_header(
    bytes: &[u8],
    expected_dimension: usize,
    expected_count: usize,
) -> Result<(), String> {
    if bytes.len() < DENSE_VECTOR_HEADER_LEN || &bytes[..8] != DENSE_VECTOR_MAGIC {
        return Err("dense vector magic/header mismatch".to_owned());
    }
    let version = u32::from_le_bytes(
        bytes[8..12]
            .try_into()
            .map_err(|_| "decode vector version")?,
    );
    let dimension = u32::from_le_bytes(
        bytes[12..16]
            .try_into()
            .map_err(|_| "decode vector dimension")?,
    );
    let count = u64::from_le_bytes(
        bytes[16..24]
            .try_into()
            .map_err(|_| "decode vector count")?,
    );
    if version != DENSE_BINARY_VERSION
        || usize::try_from(dimension).ok() != Some(expected_dimension)
        || usize::try_from(count).ok() != Some(expected_count)
    {
        return Err("dense vector binary contract mismatch".to_owned());
    }
    Ok(())
}

fn decode_dense_ids(bytes: &[u8], expected_count: usize) -> Result<Vec<String>, String> {
    if bytes.len() < DENSE_IDS_HEADER_LEN || &bytes[..8] != DENSE_IDS_MAGIC {
        return Err("dense id magic/header mismatch".to_owned());
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().map_err(|_| "decode id version")?);
    let count = u64::from_le_bytes(bytes[12..20].try_into().map_err(|_| "decode id count")?);
    if version != DENSE_BINARY_VERSION || usize::try_from(count).ok() != Some(expected_count) {
        return Err("dense id binary contract mismatch".to_owned());
    }
    let mut cursor = DENSE_IDS_HEADER_LEN;
    let mut ids = Vec::with_capacity(expected_count);
    let mut seen = HashSet::with_capacity(expected_count);
    for _ in 0..expected_count {
        let end = cursor
            .checked_add(4)
            .ok_or_else(|| "dense id length overflow".to_owned())?;
        let length = u32::from_le_bytes(
            bytes
                .get(cursor..end)
                .ok_or_else(|| "dense id file is truncated".to_owned())?
                .try_into()
                .map_err(|_| "decode dense id length".to_owned())?,
        ) as usize;
        cursor = end;
        let end = cursor
            .checked_add(length)
            .ok_or_else(|| "dense id offset overflow".to_owned())?;
        let raw = bytes
            .get(cursor..end)
            .ok_or_else(|| "dense id file is truncated".to_owned())?;
        let id = String::from_utf8(raw.to_vec()).map_err(|_| "dense id is not UTF-8".to_owned())?;
        if !seen.insert(id.clone()) {
            return Err("dense id table contains a duplicate id".to_owned());
        }
        ids.push(id);
        cursor = end;
    }
    if cursor != bytes.len() {
        return Err("dense id table has trailing bytes".to_owned());
    }
    Ok(ids)
}

fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn append_incremental_dense_rows<I>(
    path: &Path,
    model_identity: &str,
    dimension: usize,
    rows: I,
) -> Result<Vec<(String, i64, i64)>, String>
where
    I: IntoIterator<Item = (String, Vec<f32>)>,
{
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| format!("create incremental dense directory: {err}"))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|err| format!("open incremental dense vectors: {err}"))?;
    let mut offsets = Vec::new();
    for (observation_id, vector) in rows {
        if vector.len() != dimension {
            return Err(format!(
                "incremental dense vector dimension mismatch for {observation_id}"
            ));
        }
        let offset = file
            .seek(SeekFrom::End(0))
            .map_err(|err| format!("seek incremental dense vectors: {err}"))?;
        let id_bytes = observation_id.as_bytes();
        let id_len = u32::try_from(id_bytes.len())
            .map_err(|_| "incremental dense observation id is too long".to_owned())?;
        file.write_all(&id_len.to_le_bytes())
            .and_then(|_| file.write_all(&(dimension as u32).to_le_bytes()))
            .and_then(|_| file.write_all(id_bytes))
            .map_err(|err| format!("append incremental dense header: {err}"))?;
        for value in &vector {
            file.write_all(&value.to_le_bytes())
                .map_err(|err| format!("append incremental dense value: {err}"))?;
        }
        let byte_len = 8_i64
            .checked_add(id_bytes.len() as i64)
            .and_then(|value| value.checked_add((dimension * std::mem::size_of::<f32>()) as i64))
            .ok_or_else(|| "incremental dense record size overflow".to_owned())?;
        offsets.push((observation_id, offset as i64, byte_len));
    }
    let _ = model_identity;
    Ok(offsets)
}

fn exact_dense_candidate_scores(
    project_dir: &Path,
    model_identity: &str,
    dimension: usize,
    query: &[f32],
    candidates: &[(String, f32)],
) -> Result<HashMap<String, f32>, String> {
    if candidates.is_empty() {
        return Ok(HashMap::new());
    }
    let mut output = HashMap::new();
    let incremental_path = project_dir.join("rust_dense_incremental.bin");
    if incremental_path.exists() {
        let root = project_dir
            .parent()
            .and_then(Path::parent)
            .ok_or_else(|| "resolve dense incremental database root".to_owned())?;
        let conn = Connection::open(root.join("mmem.db"))
            .map_err(|err| format!("open dense incremental state: {err}"))?;
        let mut file = File::open(&incremental_path)
            .map_err(|err| format!("open incremental dense vectors: {err}"))?;
        for (id, _) in candidates {
            let Some((offset, byte_len, stored_model, stored_dimension)) = conn
                .query_row(
                    "SELECT byte_offset, byte_len, model_identity, dimension
                     FROM dense_incremental_state
                     WHERE project = ?1 AND observation_id = ?2",
                    params![
                        project_dir
                            .file_name()
                            .and_then(|name| name.to_str())
                            .unwrap_or_default(),
                        id
                    ],
                    |row| {
                        Ok((
                            row.get::<_, i64>(0)?,
                            row.get::<_, i64>(1)?,
                            row.get::<_, String>(2)?,
                            row.get::<_, usize>(3)?,
                        ))
                    },
                )
                .optional()
                .map_err(|err| format!("read incremental dense offset: {err}"))?
            else {
                continue;
            };
            if stored_model != model_identity || stored_dimension != dimension {
                continue;
            }
            let expected_record_len = 8_i64
                .checked_add(id.len() as i64)
                .and_then(|value| {
                    value.checked_add((dimension * std::mem::size_of::<f32>()) as i64)
                })
                .ok_or_else(|| "incremental dense lookup size overflow".to_owned())?;
            if offset < 0 || byte_len != expected_record_len {
                continue;
            }
            file.seek(SeekFrom::Start(offset as u64))
                .map_err(|err| format!("seek incremental dense record: {err}"))?;
            let mut id_len = [0_u8; 4];
            let mut stored_dim = [0_u8; 4];
            file.read_exact(&mut id_len)
                .and_then(|_| file.read_exact(&mut stored_dim))
                .map_err(|err| format!("read incremental dense header: {err}"))?;
            let id_len = u32::from_le_bytes(id_len) as usize;
            let stored_dim = u32::from_le_bytes(stored_dim) as usize;
            let mut stored_id = vec![0_u8; id_len];
            file.read_exact(&mut stored_id)
                .map_err(|err| format!("read incremental dense id: {err}"))?;
            if stored_dim != dimension || stored_id.as_slice() != id.as_bytes() {
                continue;
            }
            let mut vector = vec![0.0_f32; dimension];
            for value in &mut vector {
                let mut bytes = [0_u8; 4];
                file.read_exact(&mut bytes)
                    .map_err(|err| format!("read incremental dense value: {err}"))?;
                *value = f32::from_le_bytes(bytes);
            }
            output.insert(
                id.clone(),
                cosine_f32(query, &vector, DenseKernel::ScalarF32),
            );
        }
        if output.len() == candidates.len() {
            return Ok(output);
        }
    }
    let mut manifests: Vec<PathBuf> = fs::read_dir(project_dir)
        .map_err(|err| format!("read dense candidates: {err}"))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| is_dense_manifest(path))
        .collect();
    manifests.sort_by(|left, right| {
        dense_file_generation(right)
            .cmp(&dense_file_generation(left))
            .then_with(|| right.cmp(left))
    });
    for manifest_path in manifests {
        let bytes = match fs::read(&manifest_path) {
            Ok(bytes) => bytes,
            Err(_) => continue,
        };
        let manifest: DenseManifest = match serde_json::from_slice(&bytes) {
            Ok(manifest) => manifest,
            Err(_) => continue,
        };
        if manifest.model_identity != model_identity
            || manifest.dimension != dimension
            || manifest.normalization != DENSE_NORMALIZATION
        {
            continue;
        }
        let vectors_path = safe_existing_artifact_path(project_dir, &manifest.vectors_file);
        let ids_path = safe_existing_artifact_path(project_dir, &manifest.ids_file);
        let (Some(vectors_path), Some(ids_path)) = (vectors_path, ids_path) else {
            continue;
        };
        let ids = decode_dense_ids(
            &fs::read(&ids_path).map_err(|err| format!("read dense candidate ids: {err}"))?,
            manifest.vector_count,
        )?;
        let file = File::open(&vectors_path)
            .map_err(|err| format!("open dense candidate vectors: {err}"))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|err| format!("map dense candidate vectors: {err}"))?;
        let expected_bytes = DENSE_VECTOR_HEADER_LEN
            .checked_add(
                manifest
                    .vector_count
                    .checked_mul(manifest.dimension)
                    .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
                    .ok_or_else(|| "dense candidate vector size overflow".to_owned())?,
            )
            .ok_or_else(|| "dense candidate vector header overflow".to_owned())?;
        if mmap.len() != expected_bytes
            || decode_dense_vector_header(&mmap, manifest.dimension, manifest.vector_count).is_err()
        {
            continue;
        }
        let id_to_row = ids
            .iter()
            .enumerate()
            .map(|(row, id)| (id.clone(), row))
            .collect::<HashMap<_, _>>();
        let selected_ids = candidates
            .iter()
            .filter_map(|(id, _)| id_to_row.get(id).map(|row| (id.clone(), *row)))
            .collect::<Vec<_>>();
        let rows = selected_ids.iter().map(|(_, row)| *row).collect::<Vec<_>>();
        let index = DenseIndex {
            version: manifest.version,
            model_identity: manifest.model_identity,
            dimension: manifest.dimension,
            normalization: manifest.normalization,
            content_generation: manifest.content_generation,
            vectors: HashMap::new(),
            ids,
            id_to_row,
            mapped: Some(Arc::new(MappedDense {
                mmap: Arc::new(mmap),
                vector_offset: DENSE_VECTOR_HEADER_LEN,
                vector_count: manifest.vector_count,
                dimension: manifest.dimension,
            })),
            ann: None,
        };
        let scores = index.score_rows_f32(query, &rows, dense_kernel());
        output.extend(
            selected_ids
                .into_iter()
                .zip(scores)
                .map(|((id, _), score)| (id, score)),
        );
        if output.len() == candidates.len() {
            return Ok(output);
        }
    }
    let unresolved = candidates
        .iter()
        .map(|(id, _)| id.as_str())
        .filter(|id| !output.contains_key(*id))
        .take(8)
        .collect::<Vec<_>>();
    Err(format!(
        "exact dense rerank missing {} candidate vectors for model {model_identity} dimension {dimension}: {}",
        unresolved.len(),
        unresolved.join(", ")
    ))
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|err| format!("open artifact for checksum: {err}"))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = std::io::Read::read(&mut file, &mut buffer)
            .map_err(|err| format!("read artifact for checksum: {err}"))?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn default_observation() -> String {
    "observation".to_owned()
}

fn now_iso() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

fn project_slug(project: &str) -> String {
    let value = if project.trim().is_empty() {
        std::env::current_dir()
            .ok()
            .and_then(|path| {
                path.file_name()
                    .map(|name| name.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "default".to_owned())
    } else {
        project.to_owned()
    };
    safe_component(&value)
}

fn safe_component(value: &str) -> String {
    let mut output = String::new();
    for ch in value.trim().chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            output.push(ch);
        } else {
            output.push('_');
        }
    }
    while output.contains("..") {
        output = output.replace("..", "_");
    }
    let output = output.trim_matches(|ch| ch == '.' || ch == '_').to_owned();
    if output.is_empty() {
        "default".to_owned()
    } else {
        output
    }
}

fn split_csv(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

fn session_json(row: &rusqlite::Row<'_>) -> rusqlite::Result<Value> {
    Ok(json!({
        "session_id": row.get::<_, String>(0)?,
        "project": row.get::<_, String>(1)?,
        "started_at": row.get::<_, String>(2)?,
        "ended_at": row.get::<_, Option<String>>(3)?,
        "observation_count": row.get::<_, i64>(4)?,
    }))
}

fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            current.push(ch.to_ascii_lowercase());
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn dense_kernel() -> DenseKernel {
    let requested = std::env::var("MMEM_NATIVE_DENSE_KERNEL")
        .unwrap_or_else(|_| "avx2".to_owned())
        .to_ascii_lowercase();
    if requested == "scalar" || requested == "scalar-f32" {
        return DenseKernel::ScalarF32;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return DenseKernel::Avx2;
    }
    #[cfg(target_arch = "x86")]
    if std::is_x86_feature_detected!("avx2") {
        return DenseKernel::Avx2;
    }
    DenseKernel::ScalarF32
}

fn dense_kernel_name() -> &'static str {
    match dense_kernel() {
        DenseKernel::ScalarF32 => "scalar-f32",
        DenseKernel::Avx2 => "avx2",
    }
}

fn dense_candidate_positions(lexical: &[f32], units: &[TraceUnit]) -> Option<Vec<usize>> {
    let limit = std::env::var("MMEM_NATIVE_DENSE_CANDIDATES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)?;
    let mut candidates: Vec<ScoredPosition> = lexical
        .iter()
        .enumerate()
        .filter_map(|(position, score)| {
            (*score > 0.0).then_some(ScoredPosition {
                position,
                score: *score,
            })
        })
        .collect();
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() > limit {
        let kth = limit - 1;
        candidates.select_nth_unstable_by(kth, |left, right| {
            compare_scored_positions(left, right, units)
        });
        candidates.truncate(limit);
    }
    candidates.sort_unstable_by(|left, right| compare_scored_positions(left, right, units));
    Some(
        candidates
            .into_iter()
            .map(|candidate| candidate.position)
            .collect(),
    )
}

fn lexical_seed_vector(lexical: &[f32], units: &[TraceUnit], limit: usize) -> Vec<f32> {
    let mut candidates: Vec<ScoredPosition> = lexical
        .iter()
        .enumerate()
        .filter_map(|(position, score)| {
            (*score > 0.0).then_some(ScoredPosition {
                position,
                score: *score,
            })
        })
        .collect();
    candidates.sort_unstable_by(|left, right| compare_scored_positions(left, right, units));
    candidates.truncate(limit);
    let mut output = vec![0.0; lexical.len()];
    for candidate in candidates {
        output[candidate.position] = candidate.score;
    }
    output
}

fn compare_scored_positions(
    left: &ScoredPosition,
    right: &ScoredPosition,
    units: &[TraceUnit],
) -> std::cmp::Ordering {
    right
        .score
        .total_cmp(&left.score)
        .then_with(|| units[left.position].id.cmp(&units[right.position].id))
}

fn hierarchy_node_records(
    hierarchy: &retrieval::Hierarchy,
    units: &[TraceUnit],
) -> Vec<HierarchyNodeRecord> {
    let mut records = Vec::new();
    for turn in &hierarchy.turns {
        records.push(HierarchyNodeRecord {
            id: format!("turn:{}", turn.id),
            content: hierarchy_text(&turn.positions, units),
            members: hierarchy_members(&turn.positions, units),
        });
    }
    for window in &hierarchy.windows {
        records.push(HierarchyNodeRecord {
            id: format!("window:{}", window.id),
            content: hierarchy_text(&window.positions, units),
            members: hierarchy_members(&window.positions, units),
        });
    }
    for episode in &hierarchy.episodes {
        records.push(HierarchyNodeRecord {
            id: format!("episode:{}", episode.id),
            content: hierarchy_text(&episode.positions, units),
            members: hierarchy_members(&episode.positions, units),
        });
    }
    for (turn_id, positions) in &hierarchy.local_spans {
        records.push(HierarchyNodeRecord {
            id: format!("span:{turn_id}"),
            content: hierarchy_text(positions, units),
            members: hierarchy_members(positions, units),
        });
    }
    records
}

fn hierarchy_members(positions: &[usize], units: &[TraceUnit]) -> Vec<String> {
    positions
        .iter()
        .filter_map(|position| units.get(*position).map(|unit| unit.id.clone()))
        .collect()
}

fn incremental_hierarchy(
    previous: &HierarchyArtifact,
    units: &[TraceUnit],
) -> retrieval::Hierarchy {
    let current_ids = units
        .iter()
        .map(|unit| unit.id.as_str())
        .collect::<HashSet<_>>();
    if previous
        .unit_ids
        .iter()
        .any(|unit_id| !current_ids.contains(unit_id.as_str()))
    {
        return retrieval::build_hierarchy(units);
    }

    let old_ids = previous
        .unit_ids
        .iter()
        .map(String::as_str)
        .collect::<HashSet<_>>();
    let changed_sessions = units
        .iter()
        .filter(|unit| !old_ids.contains(unit.id.as_str()))
        .map(|unit| unit.session_id.as_str())
        .collect::<HashSet<_>>();
    let mut sessions = units
        .iter()
        .map(|unit| unit.session_id.as_str())
        .collect::<Vec<_>>();
    sessions.sort_unstable();
    sessions.dedup();
    let positions = units
        .iter()
        .enumerate()
        .map(|(position, unit)| (unit.id.as_str(), position))
        .collect::<HashMap<_, _>>();
    let old_position_to_id = previous
        .unit_ids
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let mut output = retrieval::Hierarchy::default();

    for session_id in sessions {
        if changed_sessions.contains(session_id) {
            let local_units = units
                .iter()
                .filter(|unit| unit.session_id == session_id)
                .cloned()
                .collect::<Vec<_>>();
            let local_positions = local_units
                .iter()
                .map(|unit| positions[unit.id.as_str()])
                .collect::<Vec<_>>();
            let local = retrieval::build_hierarchy(&local_units);
            output.turns.extend(local.turns.into_iter().map(|mut turn| {
                turn.positions = turn
                    .positions
                    .into_iter()
                    .map(|position| local_positions[position])
                    .collect();
                turn
            }));
            output
                .windows
                .extend(local.windows.into_iter().map(|mut window| {
                    window.positions = window
                        .positions
                        .into_iter()
                        .map(|position| local_positions[position])
                        .collect();
                    window
                }));
            output
                .episodes
                .extend(local.episodes.into_iter().map(|mut episode| {
                    episode.positions = episode
                        .positions
                        .into_iter()
                        .map(|position| local_positions[position])
                        .collect();
                    episode
                }));
            output
                .local_spans
                .extend(local.local_spans.into_iter().map(|(turn_id, span)| {
                    (
                        turn_id,
                        span.into_iter()
                            .map(|position| local_positions[position])
                            .collect(),
                    )
                }));
            continue;
        }

        output.turns.extend(
            previous
                .hierarchy
                .turns
                .iter()
                .filter(|turn| turn.session_id == session_id)
                .cloned()
                .map(|mut turn| {
                    turn.positions =
                        remap_positions(&turn.positions, &old_position_to_id, &positions);
                    turn
                }),
        );
        output.windows.extend(
            previous
                .hierarchy
                .windows
                .iter()
                .filter(|window| window.session_id == session_id)
                .cloned()
                .map(|mut window| {
                    window.positions =
                        remap_positions(&window.positions, &old_position_to_id, &positions);
                    window
                }),
        );
        output.episodes.extend(
            previous
                .hierarchy
                .episodes
                .iter()
                .filter(|episode| episode.session_id == session_id)
                .cloned()
                .map(|mut episode| {
                    episode.positions =
                        remap_positions(&episode.positions, &old_position_to_id, &positions);
                    episode
                }),
        );
        for (turn_id, span) in &previous.hierarchy.local_spans {
            if previous
                .hierarchy
                .turns
                .iter()
                .any(|turn| turn.id == *turn_id && turn.session_id == session_id)
            {
                output.local_spans.insert(
                    turn_id.clone(),
                    remap_positions(span, &old_position_to_id, &positions),
                );
            }
        }
    }
    output.turn_by_position = output
        .turns
        .iter()
        .flat_map(|turn| {
            turn.positions
                .iter()
                .copied()
                .map(|position| (position, turn.id.clone()))
                .collect::<Vec<_>>()
        })
        .collect();
    output
}

fn remap_positions(
    positions: &[usize],
    old_position_to_id: &[&str],
    current_positions: &HashMap<&str, usize>,
) -> Vec<usize> {
    positions
        .iter()
        .filter_map(|position| {
            old_position_to_id
                .get(*position)
                .and_then(|id| current_positions.get(id).copied())
        })
        .collect()
}

fn hierarchy_text(positions: &[usize], units: &[TraceUnit]) -> String {
    positions
        .iter()
        .filter_map(|position| units.get(*position).map(|unit| unit.content.as_str()))
        .collect::<Vec<_>>()
        .join(" ")
}

fn hierarchy_candidate_positions(
    hits: &[HierarchyNodeHit],
    hierarchy: &retrieval::Hierarchy,
    units: &[TraceUnit],
) -> HashSet<usize> {
    let mut positions = HashSet::new();
    let unit_positions = units
        .iter()
        .enumerate()
        .map(|(position, unit)| (unit.id.as_str(), position))
        .collect::<HashMap<_, _>>();
    for hit in hits {
        if !hit.members.is_empty() {
            positions.extend(
                hit.members
                    .iter()
                    .filter_map(|member| unit_positions.get(member.as_str()).copied()),
            );
            continue;
        }
        let node_id = &hit.id;
        if let Some(turn_id) = node_id.strip_prefix("turn:") {
            if let Some(turn) = hierarchy.turns.iter().find(|turn| turn.id == turn_id) {
                positions.extend(turn.positions.iter().copied());
            }
        } else if let Some(window_id) = node_id.strip_prefix("window:") {
            if let Some(window) = hierarchy
                .windows
                .iter()
                .find(|window| window.id == window_id)
            {
                positions.extend(window.positions.iter().copied());
            }
        } else if let Some(episode_id) = node_id.strip_prefix("episode:") {
            if let Some(episode) = hierarchy
                .episodes
                .iter()
                .find(|episode| episode.id == episode_id)
            {
                positions.extend(episode.positions.iter().copied());
            }
        } else if let Some(turn_id) = node_id.strip_prefix("span:") {
            if let Some(span) = hierarchy.local_spans.get(turn_id) {
                positions.extend(span.iter().copied());
            }
        }
    }
    positions
}

fn lexical_scores_with_index(
    query: &str,
    project: Option<&str>,
    units: &[TraceUnit],
    index: &LexicalIndex,
) -> Result<Vec<f32>, String> {
    let query_tokens = tokenize(query);
    if query_tokens.is_empty() || units.is_empty() {
        return Ok(vec![0.0; units.len()]);
    }
    if let Some(persistent) = index.persistent.as_ref() {
        let mut output = vec![0.0; units.len()];
        let positions = units
            .iter()
            .enumerate()
            .map(|(position, unit)| (unit.id.as_str(), position))
            .collect::<HashMap<_, _>>();
        let persistent_query = query_tokens.join(" ");
        let lexical_limit = if env_flag("MMEM_NATIVE_CANDIDATE_MODE") {
            env_usize("MMEM_NATIVE_LEXICAL_CANDIDATES", 256)
        } else {
            units.len()
        };
        let hits = persistent.search_scores(&persistent_query, lexical_limit.max(1), project)?;
        for (observation_id, score) in hits {
            if let Some(position) = positions.get(observation_id.as_str()) {
                output[*position] = score;
            }
        }
        return Ok(output);
    }
    let k1 = 1.5;
    let b = 0.75;
    let query_terms: Vec<usize> = query_tokens
        .iter()
        .filter_map(|token| index.terms.get(token).copied())
        .collect();
    let mut output = vec![0.0; units.len()];
    for position in 0..units.len() {
        let Some(counts) = index.term_frequencies.get(position) else {
            continue;
        };
        let document_len = index.document_lengths[position];
        let mut score = 0.0_f32;
        for term_id in &query_terms {
            let tf = *counts.get(term_id).unwrap_or(&0) as f32;
            if tf == 0.0 {
                continue;
            }
            let idf = index.idf.get(*term_id).copied().unwrap_or(0.0);
            let denominator =
                tf + k1 * (1.0 - b + b * document_len as f32 / index.avg_len.max(1.0));
            score += idf * (tf * (k1 + 1.0) / denominator);
        }
        if score > 0.0 {
            output[position] = score;
        }
    }
    if !output.iter().any(|score| *score > 0.0) {
        for position in 0..units.len() {
            let Some(tokens) = index.term_frequencies.get(position) else {
                continue;
            };
            let overlap = query_tokens
                .iter()
                .filter_map(|token| index.terms.get(token))
                .filter(|term_id| tokens.contains_key(term_id))
                .count() as f32;
            if overlap > 0.0 {
                output[position] = overlap;
            }
        }
    }
    Ok(output)
}

fn fuse_score_vectors(lexical: &[f32], dense: Option<&DenseScores>) -> Vec<f32> {
    let Some(dense) = dense else {
        return lexical.to_vec();
    };
    if let Some(sparse) = dense.sparse.as_ref() {
        let mut lexical_norm = lexical.to_vec();
        normalize_positive_in_place(&mut lexical_norm);
        let sparse_scores = sparse
            .iter()
            .map(|(position, score)| (*position, *score))
            .collect::<Vec<_>>();
        let mut dense_values = sparse_scores
            .iter()
            .map(|(_, score)| *score)
            .collect::<Vec<_>>();
        normalize_positive_in_place(&mut dense_values);
        let dense_norm = sparse_scores
            .into_iter()
            .map(|(position, _)| position)
            .zip(dense_values)
            .collect::<HashMap<_, _>>();
        let lexical_weight = env_f32("MMEM_COMBINED_LEXICAL_WEIGHT", 0.55);
        let dense_weight = env_f32("MMEM_COMBINED_DENSE_WEIGHT", 0.45);
        return lexical_norm
            .iter()
            .enumerate()
            .map(|(position, lexical_score)| {
                lexical_weight * *lexical_score
                    + dense_weight * dense_norm.get(&position).copied().unwrap_or(0.0)
            })
            .collect();
    }
    if dense.values.len() != lexical.len() || dense.present.len() != lexical.len() {
        return lexical.to_vec();
    }
    let mut lexical_norm = lexical.to_vec();
    normalize_positive_in_place(&mut lexical_norm);
    let mut dense_norm = dense.values.clone();
    normalize_present_in_place(&mut dense_norm, &dense.present);
    let lexical_weight = env_f32("MMEM_COMBINED_LEXICAL_WEIGHT", 0.55);
    let dense_weight = env_f32("MMEM_COMBINED_DENSE_WEIGHT", 0.45);
    lexical_norm
        .iter()
        .enumerate()
        .map(|(position, lexical_score)| {
            let dense_score = if dense.present[position] {
                dense_norm[position]
            } else {
                0.0
            };
            lexical_weight * *lexical_score + dense_weight * dense_score
        })
        .collect()
}

fn normalize_sparse_scores(scores: &HashMap<String, f32>) -> HashMap<String, f32> {
    let mut output = scores.clone();
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    for score in output.values().copied().filter(|score| *score > 0.0) {
        minimum = minimum.min(score);
        maximum = maximum.max(score);
    }
    if !minimum.is_finite() {
        output.clear();
    } else if maximum <= minimum {
        for score in output.values_mut() {
            *score = if *score > 0.0 { 1.0 } else { 0.0 };
        }
    } else {
        for score in output.values_mut() {
            *score = if *score > 0.0 {
                (*score - minimum) / (maximum - minimum)
            } else {
                0.0
            };
        }
    }
    output
}

fn timestamp_matches_date(timestamp: &str, cue: &str) -> bool {
    chrono::DateTime::parse_from_rfc3339(timestamp)
        .map(|value| value.date_naive().to_string() == cue)
        .unwrap_or(true)
}

fn is_iso_date_only_cue(cue: &str) -> bool {
    cue.len() == 10
        && cue.as_bytes()[4] == b'-'
        && cue.as_bytes()[7] == b'-'
        && cue[..4].chars().all(|ch| ch.is_ascii_digit())
        && cue[5..7].chars().all(|ch| ch.is_ascii_digit())
        && cue[8..].chars().all(|ch| ch.is_ascii_digit())
}

fn embed_query_vector(worker: &mut WorkerClient, query: &str) -> Result<Vec<f32>, String> {
    let response = worker.embed(vec![query.to_owned()])?;
    if !response.ok {
        return Err(response
            .error
            .unwrap_or_else(|| "dense query failed".to_owned()));
    }
    let vector: Vec<f32> = serde_json::from_value(
        response
            .payload
            .get("vectors")
            .and_then(|value| value.get(0))
            .cloned()
            .unwrap_or(Value::Null),
    )
    .map_err(|err| format!("decode dense query: {err}"))?;
    if !is_l2_normalized(&vector) {
        return Err("dense query vector contract mismatch".to_owned());
    }
    Ok(vector)
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite())
        .unwrap_or(default)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn use_qdrant_dense() -> bool {
    std::env::var("MMEM_DENSE_BACKEND")
        .ok()
        .map(|value| value.eq_ignore_ascii_case("qdrant"))
        .unwrap_or(false)
        || std::env::var("MMEM_DENSE_ANN")
            .ok()
            .is_some_and(|value| matches!(value.as_str(), "1" | "true" | "yes"))
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|value| matches!(value.as_str(), "1" | "true" | "yes"))
}

fn normalize_positive_in_place(scores: &mut [f32]) {
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    for score in scores.iter().copied().filter(|score| *score > 0.0) {
        minimum = minimum.min(score);
        maximum = maximum.max(score);
    }
    if !minimum.is_finite() {
        scores.fill(0.0);
        return;
    }
    if maximum <= minimum {
        for score in scores {
            *score = if *score > 0.0 { 1.0 } else { 0.0 };
        }
        return;
    }
    for score in scores {
        *score = if *score > 0.0 {
            (*score - minimum) / (maximum - minimum)
        } else {
            0.0
        };
    }
}

fn normalize_present_in_place(scores: &mut [f32], present: &[bool]) {
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    for (score, _is_present) in scores.iter().zip(present).filter(|(_, present)| **present) {
        minimum = minimum.min(*score);
        maximum = maximum.max(*score);
    }
    if !minimum.is_finite() {
        scores.fill(0.0);
        return;
    }
    for (score, is_present) in scores.iter_mut().zip(present) {
        if !*is_present {
            *score = 0.0;
        } else if maximum <= minimum {
            *score = 1.0;
        } else {
            *score = (*score - minimum) / (maximum - minimum);
        }
    }
}

fn cosine(left: &[f32], right: &[f32]) -> f64 {
    f64::from(cosine_f32(left, right, DenseKernel::ScalarF32))
}

fn cosine_f32(left: &[f32], right: &[f32], kernel: DenseKernel) -> f32 {
    if left.len() != right.len() {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    if kernel == DenseKernel::Avx2 {
        // dense_kernel() only returns Avx2 after the runtime feature check.
        return unsafe { cosine_avx2(left, right) };
    }
    #[cfg(target_arch = "x86")]
    if kernel == DenseKernel::Avx2 {
        return unsafe { cosine_avx2(left, right) };
    }
    left.iter().zip(right).map(|(a, b)| *a * *b).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cosine_avx2(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps};

    let mut index = 0;
    let mut accumulator = _mm256_setzero_ps();
    while index + 8 <= left.len() {
        let left_values = _mm256_loadu_ps(left.as_ptr().add(index));
        let right_values = _mm256_loadu_ps(right.as_ptr().add(index));
        accumulator = _mm256_add_ps(accumulator, _mm256_mul_ps(left_values, right_values));
        index += 8;
    }
    let mut lanes = [0.0_f32; 8];
    std::arch::x86_64::_mm256_storeu_ps(lanes.as_mut_ptr(), accumulator);
    let mut total = lanes.iter().sum::<f32>();
    while index < left.len() {
        total += left[index] * right[index];
        index += 1;
    }
    total
}

#[cfg(target_arch = "x86")]
#[target_feature(enable = "avx2")]
unsafe fn cosine_avx2(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86::{_mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps};

    let mut index = 0;
    let mut accumulator = _mm256_setzero_ps();
    while index + 8 <= left.len() {
        let left_values = _mm256_loadu_ps(left.as_ptr().add(index));
        let right_values = _mm256_loadu_ps(right.as_ptr().add(index));
        accumulator = _mm256_add_ps(accumulator, _mm256_mul_ps(left_values, right_values));
        index += 8;
    }
    let mut lanes = [0.0_f32; 8];
    std::arch::x86::_mm256_storeu_ps(lanes.as_mut_ptr(), accumulator);
    let mut total = lanes.iter().sum::<f32>();
    while index < left.len() {
        total += left[index] * right[index];
        index += 1;
    }
    total
}

fn is_l2_normalized(vector: &[f32]) -> bool {
    let norm = vector
        .iter()
        .map(|value| (*value as f64) * (*value as f64))
        .sum::<f64>()
        .sqrt();
    norm.is_finite() && (norm - 1.0).abs() <= 1e-3
}

fn is_meta_observation(content: &str) -> bool {
    let Some(rest) = content.strip_prefix('[') else {
        return false;
    };
    let Some((tool, suffix)) = rest.split_once(']') else {
        return false;
    };
    !tool.is_empty()
        && tool
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        && (suffix.starts_with(" args=") || suffix.starts_with(" FAILED args="))
}

fn resolve_superseded_position(
    id: &str,
    units: &[TraceUnit],
    positions: &HashMap<String, usize>,
) -> Option<usize> {
    let mut current = id.to_owned();
    let mut seen = HashSet::new();
    for _ in 0..10 {
        if !seen.insert(current.clone()) {
            return None;
        }
        let position = *positions.get(&current)?;
        let unit = units.get(position)?;
        match unit.status.as_str() {
            "active" => return Some(position),
            "invalid" => return None,
            "superseded" => current = unit.superseded_by.clone()?,
            _ => return None,
        }
    }
    None
}

fn format_hits(hits: &[ScoredUnit], format: &str) -> Result<String, String> {
    if hits.is_empty() {
        return Ok("No matching observations found.".to_owned());
    }
    let payload: Vec<Value> = hits
        .iter()
        .map(|hit| {
            json!({
                "observation_id": hit.unit.id,
                "score": hit.score,
                "session_id": hit.unit.session_id,
                "project": hit.unit.project,
                "timestamp": hit.unit.timestamp,
                "hook_type": hit.unit.hook_type,
                "source_type": hit.unit.source_type,
                "content": hit.unit.content,
                "metadata": hit.unit.metadata,
                "supersedes": hit.supersedes,
                "supersedes_reason": hit.supersedes_reason,
            })
        })
        .collect();
    Ok(format_values(payload, format))
}

fn format_values(values: Vec<Value>, format: &str) -> String {
    if values.is_empty() {
        return "No matching observations found.".to_owned();
    }
    if format == "compact" {
        return values
            .iter()
            .map(|value| {
                let id = value
                    .get("observation_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let score = value.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                let content = value.get("content").and_then(Value::as_str).unwrap_or("");
                let short_id: String = id.chars().take(8).collect();
                let short_content: String = content.chars().take(160).collect();
                let marker = value
                    .get("supersedes")
                    .and_then(Value::as_str)
                    .map(|supersedes| {
                        let reason = value
                            .get("supersedes_reason")
                            .and_then(Value::as_str)
                            .filter(|reason| !reason.is_empty())
                            .map(|reason| format!(" — {reason}"))
                            .unwrap_or_default();
                        format!(
                            " (superseded: {}{reason})",
                            supersedes.chars().take(8).collect::<String>()
                        )
                    })
                    .unwrap_or_default();
                format!("- [{short_id}] score={score:.3}{marker} {short_content}")
            })
            .collect::<Vec<_>>()
            .join("\n");
    }
    if format == "narrative" {
        return values
            .iter()
            .map(|value| {
                let id = value
                    .get("observation_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let session = value
                    .get("session_id")
                    .and_then(Value::as_str)
                    .filter(|session| !session.is_empty())
                    .map(|session| format!("From session {session} at "))
                    .unwrap_or_default();
                let timestamp = value.get("timestamp").and_then(Value::as_str).unwrap_or("");
                let content = value.get("content").and_then(Value::as_str).unwrap_or("");
                let marker = value
                    .get("supersedes")
                    .and_then(Value::as_str)
                    .map(|supersedes| {
                        let reason = value
                            .get("supersedes_reason")
                            .and_then(Value::as_str)
                            .filter(|reason| !reason.is_empty())
                            .map(|reason| format!(" — {reason}"))
                            .unwrap_or_default();
                        format!(" (superseded: {supersedes}{reason})")
                    })
                    .unwrap_or_default();
                format!("{session}{timestamp} (observation_id: {id}){marker}: {content}")
            })
            .collect::<Vec<_>>()
            .join("\n\n");
    }
    serde_json::to_string_pretty(&values)
        .unwrap_or_else(|_| "No matching observations found.".to_owned())
}

fn score_preview(scores: &[f32], units: &[TraceUnit]) -> Vec<Value> {
    let mut ranked: Vec<usize> = scores
        .iter()
        .enumerate()
        .filter_map(|(position, score)| (*score > 0.0).then_some(position))
        .collect();
    ranked.sort_by(|left, right| {
        scores[*right]
            .total_cmp(&scores[*left])
            .then_with(|| units[*left].id.cmp(&units[*right].id))
    });
    ranked
        .into_iter()
        .take(5)
        .map(|position| {
            json!({
                "unit_id": units[position].id,
                "score": (scores[position] as f64 * 10000.0).round() / 10000.0,
                "preview": units[position].content.replace('\n', " ").chars().take(120).collect::<String>(),
            })
        })
        .collect()
}

fn status_summary(units: &[TraceUnit]) -> Value {
    let mut active = 0;
    let mut superseded = 0;
    let mut invalid = 0;
    for unit in units {
        match unit.status.as_str() {
            "superseded" => superseded += 1,
            "invalid" => invalid += 1,
            _ => active += 1,
        }
    }
    json!({"active": active, "superseded": superseded, "invalid": invalid})
}

pub fn trim_token_budget(text: String, token_budget: i64) -> String {
    if token_budget <= 0 {
        return text;
    }
    let max_chars = (token_budget as usize).saturating_mul(4);
    if text.chars().count() <= max_chars {
        return text;
    }
    let shortened: String = text.chars().take(max_chars.saturating_sub(3)).collect();
    format!("{}...", shortened.trim_end())
}

#[cfg(test)]
mod tests {
    use super::{
        format_values, incremental_hierarchy, lexical_scores_with_index, DenseIndex,
        DenseWriterGuard, GenerationSnapshot, HierarchyArtifact, LexicalIndex, LoadedProject,
        NativeStore, StoreSignature, TraceUnit,
    };
    use crate::retrieval;
    use fs4::fs_std::FileExt;
    use serde_json::{json, Value};
    use std::collections::HashMap;
    use std::fs;
    use std::io::Write;
    use std::sync::Arc;
    use tempfile::tempdir;

    #[test]
    fn native_store_round_trips_jsonl_sqlite_and_status() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        let first = store
            .observe(
                "Rust host owns the trace store".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "post_tool_use".to_owned(),
                "observation".to_owned(),
                serde_json::json!({"source":"test"}),
            )
            .expect("observe");
        let second = store
            .save(
                "ZeroMQ connects Rust and the OpenVINO worker".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "decision".to_owned(),
                "rust,zeromq".to_owned(),
                "native".to_owned(),
                String::new(),
                String::new(),
            )
            .expect("save");
        let recalled = store
            .recall("OpenVINO worker", "mmem", 10, "full", false, false, None)
            .expect("recall");
        let hits: Vec<Value> = serde_json::from_str(&recalled).expect("JSON recall");
        assert_eq!(hits[0]["observation_id"], second);
        assert_eq!(hits[0]["source_type"], "curated");
        store
            .invalidate(&first, "test invalidation", "", "tester")
            .expect("invalidate");
        let hidden = store
            .recall("trace store", "mmem", 10, "full", false, false, None)
            .expect("hidden recall");
        assert!(!hidden.contains(&first));
        store
            .reactivate(&first, "tester", "undo test")
            .expect("reactivate");
        let sessions = store.sessions("mmem").expect("sessions");
        assert!(sessions.contains("session-1"));
    }

    #[test]
    fn persisted_projection_reopens_without_trace_replay() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        let id = store
            .observe(
                "projection survives a trace file removal".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "observation".to_owned(),
                "observation".to_owned(),
                json!({"test": true}),
            )
            .expect("observe");
        let trace = root
            .path()
            .join("projects")
            .join("mmem")
            .join("traces")
            .join("session-1.jsonl");
        let _ = store
            .recall(
                "projection survives",
                "mmem",
                10,
                "full",
                false,
                false,
                None,
            )
            .expect("initial recall");
        fs::remove_file(trace).expect("remove source trace after projection commit");
        let reopened = NativeStore::new(root.path().to_path_buf()).expect("reopen store");
        let recalled = reopened
            .recall(
                "projection survives",
                "mmem",
                10,
                "full",
                false,
                false,
                None,
            )
            .expect("projection recall");
        assert!(recalled.contains(&id));
    }

    #[test]
    fn projection_ingests_python_style_jsonl_tail_after_initial_sync() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        store
            .observe(
                "initial projection row".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "observation".to_owned(),
                "observation".to_owned(),
                json!({}),
            )
            .expect("initial observe");
        store
            .recall("initial projection", "mmem", 10, "full", false, false, None)
            .expect("initial projection sync");

        let trace = root
            .path()
            .join("projects")
            .join("mmem")
            .join("traces")
            .join("session-1.jsonl");
        let mut file = fs::OpenOptions::new()
            .append(true)
            .open(trace)
            .expect("open trace tail");
        writeln!(
            file,
            "{}",
            serde_json::to_string(&json!({
                "id": "python-tail-id",
                "session_id": "session-1",
                "project": "mmem",
                "timestamp": "2026-08-19T10:00:00Z",
                "content": "python appended tail is visible",
                "hook_type": "post_tool_use",
                "source_type": "observation",
                "metadata": {},
                "seq": 1
            }))
            .expect("encode Python trace row")
        )
        .expect("append Python trace row");

        let recalled = store
            .recall(
                "python appended tail",
                "mmem",
                10,
                "full",
                false,
                false,
                None,
            )
            .expect("recall Python tail");
        assert!(recalled.contains("python-tail-id"));
    }

    #[test]
    fn candidate_path_initializes_and_refreshes_lexical_and_hierarchy_indexes() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        store
            .observe(
                "candidate initial fact".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "user_prompt".to_owned(),
                "observation".to_owned(),
                json!({}),
            )
            .expect("initial candidate fact");
        let initial = store
            .recall_candidate("initial fact", "mmem", 10, "full", false, false, None)
            .expect("initial candidate recall");
        assert!(initial.contains("candidate initial fact"));
        let appended = store
            .observe(
                "candidate appended fact".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "assistant_message".to_owned(),
                "observation".to_owned(),
                json!({}),
            )
            .expect("appended candidate fact");
        let refreshed = store
            .recall_candidate("appended fact", "mmem", 10, "full", false, false, None)
            .expect("refreshed candidate recall");
        assert!(refreshed.contains(&appended));
    }

    #[test]
    fn incremental_hierarchy_matches_clean_rebuild_after_session_tail_append() {
        let first = TraceUnit {
            id: "turn-1".to_owned(),
            session_id: "session-1".to_owned(),
            project: "mmem".to_owned(),
            timestamp: "2026-08-19T10:00:00Z".to_owned(),
            content: "first turn".to_owned(),
            hook_type: "user_prompt".to_owned(),
            source_type: "observation".to_owned(),
            metadata: json!({}),
            seq: Some(0),
            status: "active".to_owned(),
            superseded_by: None,
            invalidated_reason: None,
        };
        let second = TraceUnit {
            id: "turn-2".to_owned(),
            session_id: "session-1".to_owned(),
            project: "mmem".to_owned(),
            timestamp: "2026-08-19T10:01:00Z".to_owned(),
            content: "assistant answer".to_owned(),
            hook_type: "assistant_message".to_owned(),
            source_type: "observation".to_owned(),
            metadata: json!({}),
            seq: Some(1),
            status: "active".to_owned(),
            superseded_by: None,
            invalidated_reason: None,
        };
        let initial_units = vec![first.clone()];
        let initial = retrieval::build_hierarchy(&initial_units);
        let artifact = HierarchyArtifact {
            content_generation: GenerationSnapshot(vec![("mmem".to_owned(), 1)]),
            unit_ids: vec![first.id.clone()],
            hierarchy: initial,
        };
        let appended_units = vec![first, second];
        let incremental = incremental_hierarchy(&artifact, &appended_units);
        let clean = retrieval::build_hierarchy(&appended_units);
        assert_eq!(incremental.turns.len(), clean.turns.len());
        assert_eq!(incremental.windows.len(), clean.windows.len());
        assert_eq!(incremental.episodes.len(), clean.episodes.len());
        assert_eq!(incremental.local_spans, clean.local_spans);
        assert_eq!(incremental.turn_by_position, clean.turn_by_position);
    }

    #[test]
    fn resident_snapshot_refreshes_after_append_and_status_change() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        let _first = store
            .observe(
                "alpha resident snapshot".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "observation".to_owned(),
                "observation".to_owned(),
                serde_json::json!({}),
            )
            .expect("first observe");
        assert_eq!(
            store
                .recall("beta", "mmem", 10, "full", false, false, None)
                .expect("initial recall"),
            "No matching observations found."
        );

        let second = store
            .observe(
                "beta appended after snapshot".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "observation".to_owned(),
                "observation".to_owned(),
                serde_json::json!({}),
            )
            .expect("second observe");
        let refreshed = store
            .recall("beta", "mmem", 10, "full", false, false, None)
            .expect("refreshed recall");
        assert!(refreshed.contains(&second));

        store
            .invalidate(&second, "test status refresh", "", "tester")
            .expect("invalidate appended unit");
        let hidden = store
            .recall("beta", "mmem", 10, "full", false, false, None)
            .expect("status-refreshed recall");
        assert!(!hidden.contains(&second));
    }

    #[test]
    fn no_match_does_not_resolve_a_zero_score_superseded_chain() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        let old = store
            .observe(
                "old superseded fact".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "observation".to_owned(),
                "observation".to_owned(),
                serde_json::json!({}),
            )
            .expect("old fact");
        store
            .save(
                "replacement fact".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "decision".to_owned(),
                String::new(),
                String::new(),
                old,
                "newer fact".to_owned(),
            )
            .expect("replacement fact");
        assert_eq!(
            store
                .recall(
                    "query with no matching terms",
                    "mmem",
                    10,
                    "full",
                    false,
                    false,
                    None
                )
                .expect("no-match recall"),
            "No matching observations found."
        );
    }

    #[test]
    fn smart_search_expands_live_replacements_and_hides_tool_envelopes() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        let old = store
            .observe(
                "old superseded fact".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "observation".to_owned(),
                "observation".to_owned(),
                serde_json::json!({}),
            )
            .expect("old fact");
        let replacement = store
            .save(
                "replacement fact".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "decision".to_owned(),
                String::new(),
                String::new(),
                old.clone(),
                "newer fact".to_owned(),
            )
            .expect("replacement fact");
        let expanded = store
            .smart_search(
                "no matching terms",
                "mmem",
                10,
                &old,
                "full",
                false,
                false,
                None,
            )
            .expect("expanded replacement");
        assert!(expanded.contains(&replacement));
        let expanded_hits: Vec<Value> = serde_json::from_str(&expanded).expect("expanded JSON");
        assert_eq!(expanded_hits[0]["supersedes"], old);

        let tool = store
            .observe(
                "[apply_patch] args={\"patch\":\"noise\"}".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "post_tool_use".to_owned(),
                "observation".to_owned(),
                serde_json::json!({}),
            )
            .expect("tool envelope");
        let hidden = store
            .smart_search(
                "no matching terms",
                "mmem",
                10,
                &tool,
                "full",
                false,
                false,
                None,
            )
            .expect("hidden tool envelope");
        assert!(!hidden.contains(&tool));
        let visible = store
            .smart_search(
                "no matching terms",
                "mmem",
                10,
                &tool,
                "full",
                true,
                true,
                None,
            )
            .expect("visible tool envelope");
        assert!(visible.contains(&tool));
    }

    #[test]
    fn hidden_tool_envelopes_cannot_resolve_superseded_recall() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        let old = store
            .observe(
                "[apply_patch] args={\"query\":\"alpha\"}".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "post_tool_use".to_owned(),
                "observation".to_owned(),
                serde_json::json!({}),
            )
            .expect("tool envelope");
        let replacement = store
            .save(
                "unrelated replacement".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "decision".to_owned(),
                String::new(),
                String::new(),
                old,
                "curated replacement".to_owned(),
            )
            .expect("replacement");
        let recalled = store
            .recall("alpha", "mmem", 10, "full", false, false, None)
            .expect("recall");
        assert_eq!(recalled, "No matching observations found.");
        assert!(!recalled.contains(&replacement));
    }

    #[test]
    fn hidden_tool_replacements_cannot_leak_through_superseded_recall() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        let old = store
            .observe(
                "alpha source fact".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "observation".to_owned(),
                "observation".to_owned(),
                serde_json::json!({}),
            )
            .expect("source fact");
        let replacement = store
            .save(
                "[apply_patch] args={\"query\":\"alpha\"}".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "post_tool_use".to_owned(),
                String::new(),
                String::new(),
                old,
                "tool output is not a curated fact".to_owned(),
            )
            .expect("tool replacement");
        let hidden = store
            .recall("alpha", "mmem", 10, "full", false, false, None)
            .expect("hidden replacement recall");
        assert_eq!(hidden, "No matching observations found.");
        let visible = store
            .recall("alpha", "mmem", 10, "full", false, true, None)
            .expect("visible replacement recall");
        assert!(visible.contains(&replacement));
    }

    #[test]
    fn narrative_and_compact_formats_preserve_supersede_markers() {
        let values = vec![json!({
            "observation_id": "new-id",
            "score": 0.75,
            "session_id": "session-1",
            "timestamp": "2026-01-01T00:00:00Z",
            "content": "replacement fact",
            "supersedes": "old-id",
            "supersedes_reason": "corrected source",
        })];
        let compact = format_values(values.clone(), "compact");
        assert!(compact.contains("superseded: old-id"));
        let narrative = format_values(values, "narrative");
        assert!(narrative.contains("From session session-1 at"));
        assert!(narrative.contains("observation_id: new-id"));
        assert!(narrative.contains("superseded: old-id — corrected source"));
    }

    #[test]
    fn fresh_heap_dense_index_rebuilds_rows_before_scoring() {
        let mut vectors = HashMap::new();
        vectors.insert("doc-b".to_owned(), vec![0.0, 1.0]);
        vectors.insert("doc-a".to_owned(), vec![1.0, 0.0]);
        let mut index = DenseIndex {
            version: super::DENSE_INDEX_VERSION,
            model_identity: "test-model".to_owned(),
            dimension: 2,
            normalization: super::DENSE_NORMALIZATION.to_owned(),
            content_generation: GenerationSnapshot::default(),
            vectors,
            ids: Vec::new(),
            id_to_row: HashMap::new(),
            mapped: None,
            ann: None,
        };
        index.rebuild_row_index();
        assert_eq!(index.ids, vec!["doc-a", "doc-b"]);
        assert_eq!(index.id_to_row["doc-a"], 0);
        assert_eq!(index.id_to_row["doc-b"], 1);
        assert_eq!(
            index.score_all_f32(&[1.0, 0.0], super::DenseKernel::ScalarF32),
            vec![1.0, 0.0]
        );
        assert_eq!(
            index.score_rows_f32(&[0.0, 1.0], &[1, 0], super::DenseKernel::ScalarF32),
            vec![1.0, 0.0]
        );
    }

    #[test]
    fn durable_generation_refreshes_across_store_instances() {
        let root = tempdir().expect("temp store");
        let first_store = NativeStore::new(root.path().to_path_buf()).expect("first store");
        first_store
            .observe(
                "alpha from first host".to_owned(),
                "session-1".to_owned(),
                "mmem".to_owned(),
                "observation".to_owned(),
                "observation".to_owned(),
                serde_json::json!({}),
            )
            .expect("first observe");
        first_store
            .recall("beta", "mmem", 10, "full", false, false, None)
            .expect("prime resident snapshot");

        let second_store = NativeStore::new(root.path().to_path_buf()).expect("second store");
        let second = second_store
            .observe(
                "beta from second host".to_owned(),
                "session-2".to_owned(),
                "mmem".to_owned(),
                "observation".to_owned(),
                "observation".to_owned(),
                serde_json::json!({}),
            )
            .expect("second observe");
        let refreshed = first_store
            .recall("beta", "mmem", 10, "full", false, false, None)
            .expect("cross-host refresh");
        assert!(refreshed.contains(&second));

        second_store
            .invalidate(&second, "cross-host status refresh", "", "tester")
            .expect("cross-host invalidate");
        let hidden = first_store
            .recall("beta", "mmem", 10, "full", false, false, None)
            .expect("cross-host status visibility");
        assert!(!hidden.contains(&second));
    }

    #[test]
    fn indexed_bm25_preserves_duplicate_terms_and_fallback() {
        let units = vec![
            TraceUnit {
                id: "one".to_owned(),
                session_id: "s".to_owned(),
                project: "mmem".to_owned(),
                timestamp: "2026-01-01T00:00:00Z".to_owned(),
                content: "rust cache".to_owned(),
                hook_type: "observation".to_owned(),
                source_type: "observation".to_owned(),
                metadata: serde_json::json!({}),
                seq: Some(0),
                status: "active".to_owned(),
                superseded_by: None,
                invalidated_reason: None,
            },
            TraceUnit {
                id: "two".to_owned(),
                session_id: "s".to_owned(),
                project: "mmem".to_owned(),
                timestamp: "2026-01-01T00:00:01Z".to_owned(),
                content: "rust worker".to_owned(),
                hook_type: "observation".to_owned(),
                source_type: "observation".to_owned(),
                metadata: serde_json::json!({}),
                seq: Some(1),
                status: "active".to_owned(),
                superseded_by: None,
                invalidated_reason: None,
            },
        ];
        let index = LexicalIndex::build(&units);
        let once = lexical_scores_with_index("rust", None, &units, &index).expect("BM25 score");
        let twice =
            lexical_scores_with_index("rust rust", None, &units, &index).expect("BM25 score");
        assert!((twice[0] - 2.0 * once[0]).abs() < 1e-6);
        assert!((twice[1] - 2.0 * once[1]).abs() < 1e-6);

        let common_units = vec![
            TraceUnit {
                id: "a".to_owned(),
                session_id: "s".to_owned(),
                project: "mmem".to_owned(),
                timestamp: "2026-01-01T00:00:00Z".to_owned(),
                content: "common".to_owned(),
                hook_type: "observation".to_owned(),
                source_type: "observation".to_owned(),
                metadata: serde_json::json!({}),
                seq: Some(0),
                status: "active".to_owned(),
                superseded_by: None,
                invalidated_reason: None,
            },
            TraceUnit {
                id: "b".to_owned(),
                session_id: "s".to_owned(),
                project: "mmem".to_owned(),
                timestamp: "2026-01-01T00:00:01Z".to_owned(),
                content: "common".to_owned(),
                hook_type: "observation".to_owned(),
                source_type: "observation".to_owned(),
                metadata: serde_json::json!({}),
                seq: Some(1),
                status: "active".to_owned(),
                superseded_by: None,
                invalidated_reason: None,
            },
        ];
        let common_index = LexicalIndex::build(&common_units);
        let fallback =
            lexical_scores_with_index("common common", None, &common_units, &common_index)
                .expect("BM25 fallback score");
        assert_eq!(fallback[0], 2.0);
        assert_eq!(fallback[1], 2.0);
    }

    #[test]
    fn avx2_f32_dense_kernel_matches_scalar_oracle() {
        let query: Vec<f32> = (0..1031)
            .map(|value| (value as f32 * 0.0017).sin())
            .collect();
        let vector: Vec<f32> = (0..1031)
            .map(|value| (value as f32 * 0.0023).cos())
            .collect();
        let scalar = super::cosine_f32(&query, &vector, super::DenseKernel::ScalarF32);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            let fast = super::cosine_f32(&query, &vector, super::DenseKernel::Avx2);
            assert!((fast - scalar).abs() < 1e-3, "scalar={scalar} fast={fast}");
        }
    }

    #[test]
    fn dense_generation_publication_keeps_older_artifact() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        let make_index = |generation, model_identity: &str, dimension| {
            let mut vectors = HashMap::new();
            let mut first = vec![0.0; dimension];
            if dimension > 0 {
                first[0] = 1.0;
            }
            vectors.insert("doc-a".to_owned(), first);
            let mut second = vec![0.0; dimension];
            if dimension > 1 {
                second[1] = 1.0;
            }
            vectors.insert("doc-b".to_owned(), second);
            DenseIndex {
                version: super::DENSE_INDEX_VERSION,
                model_identity: model_identity.to_owned(),
                dimension,
                normalization: super::DENSE_NORMALIZATION.to_owned(),
                content_generation: GenerationSnapshot(vec![("mmem".to_owned(), generation)]),
                vectors,
                ids: Vec::new(),
                id_to_row: HashMap::new(),
                mapped: None,
                ann: None,
            }
        };
        store
            .write_dense_index("mmem", &make_index(1, "test-model-a", 2))
            .expect("publish generation one");
        store
            .write_dense_index("mmem", &make_index(2, "test-model-a", 2))
            .expect("publish generation two");
        store
            .write_dense_index("mmem", &make_index(2, "test-model-b", 2))
            .expect("publish second model contract");
        store
            .write_dense_index("mmem", &make_index(2, "test-model-a", 3))
            .expect("publish second dimension contract");
        for generation in 3..=8 {
            store
                .write_dense_index("mmem", &make_index(generation, "test-model-a", 2))
                .expect("publish repeated generation");
        }
        let dense_dir = root.path().join("projects").join("mmem");
        let generations = std::fs::read_dir(&dense_dir)
            .expect("read dense directory")
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("rust_dense_index.g"))
            })
            .count();
        assert_eq!(generations, 4);
        let contract = super::dense_contract_key("test-model-a", "l2", 2);
        let retained_for_contract = std::fs::read_dir(&dense_dir)
            .expect("read retained dense artifacts")
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| {
                path.extension().and_then(|value| value.to_str()) == Some("json")
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.contains(&format!(".m{contract}.a")))
            })
            .count();
        assert_eq!(retained_for_contract, 2);
        assert!(!std::fs::read_dir(&dense_dir)
            .expect("read temp artifacts")
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .any(|path| path.extension().and_then(|value| value.to_str()) == Some("part")));
        let loaded = LoadedProject {
            signature: StoreSignature {
                database: None,
                traces: Vec::new(),
            },
            generation: GenerationSnapshot(vec![("mmem".to_owned(), 1)]),
            content_generation: GenerationSnapshot(vec![("mmem".to_owned(), 2)]),
            units: Vec::new(),
            unit_positions: HashMap::new(),
            lexical: LexicalIndex::build(&[]),
            hierarchy: Arc::new(crate::retrieval::Hierarchy::default()),
            hierarchy_search: None,
        };
        let selected = store
            .read_compatible_dense_index("mmem", &loaded, "test-model-a", Some(3))
            .expect("select dimension contract")
            .expect("dimension artifact");
        assert_eq!(selected.dimension, 3);
        assert_eq!(selected.vector_count(), 2);
        assert!(
            selected.mapped.is_some(),
            "persisted vectors must be memory-mapped"
        );
        assert!(
            selected.vectors.is_empty(),
            "mapped index must not materialize vectors"
        );
        assert_eq!(selected.score("doc-a", &[1.0, 0.0, 0.0]), Some(1.0));
        assert_eq!(selected.score("doc-b", &[0.0, 1.0, 0.0]), Some(1.0));
        assert_eq!(
            super::generation_number(
                &store
                    .read_latest_dense_index("mmem")
                    .expect("read latest dense index")
                    .content_generation
            ),
            8
        );
    }

    #[test]
    fn dense_mmap_rejects_truncated_vector_file() {
        let root = tempdir().expect("temp store");
        let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        let mut vectors = HashMap::new();
        vectors.insert("doc-a".to_owned(), vec![1.0, 0.0]);
        store
            .write_dense_index(
                "mmem",
                &DenseIndex {
                    version: super::DENSE_INDEX_VERSION,
                    model_identity: "test-model".to_owned(),
                    dimension: 2,
                    normalization: super::DENSE_NORMALIZATION.to_owned(),
                    content_generation: GenerationSnapshot(vec![("mmem".to_owned(), 1)]),
                    vectors,
                    ids: Vec::new(),
                    id_to_row: HashMap::new(),
                    mapped: None,
                    ann: None,
                },
            )
            .expect("publish dense artifact");
        let dir = root.path().join("projects").join("mmem");
        let manifest_path = std::fs::read_dir(&dir)
            .expect("read dense directory")
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .find(|path| super::is_dense_manifest(path))
            .expect("manifest");
        let manifest: super::DenseManifest =
            serde_json::from_slice(&std::fs::read(&manifest_path).expect("read manifest"))
                .expect("decode manifest");
        let vectors_path = dir.join(manifest.vectors_file);
        let length = std::fs::metadata(&vectors_path)
            .expect("vector metadata")
            .len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&vectors_path)
            .expect("open vector artifact")
            .set_len(length - 1)
            .expect("truncate vector artifact");
        assert!(store.read_latest_dense_index("mmem").is_err());
    }

    #[test]
    fn dense_writer_guard_releases_only_its_owned_lock() {
        let root = tempdir().expect("temp store");
        let lock = root.path().join("dense.lock");
        let contender = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&lock)
            .expect("open contender");
        let guard = DenseWriterGuard::acquire(lock.clone()).expect("acquire dense lock");
        assert!(lock.exists());
        assert!(!matches!(contender.try_lock_exclusive(), Ok(true)));
        drop(guard);
        assert!(matches!(contender.try_lock_exclusive(), Ok(true)));
        contender.unlock().expect("unlock contender");
        assert!(lock.exists(), "kernel lock file is retained for safe reuse");
    }

    #[test]
    fn resident_cache_eviction_is_bounded() {
        let root = tempdir().expect("temp store");
        let mut store = NativeStore::new(root.path().to_path_buf()).expect("store init");
        store.cache_limit = 1;
        for (project, content) in [("one", "one alpha"), ("two", "two beta")] {
            store
                .observe(
                    content.to_owned(),
                    "session".to_owned(),
                    project.to_owned(),
                    "observation".to_owned(),
                    "observation".to_owned(),
                    serde_json::json!({}),
                )
                .expect("observe project");
            store
                .recall(content, project, 10, "full", false, false, None)
                .expect("recall project");
        }
        assert!(store.units_cache.lock().expect("units cache").len() <= 1);
        let dense = |model: &str| {
            Arc::new(DenseIndex {
                version: super::DENSE_INDEX_VERSION,
                model_identity: model.to_owned(),
                dimension: 0,
                normalization: super::DENSE_NORMALIZATION.to_owned(),
                content_generation: GenerationSnapshot::default(),
                vectors: HashMap::new(),
                ids: Vec::new(),
                id_to_row: HashMap::new(),
                mapped: None,
                ann: None,
            })
        };
        store
            .dense_cache
            .lock()
            .expect("dense cache")
            .insert("one".to_owned(), dense("one"));
        store.touch_dense_cache("one");
        store
            .dense_cache
            .lock()
            .expect("dense cache")
            .insert("two".to_owned(), dense("two"));
        store.touch_dense_cache("two");
        assert!(store.dense_cache.lock().expect("dense cache").len() <= 1);
    }

    #[test]
    fn concurrent_appends_have_unique_monotonic_sequences() {
        let root = Arc::new(tempdir().expect("temp store"));
        let mut handles = Vec::new();
        for index in 0..8 {
            let root = Arc::clone(&root);
            handles.push(std::thread::spawn(move || {
                let store = NativeStore::new(root.path().to_path_buf()).expect("store init");
                store
                    .observe(
                        format!("concurrent trace {index}"),
                        "shared-session".to_owned(),
                        "mmem".to_owned(),
                        "observation".to_owned(),
                        "observation".to_owned(),
                        serde_json::json!({}),
                    )
                    .expect("observe");
            }));
        }
        for handle in handles {
            handle.join().expect("append thread");
        }

        let trace_path = root
            .path()
            .join("projects")
            .join("mmem")
            .join("traces")
            .join("shared-session.jsonl");
        let mut sequences: Vec<i64> = std::fs::read_to_string(trace_path)
            .expect("trace file")
            .lines()
            .map(|line| {
                serde_json::from_str::<Value>(line)
                    .expect("trace json")
                    .get("seq")
                    .and_then(Value::as_i64)
                    .expect("trace sequence")
            })
            .collect();
        sequences.sort_unstable();
        assert_eq!(sequences, (0..8).collect::<Vec<_>>());
    }
}
