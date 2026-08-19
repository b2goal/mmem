//! Qdrant Edge-backed dense retrieval.
//!
//! This is intentionally an opt-in backend. The existing mmap scorer remains
//! the exact oracle until ANN recall and latency gates pass. Qdrant Edge owns
//! point segments, WAL, deletes, and optimization for this artifact.

use std::fmt;
use std::path::Path;

use qdrant_edge::external::serde_json::{json, Map, Value};
use qdrant_edge::{
    Distance, EdgeConfig, EdgeShard, EdgeVectorParams, NamedQuery, PointId, PointInsertOperations,
    PointOperations, PointStructPersisted, QueryEnum, QueryRequestBuilder, ScoringQuery,
    UpdateOperation, VectorInternal, VectorStructPersisted, DEFAULT_VECTOR_NAME,
};
use sha2::{Digest, Sha256};

const VECTOR_NAME: &str = DEFAULT_VECTOR_NAME;
const OBSERVATION_ID_PAYLOAD: &str = "observation_id";

pub(crate) struct QdrantDenseIndex {
    shard: EdgeShard,
    dimension: usize,
}

impl fmt::Debug for QdrantDenseIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("QdrantDenseIndex")
            .field("dimension", &self.dimension)
            .finish()
    }
}

impl QdrantDenseIndex {
    pub(crate) fn open_existing(path: &Path) -> Result<Self, String> {
        let shard = EdgeShard::load(path, None)
            .map_err(|err| format!("load existing Qdrant shard: {err}"))?;
        let dimension = shard
            .config()
            .vectors
            .get(VECTOR_NAME)
            .map(|params| params.size)
            .ok_or_else(|| "existing Qdrant shard has no default vector".to_owned())?;
        Ok(Self { shard, dimension })
    }

    pub(crate) fn open(path: &Path, dimension: usize) -> Result<Self, String> {
        if dimension == 0 {
            return Err("Qdrant dense dimension must be non-zero".to_owned());
        }
        std::fs::create_dir_all(path).map_err(|err| format!("create Qdrant directory: {err}"))?;
        let config = EdgeConfig::builder()
            .vector(
                VECTOR_NAME,
                EdgeVectorParams::builder(dimension, Distance::Dot).build(),
            )
            .on_disk_payload(false)
            .build();
        let shard = if path.join("edge_config.json").exists() {
            EdgeShard::load(path, Some(config.clone()))
                .map_err(|err| format!("load Qdrant shard: {err}"))?
        } else {
            EdgeShard::new(path, config).map_err(|err| format!("create Qdrant shard: {err}"))?
        };
        let stored_dimension = shard
            .config()
            .vectors
            .get(VECTOR_NAME)
            .map(|params| params.size)
            .unwrap_or(dimension);
        if stored_dimension != dimension {
            return Err(format!(
                "Qdrant dimension mismatch: stored {stored_dimension}, expected {dimension}"
            ));
        }
        Ok(Self { shard, dimension })
    }

    pub(crate) fn upsert<I>(&self, rows: I) -> Result<usize, String>
    where
        I: IntoIterator<Item = (String, Vec<f32>)>,
    {
        let mut points = Vec::new();
        for (observation_id, vector) in rows {
            if vector.len() != self.dimension {
                return Err(format!(
                    "Qdrant vector dimension mismatch: got {}, expected {}",
                    vector.len(),
                    self.dimension
                ));
            }
            let mut payload = Map::new();
            payload.insert(OBSERVATION_ID_PAYLOAD.to_owned(), json!(observation_id));
            points.push(PointStructPersisted {
                id: point_id(&observation_id),
                vector: VectorStructPersisted::Single(vector),
                payload: Some(payload.into()),
            });
        }
        if points.is_empty() {
            return Ok(0);
        }
        self.shard
            .update(UpdateOperation::PointOperation(
                PointOperations::UpsertPoints(PointInsertOperations::PointsList(points)),
            ))
            .map_err(|err| format!("upsert Qdrant vectors: {err}"))?;
        Ok(1)
    }

    pub(crate) fn delete<I>(&self, ids: I) -> Result<(), String>
    where
        I: IntoIterator<Item = String>,
    {
        let ids = ids.into_iter().map(|id| point_id(&id)).collect::<Vec<_>>();
        if ids.is_empty() {
            return Ok(());
        }
        self.shard
            .update(UpdateOperation::PointOperation(
                PointOperations::DeletePoints { ids },
            ))
            .map_err(|err| format!("delete Qdrant vectors: {err}"))
    }

    pub(crate) fn search(&self, query: &[f32], limit: usize) -> Result<Vec<(String, f32)>, String> {
        if query.len() != self.dimension {
            return Err(format!(
                "Qdrant query dimension mismatch: got {}, expected {}",
                query.len(),
                self.dimension
            ));
        }
        let request = QueryRequestBuilder::new(limit)
            .query(ScoringQuery::Vector(QueryEnum::Nearest(NamedQuery::new(
                VectorInternal::from(query.to_vec()),
                VECTOR_NAME,
            ))))
            .with_payload(true.into())
            .build();
        let points = self
            .shard
            .query(request)
            .map_err(|err| format!("query Qdrant vectors: {err}"))?;
        Ok(points
            .into_iter()
            .filter_map(|point| {
                let id = point
                    .payload
                    .as_ref()
                    .and_then(|payload| payload.0.get(OBSERVATION_ID_PAYLOAD))
                    .and_then(Value::as_str)
                    .map(str::to_owned)?;
                Some((id, point.score))
            })
            .collect())
    }

    pub(crate) fn optimize(&self) -> Result<bool, String> {
        self.shard
            .optimize()
            .map_err(|err| format!("optimize Qdrant shard: {err}"))
    }
}

fn point_id(observation_id: &str) -> PointId {
    let digest = Sha256::digest(observation_id.as_bytes());
    let mut bytes = [0_u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    PointId::Uuid(qdrant_edge::external::uuid::Uuid::from_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::QdrantDenseIndex;
    use tempfile::tempdir;

    #[test]
    fn qdrant_edge_persists_upserts_search_and_deletes() {
        let root = tempdir().expect("qdrant tempdir");
        let index = QdrantDenseIndex::open(root.path(), 2).expect("open qdrant index");
        index
            .upsert([
                ("doc-a".to_owned(), vec![1.0, 0.0]),
                ("doc-b".to_owned(), vec![0.0, 1.0]),
            ])
            .expect("upsert vectors");
        let hits = index.search(&[1.0, 0.0], 2).expect("search vectors");
        assert_eq!(hits.first().map(|hit| hit.0.as_str()), Some("doc-a"));
        drop(index);

        let reopened = QdrantDenseIndex::open(root.path(), 2).expect("reopen qdrant index");
        reopened
            .delete(["doc-a".to_owned()])
            .expect("delete vector");
        let hits = reopened
            .search(&[1.0, 0.0], 2)
            .expect("search after delete");
        assert!(hits.iter().all(|hit| hit.0 != "doc-a"));
    }
}
