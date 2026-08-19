//! Tantivy-backed hierarchy-node retrieval.
//!
//! Node membership and stable IDs are maintained by the store. Tantivy owns
//! the searchable text segments and commit lifecycle; curation/status remains
//! a query-time overlay in the store.

use std::fmt;
use std::path::Path;

use tantivy::collector::TopDocs;
use tantivy::directory::MmapDirectory;
use tantivy::query::QueryParser;
use tantivy::schema::{Schema, Value, STORED, STRING, TEXT};
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

const WRITER_MEMORY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug)]
pub(crate) struct HierarchyNodeRecord {
    pub(crate) id: String,
    pub(crate) content: String,
    pub(crate) members: Vec<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct HierarchyNodeHit {
    pub(crate) id: String,
    pub(crate) score: f32,
    pub(crate) members: Vec<String>,
}

pub(crate) struct TantivyHierarchyIndex {
    index: Index,
    reader: IndexReader,
    node_id: tantivy::schema::Field,
    content: tantivy::schema::Field,
    members: tantivy::schema::Field,
}

impl fmt::Debug for TantivyHierarchyIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TantivyHierarchyIndex")
            .field("num_docs", &self.reader.searcher().num_docs())
            .finish()
    }
}

impl TantivyHierarchyIndex {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(path)
            .map_err(|err| format!("create hierarchy Tantivy directory: {err}"))?;
        let directory = MmapDirectory::open(path)
            .map_err(|err| format!("open hierarchy Tantivy directory: {err}"))?;
        let index = Index::open_or_create(directory, hierarchy_schema())
            .map_err(|err| format!("open hierarchy Tantivy index: {err}"))?;
        let schema = index.schema();
        let node_id = schema
            .get_field("node_id")
            .map_err(|err| format!("read hierarchy node_id field: {err}"))?;
        let content = schema
            .get_field("content")
            .map_err(|err| format!("read hierarchy content field: {err}"))?;
        let members = schema
            .get_field("members")
            .map_err(|err| format!("read hierarchy members field: {err}"))?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(|err| format!("open hierarchy Tantivy reader: {err}"))?;
        Ok(Self {
            index,
            reader,
            node_id,
            content,
            members,
        })
    }

    pub(crate) fn sync(
        &self,
        rows: &[HierarchyNodeRecord],
        removed_ids: &[String],
    ) -> Result<(), String> {
        if rows.is_empty() && removed_ids.is_empty() {
            return Ok(());
        }
        let mut writer: IndexWriter = self
            .index
            .writer(WRITER_MEMORY_BYTES)
            .map_err(|err| format!("open hierarchy Tantivy writer: {err}"))?;
        for id in removed_ids {
            writer.delete_term(Term::from_field_text(self.node_id, id));
        }
        for row in rows {
            writer.delete_term(Term::from_field_text(self.node_id, &row.id));
            writer
                .add_document(doc!(
                    self.node_id => row.id.clone(),
                    self.content => row.content.clone(),
                    self.members => serde_json::to_string(&row.members)
                        .map_err(|err| format!("encode hierarchy members: {err}"))?,
                ))
                .map_err(|err| format!("add hierarchy Tantivy node: {err}"))?;
        }
        writer
            .commit()
            .map_err(|err| format!("commit hierarchy Tantivy nodes: {err}"))?;
        self.reader
            .reload()
            .map_err(|err| format!("reload hierarchy Tantivy reader: {err}"))?;
        Ok(())
    }

    pub(crate) fn search(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<HierarchyNodeHit>, String> {
        if query.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let parser = QueryParser::for_index(&self.index, vec![self.content]);
        let query = parser
            .parse_query(query)
            .or_else(|_| parser.parse_query(&query.replace(['"', ':'], " ")))
            .map_err(|err| format!("parse hierarchy Tantivy query: {err}"))?;
        let searcher = self.reader.searcher();
        let hits = searcher
            .search(&query, &TopDocs::with_limit(limit).order_by_score())
            .map_err(|err| format!("search hierarchy Tantivy index: {err}"))?;
        hits.into_iter()
            .map(|(score, address)| {
                let document: TantivyDocument = searcher
                    .doc(address)
                    .map_err(|err| format!("read hierarchy Tantivy node: {err}"))?;
                let id = document
                    .get_first(self.node_id)
                    .and_then(|value| value.as_str())
                    .ok_or_else(|| "hierarchy Tantivy node has no node_id".to_owned())?;
                let members = document
                    .get_first(self.members)
                    .and_then(|value| value.as_str())
                    .map(|value| serde_json::from_str(value).unwrap_or_default())
                    .unwrap_or_default();
                Ok(HierarchyNodeHit {
                    id: id.to_owned(),
                    score,
                    members,
                })
            })
            .collect()
    }
}

fn hierarchy_schema() -> Schema {
    let mut builder = Schema::builder();
    builder.add_text_field("content", TEXT);
    builder.add_text_field("node_id", STRING | STORED);
    builder.add_text_field("members", STRING | STORED);
    builder.build()
}

#[cfg(test)]
mod tests {
    use super::{HierarchyNodeRecord, TantivyHierarchyIndex};
    use tempfile::tempdir;

    #[test]
    fn hierarchy_index_persists_sync_search_and_removal() {
        let root = tempdir().expect("hierarchy tempdir");
        let index = TantivyHierarchyIndex::open(root.path()).expect("open hierarchy index");
        index
            .sync(
                &[
                    HierarchyNodeRecord {
                        id: "turn:alpha".to_owned(),
                        content: "rust indexing architecture".to_owned(),
                        members: vec!["doc-a".to_owned()],
                    },
                    HierarchyNodeRecord {
                        id: "turn:beta".to_owned(),
                        content: "unrelated note".to_owned(),
                        members: vec!["doc-b".to_owned()],
                    },
                ],
                &[],
            )
            .expect("sync hierarchy nodes");
        assert_eq!(
            index
                .search("indexing", 4)
                .expect("search hierarchy nodes")
                .first()
                .map(|hit| hit.id.as_str()),
            Some("turn:alpha")
        );
        drop(index);

        let reopened = TantivyHierarchyIndex::open(root.path()).expect("reopen hierarchy index");
        reopened
            .sync(&[], &["turn:alpha".to_owned()])
            .expect("remove hierarchy node");
        assert!(reopened
            .search("indexing", 4)
            .expect("search after hierarchy removal")
            .is_empty());
    }
}
