//! Tantivy-backed lexical retrieval.
//!
//! The store owns source/projection freshness and calls this module with only
//! the rows that have not been indexed yet. Tantivy owns the inverted index,
//! segment commits, and merge lifecycle.

use std::fmt;
use std::path::Path;

use tantivy::collector::TopDocs;
use tantivy::directory::MmapDirectory;
use tantivy::query::{BooleanQuery, Occur, QueryParser, TermQuery};
use tantivy::schema::{IndexRecordOption, Schema, Value, STORED, STRING, TEXT};
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

const WRITER_MEMORY_BYTES: usize = 32 * 1024 * 1024;

pub(crate) struct TantivyLexicalIndex {
    index: Index,
    reader: IndexReader,
    content: tantivy::schema::Field,
    observation_id: tantivy::schema::Field,
    project: tantivy::schema::Field,
}

impl fmt::Debug for TantivyLexicalIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TantivyLexicalIndex")
            .field("num_docs", &self.reader.searcher().num_docs())
            .finish()
    }
}

impl TantivyLexicalIndex {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        std::fs::create_dir_all(path).map_err(|err| format!("create Tantivy directory: {err}"))?;
        let directory =
            MmapDirectory::open(path).map_err(|err| format!("open Tantivy directory: {err}"))?;
        let schema = lexical_schema();
        let index = Index::open_or_create(directory, schema)
            .map_err(|err| format!("open Tantivy index: {err}"))?;
        let schema = index.schema();
        let content = schema
            .get_field("content")
            .map_err(|err| format!("read Tantivy content field: {err}"))?;
        let observation_id = schema
            .get_field("observation_id")
            .map_err(|err| format!("read Tantivy observation_id field: {err}"))?;
        let project = schema
            .get_field("project")
            .map_err(|err| format!("read Tantivy project field: {err}"))?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(|err| format!("open Tantivy reader: {err}"))?;
        Ok(Self {
            index,
            reader,
            content,
            observation_id,
            project,
        })
    }

    pub(crate) fn add_rows<I>(&self, rows: I) -> Result<bool, String>
    where
        I: IntoIterator<Item = (String, String, String)>,
    {
        let mut writer: IndexWriter = self
            .index
            .writer(WRITER_MEMORY_BYTES)
            .map_err(|err| format!("open Tantivy writer: {err}"))?;
        let mut added = false;
        for (observation_id, project, content) in rows {
            writer
                .add_document(doc!(
                    self.observation_id => observation_id,
                    self.project => project,
                    self.content => content,
                ))
                .map_err(|err| format!("add Tantivy document: {err}"))?;
            added = true;
        }
        if added {
            writer
                .commit()
                .map_err(|err| format!("commit Tantivy documents: {err}"))?;
            self.reader
                .reload()
                .map_err(|err| format!("reload Tantivy reader: {err}"))?;
        }
        Ok(added)
    }

    pub(crate) fn search_scores(
        &self,
        query: &str,
        limit: usize,
        project: Option<&str>,
    ) -> Result<Vec<(String, f32)>, String> {
        if query.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let parser = QueryParser::for_index(&self.index, vec![self.content]);
        let content_query = parser
            .parse_query(query)
            .or_else(|_| parser.parse_query(&query.replace(['"', ':'], " ")))
            .map_err(|err| format!("parse Tantivy query: {err}"))?;
        let query: Box<dyn tantivy::query::Query> = if let Some(project) = project {
            Box::new(BooleanQuery::new(vec![
                (Occur::Must, content_query),
                (
                    Occur::Must,
                    Box::new(TermQuery::new(
                        Term::from_field_text(self.project, project),
                        IndexRecordOption::Basic,
                    )),
                ),
            ]))
        } else {
            content_query
        };
        let searcher = self.reader.searcher();
        let top_docs = searcher
            .search(query.as_ref(), &TopDocs::with_limit(limit).order_by_score())
            .map_err(|err| format!("search Tantivy index: {err}"))?;
        top_docs
            .into_iter()
            .map(|(score, address)| {
                let document: TantivyDocument = searcher
                    .doc(address)
                    .map_err(|err| format!("read Tantivy document: {err}"))?;
                let id = document
                    .get_first(self.observation_id)
                    .and_then(|value| value.as_str())
                    .ok_or_else(|| "Tantivy document has no observation_id".to_owned())?;
                Ok((id.to_owned(), score))
            })
            .collect()
    }
}

fn lexical_schema() -> Schema {
    let mut builder = Schema::builder();
    builder.add_text_field("content", TEXT);
    builder.add_text_field("observation_id", STRING | STORED);
    builder.add_text_field("project", STRING | STORED);
    builder.build()
}

#[cfg(test)]
mod tests {
    use super::TantivyLexicalIndex;
    use tempfile::tempdir;

    #[test]
    fn lexical_search_filters_project_before_top_k() {
        let root = tempdir().expect("lexical tempdir");
        let index = TantivyLexicalIndex::open(root.path()).expect("open lexical index");
        index
            .add_rows([
                (
                    "project-a-hit".to_owned(),
                    "project-a".to_owned(),
                    "shared query term".to_owned(),
                ),
                (
                    "project-b-hit-1".to_owned(),
                    "project-b".to_owned(),
                    "shared query term".to_owned(),
                ),
                (
                    "project-b-hit-2".to_owned(),
                    "project-b".to_owned(),
                    "shared query term".to_owned(),
                ),
            ])
            .expect("add lexical rows");
        let hits = index
            .search_scores("shared", 1, Some("project-a"))
            .expect("search project lexical rows");
        assert_eq!(
            hits.first().map(|hit| hit.0.as_str()),
            Some("project-a-hit")
        );
    }
}
