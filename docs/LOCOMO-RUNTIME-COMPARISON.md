# LoCoMo runtime comparison: Python path vs Rust native dense

Benchmark date: 2026-08-18

This document records the end-to-end LoCoMo comparison used to decide whether
the Rust native runtime is ready to replace the Python retrieval path. The
dataset was loaded through [MTEB](https://github.com/embeddings-benchmark/mteb)
2.19.5 from the LoCoMo test split. The underlying LoCoMo reference is the
[Snap Research dataset](https://github.com/snap-research/locomo/tree/main/data).

## Executive summary

- Rust has slightly better top-ranked quality: nDCG@10 is **48.71%** versus
  **47.73%** for Python, and MRR@10 is **46.22%** versus **44.16%**.
- Python has better depth and hit coverage: Recall@10 is **64.72%** versus
  **62.68%**, and Hit@10 is **70.04%** versus **68.27%**.
- Python warm p50 latency is **290.6 ms**; Rust native is **631.8 ms**.
  Rust is therefore about **2.17x slower** on the current warm query path.
- Cold startup is comparable: Python index build plus a new-process first query
  is approximately **42.1 s**; Rust's first recall, including host/worker
  startup and dense index population, is **47.1 s**.
- Recommendation: keep Python as the default/oracle for now. Rust is promising
  as a migration candidate, but needs query-state caching and index-format work
  before default cutover.

## Protocol

| Item | Value |
|---|---|
| Dataset | MTEB LoCoMo, test split |
| MTEB version | 2.19.5 |
| Subsets | single-hop, multi-hop, temporal reasoning, open-domain, adversarial |
| Corpus | 5,882 documents |
| Queries | 1,976 |
| Shared model | `xuanthanh318/bge-m3-int4-asym-g64-openvino` |
| Model revision | `279093c2c54368c7da526d2dd79802141f8b34f6` |
| Backend/device | OpenVINO on GPU |
| Embedding dimension | 1,024 |
| Corpus input | MTEB-standardized `title + text` |
| Relevance data | MTEB `relevant_docs` qrels |
| Ranking cutoff | 10 |

Both runtimes received the same JSONL corpus, document IDs, document text,
queries, and qrels. The Python path used the full `DualViewRetriever`: BM25,
dense seeds, graph view, hierarchy view, evidence closure, and calibration.
The Rust path used the current native implementation: BM25 plus normalized
dense fusion. The Rust path does not yet implement the Python graph/hierarchy
views, so this is a migration-path comparison rather than algorithmic parity.

The aggregate metrics below are query-weighted over all 1,976 queries. Per-subset
metrics are also reported to expose workload differences.

## Aggregate quality and warm latency

| Runtime | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | Hit@10 | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python DualView | 47.73% | 53.68% | **64.72%** | 44.16% | **70.04%** | **290.6 ms** | **353.6 ms** |
| Rust native BM25+dense | **48.71%** | **55.69%** | 62.68% | **46.22%** | 68.27% | 631.8 ms | 686.4 ms |

Rust's higher nDCG/MRR means that it often places a relevant document earlier.
Python's higher Recall@10/Hit@10 means that its broader candidate set finds
relevant evidence more reliably within the top ten.

## Results by subset

| Subset | Python nDCG@10 | Rust nDCG@10 | Python Recall@10 | Rust Recall@10 |
|---|---:|---:|---:|---:|
| Single-hop | **56.45%** | 56.27% | **76.47%** | 72.08% |
| Multi-hop | 23.14% | **25.68%** | 31.39% | **32.79%** |
| Temporal reasoning | 54.43% | **58.72%** | 70.07% | **71.99%** |
| Open-domain | 23.84% | **24.30%** | **35.00%** | 33.28% |
| Adversarial | **46.67%** | 46.58% | **65.58%** | 62.89% |

The largest Rust quality advantage is on temporal reasoning (+4.30 nDCG
points). Python's largest advantage is breadth on single-hop and adversarial
queries.

## Latency and index observations

### Cold path

| Runtime | Measurement | Time |
|---|---|---:|
| Python | Full hierarchy/graph/dense index build | 33.06 s |
| Python | New process, first query against the built index | 9.07 s |
| Python | Approximate fresh-run total | **42.13 s** |
| Rust | First `memory_recall`, including host/worker startup, model load, dense index population, and query | **47.14 s** |

The Rust number is intentionally measured at the actual first MCP recall. Its
index build is lazy, so the current runtime does not expose a separate index
build phase through the native MCP tool surface.

### Warm path: historical full comparison

Warm query latency was measured after one warm-up query and excludes model
startup. Python was measured through the in-process Python retriever; Rust was
measured through the native MCP stdio `memory_recall` path. This is the
pre-resident-snapshot baseline; the phase-3 isolation result below measures
the new resident lexical path separately.

The dense vector storage observed during the run was:

| Index | Size |
|---|---:|
| Python `dense_vectors.npy` | 23.0 MiB |
| Rust `rust_dense_index.json` | 71.8 MiB |

Rust's JSON dense format is approximately 3.1x larger than Python's binary
float32 matrix for the same 5,882 x 1,024 vector set.

### Phase 3 resident lexical isolation

Benchmark date: **2026-08-19**. This run isolates the native resident
snapshot/BM25 path with `dense=false`, so it is not a replacement for the full
quality comparison above. The same 5,882-document corpus and 1,975 queries
(queries whose relevant documents exist in the shared corpus) were sent
through native MCP recall. The corpus was seeded into the isolated SQLite store
before timing; the measured search path remained native MCP.

| Metric | Native resident BM25-only |
|---|---:|
| First recall after load | 349.4 ms |
| Warm p50 | **72.0 ms** |
| Warm p95 | **81.3 ms** |
| Warm mean | 72.0 ms |

| Subset | nDCG@10 | Recall@10 | MRR@10 | Hit@10 |
|---|---:|---:|---:|---:|
| Single-hop (840) | 47.31% | 60.26% | 43.73% | 61.55% |
| Multi-hop (280) | 15.46% | 19.05% | 20.69% | 36.79% |
| Temporal reasoning (320) | 47.94% | 61.07% | 45.45% | 64.38% |
| Open-domain (89) | 18.17% | 24.94% | 19.53% | 34.83% |
| Adversarial (446) | 40.36% | 54.04% | 36.46% | 54.93% |

This confirms that resident lexical state removes the historical full-corpus
reload cost. Dense contract/index work and graph/hierarchy parity still need a
separate matched run before a cutover decision.

The reproducible harness is
[`tools/benchmarks/locomo_phase3_bm25.py`](../tools/benchmarks/locomo_phase3_bm25.py),
and the committed machine-readable manifest contains the binary/dataset
digests plus raw per-query timings and metrics:
[`locomo-phase3-bm25-result.json`](benchmarks/locomo-phase3-bm25-result.json).
Future runs can pass `--baseline` to enforce the recorded quality and latency
no-regression gate.

### Phase 4 shared mmap dense comparison

Benchmark date: **2026-08-19**. This run uses the shared binary format with
OpenVINO, the same 5,882-document corpus and 1,975 valid queries, and excludes
graph/hierarchy so Python and Rust compare the same BM25+dense fusion contract.
The Python reference uses the same 0.55 lexical / 0.45 dense min-max fusion.

| Runtime | nDCG@10 | Recall@10 | MRR@10 | Hit@10 |
|---|---:|---:|---:|---:|
| Python matched BM25+dense | **48.99%** | **63.11%** | **46.51%** | **68.71%** |
| Rust mmap BM25+dense | 48.73% | 62.72% | 46.24% | 68.30% |

The quality delta is small and within the intended format-only parity gate.
Rust's native warm p50 is **508.9 ms** and p95 **532.5 ms**, versus the
historical pre-mmap Rust p50 **631.8 ms** and p95 **686.4 ms**. The first
recall (model load plus dense build) is 50.89 s; a fresh host process reading
the published mmap artifact takes 10.95 s for its first recall.

The shared artifact is 24.3 MB: 24.09 MB vector payload plus 0.21 MB IDs and
manifest data, versus the historical 71.8 MiB Rust JSON dense artifact. The
process-tree sample reports 1.86 GB peak working set and 2.36 GB private bytes
for the OpenVINO host/worker; mapped vector payload is reported separately.
This memory figure includes the model worker and is not directly comparable to
the vector-file size.

The full raw comparison, including provenance, SHA-256 inputs/binary,
fresh-process boundary, RSS samples and per-query metrics, is in
[`locomo-phase4-dense-result.json`](benchmarks/locomo-phase4-dense-result.json).

## Decision and next steps

Do not make Rust native the default retrieval backend yet. The quality signal
is encouraging, but the current warm latency is too high for the daily memory
workflow and the native path still lacks hierarchy/graph parity.

Recommended sequence:

1. Port or bridge graph, hierarchy, temporal filtering, and evidence closure
   into the native path, then repeat the full LoCoMo benchmark.
2. Add candidate-first retrieval or a vectorized dense kernel only if the
   daily warm-latency target requires it; preserve the matched quality gate.
3. Add append segments/compaction only when growth benchmarks prove that full
   generation rebuilds are the limiting cost.

Suggested cutover gate for the next run: Rust warm p50 at or below the Python
baseline, with Recall@10 and Hit@10 no lower than the Python oracle, while
preserving the current nDCG/MRR advantage.

## Reproducibility notes

The benchmark used isolated roots under `.temp/` and did not modify the active
Codex memory store. The raw comparison artifact was retained at
`.temp/locomo-compare-run/result.json` during the run; generated corpus/index
directories and the scratch harness were removed afterward.

This result is a single full-dataset run. It is suitable for architecture
direction, not for confidence intervals or final production SLO claims.
