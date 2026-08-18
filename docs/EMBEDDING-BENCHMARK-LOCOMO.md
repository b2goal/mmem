# Embedding benchmark on LoCoMo

Benchmark date: 2026-08-18

This document records the local comparison of
[`hotchpotch/bekko-embedding-v1-a25m`](https://huggingface.co/hotchpotch/bekko-embedding-v1-a25m)
and the full-size [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) model. It covers
the original BGE-M3 ONNX artifact and a matrix of OpenVINO INT4 weight-compression
variants. No `small` or `base` BGE model is included.

## Executive summary

- Bekko is the smallest and fastest tested model: 190.3 MiB on disk and 31.499 s
  of MTEB encoding time.
- BGE-M3 INT4 ASYM with group size 32 provides the best compressed-model quality:
  45.994% nDCG@10, 7.510 percentage points above Bekko, while taking 45.486 s to
  encode (44.4% slower than Bekko).
- BGE-M3 INT4 ASYM with group size 64 is the best balance in this matrix: 44.644%
  nDCG@10, 6.160 points above Bekko, with 39.343 s encoding time (24.9% slower).
- The BGE-M3 INT4 artifacts are 406.7--424.7 MiB, around 2.14--2.23 times the
  Bekko artifact size.
- All six data-aware `scale_estimation=true` variants produced 419 NaN similarity
  scores on the Intel Arc 140V GPU. They were excluded from quality ranking.
- LoCoMo in this run is English (`eng-Latn`). BGE-M3 is multilingual, but this
  benchmark does not measure Vietnamese or cross-language retrieval.

## Environment and protocol

| Item | Value |
|---|---|
| Operating system | Windows 11 (`10.0.26200`) |
| CPU | Intel Core Ultra 7 258V |
| GPU | Intel Arc 140V GPU, reported as `GPU.0` |
| Shared GPU memory | 16 GB reported by OpenVINO |
| OpenVINO | 2026.3.0 (`22451-8a17657b995`) |
| NNCF | 3.3 |
| MTEB | 2.19.5 |
| Python | 3.12.13 |
| Dataset | MTEB LoCoMo, test split, revision `02e2c3d...` |
| LoCoMo subsets | single-hop, multi-hop, temporal reasoning, open-domain, adversarial |
| Corpus size | 5,882 documents |
| Total queries | 1,976 across five subsets |
| Batch size | 32 |
| Similarity | Dense embedding, normalized embeddings |
| Sequence limit | 8,192 tokens |

Both models were executed through OpenVINO on `GPU.0`. Bekko used its published
OpenVINO artifact. BGE-M3 FP32 used the published ONNX model directly through
OpenVINO. The compressed BGE-M3 variants were saved as OpenVINO IR before testing.

The reported aggregate retrieval metrics are unweighted means of the five LoCoMo
subset scores. `Encoding time` is the sum of MTEB phases named `Encoding queries
and documents`; it excludes dataset loading and scoring.

## Main comparison

| Model | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | Hit@10 | Encoding time | Artifact size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bekko A25M OpenVINO | 38.484% | 44.036% | 51.834% | 37.118% | 60.444% | **31.499 s** | **190.3 MiB** |
| BGE-M3 INT4 ASYM g64 | 44.644% | 49.734% | 59.425% | 43.496% | 68.601% | 39.343 s | 413.6 MiB |
| BGE-M3 INT4 ASYM g32 | **45.994%** | **52.125%** | **60.878%** | **44.845%** | **70.640%** | 45.486 s | 424.7 MiB |
| BGE-M3 FP32 ONNX | 46.546% | 51.456% | 60.806% | 45.579% | 70.058% | 202.344 s* | 2,266,820,608 bytes* |

`*` The FP32 run did not use the same in-process corpus reuse as the INT4 matrix,
so its encoding time is not a fair speed comparison. The FP32 size is the external
ONNX weights file and is not an exact format-to-format comparison with OpenVINO IR.

### BGE-M3 INT4 ASYM g32 versus Bekko

| Measure | Difference |
|---|---:|
| nDCG@10 | +7.510 percentage points (+19.5% relative) |
| Recall@5 | +8.089 percentage points |
| Recall@10 | +9.044 percentage points |
| MRR@10 | +7.727 percentage points |
| Hit@10 | +10.196 percentage points |
| Encoding time | +13.987 s (+44.4%; Bekko is 1.44x faster) |
| Artifact size | 2.23x Bekko |

## Complete successful INT4 matrix

All variants below use `ratio=1.0` and `scale_estimation=false`. With NNCF's
default sensitivity protections, compression statistics reported approximately
53% of parameters in 143 layers as INT4 and 47% of parameters in four backup
layers as INT8 ASYM. These are therefore practical mixed INT4/INT8 artifacts,
not forced all-layer INT4 models.

| Mode | Group | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | Hit@10 | Encode | Compile | IR size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INT4 ASYM | 32 | **45.994%** | **52.125%** | **60.878%** | **44.845%** | **70.640%** | 45.486 s | 4.155 s | 424.7 MiB |
| INT4 SYM | 32 | 44.710% | 49.705% | 58.885% | 43.586% | 67.709% | 48.343 s | 3.461 s | 420.0 MiB |
| INT4 ASYM | 64 | 44.644% | 49.734% | 59.425% | 43.496% | 68.601% | 39.343 s | 3.095 s | 413.6 MiB |
| INT4 SYM | 64 | 43.525% | 48.331% | 58.183% | 42.186% | 66.704% | **39.016 s** | 3.449 s | 411.2 MiB |
| INT4 ASYM | 128 | 42.498% | 47.574% | 56.489% | 41.277% | 65.903% | 40.875 s | 2.434 s | 408.0 MiB |
| INT4 SYM | 128 | 42.166% | 47.444% | 55.939% | 40.893% | 64.991% | 40.079 s | 3.378 s | **406.7 MiB** |

Smaller groups preserved quality better. ASYM outperformed SYM at every tested
group size. Group size 128 saved only about 16.7 MiB versus ASYM g32 but lost
3.496 nDCG points, making it unattractive for this workload.

## Results by LoCoMo subset

### Bekko and BGE-M3 FP32

| Model | Subset | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | Hit@10 |
|---|---|---:|---:|---:|---:|---:|
| Bekko | Single-hop | 48.284% | 56.925% | 66.905% | 43.049% | 68.452% |
| Bekko | Multi-hop | 28.501% | 28.626% | 38.154% | 33.883% | 67.500% |
| Bekko | Temporal reasoning | 56.381% | 64.720% | 70.353% | 53.290% | 72.897% |
| Bekko | Open-domain | 25.255% | 29.213% | 33.868% | 26.098% | 42.697% |
| Bekko | Adversarial | 34.001% | 40.695% | 49.888% | 29.268% | 50.673% |
| BGE-M3 FP32 | Single-hop | 59.576% | 69.901% | 77.401% | 54.477% | 78.571% |
| BGE-M3 FP32 | Multi-hop | 40.076% | 36.256% | 48.546% | 48.502% | 76.429% |
| BGE-M3 FP32 | Temporal reasoning | 63.284% | 71.080% | 78.764% | 59.820% | 81.931% |
| BGE-M3 FP32 | Open-domain | 33.501% | 35.647% | 45.170% | 34.136% | 58.427% |
| BGE-M3 FP32 | Adversarial | 36.293% | 44.395% | 54.148% | 30.962% | 54.933% |

### BGE-M3 INT4 group size 32

| Mode | Subset | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | Hit@10 |
|---|---|---:|---:|---:|---:|---:|
| ASYM | Single-hop | 58.642% | 69.345% | 76.131% | 53.672% | 77.381% |
| ASYM | Multi-hop | 39.004% | 35.554% | 47.371% | 47.971% | 76.429% |
| ASYM | Temporal reasoning | 62.000% | 70.561% | 78.349% | 58.230% | 81.308% |
| ASYM | Open-domain | 33.971% | 41.105% | 49.289% | 33.069% | 64.045% |
| ASYM | Adversarial | 36.354% | 44.058% | 53.251% | 31.282% | 54.036% |
| SYM | Single-hop | 57.861% | 66.925% | 75.714% | 52.900% | 77.024% |
| SYM | Multi-hop | 37.377% | 35.344% | 46.462% | 44.857% | 71.429% |
| SYM | Temporal reasoning | 61.975% | 68.328% | 77.259% | 58.868% | 80.997% |
| SYM | Open-domain | 31.269% | 34.991% | 43.980% | 31.055% | 57.303% |
| SYM | Adversarial | 35.069% | 42.937% | 51.009% | 30.250% | 51.794% |

### BGE-M3 INT4 group size 64

| Mode | Subset | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | Hit@10 |
|---|---|---:|---:|---:|---:|---:|
| ASYM | Single-hop | 57.511% | 67.183% | 75.952% | 52.281% | 77.262% |
| ASYM | Multi-hop | 37.975% | 36.193% | 46.656% | 46.221% | 75.357% |
| ASYM | Temporal reasoning | 60.181% | 67.965% | 75.753% | 56.678% | 78.816% |
| ASYM | Open-domain | 33.065% | 35.178% | 47.417% | 32.901% | 59.551% |
| ASYM | Adversarial | 34.490% | 42.152% | 51.345% | 29.399% | 52.018% |
| SYM | Single-hop | 56.054% | 66.488% | 74.325% | 50.966% | 75.833% |
| SYM | Multi-hop | 36.849% | 34.411% | 46.140% | 44.129% | 71.429% |
| SYM | Temporal reasoning | 60.028% | 68.328% | 75.026% | 56.842% | 78.505% |
| SYM | Open-domain | 31.521% | 32.744% | 45.759% | 30.747% | 57.303% |
| SYM | Adversarial | 33.175% | 39.686% | 49.664% | 28.246% | 50.448% |

### BGE-M3 INT4 group size 128

| Mode | Subset | nDCG@10 | Recall@5 | Recall@10 | MRR@10 | Hit@10 |
|---|---|---:|---:|---:|---:|---:|
| ASYM | Single-hop | 55.882% | 65.734% | 74.107% | 50.629% | 75.238% |
| ASYM | Multi-hop | 36.436% | 34.892% | 44.507% | 44.087% | 72.500% |
| ASYM | Temporal reasoning | 58.595% | 65.940% | 73.936% | 55.449% | 76.947% |
| ASYM | Open-domain | 28.595% | 29.935% | 39.673% | 28.470% | 53.933% |
| ASYM | Adversarial | 32.983% | 41.368% | 50.224% | 27.747% | 50.897% |
| SYM | Single-hop | 56.342% | 64.881% | 73.651% | 51.600% | 74.762% |
| SYM | Multi-hop | 35.294% | 34.735% | 44.531% | 42.432% | 71.786% |
| SYM | Temporal reasoning | 58.641% | 67.394% | 73.157% | 55.323% | 76.947% |
| SYM | Open-domain | 27.419% | 29.401% | 39.364% | 26.732% | 51.685% |
| SYM | Adversarial | 33.135% | 40.807% | 48.991% | 28.380% | 49.776% |

## Failed scale-estimation matrix

The following variants were compressed and compiled, but each failed retrieval
evaluation with the same error: `ValueError: NaN values detected in the similarity
scores: 419`.

| Mode | Group | Scale estimation | Result | IR size |
|---|---:|---:|---|---:|
| INT4 SYM | 32 | true | Failed: 419 NaN scores | 420.1 MiB |
| INT4 SYM | 64 | true | Failed: 419 NaN scores | 411.2 MiB |
| INT4 SYM | 128 | true | Failed: 419 NaN scores | 406.8 MiB |
| INT4 ASYM | 32 | true | Failed: 419 NaN scores | 424.7 MiB |
| INT4 ASYM | 64 | true | Failed: 419 NaN scores | 413.6 MiB |
| INT4 ASYM | 128 | true | Failed: 419 NaN scores | 408.1 MiB |

Scale estimation used 18 short multilingual and LoCoMo-like calibration examples.
Its compression phase took approximately 113--164 seconds for completed fresh
runs. The identical NaN count across all modes and group sizes suggests a numerical
or runtime interaction in this data-aware pipeline on the tested GPU; it does not
represent a low retrieval score.

NF4, FP4 and MXFP4 were not tested because they are separate 4-bit formats rather
than the requested integer INT4 matrix. Channel-wise (`group_size=-1`) compression
was also excluded; the tested group sizes 32, 64 and 128 are the practical
group-wise choices for this model class.

## Memory and index-size considerations

Observed Bekko process memory was approximately 470 MB. BGE-M3 INT4 process memory
above 1 GB is plausible given its roughly 425 MiB artifact, runtime graph, tokenizer,
activation buffers and shared-memory GPU execution, but BGE-M3 process RAM was not
instrumented in this benchmark. It must therefore be treated as an expectation,
not a measured result.

BGE-M3 dense embeddings have 1,024 dimensions versus Bekko's 384 dimensions. With
the same scalar type and index structure, raw BGE-M3 vectors require about 2.67
times as much storage:

| One million vectors | Raw FP32 vector storage |
|---|---:|
| Bekko, 384 dimensions | about 1.43 GiB |
| BGE-M3, 1,024 dimensions | about 3.81 GiB |

Quantizing model weights to INT4 does not automatically quantize stored embeddings.
Vector-index precision and quantization must be configured independently.

## Interpretation and recommendation

- Use Bekko when latency, process memory and vector-index size dominate. It is a
  strong first-stage retriever for constrained deployments.
- Use BGE-M3 INT4 ASYM g32 when retrieval quality is the priority. It retained
  98.8% of FP32 nDCG@10 and substantially outperformed Bekko on every LoCoMo subset.
- Use BGE-M3 INT4 ASYM g64 as the default quality/performance compromise. The small
  speed difference between ASYM g64 and the fastest SYM g64 is outweighed by ASYM's
  better quality across all aggregate metrics.
- A two-stage system can use Bekko for a wide initial candidate set and a stronger
  model or reranker for final ordering, but that architecture was not benchmarked here.
- BGE-M3 supports multilingual retrieval and 8,192-token inputs, but this run only
  evaluates its dense English retrieval path. Sparse, multi-vector, Vietnamese and
  cross-language behavior require separate evaluations.

## Measurement limitations

1. Each configuration was measured once, so timing lacks repeated-run variance and
   confidence intervals.
2. Bekko's MTEB evaluation wall time was 173.147 s, dominated by 128.453 s of data
   loading. INT4 wall times benefited from already-warm dataset caches; wall time is
   therefore not used for cross-model speed claims.
3. The INT4 harness reused the corpus encoding across LoCoMo subsets, while the
   original Bekko run encoded the corpus per subset. Despite this advantage for
   BGE-M3, its summed encoding phase was still slower, strengthening the conclusion
   that Bekko is faster. A dedicated identical-throughput microbenchmark would be
   needed for precise documents/second and queries/second comparisons.
4. OpenVINO on an integrated GPU shares system memory. Process RSS, driver allocations
   and total system-memory impact can differ; memory was not sampled consistently.
5. LoCoMo is only one retrieval dataset and is English-only in this evaluation.
6. The slight INT4 improvement over FP32 in some recall/hit metrics should be treated
   as evaluation variation or quantization-induced ranking changes, not as proof that
   INT4 is intrinsically more accurate.

## Reproduction inputs

- Bekko artifact: `openvino/openvino_model.xml` from the linked Bekko repository.
- BGE-M3 artifact: `onnx/model.onnx` plus `onnx/model.onnx_data` from the linked
  BGE-M3 repository.
- INT4 compression API: NNCF `compress_weights`, with `mode=INT4_SYM` or
  `mode=INT4_ASYM`, `group_size` in `{32, 64, 128}`, `ratio=1.0`, and both values of
  `scale_estimation` tested.
- Evaluation: MTEB 2.19.5 `LoCoMo`, test split, batch size 32, normalized dense
  embeddings, OpenVINO `GPU` device verified as `GPU.0`.

All downloaded models, generated IR files, caches, scripts and raw result files used
for this investigation were kept outside tracked project files. Only this durable
summary is committed to the repository.
