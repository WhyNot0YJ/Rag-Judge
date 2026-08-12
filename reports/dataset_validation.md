# MultiHop-RAG Dataset Validation

**Integrity status:** PASS

**Complete official dataset:** YES

## Counts

| Item | Actual | Official expected |
|---|---:|---:|
| Queries | 2556 | 2556 |
| Documents | 609 | 609 |
| Evidence facts | 6084 | n/a |

## Question Types

| Type | Count |
|---|---:|
| `comparison_query` | 856 |
| `inference_query` | 816 |
| `null_query` | 301 |
| `temporal_query` | 583 |

## Evidence and Document Mapping

| Check | Count |
|---|---:|
| Evidence per query (min / avg / max) | 0 / 2.3803 / 4 |
| Missing corpus document | 0 |
| Ambiguous corpus document | 0 |
| Metadata mismatch | 0 |
| Fact not contained in mapped document | 0 |
| Repeated document reference within a query (allowed) | 176 |
| Exact duplicate evidence within a query | 0 |
| Unreferenced corpus documents | 0 |

## Duplicates and Anomalies

| Check | Count |
|---|---:|
| Duplicate queries | 0 |
| Duplicate query IDs | 0 |
| Duplicate document URLs | 0 |
| Duplicate document IDs | 0 |
| `null_query` with evidence | 0 |
| Non-null query without evidence | 0 |
| Total integrity issues | 0 |

`null_query` records intentionally have no gold evidence. They remain in generation
experiments and are excluded only from retrieval metrics.
