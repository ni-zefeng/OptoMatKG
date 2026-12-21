# OptoMatKG

Research code for system-level retrieval and photovoltaic screening in optoelectronic materials. This repository contains the paper-specific graph, retrieval and screening modules. Research dependencies are listed in requirements.txt. The ranking check uses only the Python standard library.

## Verify archived rankings locally

From the repository root, with Python 3.10 or later, run

    python benchmark/verify.py

No network, model weights, database or API key is needed for this check. It recomputes Hit@10 and MRR@10 for the selected pipeline from archived top-ten system IDs and checks graph totals. It does not regenerate rankings.

| Split | Queries | Hits | MRR@10 |
|---|---:|---:|---:|
| validation | 200 | 167 | 0.621304 |
| new (synthetic) | 500 | 429 | 0.679767 |
| retrospective | 300 | 245 | 0.604831 |
| legacy_extra (supplementary) | 157 | 126 | 0.608508 |

The benchmark measures source-system recovery. Split names reflect the original files. These cohorts were examined during development. The normalized DOI and system suffix must both match. See benchmark/queries.csv for queries, targets and ranked IDs, metrics.csv for aggregate comparisons and protocol.json for selection settings.

## Contents and limits

- kg/ contains graph utilities, ranking code and ontology documentation. Schema documentation may differ from benchmark/graph.json, which gives the reported snapshot counts including auxiliary edges.
- scripts/ includes the experimental pipeline, including v5_eval.py. Full execution requires local indexes, model weights, feature arrays and configured paths. Dependency versions are not locked.
- [construction/](construction/) contains the Qwen-Plus extraction protocol reconstructed from the archived schema. The historical extraction prompt and exact model snapshot are unavailable. Running python construction/extract.py INPUT.json without --send performs local input checks only. Review permissions and API charges before sending any text.
- The source articles, fused full-text JSON records, credentials, complete graph database and trained artifacts are excluded. Graph counts are not a graph dump. Third-party publications remain subject to their own terms.
