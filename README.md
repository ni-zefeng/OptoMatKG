# OptoMatKG

Research code for system-level retrieval and photovoltaic screening in optoelectronic materials. This repository contains the paper-specific graph, retrieval and screening modules. Research dependencies are listed in requirements.txt. The ranking check uses only the Python standard library.

## [Search the knowledge graph](framework/README.md)

Download OptoMatKG_CSV.zip from [Figshare](https://doi.org/10.6084/m9.figshare.35452144.v1) into the framework folder. From the repository root run:

    cd framework
    python build_index.py OptoMatKG_CSV.zip
    python search.py "GaN photodetector dark current" --material GaN --top 3

The default mode runs locally with Python 3.10+. See the [usage guide](framework/README.md) for numerical filters, interactive queries and optional Qwen3 + LambdaMART + GTE retrieval over the reduced graph.

## Resources for verification

**Dataset:** [Figshare v1 (DOI 10.6084/m9.figshare.35452144.v1)](https://doi.org/10.6084/m9.figshare.35452144.v1) · [All versions](https://doi.org/10.6084/m9.figshare.35452144) · [Public file inventory](https://api.figshare.com/v2/articles/35452144/versions/1)

| Resource | Files and scope |
|---|---|
| Source code | [Graph import](kg/import_kg_to_neo4j.py), [retrieval and ranking](scripts/), [screening](kg/card_screening.py) |
| Ontology | [English release schema](kg/RELEASE_SCHEMA.md), [ontology notes](kg/ONTOLOGY_v3.md), [graph counts](benchmark/graph.json) |
| Extraction | [Information extraction prompt (v1.2)](construction/prompt.txt), [Qwen-Plus script](construction/extract.py). The historical prompt and exact API snapshot were not recovered. |
| Retrieval benchmark | [Queries, targets and top-ten IDs](benchmark/queries.csv), [metrics](benchmark/metrics.csv), [protocol](benchmark/protocol.json), [verification script](benchmark/verify.py) |
| Knowledge graph | On Figshare choose optomatkg.dump for Neo4j or OptoMatKG_CSV.zip for tabular analysis. Both contain 2,625,359 nodes and 3,833,209 relationships across 76,079 study records and 210,619 systems. |

### Check the graph independently

Download the CSV archive and verify.py from Figshare into the same directory. Run python verify.py there to check node identifiers, edge endpoints and counts. For Neo4j restoration, follow the dataset README in a fresh isolated installation.

**Checksum correction for Figshare v1.** The deposited SHA256SUMS.txt lists an earlier digest for the dataset README.md. The other four entries match. Download the [corrected checksum list](benchmark/figshare-v1.sha256) and place it beside the five Figshare files. Use the Figshare README.md, not this repository README.md. On Linux run sha256sum -c figshare-v1.sha256.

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
- [construction/](construction/) contains the Qwen-Plus extraction protocol for new runs based on the archived JSON schema. The historical extraction prompt and exact model snapshot are unavailable. Running python construction/extract.py INPUT.json without --send performs local input checks only. Review permissions and API charges before sending any text.
- The Figshare release preserves the topology with selected attributes. Source articles, full-text JSON records, credentials, unfiltered database and trained artifacts are excluded. Third-party publications remain subject to their own terms.
