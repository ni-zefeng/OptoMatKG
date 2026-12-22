# OptoMatKG | Search the released knowledge graph

Use an English query to retrieve systems from the [Figshare v1 dataset](https://doi.org/10.6084/m9.figshare.35452144.v1). This folder is self-contained. Graph search requires Python 3.10+ and no API key, Neo4j server or model downloads.

## First search

1. Download this repository and open a terminal in the framework directory.
2. Download **OptoMatKG_CSV.zip** from Figshare into this directory. Leave it zipped. Do not use the Neo4j dump as input.
3. Run these commands:

```bash
python build_index.py OptoMatKG_CSV.zip
python search.py "GaN photodetector dark current" --material GaN --top 3
```

The builder checks the archive SHA-256 and indexes all 210,619 systems. Allow several GB of RAM and 1 GB free disk for the build. The SQLite index is about 306 MB. Reuse it for later queries. Use --db PATH on both commands to select another index. A failed build may leave a .building file. Choose a new --db path for a fresh attempt.

Run **python search.py** without a query for an interactive session. Press Enter on a blank line to exit. The default mode ranks up to 1,000 systems using typed label and fragment matches. English abbreviations are not automatically expanded. Use full metric names where possible.

## Screen the results

```bash
python search.py "perovskite solar cell power conversion efficiency" --material perovskite --min "Power conversion efficiency" "%" 20 --top 3
```

Query terms influence rank. Use --material for a required phrase in a material name. Repeat --min METRIC UNIT VALUE to require multiple lower bounds on the same system. Metric names are case and punctuation normalized. Units match exactly. Missing values or units cannot pass. No unit conversion is performed. Filters apply to the retrieved pool only. Empty results do not rule out other matches in the graph.

Each JSON result includes system_id, the extracted system_label, a DOI link, materials, processes, structures and performance measurements. Preserve the #sys suffix. Null indicates missing data. Values and labels can be incorrect. For example, some photovoltaic records carry the label Battery. Check the linked paper before interpreting performance. The release omits measurement conditions and source text, so these filters cannot certify simultaneous measurement conditions or textual support.

## Optional multi-stage retrieval

Use a separate Python environment with a suitable PyTorch installation. From this directory run:

```bash
python -m pip install -r requirements.txt
python search.py "GaN photodetector dark current" --full --top 3 --batch 8
```

The first run downloads Qwen/Qwen3-Embedding-0.6B and Alibaba-NLP/gte-reranker-modernbert-base and encodes all system profiles. A GPU is recommended. The CPU fallback can take many hours. Reduce --batch for limited GPU memory. Allow room for both models and about 863 MB of vectors. Set OPTOMAT_QWEN and OPTOMAT_GTE to local model directories for offline operation. Use a fresh index path if replacing local model files in place.

1. Retrieve up to 1,000 dense and 1,000 graph candidates.
2. Apply reciprocal rank fusion with offset 60 and dense/graph weights 1 and 2. Keep 500.
3. Rank using typed.txt, the 13-feature LambdaMART model from the experiment. Its SHA-256 is 25be1325debfd8676ad567272e88bc90b0730b75ec0ab0414d9b35ead4492130.
4. Rerank with the GTE cross-encoder and fuse ranks with offset 10, weighting GTE at 75% and LambdaMART at 25%.

This implementation builds profiles from the reduced graph. The original text profiles, ordering and model snapshots can differ. For the published metrics use the separate archived ranking check in the repository root. Graph search was tested on the entire released CSV archive. Neural execution was smoke-tested with 12 systems on CPU.

## Python usage

Run from this directory after building the index.

```python
import sqlite3
from search import search

with sqlite3.connect("file:systems.sqlite?mode=ro", uri=True) as db:
    for item in search(db, "GaN photodetector", top=3, material="GaN"):
        print(item["system_id"], item["url"], item["performance"])
```

