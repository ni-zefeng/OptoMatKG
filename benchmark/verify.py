"""Verify the archived selected pipeline's top ten without model or database access."""
import csv,json,math
from collections import defaultdict
from pathlib import Path
root=Path(__file__).resolve().parent
def rows(name):
    with (root/name).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)
def key(x):
    doi,tag=x.strip().lower().rsplit("#",1)
    for prefix in ("doi:","https://doi.org/","http://doi.org/","https://dx.doi.org/"):
        doi=doi.removeprefix(prefix)
    return doi.replace("/","").replace(" ",""),tag
scores=defaultdict(list)
for r in rows("queries.csv"):
    rank=next((i for i,x in enumerate(json.loads(r["top10"])[:10],1) if key(x)==key(r["gold"])),0)
    scores[r["split"]].append(1/rank if rank else 0)
ref={r["split"]:r for r in rows("metrics.csv") if r["method"]=="selected"}
assert set(scores)==set(ref) and len(scores)==4
for split,v in scores.items():
    hits=sum(x>0 for x in v)
    mrr=sum(v)/len(v)
    r=ref[split]
    print(split,len(v),hits,round(hits/len(v),6),round(mrr,6))
    if len(v)!=int(r["n"]) or hits!=int(r["hits"]) or not math.isclose(mrr,float(r["mrr10"])):
        raise ValueError(split)
g=json.loads((root/"graph.json").read_text())
assert sum(g["labels"].values())==g["nodes"] and sum(g["relations"].values())==g["edges"]
