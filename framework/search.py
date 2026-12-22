"""Search the Figshare graph. English text and material formulas are supported."""
from build_index import norm, parts
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote
import sqlite3
import math
import json
import argparse


def graph(db, query):
    n = db.execute("SELECT count(*) FROM doc").fetchone()[0]
    words = norm(query).split()
    if not 1 <= len(words) <= 64:
        raise ValueError("Enter 1 to 64 words")
    labels = {" ".join(words[i:j]) for i in range(len(words)) for j in range(i+1,len(words)+1)}
    features = defaultdict(lambda: [0]*7)
    for t in range(4):
        for term in sorted(labels if t < 3 else parts(words)):
            hits = db.execute("SELECT id FROM posting WHERE t=? AND term=?", (t,term)).fetchall()
            w = math.log((n+1)/(len(hits)+1))
            for (i,) in hits:
                f = features[i]
                if t < 3:
                    f[t] += 1
                f[3+t] += w
    scores = {}
    for i, f in features.items():
        p,r,m,frag = f[3:]
        size = db.execute("SELECT size FROM doc WHERE id=?", (i,)).fetchone()[0]
        score = p+r+m+min(p,r)+0.5*frag/math.sqrt(1+size/50)
        if score > 0:
            scores[i] = score
    return sorted(scores,key=lambda i:(-scores[i],i))[:1000], features


def fuse(dense, typed, features):
    a = {i:j for j,i in enumerate(dense,1)}
    b = {i:j for j,i in enumerate(typed,1)}
    def score(i):
        return (1/(60+a[i]) if i in a else 0)+(2/(60+b[i]) if i in b else 0)
    pool = sorted(a.keys()|b.keys(),key=lambda i:(-score(i),i))[:500]
    X = []
    for j,i in enumerate(pool,1):
        f = features.get(i,[0]*7)
        p,r,m = f[3:6]
        X.append([j,a.get(i,1001),b.get(i,1001),int(i in a and i in b),
                  *f[:6],min(p,r),min(m,r),min(m,p)])
    return pool,X


def record(db, i):
    sid,name,raw = db.execute("SELECT sys,name,facts FROM doc WHERE id=?", (i,)).fetchone()
    perf,proc,mat,struct = json.loads(raw)
    doi = sid.rsplit("#",1)[0]
    return dict(system_id=sid,system_label=name,doi=doi,url="https://doi.org/"+quote(doi,safe="/"),
                materials=mat,processes=proc,structures=struct,
                performance=[dict(metric=k,value=float(v) if v else None,unit=u or None) for k,v,u in perf])


def search(db, query, top=10, neural=None, limits=(), material=None):
    typed,features = graph(db,query)
    ids = typed
    if neural is not None:
        pool,X = fuse(neural.dense(query),typed,features)
        ids = neural.rerank(db,query,pool,X)
    results = []
    for i in ids:
        item = record(db,i)
        if material and not any(" "+norm(material)+" " in " "+norm(m)+" " for m in item["materials"]):
            continue
        if all(any(norm(m["metric"]) == norm(metric) and m["unit"] == unit
                   and m["value"] is not None and m["value"] >= float(bound)
                   for m in item["performance"]) for metric,unit,bound in limits):
            results.append(item)
            if len(results) == top:
                break
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("query",nargs="?")
    p.add_argument("--top",type=int,default=5)
    p.add_argument("--db",type=Path,default=Path("systems.sqlite"))
    p.add_argument("--full",action="store_true")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--min",dest="limits",nargs=3,action="append",default=[],
                   metavar=("METRIC","UNIT","VALUE"))
    p.add_argument("--material",help="Require a phrase in at least one material label")
    a = p.parse_args()
    try:
        if any(not math.isfinite(float(b)) for _,_,b in a.limits):
            raise ValueError
    except ValueError:
        p.error("Each lower bound must be a finite number")
    if not a.db.is_file() or a.batch < 1 or not 1 <= a.top <= 500:
        p.error("Build the index first. Use positive batch size and top 1-500.")
    db = sqlite3.connect(a.db.resolve().as_uri()+"?mode=ro",uri=True)
    engine = None
    if a.full:
        from neural import Pipeline
        engine = Pipeline(db,a.db,a.batch)
    while True:
        try:
            text = a.query if a.query is not None else input("Query (Enter to exit): ")
        except EOFError:
            break
        if not text.strip():
            break
        print(json.dumps(search(db,text,a.top,engine,a.limits,a.material),indent=2,ensure_ascii=False))
        if a.query is not None:
            break

