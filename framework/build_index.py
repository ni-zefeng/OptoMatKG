"""Build a local system index from the Figshare v1 archive, without extracting it."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import zipfile
from collections import defaultdict
from pathlib import Path

DIGEST = "36cd60bf63d44138c8cec8bbacde1eaa221cd085ac53eef5a55763dc68b7c827"


def norm(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def parts(words):
    return set(words) | {a + " " + b for a, b in zip(words, words[1:])}


def rows(z, name):
    with z.open(name + ".csv") as f:
        yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))


def systems(z):
    info = {}
    for label, field in [("Process", "procName"), ("Material", "matName"),
                         ("Performance", "perfName"), ("Structure", "structName")]:
        for r in rows(z, label):
            value = r[field]
            if label == "Performance":
                value = [value, r["perfValueNumeric:double"], r["unit"]]
            info[r[":ID"]] = value
    edges = defaultdict(list)
    structures = defaultdict(list)
    field_id = {"HAS_PERFORMANCE": 0, "ACT_ON": 1, "CONSIST_OF": 2}
    for r in rows(z, "edges"):
        a, b, t = r[":START_ID"], r[":END_ID"], r[":TYPE"]
        if t == "HAS_STRUCTURE":
            structures[a].append(info[b])
        if t in field_id:
            if t == "ACT_ON":
                a, b = b, a
            edges[a].append((field_id[t], b))
    for r in rows(z, "System"):
        groups = [[], [], [], []]
        for t, b in edges[r[":ID"]]:
            groups[t].append(info[b])
            if t == 2:
                groups[3].extend(structures[b])
        yield r["sysId"], r["sysName"], groups


def build(source, dest):
    if dest.exists():
        raise FileExistsError("Choose a new index path or reuse your existing index.")
    with source.open("rb") as f:
        h = hashlib.sha256()
        for buf in iter(lambda: f.read(1048576), b""):
            h.update(buf)
    if h.hexdigest() != DIGEST:
        raise ValueError("Expected the original Figshare v1 OptoMatKG_CSV.zip")
    tmp = dest.with_suffix(".building")
    with tmp.open("xb"):
        pass
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
        CREATE TABLE doc(id INTEGER PRIMARY KEY, sys TEXT UNIQUE, name TEXT,
                         profile TEXT, facts TEXT, size INTEGER);
        CREATE TABLE posting(t INTEGER, term TEXT, id INTEGER);
        """)
        with zipfile.ZipFile(source) as z:
            for i, (sid, name, g) in enumerate(systems(z)):
                metrics, processes, materials, structures = g
                terms = set()
                for t, names in enumerate(([x[0] for x in metrics], processes, materials)):
                    for label in sorted({norm(v) for v in names}):
                        if len(label) < 3 and label not in ("pl", "ff", "el"):
                            continue
                        db.execute("INSERT INTO posting VALUES(?,?,?)", (t, label, i))
                        terms.update(parts(label.split()))
                db.executemany("INSERT INTO posting VALUES(3,?,?)", ((w,i) for w in sorted(terms)))
                performance = [": ".join(filter(None, (k, " ".join(filter(None,(v,u)))))) for k,v,u in metrics]
                profile = " | ".join(["study "+sid.rsplit("#",1)[0], name] +
                    [k+": "+", ".join(filter(None,v)) for k,v in zip(
                    ["materials","structures","processes","performance"],
                    [materials,structures,processes,performance])])
                db.execute("INSERT INTO doc VALUES(?,?,?,?,?,?)",
                           (i,sid,name,profile,json.dumps(g,ensure_ascii=False),len(terms)))
        if db.execute("SELECT count(*) FROM doc").fetchone()[0] != 210619:
            raise ValueError("Unexpected system count")
        db.execute("CREATE INDEX lookup ON posting(t,term,id)")
        db.commit()
    finally:
        db.close()
    os.replace(tmp,dest)
    print("Indexed 210619 systems:",dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--db", type=Path, default=Path("systems.sqlite"))
    a = p.parse_args()
    build(a.archive,a.db)

