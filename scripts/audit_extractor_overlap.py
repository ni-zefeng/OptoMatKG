"""Descriptive overlap of archived extractor outputs. No reference model or human labels."""
import csv
from collections import Counter
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path
import re
import unicodedata

ROOT=Path('tests/evaluation/results/extractor_compare_20260702_113457')
OUT=Path('revision')


def normalize(value):
    text=unicodedata.normalize('NFKC',str(value or '')).casefold()
    return ' '.join(re.findall(r'[^\W_]+',text))


def main():
    batch=json.loads((ROOT/'compare_batch.json').read_text(encoding='utf8'))
    facts={}
    coverage={}
    paper_ids=None
    for model in batch['models']:
        facts[model]=dict(labels=set(),values=set(),triples=set())
        counts=Counter()
        files=sorted((ROOT/model).glob('*/05_extraction_final.json'))
        ids={p.parent.name for p in files}
        if paper_ids is None:
            paper_ids=ids
        assert ids==paper_ids and len(ids)==11
        for path in files:
            data=json.loads(path.read_text(encoding='utf8'))
            doc=path.parent.name
            counts['doi_agrees']+=str(data['study'].get('doi')).lower().replace('/','')==doc.lower()
            for system in data['investigated_systems']:
                counts['systems']+=1
                for measurement in system.get('performances') or []:
                    counts['performance_entries']+=1
                    if not isinstance(measurement,dict):
                        continue
                    label=normalize(measurement.get('metric') or measurement.get('name'))
                    if label:
                        facts[model]['labels'].add((doc,label))
                    value=str(measurement.get('value')).strip()
                    unit=str(measurement.get('unit') or '').strip().replace('µ','μ')
                    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',value):
                        continue
                    if not unit:
                        continue
                    counts['literal_with_unit']+=1
                    facts[model]['values'].add((doc,Decimal(value),unit))
                    if label:
                        facts[model]['triples'].add((doc,label,Decimal(value),unit))
        coverage[model]=counts
    summary=[]
    for a,b in combinations(facts,2):
        for mode in ('labels','values','triples'):
            x,y=facts[a][mode],facts[b][mode]
            summary.append([a,b,mode,len(x),len(y),len(x&y),len(x|y),len(x&y)/len(x|y) if x|y else None])
    with (OUT/'extractor_overlap.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model_a','model_b','key','a','b','intersection','union','jaccard'])
        w.writerows(summary)
    (OUT/'extractor_coverage.json').write_text(json.dumps(coverage,indent=2),encoding='utf8')
    print(coverage)
    print([r for r in summary if r[2]=='triples'])

if __name__=='__main__':
    main()
