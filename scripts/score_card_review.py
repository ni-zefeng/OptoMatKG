"""Compute unweighted agreement only after independent labels are available."""
import csv
from collections import Counter
from pathlib import Path

CODES={'supported','contradicted','unclear','unavailable'}


def agreement(a,b):
    if not a or len(a)!=len(b):
        raise ValueError('nonempty paired labels required')
    n=len(a)
    ca,cb=Counter(a),Counter(b)
    observed=sum(x==y for x,y in zip(a,b))/n
    expected=sum(ca[t]*cb[t] for t in ca)/n**2
    return observed,(observed-expected)/(1-expected) if expected<1 else None


def main():
    data=[]
    for name in 'AB':
        with Path(f'revision/card_review_{name}.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        group={r['item']:r for r in rows}
        if len(group)!=len(rows) or len(rows)!=90:
            raise ValueError('Expected 90 distinct items')
        for r in rows:
            label=r['support'].strip()
            if label and label not in CODES:
                raise ValueError(r['item'])
            if label in ('supported','contradicted') and not r['source_location'].strip():
                raise ValueError('Missing source location: '+r['item'])
        data.append(group)
    a,b=data
    keys=sorted(a)
    if a.keys()!=b.keys() or any(a[k][f]!=b[k][f] for k in keys for f in ('doi','system','card_field')):
        raise ValueError('Mismatched review sheets')
    labels=[(a[k]['support'].strip(),b[k]['support'].strip()) for k in keys]
    missing=sum(not x or not y for x,y in labels)
    if missing:
        print('Incomplete pairs:',missing,'No kappa computed.')
        return
    complete=[(x,y) for x,y in labels if 'unavailable' not in (x,y)]
    print('excluded unavailable:',len(labels)-len(complete),'paired:',len(complete))
    if complete:
        print('agreement, kappa:',agreement(*zip(*complete)))
        print('confusion:',Counter(complete))


if __name__=='__main__':
    main()
