"""Evaluate unique DOI lists from up to 50 cards per channel."""
import csv
import json
from pathlib import Path
import numpy as np


out = Path('revision')
base = Path('tests/evaluation/results')

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def load(channel):
    raw = rows(out/f'{channel}_ranks.csv')
    data = {r['id']:(json.loads(r['gold']),list(dict.fromkeys(json.loads(r['top50'])))) for r in raw}
    assert len(data)==len(raw)==500
    return data

def fuse(a,b):
    scores={}
    for channel in (a,b):
        for i,d in enumerate(channel,1):
            scores[d]=scores.get(d,0)+1/(60+i)
    return sorted(scores,key=scores.get,reverse=True)

def main():
    a,b=load('bm25'),load('e5')
    assert a.keys()==b.keys()
    c=load('matsci')
    assert a.keys()==c.keys()
    golds=[]
    ranks=[]
    for key,(gold,x) in a.items():
        assert gold==c[key][0]==b[key][0] and len(gold)==1 and gold[0]
        golds.append(gold[0])
        y=b[key][1]
        ranks.append([z.index(gold[0])+1 if gold[0] in z[:10] else 0 for z in (x,y,fuse(x,y),c[key][1])])
    r=np.array(ranks)
    with (out/'paired.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','doi','bm25_rank10','e5_rank10','rrf_rank10','matsci_rank10'])
        w.writerows([key,g,*rr] for key,g,rr in zip(a,golds,r))
    h=(r>0).astype(float)
    _,group=np.unique(golds,return_inverse=True)
    counts=np.bincount(group)
    sample=np.random.default_rng(42).integers(len(counts),size=(5000,len(counts)))
    hits=np.stack([np.bincount(group,weights=v) for v in h.T],axis=1)
    boot=hits[sample].sum(1)/counts[sample].sum(1)[:,None]
    result={'n':len(r),'unique_gold':len(counts)}
    for i,name in enumerate(['BM25','E5','RRF','MatSciBERT']):
        win=int(sum(h[:,i]>h[:,0]))
        loss=int(sum(h[:,i]<h[:,0]))
        result[name]=dict(hit10=h[:,i].mean(),mrr10=(h[:,i]/r[:,i].clip(1)).mean(),
            ndcg10=(h[:,i]/np.log2(1+r[:,i].clip(1))).mean(),
            hit_ci=np.percentile(boot[:,i],[2.5,97.5]).tolist(),
            delta_ci_vs_bm25=np.percentile(boot[:,i]-boot[:,0],[2.5,97.5]).tolist(),
            wins=win,losses=loss)
    old=json.loads((base/'paper_experiments_20260623_154752/extended_runs.json').read_text(encoding='utf8'))
    later=rows(base/'20260710_063848/fixed_runs_template.csv')
    for label,data in [('first',old),('later',later)]:
        groups=[{t['id']:t for t in data if t['method']==m} for m in ('b1','b2','b3')]
        x,y,z=groups
        assert x.keys()==y.keys()==z.keys()
        result[label]=dict(n=len(x),b2_hits=sum(float(t['recall_at_10']) for t in y.values()),
            b2_errors=sum(bool(t.get('error')) for t in y.values()),
            b2_empty=sum(float(t['evidence_count'])==0 for t in y.values()),
            b1_b3_differences={k:sum(float(x[j][k])!=float(z[j][k]) for j in x) for k in ('recall_at_10','mrr','evidence_count')})
    result['old_invalid_ndcg']={d:sum(float(t['ndcg_at_k'] or 0)>1 for t in rows(base/d/'baseline_runs.csv')) for d in ['20260817_101103','20260819_134554']}
    s=json.dumps(result,indent=2)
    (out/'summary.json').write_text(s,encoding='utf8')
    print(s)

if __name__=='__main__':
    main()
