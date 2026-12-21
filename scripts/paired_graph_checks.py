"""Pre-specified paired graph-vs-fields and fields-vs-lexical rechecks."""
import csv
from pathlib import Path
import json
import numpy as np
from scipy.stats import binomtest
from scripts.check_revision_systems import read, OUT
from kg.system_ranker import canonical


def delta(a,b,text,seed=42):
    x=(a>0).astype(int)
    y=(b>0).astype(int)
    d=x-y
    wins=int(sum(d>0))
    losses=int(sum(d<0))
    rr=x/a.clip(1)-y/b.clip(1)
    _,group=np.unique(text,return_inverse=True)
    sizes=np.bincount(group)
    totals=np.array([np.bincount(group,weights=w) for w in (d,rr)]).T
    rng=np.random.default_rng(seed)
    samples=[]
    for _ in range(20):
        idx=rng.integers(len(sizes),size=(250,len(sizes)))
        samples.append(totals[idx].sum(1)/sizes[idx].sum(1)[:,None])
    bounds=np.percentile(np.vstack(samples),[2.5,97.5],axis=0)
    return dict(n=len(d),unique_queries=len(sizes),wins=wins,losses=losses,
                hit_delta=d.mean(),hit_ci=bounds[:,0].tolist(),mrr_delta=rr.mean(),mrr_ci=bounds[:,1].tolist(),
                unadjusted_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)


def main():
    saved=read('graph_paired.csv')
    cases=json.loads((OUT/'query_manifest.json').read_text(encoding='utf8'))
    assert [q[1] for q in cases[:2000]]==[r['id'] for r in saved]
    a=np.array([[int(row[k]) for k in ['raw','local','graph']] for row in saved])
    extra={(row['file'],row['line']):[int(row[k]) for k in ['bm25','fields','graph']] for row in read('supplementary_runs.csv') if row['repeat']=='0'}
    a=np.vstack([a,[extra[q[0],q[1]] for q in cases[2000:]]])
    text=np.array([canonical(q[2]) for q in cases])
    results={}
    for name,idx in [('main',slice(2000)),('first500',slice(500)),('later',slice(500,2000)),('extra',slice(2000,None))]:
        base,local,graph=a[idx].T
        results[name]=dict(fields_vs_bm25=delta(local,base,text[idx]),
            graph_vs_fields=delta(graph,local,text[idx]),graph_vs_bm25=delta(graph,base,text[idx]))
        print(name,results[name]['graph_vs_fields'])
    (OUT/'graph_paired_stats.json').write_text(json.dumps(results,indent=2),encoding='utf8')

if __name__=='__main__':
    main()
