"""One-hop article grouping on frozen candidates. No live graph or additional documents."""
import json
import csv
from time import perf_counter
import numpy as np
from scripts.check_revision_systems import system, OUT, read
from scripts.run_revision_noise import ranks
from kg.system_ranker import matched_fields


def propagate(labels,score):
    """Best within-article score; never move a measurement into another card."""
    best=np.zeros(labels.max()+1)
    np.maximum.at(best,labels,score)
    return best[labels]


def main():
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl',encoding='utf8') as f:
        queries={r['id']:r for r in map(json.loads,f)}
    rows=read('bm25_indices_2000.csv')
    ids=np.array([json.loads(r['indices']) for r in rows])
    need=set(ids.ravel())
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        meta={i:json.loads(line) for i,line in enumerate(f) if i in need}
    labels=np.empty_like(ids)
    matches=np.empty_like(ids)
    target=np.zeros_like(ids,dtype=bool)
    for k,r in enumerate(rows):
        q=queries[r['id']]
        group={}
        for j,i in enumerate(ids[k]):
            c=meta[i]
            labels[k,j]=k*50+group.setdefault(c['doi'].casefold(),len(group))
            matches[k,j]=sum(matched_fields(q['query'],c['text']))
            target[k,j]=system(c['sys_id'])==system(q['gold_sys_id'][0])
    self_r=ranks(matches,target)
    assert np.array_equal(self_r,[int(r['fields_raw_rank']) for r in read('system_ablation.csv')])
    outputs={'local':self_r}
    peak=propagate(labels,matches)
    for alpha in (.25,.5,1.):
        outputs[f'neighbor_{alpha}']=ranks((1-alpha)*matches+alpha*peak,target)
    for seed in range(42,62):
        perm=np.random.default_rng(seed).permuted(labels,axis=1)
        outputs[f'random_{seed}']=ranks(.5*(matches+propagate(perm,matches)),target)
    with (OUT/'article_edges.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id',*outputs])
        w.writerows(zip([r['id'] for r in rows],*outputs.values()))
    report={}
    for cohort,s in [('first500',slice(500)),('later1500',slice(500,None)),('all',slice(None))]:
        result={}
        for key,rr in outputs.items():
            b=rr[s]
            a=self_r[s]
            result[key]=dict(hits=int(sum(b>0)),mrr=float(((b>0)/b.clip(1)).mean()),
                             wins=int(sum((a==0)&(b>0))),losses=int(sum((a>0)&(b==0))))
        report[cohort]=result
        print(cohort,[v['hits'] for v in list(result.values())[:4]],np.mean([v['hits'] for k,v in result.items() if k.startswith('random')]))
    (OUT/'article_edges.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
