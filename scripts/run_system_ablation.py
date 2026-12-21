"""Fixed 50-card pool, query-only ranking. Report cohorts separately."""
import csv
import json
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from scripts.check_revision_systems import OUT, read, system
from kg.system_ranker import rank_systems, canonical

MODES={'doi':(1,()),'raw':(None,()),'cap2':(2,()),'cap3':(3,()),
       'performance':(2,('performance',)),'process':(2,('processes',)),
       'fields':(2,('performance','processes')),'fields_raw':(None,('performance','processes'))}


def evaluate(row, q, meta):
    cards=[meta[i] for i in json.loads(row['indices'])]
    gold=system(q['gold_sys_id'][0])
    output=[]
    for name,(cap,fields) in MODES.items():
        selected=rank_systems(q['query'],cards,cap=cap,fields=fields)
        ids=[system(cards[i]['sys_id']) for i in selected]
        dois={d for d,_ in ids}
        rank=ids.index(gold)+1 if gold in ids else 0
        output.append([rank,int(gold[0] in dois),len(dois),len(ids)])
    return output


def summarize(arr):
    result={'n':len(arr)}
    for i,name in enumerate(MODES):
        ranks,docs,unique,size=arr[:,i].T
        result[name]=dict(system_hits=int((ranks>0).sum()),doi_hits=int(docs.sum()),
                         unique=float(unique.mean()),mrr=float((1/ranks.clip(1)*(ranks>0)).mean()),
                         short=int(sum(size<10)))
    for name,ref in [('fields','raw'),('fields','cap2'),('fields_raw','raw'),('cap2','doi')]:
        a,b=[(arr[:,list(MODES).index(k),0]>0).astype(int) for k in (name,ref)]
        delta=a-b
        wins=int(sum(delta>0))
        losses=int(sum(delta<0))
        rng=np.random.default_rng(42)
        means=np.concatenate([rng.choice(delta,(500,len(delta))).mean(1) for _ in range(10)])
        result[name+'_vs_'+ref]=dict(wins=wins,losses=losses,
            ci=np.percentile(means,[2.5,97.5]).tolist(),
            p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)
    return result


def main():
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl',encoding='utf8') as f:
        queries={q['id']:q for q in map(json.loads,f)}
    rows=read('bm25_indices_2000.csv')
    assert len(rows)==len(queries)==2000 and rows[:500]==read('bm25_indices.csv')
    needed={i for row in rows for i in json.loads(row['indices'])}
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        meta={i:json.loads(line) for i,line in enumerate(f) if i in needed}
    arr=np.array([evaluate(row,queries[row['id']],meta) for row in rows])
    assert (arr[:500,0,0]>0).sum()==253 and (arr[:500,1,0]>0).sum()==325
    with (OUT/'system_ablation.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['id']+[m+'_'+v for m in MODES for v in ('rank','doi_hit','unique','size')])
        w.writerows([r['id'],*v.flatten()] for r,v in zip(rows,arr))
    texts=[canonical(queries[r['id']]['query']) for r in rows]
    counts=Counter(texts)
    single=np.array([counts[t]==1 for t in texts])
    results={'first500':summarize(arr[:500]),'later1500':summarize(arr[500:]),
             'later_unique':summarize(arr[500:][single[500:]])}
    (OUT/'system_ablation.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    for cohort,stats in results.items():
        print(cohort,stats['n'])
        for k in MODES:
            v=stats[k]
            print(k,v['system_hits'],v['doi_hits'],round(v['unique'],3),round(v['mrr'],4),v['short'])
        print(stats['fields_vs_raw'],stats['fields_vs_cap2'])


if __name__=='__main__':
    main()
