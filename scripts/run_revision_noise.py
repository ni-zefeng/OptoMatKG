"""Post-retrieval corruption, applied once per card across queries within a seed."""
import csv
import json
from collections import defaultdict
from time import perf_counter
import numpy as np
from kg.system_ranker import matched_fields
from scripts.check_revision_systems import system, OUT, read

LEVELS=(0,.05,.10,.20,.30)
SEEDS=range(42,62)


def ranks(bonus, target):
    score=bonus-np.log2(np.arange(1,bonus.shape[1]+1))
    order=np.argsort(-score,axis=1,kind='stable')[:,:10]
    found=np.take_along_axis(target,order,axis=1)
    return np.where(found.any(axis=1),found.argmax(axis=1)+1,0)


def main():
    rows=read('bm25_indices_2000.csv')
    ix=np.array([json.loads(r['indices']) for r in rows])
    assert ix.shape==(2000,50)
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl',encoding='utf8') as f:
        qs={q['id']:q for q in map(json.loads,f)}
    needed=set(ix.ravel())
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        cards={i:json.loads(line) for i,line in enumerate(f) if i in needed}
    size=int(ix.max())+1
    by_article=defaultdict(list)
    for i,c in cards.items():
        by_article[c['doi'].lower()].append(i)
    # Fixed next sibling within the article, using only the union of retrieved cards.
    donor=np.arange(size)
    for group in by_article.values():
        donor[group]=group[1:]+group[:1]
    borrowed=donor[ix]
    eligible=borrowed!=ix
    target=np.zeros(ix.shape,dtype=bool)
    bonus=np.zeros(ix.shape)
    swap=bonus.copy()
    elapsed=[]
    for j,row in enumerate(rows):
        q=qs[row['id']]
        gold=system(q['gold_sys_id'][0])
        keys=[system(cards[k]['sys_id']) for k in ix[j]]
        assert len(set(keys))==len(keys)
        target[j]=[v==gold for v in keys]
        start=perf_counter()
        bonus[j]=[sum(matched_fields(q['query'],cards[k]['text'])) for k in ix[j]]
        elapsed.append((perf_counter()-start)*1000)
        swap[j]=[sum(matched_fields(q['query'],cards[k]['text'])) for k in borrowed[j]]
    baseline=read('system_ablation.csv')
    ref=ranks(bonus,target)
    assert [r['id'] for r in baseline]==[r['id'] for r in rows]
    assert np.array_equal(ref,[int(r['fields_raw_rank']) for r in baseline])
    assert np.array_equal(ranks(np.zeros_like(bonus),target),[int(r['raw_rank']) for r in baseline])
    logs=[]
    for seed in SEEDS:
        draw=np.random.default_rng(seed).random(size)[ix]
        for level in LEVELS:
            for kind,other in [('erase',0),('sibling',swap)]:
                mask=(draw<level)
                if kind=='sibling':
                    mask &= eligible
                new=np.where(mask,other,bonus)
                rr=ranks(new,target)
                for cohort,sl in [('first500',slice(500)),('later1500',slice(500,None)),('all',slice(None))]:
                    a,b=ref[sl],rr[sl]
                    logs.append(dict(seed=seed,rate=level,kind=kind,cohort=cohort,
                        selected_slot_fraction=mask[sl].mean(),changed_bonus_fraction=(new[sl]!=bonus[sl]).mean(),
                        hit10=(b>0).mean(),mrr10=((b>0)/b.clip(1)).mean(),
                        losses=int(((a>0)&(b==0)).sum()),wins=int(((a==0)&(b>0)).sum())))
    with (OUT/'noise_runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=logs[0].keys())
        w.writeheader()
        w.writerows(logs)
    result={'unique_cards':len(cards),'sibling_eligible_slots':int(eligible.sum()),
            'match_ms_p50_p95':np.percentile(elapsed,[50,95]).tolist()}
    for kind in ['erase','sibling']:
        result[kind]={}
        for level in LEVELS:
            data=[r for r in logs if r['cohort']=='all' and r['kind']==kind and r['rate']==level]
            summary={k:round(float(np.mean([r[k] for r in data])),6) for k in list(data[0])[4:]}
            summary['hit_sd']=round(float(np.std([r['hit10'] for r in data],ddof=1)),6)
            result[kind][str(level)]=summary
    (OUT/'noise_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result)


if __name__=='__main__':
    main()
