"""Compare pre- vs post-rerank article deduplication using identical raw cards."""
import csv
import json
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.stats import binomtest
from scripts.check_revision_systems import OUT, read, system


def article_representatives(indices, docs):
    keep={}
    for i in indices:
        keep.setdefault(docs[i],i)
    return list(keep.values())


def evaluate(order, docs, gold, exact):
    rank=next((n for n,i in enumerate(order,1) if docs[i]==gold),0)
    card=order[rank-1] if rank else None
    return [rank,rank if card in exact else 0]


def main():
    scores=defaultdict(dict)
    for name in ('bge_scores.csv','bge_remaining.csv'):
        for row in read(name):
            group=scores[row['id']]
            i=int(row['index'])
            assert i not in group
            group[i]=float(row['logit'])
    with open('tests/evaluation/eval_combined_benchmark_2000.jsonl',encoding='utf8') as f:
        targets={r['id']:system(r['gold_sys_id'][0]) for r in map(json.loads,f)}
    needed={i for group in scores.values() for i in group}
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        cards={i:system(json.loads(line)['sys_id']) for i,line in enumerate(f) if i in needed}
    values=[]
    labels=['bm25','early','late','within']
    keys=[]
    raw=[]
    for row in read('bm25_indices.csv'):
        key=row['id']
        keys.append(key)
        indices=json.loads(row['indices'])
        docs=dict(zip(indices,json.loads(row['top50'])))
        gold,=json.loads(row['gold'])
        assert scores[key].keys()==docs.keys() and targets[key][0]==gold
        exact={i for i in indices if cards[i]==targets[key]}
        base=article_representatives(indices,docs)
        raw.append([sum(i in exact for i in order[:10]) > 0
                    for order in (indices, sorted(indices,key=scores[key].get,reverse=True))])
        early=sorted(base,key=scores[key].get,reverse=True)
        late=article_representatives(sorted(indices,key=scores[key].get,reverse=True),docs)
        best={docs[i]:i for i in late}
        within=[best[docs[i]] for i in base]
        values.append([evaluate(order,docs,gold,exact) for order in (base,early,late,within)])
    assert len(set(keys))==len(keys)==500
    ranks=np.array(values)
    prev=read('bge_paired.csv')
    assert [r['id'] for r in prev]==keys
    assert np.array_equal(ranks[:,1,0],[int(r['BGE_all']) for r in prev])
    with (OUT/'dedup_paired.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['id']+[l+'_'+s for l in labels for s in ['doi','system']])
        w.writerows([k,*r.flatten()] for k,r in zip(keys,ranks))
    sample=np.random.default_rng(42).integers(len(keys),size=(5000,len(keys)))
    result={'exact_top10_without_dedup':dict(zip(['bm25','bge'],np.sum(raw,axis=0).tolist()))}
    for j,metric in enumerate(('doi','system')):
        r=ranks[:,:,j]
        hits=((r>0)&(r<=10)).astype(int)
        summary={}
        for i,name in enumerate(labels):
            summary[name]=dict(hit10=int(hits[:,i].sum()),mrr10=round(float((hits[:,i]/r[:,i].clip(1)).mean()),5),
                               in_pool=int((r[:,i]>0).sum()))
        for a,b in combinations(range(len(labels)),2):
            d=hits[:,b]-hits[:,a]
            wins=int((d>0).sum())
            losses=int((d<0).sum())
            summary[labels[b]+'_vs_'+labels[a]]=dict(wins=wins,losses=losses,
                delta_ci=np.percentile(d[sample].mean(1),[2.5,97.5]).tolist(),
                p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)
        result[metric]=summary
    text=json.dumps(result,indent=2)
    (OUT/'dedup_summary.json').write_text(text,encoding='utf8')
    print(text)


if __name__=='__main__':
    main()
