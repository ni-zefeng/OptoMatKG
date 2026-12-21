"""Paired evaluation, with stable BM25 tie breaks and complete-pool checks."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

OUT = Path('revision')


def read(name):
    with (OUT / name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def main():
    scores = defaultdict(dict)
    for r in read('bge_scores.csv'):
        by_doc = scores[r['id']]
        assert r['doi'] not in by_doc
        by_doc[r['doi']] = float(r['logit'])
    names = ['BM25','BGE_10','BGE_20','BGE_all']
    records = []
    for r in read('bm25_indices.csv'):
        key = r['id']
        gold, = json.loads(r['gold'])
        pool = list(dict.fromkeys(json.loads(r['top50'])))
        assert set(pool) == scores[key].keys()
        variants = [pool]
        for k in (10,20,len(pool)):
            variants.append(sorted(pool[:k], key=scores[key].get, reverse=True) + pool[k:])
        ranks = [v.index(gold)+1 if gold in v else 0 for v in variants]
        records.append([key,gold,len(pool),*ranks])
    assert len(records) == len(scores) == len({r[1] for r in records}) == 500
    ranks = np.array([r[3:] for r in records])
    previous = read('paired.csv')
    assert [r[0] for r in records] == [r['id'] for r in previous]
    hit = (ranks>0) & (ranks<=10)
    assert np.array_equal(ranks[:,0]*hit[:,0],[int(r['bm25_rank10']) for r in previous])
    with (OUT/'bge_paired.csv').open('w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['id','gold','pool_size',*names])
        w.writerows(records)
    stats = {'n':len(records),'pool_hits':int(sum(ranks[:,0]>0))}
    boot = np.random.default_rng(42).integers(len(records),size=(5000,len(records)))
    for i,name in enumerate(names):
        win = int(sum(hit[:,i] & ~hit[:,0]))
        loss = int(sum(hit[:,0] & ~hit[:,i]))
        item = dict(wins=win,losses=loss,hit_p=binomtest(win,win+loss).pvalue if win+loss else 1.)
        for metric,v in [('hit10',hit.astype(float)),('mrr10',hit/ranks.clip(1)),
                         ('ndcg10',hit/np.log2(1+ranks.clip(1))),('hit1',(ranks==1).astype(float))]:
            delta = v[:,i]-v[:,0]
            item[metric]=round(float(v[:,i].mean()),6)
            item[metric+'_delta_ci']=np.percentile(delta[boot].mean(1),[2.5,97.5]).round(6).tolist()
        stats[name]=item
    (OUT/'bge_summary.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(json.dumps(stats))


if __name__ == '__main__':
    main()
