"""Card depth is fixed across methods. Exact source-system match uses DOI plus suffix."""
import argparse,csv,json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from kg.system_ranker import rank_systems,canonical
from scripts.check_revision_systems import OUT,system,read
from scripts.paired_graph_checks import delta


def fuse(a,b):
    scores=Counter()
    for arr in [a,b]:
        for j,i in enumerate(arr):
            scores[i]+=1/(61+j)
    return sorted(scores,key=scores.get,reverse=True)[:50]


def get_rank(candidates,gold):
    return next((i for i,x in enumerate(candidates,1) if x==gold),0)


def results(keys,gold):
    dois=[k[0] for k in keys]
    return [get_rank(keys,gold),get_rank(dois,gold[0]),len(set(dois[:10]))]


def main(no_bge):
    raw=(OUT/'query_manifest.json').read_bytes()
    cases=json.loads(raw)
    bm=np.array([r[4] for r in cases])
    matsci,e5=[np.load(OUT/f'{k}_full.npz')['ix'] for k in ('matsci','e5')]
    assert bm.shape==matsci.shape==e5.shape==(2157,50)
    methods={'BM25':bm,'MatSciBERT':matsci,'E5':e5,
             'RRF':np.array([fuse(a,b) for a,b in zip(bm,e5)])}
    if not no_bge:
        bge=np.load(OUT/'bge_full.npz')
        assert str(bge['digest'])==hashlib.sha256(raw).hexdigest()
        assert np.isfinite(bge['scores']).all()
        methods['BGE']=np.take_along_axis(bm,np.argsort(-bge['scores'],axis=1,kind='stable'),axis=1)
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        cards=[json.loads(l) for l in f]
    need={i for row in bm for i in row}
    def grams(text):
        terms=canonical(text).split()
        return set(zip(terms,terms[1:]))
    cached={i:grams(cards[i]['text']) for i in need}
    bonus=np.zeros_like(bm)
    for j,q in enumerate(cases):
        words=grams(q[2])
        bonus[j]=[len(words & cached[i]) for i in bm[j]]
    methods['bigrams']=np.take_along_axis(bm,np.argsort(np.log2(np.arange(1,51))-bonus,axis=1,kind='stable'),axis=1)
    del cached
    keys=[system(c['sys_id']) for c in cards]
    extra=[]
    for q in cases[2000:]:
        extra.append(rank_systems(q[2],[cards[i] for i in q[4]],limit=50,cap=None))
    x=np.load(OUT/'graph_features.npz')['x']
    order=np.argsort(np.log2(np.arange(1,51))-x[:,:,1],axis=1,kind='stable')
    methods['fields']=np.take_along_axis(bm,np.vstack([order,extra]),axis=1)
    arr=np.array([[results([keys[i] for i in m[j]],system(q[3])) for m in methods.values()] for j,q in enumerate(cases)])
    assert sum((arr[:500,0,0]>0)&(arr[:500,0,0]<=10))==325
    if not no_bge:
        assert sum((arr[:500,4,0]>0)&(arr[:500,4,0]<=10))==332
    hit=(arr[:,:,0]>0)&(arr[:,:,0]<=10)
    assert hit[:2000,-1].sum()==1455
    supp={(r['file'],r['line']):r for r in read('supplementary_runs.csv') if r['repeat']=='0'}
    assert all(int(supp[q[0],q[1]]['fields'])==(rr if rr<=10 else 0) for q,rr in zip(cases[2000:],arr[2000:,-1,0]))
    if not no_bge:
        with (OUT/'experiment_pairs.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.writer(f)
            w.writerow(['cohort','id']+[k+'_'+t for k in methods for t in ['system_rank','doi_rank','unique10']])
            w.writerows([*q[:2],*a.flatten()] for q,a in zip(cases,arr))
    groups={'main':np.arange(2000),'supplementary':np.arange(2000,len(cases))}
    for cohort in dict.fromkeys(c[0] for c in cases):
        groups[cohort]=np.array([i for i,c in enumerate(cases) if c[0]==cohort])
    report={}
    for label,idx in groups.items():
        res={}
        ranks=arr[idx,:,0]
        matches=hit[idx].astype(int)
        _,cluster=np.unique([canonical(cases[i][2]) for i in idx],return_inverse=True)
        sizes=np.bincount(cluster)
        rng=np.random.default_rng(42)
        samples=rng.integers(len(sizes),size=(5000,len(sizes)),dtype=np.int32)
        denom=sizes[samples].sum(1)
        for j,name in enumerate(methods):
            h=matches[:,j]
            r=ranks[:,j].clip(1)
            d=matches[:,-1]-h
            wins=int(sum(d>0))
            losses=int(sum(d<0))
            numerator=np.bincount(cluster,weights=d)[samples].sum(1)
            doi=arr[idx,j,1]
            res[name]=dict(n=len(idx),hits=int(sum(h)),hit10=h.mean(),mrr10=(h/r).mean(),
                ndcg10=(h/np.log2(1+r)).mean(),hit1=(ranks[:,j]==1).mean(),
                pool50=(ranks[:,j]>0).mean(),doi10=((doi>0)&(doi<=10)).mean(),
                unique10=arr[idx,j,2].mean(),field_wins=wins,field_losses=losses,
                delta_ci=np.percentile(numerator/denom,[2.5,97.5]).tolist(),
                mcnemar=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)
        report[label]=res
        print(label,[(k,v['hits'],round(v['mrr10'],4)) for k,v in res.items()])
    if not no_bge:
        (OUT/'experiment_scores.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        g=np.array([int(r['graph']) for r in read('graph_paired.csv')]+
                   [int(supp[q[0],q[1]]['graph']) for q in cases[2000:]])
        query_text=np.array([canonical(q[2]) for q in cases])
        contrasts={}
        for cohort in ['main','supplementary']:
            idx=groups[cohort]
            contrasts[cohort]={}
            for i,name in enumerate(methods):
                r=arr[idx,i,0]
                contrasts[cohort][name]=delta(g[idx],np.where(r<=10,r,0),query_text[idx])
        (OUT/'graph_contrasts.json').write_text(json.dumps(contrasts,indent=2),encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--no-bge',action='store_true')
    main(ap.parse_args().no_bge)
