"""Select weights only on validation. No pool expansion at inference."""
from scripts.holdout_features import META,rows,digest,system,json,np
from pathlib import Path
import csv,sys
from scipy.stats import binomtest
out=Path('revision/rerank_v4')
spec=json.loads((out/'protocol.json').read_text())
assert digest(out/'pool.npz')==spec['pool']
data=np.load(out/'pool.npz')
cases=[rows[i] for i in data['ix']]
pool=data['cards']
ids=[json.loads(l)['sys_id'] for l in META.open(encoding='utf8')]
lookup={system(s):i for i,s in enumerate(ids)}
target=np.array([lookup[system(q['gold'])] for q in cases])
def write(name,table):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
def rank(score):
    return np.argsort(np.argsort(-score,axis=1,kind='stable'),axis=1)+1
def metrics(r):
    hit=(r>0)&(r<=10)
    return dict(n=len(r),pool=int(sum(r>0)),hits=int(sum(hit)),hit1=np.mean(r==1),hit10=hit.mean(),
                mrr10=np.mean(hit/np.maximum(1,r)),ndcg10=np.mean(hit/np.log2(1+np.maximum(1,r))))
def indices(s):return np.array([i for i,q in enumerate(cases) if q['split']==s])
def compare(r,b):
    def rr(v):return ((v>0)&(v<=10))/np.maximum(1,v)
    a,c=rr(r),rr(b)
    w=int(sum((a>0)&(c==0)))
    l=int(sum((a==0)&(c>0)))
    lo,hi=np.quantile((a-c)[np.random.default_rng(spec['seed']).integers(len(r),size=(10000,len(r)))].mean(1),[.025,.975])
    return dict(wins=w,losses=l,p_hit=binomtest(w,w+l).pvalue if w+l else 1,delta_mrr=(a-c).mean(),low=lo,high=hi)
models=['bge','qwen']
scores={k:np.load(out/(k+'_scores.npy')) for k in models}
checks={k:digest(out/(k+'_scores.npy')) for k in models}
assert all(v.shape==pool.shape and np.isfinite(v).all() for v in scores.values())
grid=[(a,b,round(1-a-b,2)) for a in spec['weights'] for b in spec['weights'] if a+b<=1]
def result(ix,weights):
    base=np.arange(1,51)
    a,b,c=weights
    score=a/(10+base)+b/(10+rank(scores['bge'][ix]))+c/(10+rank(scores['qwen'][ix]))
    r=rank(score)
    return ((pool[ix]==target[ix,None])*r).sum(1),np.take_along_axis(pool[ix],np.argsort(r)[:,:10],axis=1)
choice=out/'choice.json'
if __name__!='__main__':
    pass
elif '--test' not in sys.argv:
    ix=indices('validation')
    table=[dict(v3=a,bge=b,qwen=c,**metrics(result(ix,(a,b,c))[0])) for a,b,c in grid]
    write('validation.csv',table)
    best=max(table,key=lambda r:(r['mrr10'],r['hit10']))
    print(best)
    choice.write_text(json.dumps(dict(weights=[best[k] for k in ['v3','bge','qwen']],checks=checks),indent=2))
else:
    config=json.loads(choice.read_text())
    assert checks==config['checks']
    configs=dict(v3=(1,0,0),bge=(0,1,0),qwen=(0,0,1),selected=config['weights'])
    results=[]
    paired=[]
    detail=[]
    timing=[]
    for k in models:
        chunks=[np.load(out/f'{k}_{j}.npz') for j in range(0,len(pool),50)]
        assert np.array_equal(np.vstack([d['scores'] for d in chunks]),scores[k])
        sec=sum(float(d['seconds']) for d in chunks)
        timing.append(dict(model=k,pairs=pool.size,seconds=sec,ms_per_query=sec*1000/len(pool),
          max_allocated_GiB=max(float(d['peak']) for d in chunks)/2**30,truncated=sum(int(d['truncated']) for d in chunks)))
    write('timing.csv',timing)
    for split in ['validation','new','retrospective','legacy_extra']:
        ix=indices(split)
        ranks={}
        tops={}
        for name,w in configs.items():
            ranks[name],tops[name]=result(ix,w)
            r=ranks[name]
            results.append(dict(split=split,model=name,**metrics(r),**compare(r,ranks['v3'])))
            print(split,name,results[-1]['hits'],round(results[-1]['mrr10'],5))
        for ref in configs:
            if ref!='selected':paired.append(dict(split=split,reference=ref,**compare(ranks['selected'],ranks[ref])))
        for i,j in enumerate(ix):
            detail.append(dict(**cases[j],**{k:v[i] for k,v in ranks.items()},top10=json.dumps([ids[t] for t in tops['selected'][i]])))
    write('metrics.csv',results)
    write('paired.csv',paired)
    write('queries.csv',detail)

