from scripts.holdout_features import META,rows,digest,system,json,np
from pathlib import Path
import csv,sys
from scipy.stats import binomtest
out=Path('revision/rerank_extra')
src=Path('revision/rerank_v4')
spec=json.loads((src/'protocol.json').read_text())
assert digest(src/'pool.npz')==spec['pool']
data=np.load(src/'pool.npz')
cases=[rows[i] for i in data['ix']]
pool=data['cards']
ids=[json.loads(l)['sys_id'] for l in META.open(encoding='utf8')]
lookup={system(s):i for i,s in enumerate(ids)}
target=np.array([lookup[system(q['gold'])] for q in cases])
def save(name,table):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
def read(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
old={(r['split'],r['id']):r for r in read(src/'queries.csv')}
rank={k:np.array([int(old[q['split'],q['id']][k]) for q in cases]) for k in ['v3','bge','qwen','selected']}
length=np.load(out/'lengths.npz')
untruncated=np.maximum(length['bge'],length['qwen']).max(1)<=512
timing=[]
models=['bge','qwen'] if '--check' in sys.argv else ['bge','qwen','gte','granite']
for k in models:
    base=src if k in ['bge','qwen'] else out
    assert json.loads((base/(k+'.json')).read_text())['pool']==spec['pool']
    s=np.load(base/(k+'_scores.npy'))
    assert s.shape==pool.shape and np.isfinite(s).all()
    order=np.argsort(-s,axis=1,kind='stable')
    r=(np.take_along_axis(pool,order,axis=1)==target[:,None])@np.arange(1,51)
    if k in rank:assert np.array_equal(r,rank[k])
    rank[k]=r
    parts=[np.load(base/f'{k}_{i}.npz') for i in range(0,len(pool),50)]
    assert np.array_equal(s,np.vstack([p['scores'] for p in parts]))
    sec=sum(float(p['seconds']) for p in parts)
    timing.append(dict(model=k,n_pairs=pool.size,seconds=sec,ms_per_query=sec*1000/len(pool),peak_GiB=max(float(p['peak']) for p in parts)/2**30,truncated=sum(int(p['truncated']) for p in parts)))
def compare(ix,k,ref):
    a,b=rank[k][ix],rank[ref][ix]
    assert np.array_equal(a>0,b>0)
    h=(a>0)&(a<=10)
    g=(b>0)&(b<=10)
    m=h/np.maximum(1,a)
    diff=m-g/np.maximum(1,b)
    w,l=int(sum(h&~g)),int(sum(g&~h))
    lo,hi=np.quantile(diff[np.random.default_rng(12162026).integers(len(ix),size=(10000,len(ix)))].mean(1),[.025,.975])
    return dict(model=k,n=len(ix),pool=sum(a>0),hits=sum(h),hit1=np.mean(a==1),hit10=h.mean(),mrr10=m.mean(),ndcg10=np.mean(h/np.log2(1+np.maximum(1,a))),
                reference=ref,wins=w,losses=l,p_hit=binomtest(w,w+l).pvalue if w+l else 1,delta_mrr=diff.mean(),low=lo,high=hi)
report=[]
sub=[]
for split in ['validation','new','retrospective','legacy_extra']:
    ix=np.array([i for i,q in enumerate(cases) if q['split']==split])
    for k in rank:
        rec=dict(split=split,**compare(ix,k,'bge'))
        report.append(rec)
        if split!='validation':print(split,k,rec['hits'],round(rec['mrr10'],4),rec['wins'],rec['losses'],round(rec['p_hit'],5))
    groups={'all':ix,'no_truncation':ix[untruncated[ix]],'some_truncation':ix[~untruncated[ix]]}
    if split in ('new','retrospective'):
        for t in sorted(set(cases[i]['source'] for i in ix)):groups[t]=[i for i in ix if cases[i]['source']==t]
    for name,j in groups.items():
        if len(j):sub.append(dict(split=split,subset=name,qwen_hits=sum((rank['qwen'][j]>0)&(rank['qwen'][j]<=10)),**compare(j,'bge','qwen')))
save('subgroups.csv',sub)
if '--check' not in sys.argv:
    save('summary.csv',report)
    save('timing.csv',timing)
    save('queries.csv',[dict(**q,untruncated=untruncated[i],**{k:v[i] for k,v in rank.items()}) for i,q in enumerate(cases)])
