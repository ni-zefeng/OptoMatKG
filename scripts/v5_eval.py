"""Validation-only selection and paired evaluation on the locked cohorts."""
from scripts.holdout_features import rows,np,json,digest,META,ROOT,system
from pathlib import Path
import csv,sys
from scipy.stats import binomtest
out=Path('revision/gte_v5')
spec=json.loads((out/'protocol.json').read_text())
assert digest(out/'pool.npz')==spec['pool']
data=np.load(out/'pool.npz')
ix=data['ix']
cases=[rows[i] for i in ix]
cards=data['cards']
qwen=data['qwen']
ids=[json.loads(l)['sys_id'] for l in META.open(encoding='utf8')]
lookup={system(v):i for i,v in enumerate(ids)}
gold=np.array([lookup[system(q['gold'])] for q in cases])
def write(name,table):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
def loadcsv(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def subset(s):return np.array([i for i,q in enumerate(cases) if q['split']==s])
def position(order,targets):
    return (order==targets[:,None])@np.arange(1,order.shape[1]+1)
def reorder(a,s,d,w):
    neural=np.argsort(np.argsort(-s[:,:d],axis=1,kind='stable'),axis=1)+1
    score=(1-w)/(10+neural)+w/(10+np.arange(1,d+1))
    return np.take_along_axis(a[:,:d],np.argsort(-score,axis=1,kind='stable'),axis=1)
def hit(r):return (r>0)&(r<=10)
def rr(r):return hit(r)/np.maximum(1,r)
def measure(r):
    return dict(n=len(r),pool_hits=int(sum(r>0)),hits=int(sum(hit(r))),hit1=np.mean(r==1),hit10=np.mean(hit(r)),mrr10=np.mean(rr(r)),ndcg10=np.mean(hit(r)/np.log2(1+np.maximum(1,r))))
def pair(r,b):
    a,c=hit(r),hit(b)
    w,l=int(sum(a&~c)),int(sum(c&~a))
    diff=rr(r)-rr(b)
    idx=np.random.default_rng(spec['seed']).integers(len(r),size=(10000,len(r)))
    lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
    return dict(wins=w,losses=l,p_hit=binomtest(w,w+l).pvalue if w+l else 1,delta_mrr=diff.mean(),low=lo,high=hi)
def select():
    val=subset('validation')
    assert np.array_equal(val,np.arange(200))
    prefix=np.load('revision/rerank_extra/gte_scores.npy')[val]
    scores=np.column_stack([prefix,np.vstack([np.load(out/f'main_{i}.npz')['scores'] for i in range(0,200,20)])])
    table=[]
    for d in spec['depths']:
        for w in spec['weights']:
            r=position(reorder(cards[val],scores,d,w),gold[val])
            table.append(dict(depth=d,weight=w,**measure(r)))
    best=max(table,key=lambda t:(t['mrr10'],t['hit10'],-t['depth'],-t['weight']))
    choice=dict(**best,protocol=digest(out/'protocol.json'))
    file=out/'choice.json'
    if file.exists():assert json.loads(file.read_text())==choice
    else:file.write_text(json.dumps(choice,indent=2))
    write('validation.csv',table)
    print(choice)
def evaluate():
    choice=json.loads((out/'choice.json').read_text())
    assert choice['protocol']==digest(out/'protocol.json')
    d,w=choice['depth'],choice['weight']
    s=np.load(out/'scores.npy')
    alt=np.load(out/'control.npy')
    assert s.shape==cards.shape and alt.shape==(len(ix),d)
    assert np.array_equal(s[:,:50],np.load('revision/rerank_extra/gte_scores.npy'))
    for i in range(len(ix)):
        lut=dict(zip(cards[i],s[i]))
        assert all(v not in lut or lut[v]==score for v,score in zip(qwen[i,:d],alt[i]))
    fusion=np.load('revision/graph_v3/fusion.npy')[ix,:500]
    assert np.array_equal(np.sort(cards),np.sort(fusion))
    # ablate V3 preordering, keeping identical raw GTE logits
    fs=np.take_along_axis(s,np.take_along_axis(np.argsort(cards),np.argsort(np.argsort(fusion)),axis=1),axis=1)
    methods={'v3':cards,'qwen_gte':reorder(qwen,alt,d,0),'fusion_gte':reorder(fusion,fs,d,0),
             'typed_gte':reorder(cards,s,d,0),'selected':reorder(cards,s,d,w)}
    rank={k:position(v,gold) for k,v in methods.items()}
    old={(r['split'],r['id']):r for r in loadcsv(Path('revision/rerank_v4/queries.csv'))}
    bm={(r['split'],r['id']):r for r in loadcsv(ROOT/'ranks.csv') if r['depth']=='500'}
    keys=[(q['split'],q['id']) for q in cases]
    rank['v4']=np.array([int(old[k]['selected']) for k in keys])
    rank['bm25']=np.array([int(bm[k]['bm25']) if k in bm else -1 for k in keys])
    metrics=[]
    paired=[]
    sensitivity=[]
    for split in ['validation','new','retrospective','legacy_extra']:
        sel=subset(split)
        for k,r in rank.items():
            if k=='bm25' and split=='validation':continue
            assert min(r[sel])>=0
            metrics.append(dict(split=split,method=k,**measure(r[sel])))
            print(split,k,metrics[-1]['hits'],round(metrics[-1]['mrr10'],5))
            if k!='selected':
                paired.append(dict(split=split,reference=k,**pair(rank['selected'][sel],r[sel])))
        for dep in spec['depths']:
            for weight in sorted({0,w}):
                r=position(reorder(cards[sel],s[sel],dep,weight),gold[sel])
                sensitivity.append(dict(split=split,depth=dep,weight=weight,**measure(r)))
    write('metrics.csv',metrics)
    write('paired.csv',paired)
    write('depths.csv',sensitivity)
    write('queries.csv',[dict(**q,**{k:r[i] for k,r in rank.items()},top10=json.dumps([ids[j] for j in methods['selected'][i,:10]])) for i,q in enumerate(cases)])
    np.save(out/'selected.npy',methods['selected'])
    stats=[]
    for prefix in ['main','dense'+str(d)]:
        files=[np.load(out/f'{prefix}_{i}.npz') for i in range(0,len(cases),20)]
        assert np.array_equal(np.vstack([f['scores'] for f in files]),s[:,50:] if prefix=='main' else alt)
        stats.append(dict(stage=prefix,computed=sum(int(f['n']) for f in files),seconds=sum(float(f['seconds']) for f in files),truncated=sum(int(f['truncated']) for f in files),peak_GiB=max(float(f['peak']) for f in files)/2**30))
    write('timing.csv',stats)
if __name__=='__main__':
    if '--test' in sys.argv:evaluate()
    else:select()
