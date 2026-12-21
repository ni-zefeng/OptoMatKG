"""Post-selection diagnostics, not used for choosing weights."""
from scripts.v5_eval import *
import lightgbm as lgb
from scipy.stats import binomtest
src=Path('revision/graph_v3')
cfg=json.loads((out/'choice.json').read_text())
w=cfg['weight']
assert cfg['depth']==500
v=loadcsv(out/'queries.csv')
s=np.load(out/'scores.npy')
fusion=np.load(src/'fusion.npy')[ix,:500]
features=np.load(src/'rerank_features.npz')['x'][ix]
assert digest(src/'rank_only.txt')==json.loads((src/'rerank_choice.json').read_text())['models']['rank_only']['sha']
model=lgb.Booster(model_file=str(src/'rank_only.txt'))
rank_score=model.predict(features[:,:,:4].reshape(-1,4),num_threads=4).reshape(len(v),500)
rank_pool=np.take_along_axis(fusion,np.argsort(-rank_score,axis=1,kind='stable'),axis=1)
def mixed(pool):
    remap=np.take_along_axis(np.argsort(cards),np.argsort(np.argsort(pool)),axis=1)
    assert np.array_equal(np.take_along_axis(cards,remap,axis=1),pool)
    return position(reorder(pool,np.take_along_axis(s,remap,axis=1),500,w),gold)
def get(k):return np.array([int(r[k]) for r in v])
assert np.array_equal(mixed(cards),get('selected'))
assert all(q['gold']==r['gold'] and q['query']==r['query'] for q,r in zip(cases,v))
v4={(r['split'],r['id']):r for r in loadcsv(Path('revision/rerank_extra/queries.csv'))}
old=np.array([int(v4[q['split'],q['id']]['gte']) for q in cases])
assert np.array_equal(old,position(reorder(cards,s,50,0),gold))
ranks=dict(qwen_mixed=position(reorder(qwen,np.load(out/'control.npy'),500,w),gold),gte50=old,fusion_prior=mixed(fusion),rank_only_prior=mixed(rank_pool),typed_prior=get('selected'))
table=[]
strata=[]
for name in ['validation','new','retrospective','legacy_extra']:
    sel=subset(name)
    for k,r in ranks.items():
        table.append(dict(split=name,method=k,**measure(r[sel]),**pair(get('selected')[sel],r[sel])))
    for source in sorted({cases[i]['source'] for i in sel}):
        js=np.array([i for i in sel if cases[i]['source']==source])
        for k in ['qwen_gte','typed_gte','selected']:
            strata.append(dict(split=name,source=source,method=k,**measure(get(k)[js])))
    print(name,[(t['method'],t['hits'],round(t['mrr10'],4)) for t in table[-4:]])
write('ablation.csv',table)
write('subgroups.csv',strata)
changes=[]
for i,r in enumerate(v):
    a,b=int(r['selected']),int(r['qwen_gte'])
    if r['split']=='validation':continue
    condition='miss_pool' if not a else 'miss_ranking' if a>10 else 'hit'
    status='gain' if hit(a) and not hit(b) else 'loss' if hit(b) and not hit(a) else 'unchanged'
    changes.append(dict(outcome=condition,vs_dense=status,**{k:int(t[i]) for k,t in ranks.items()},**r))
write('errors.csv',changes)
# Family-wise adjustment across three pre-existing evaluation cohorts.
p=[t for t in loadcsv(out/'paired.csv') if t['reference']=='qwen_gte' and t['split']!='validation']
adjusted=0.
for i,t in enumerate(sorted(p,key=lambda t:float(t['p_hit']))):
    adjusted=max(adjusted,min(1.,(len(p)-i)*float(t['p_hit'])))
    t['holm_hit']=adjusted
    js=subset(t['split'])
    a,b=hit(get('selected')[js]),hit(get('qwen_gte')[js])
    delta=a.astype(int)-b.astype(int)
    idx=np.random.default_rng(spec['seed']).integers(len(js),size=(10000,len(js)))
    t['hit_delta']=delta.mean()
    t['hit_low'],t['hit_high']=np.quantile(delta[idx].mean(1),[.025,.975])
write('primary.csv',p)

