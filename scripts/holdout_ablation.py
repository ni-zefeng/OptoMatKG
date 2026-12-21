"""Retrain every variant, using frozen candidates and validation-only stopping."""
from scripts.holdout_features import ROOT, rows, np, json
from scripts.holdout_eval import save, lgb
from scripts.check_revision_systems import read
from scipy.stats import binomtest
from pathlib import Path

out=ROOT/'ablation'
out.mkdir(exist_ok=True)
summary=[]
detail=[]
def run(tag,qs,x,variants,base):
    ranks={}
    rounds={}
    for name,features in variants.items():
        def data(split,ref=None):
            parts=[]
            for q,g in zip(qs,x):
                if q['split']!=split:continue
                if split=='train':g=g[g[:,3]==0]
                if g[:,2].any():parts.append(g)
            a=np.vstack(parts)
            return lgb.Dataset(np.ascontiguousarray(a[:,features]),label=a[:,2],group=list(map(len,parts)),reference=ref)
        train=data('train')
        model=lgb.train(dict(objective='lambdarank',metric='ndcg',eval_at=[10],learning_rate=.05,
            num_leaves=15,min_data_in_leaf=30,num_threads=4,deterministic=True,force_col_wise=True,
            seed=12162026,verbosity=-1),train,300,valid_sets=[data('validation',train)],
            callbacks=[lgb.early_stopping(25,verbose=False)])
        rounds[name]=model.best_iteration
        scores=model.predict(x.reshape(-1,x.shape[-1])[:,features],num_threads=4).reshape(x.shape[:2])
        order=np.argsort(-scores,axis=1,kind='stable')[:,:10]
        ranks[name]=(np.take_along_axis(x[:,:,2],order,axis=1)@np.arange(1,11)).astype(int)
    for split in ['new','retrospective','legacy_extra']:
        ix=[i for i,q in enumerate(qs) if q['split']==split]
        if not ix:continue
        for i in ix:
            detail.append(dict(setting=tag,split=split,id=qs[i]['id'],ranks=json.dumps({k:int(v[i]) for k,v in ranks.items()})))
        def metrics(name):
            r=ranks[name][ix]
            return r>0,(r>0)/np.maximum(r,1)
        h0,m0=metrics(base)
        for name in ranks:
            hit,m=metrics(name)
            w=int(sum(hit&~h0))
            l=int(sum(~hit&h0))
            p=binomtest(w,w+l).pvalue if w+l else 1
            rng=np.random.default_rng(12162026)
            lo,hi=np.quantile((m-m0)[rng.integers(len(ix),size=(10000,len(ix)))].mean(1),[.025,.975])
            summary.append(dict(setting=tag,split=split,variant=name,n=len(ix),iteration=rounds[name],
                hits=int(hit.sum()),hit10=hit.mean(),mrr10=m.mean(),reference=base,wins=w,losses=l,p_hit=p,
                delta_mrr=m.mean()-m0.mean(),ci_low=lo,ci_high=hi))
            if split!='legacy_extra':print(tag,split,name,sum(hit),round(m.mean(),5),w,l,round(p,5),round(lo,4),round(hi,4),flush=True)

a=np.load(ROOT/'features.npy')
x=np.stack([g[:100] for g in np.split(a,np.flatnonzero(np.diff(a[:,0]))+1)])
assert np.all(x[:,:,0]==np.arange(len(rows))[:,None])
lex=list(range(4,9))
card=list(range(4,13))
v=dict(lexical=lex,card=card)
for j,name in enumerate(['performance','process','material','structure'],9):
    v['minus_'+name]=[k for k in card if k!=j]
v['minus_performance_process']=lex+[11,12]
v['minus_material_structure']=lex+[9,10]
cache=np.load('revision/graph_features.npz')
graph=dict(zip(cache['ids'],cache['x']))
indices={r['id']:json.loads(r['indices']) for r in read('bm25_indices_2000.csv')}
sel=[i for i,q in enumerate(rows) if q['split'] in ('train','validation','retrospective')]
qs=[rows[i] for i in sel]
g=np.stack([graph[q['id']] for q in qs])
z=x[sel,:50,:]
assert np.array_equal(z[:,:,1],[indices[q['id']] for q in qs])
assert np.array_equal(z[:,:,2],g[:,:,0])
print('verified',len(qs),flush=True)
run('card100',rows,x,v,'lexical')
z=np.concatenate((z,g[:,:,2:]),axis=2)
one=[13,14,15]
two=[16,17,18]
run('graph50',qs,z,dict(lexical=lex,card=card,card_one=card+one,card_two=card+two,
    card_graph=card+one+two,lexical_graph=lex+one+two),'card')
save('ablation/metrics.csv',summary)
save('ablation/ranks.csv',detail)
