"""Select on validation only. Evaluate using --test after selection."""
from scripts.rank_v2_graph import *
from scripts.check_revision_systems import read,system
from scripts.holdout_eval import lgb
from scipy.stats import binomtest
import csv,sys
params=dict(objective='lambdarank',metric='ndcg',eval_at=[10],learning_rate=.05,num_leaves=15,
            min_data_in_leaf=30,num_threads=4,deterministic=True,force_col_wise=True,seed=12162026,verbosity=-1)

def save(file,records):
    with (OUT/file).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)

def metrics(r):
    return np.where((r>0)&(r<=10),1/np.maximum(1,r),0)

def experiment(tag,qs,x,names,variants,test):
    def subset(key):
        return np.array([i for i,q in enumerate(qs) if q['split']==key],int)
    def fit(cols):
        def dataset(key,ref=None):
            parts=[]
            for g in x[subset(key)]:
                if key=='train':g=g[g[:,3]==0]
                if g[:,2].any():parts.append(g)
            a=np.vstack(parts)
            return lgb.Dataset(np.ascontiguousarray(a[:,cols]),label=a[:,2],group=list(map(len,parts)),
                    feature_name=[names[c-4] for c in cols],reference=ref)
        train=dataset('train')
        return lgb.train(params,train,300,valid_sets=[dataset('validation',train)],callbacks=[lgb.early_stopping(25,verbose=False)])
    def rank(model,ix):
        data=x[ix]
        cols=[4+names.index(n) for n in model.feature_name()]
        p=model.predict(data.reshape(-1,x.shape[-1])[:,cols],num_threads=4).reshape(data.shape[:2])
        order=np.argsort(-p,axis=1,kind='stable')
        ranks=(np.take_along_axis(data[:,:,2],order,axis=1)@np.arange(1,data.shape[1]+1)).astype(int)
        return ranks,order,p
    path=OUT/(tag+'_selection.json')
    if not test:
        results=[]
        for name,features in variants.items():
            model=fit([4+names.index(n) for n in features])
            r,_,_=rank(model,subset('validation'))
            m=metrics(r)
            file=OUT/(tag+'_'+name+'.txt')
            model.save_model(str(file))
            results.append(dict(name=name,iteration=model.best_iteration,hit10=float(np.mean(m>0)),mrr10=m.mean(),
                                sha256=digest(file),features=features))
            print(tag,name,model.best_iteration,round(m.mean(),5),np.mean(m>0),flush=True)
        winner=max(results,key=lambda d:(d['mrr10'],d['hit10'],-len(d['features'])))['name']
        path.write_text(json.dumps(dict(selected=winner,results=results,params=params,lightgbm=lgb.__version__),indent=2))
        return
    config=json.loads(path.read_text())
    selected=config['selected']
    report=[]
    detail=[]
    gains=[]
    for split in ['new','retrospective','legacy_extra']:
        ix=subset(split)
        if not len(ix):continue
        ranks={}
        top={}
        for row in config['results']:
            name=row['name']
            file=OUT/(tag+'_'+name+'.txt')
            assert digest(file)==row['sha256']
            model=lgb.Booster(model_file=str(file))
            r,order,p=rank(model,ix)
            ranks[name]=r
            top[name]=x[ix,order[:,0],1].astype(int)
            if split=='retrospective':
                for key,count,gain in zip(model.feature_name(),model.feature_importance(),model.feature_importance('gain')):
                    gains.append(dict(model=name,feature=key,splits=count,gain=gain))
        for i,j in enumerate(ix):
            q=qs[j]
            old,new=ranks['card'][i],ranks[selected][i]
            state='miss_pool' if not new else 'lost' if new>10 and old<=10 else 'miss_rank' if new>10 else 'gained' if old>10 else 'retained'
            detail.append(dict(split=split,source=q['source'],id=q['id'],query=q['query'],gold=q['gold'],status=state,
              original_top=ids[top['card'][i]],selected_top=ids[top[selected][i]],selected_rank=new,**{n:v[i] for n,v in ranks.items()}))
        for name,r in ranks.items():
            for ref in (['card','selected_offline'] if tag=='neo50' else ['card']):
                b=metrics(ranks[ref])
                m=metrics(r)
                w=int(sum((m>0)&(b==0)))
                l=int(sum((m==0)&(b>0)))
                lo,hi=np.quantile((m-b)[np.random.default_rng(12162026).integers(len(m),size=(10000,len(m)))].mean(1),[.025,.975])
                report.append(dict(split=split,model=name,selected=name==selected,n=len(ix),pool_hits=sum(r>0),hit1=np.mean(r==1),
                    hit10=np.mean(m>0),mrr10=m.mean(),ndcg10=np.mean((m>0)/np.log2(1+np.maximum(r,1))),reference=ref,
                    wins=w,losses=l,p_hit=binomtest(w,w+l).pvalue if w+l else 1,delta_mrr=(m-b).mean(),low=lo,high=hi))
                if name in ('card',selected,'selected_offline','offline_neo') and ref=='card':
                    print(tag,split,name,np.mean(m>0),round(m.mean(),5),w,l,round(lo,4),round(hi,4))
    save(tag+'_summary.csv',report)
    save(tag+'_queries.csv',detail)
    save(tag+'_importance.csv',gains)

if __name__=='__main__':
    test='--test' in sys.argv
    stats=json.loads((OUT/'graph.json').read_text())
    assert digest(ROOT/'features.npy')==stats['candidates'] and digest(OUT/'signals.npy')==stats['signals']
    ids=[json.loads(l)['sys_id'] for l in META.open(encoding='utf8')]
    x=np.concatenate((candidates(),np.load(OUT/'signals.npy')),axis=2)
    for q,g in zip(rows,x):
        assert np.array_equal(g[:,2],[system(ids[int(i)])==system(q['gold']) for i in g[:,1]])
    names=base+sum(blocks.values(),[])
    variants={'card':base}
    for k,v in blocks.items():variants['add_'+k]=base+v
    variants['all']=names
    for k,v in blocks.items():variants['minus_'+k]=[n for n in names if n not in v]
    experiment('offline100',rows,x,names,variants,test)
    best=variants[json.loads((OUT/'offline100_selection.json').read_text())['selected']]
    sel=[i for i,q in enumerate(rows) if q['split'] in ('train','validation','retrospective')]
    qs=[rows[i] for i in sel]
    z=x[sel,:50]
    cache=np.load('revision/graph_features.npz')
    graph=dict(zip(cache['ids'],cache['x']))
    indices={r['id']:json.loads(r['indices']) for r in read('bm25_indices_2000.csv')}
    g=np.stack([graph[q['id']] for q in qs])
    assert np.array_equal(z[:,:,1],[indices[q['id']] for q in qs]) and np.array_equal(z[:,:,2],g[:,:,0])
    rel='neo_perf neo_proc neo_mat neo_property neo_measure neo_structure'.split()
    raw=g[:,:,2:].astype(np.float32)
    hits=raw>0
    aug=hits*np.log(51/(1+hits.sum(1,keepdims=True)))
    more=['local_'+k for k in rel]+['neo_types','both_hops']
    z=np.concatenate((z,raw,aug,hits.sum(2,keepdims=True),
        (hits[:,:,:3].any(2)&hits[:,:,3:].any(2))[:,:,None]),axis=2).astype(np.float32)
    experiment('neo50',qs,z,names+rel+more,dict(card=base,card_neo=base+rel,selected_offline=best,
        offline_neo=best+rel,offline_weighted=best+rel+more),test)
