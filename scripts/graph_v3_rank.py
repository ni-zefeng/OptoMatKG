from scripts.graph_v3_eval import *
import lightgbm as lgb
fused=np.load(out/'fusion.npy')[:,:500]
data=np.load(out/'rerank_features.npz')
x,keep=data['x'],data['keep']
y=(fused==gold[:,None])
names='fusion_rank qwen_rank graph_rank overlap perf proc mat idf_perf idf_proc idf_mat perf_proc mat_proc mat_perf'.split()
params=dict(objective='lambdarank',metric='ndcg',eval_at=[10],learning_rate=.05,num_leaves=15,min_data_in_leaf=30,num_threads=4,deterministic=True,force_col_wise=True,seed=12162026,verbosity=-1)
def train(n):
    def dataset(split,ref=None):
        ix=indices(split)
        ix=ix[y[ix].any(1)]
        mask=keep[ix] if split=='train' else np.ones_like(y[ix])
        assert y[ix][mask].sum()==len(ix)
        print(split,len(ix))
        return lgb.Dataset(np.ascontiguousarray(x[ix][mask][:,:n]),label=y[ix][mask].astype(int),group=mask.sum(1).tolist(),reference=ref,feature_name=names[:n])
    tr=dataset('train')
    return lgb.train(params,tr,300,valid_sets=[dataset('validation',tr)],callbacks=[lgb.early_stopping(25,verbose=False)])
def predict(model,ix):
    a=x[ix].reshape(-1,x.shape[-1])[:,:model.num_feature()]
    scores=model.predict(a,num_threads=4).reshape(len(ix),500)
    order=np.argsort(-scores,axis=1,kind='stable')
    return np.take_along_axis(fused[ix],order,axis=1)
def pos(a,ix):
    return (a==gold[ix,None])@np.arange(1,501)
def pool_metrics(r):
    report=measure(r)
    del report['recall1000']
    return report
if '--test' not in sys.argv:
    ix=indices('validation')
    scores={'fusion':pool_metrics(pos(fused[ix],ix))}
    for k,n in [('rank_only',4),('typed',13)]:
        model=train(n)
        file=out/(k+'.txt')
        model.save_model(str(file))
        scores[k]=dict(**pool_metrics(pos(predict(model,ix),ix)),sha=digest(file),rounds=model.best_iteration)
    best=max(scores,key=lambda k:scores[k]['mrr10'])
    print(best,scores)
    (out/'rerank_choice.json').write_text(json.dumps(dict(selected=best,models=scores,params=params),indent=2))
else:
    cfg=json.loads((out/'rerank_choice.json').read_text())
    ix=np.arange(len(rows))
    methods={'fusion':fused}
    for k in ['rank_only','typed']:
        file=out/(k+'.txt')
        assert digest(file)==cfg['models'][k]['sha']
        methods[k]=predict(lgb.Booster(model_file=str(file)),ix)
        assert np.array_equal(np.sort(methods[k]),np.sort(fused))
    rs={k:pos(v,ix) for k,v in methods.items()}
    table=[]
    for split in ['validation','new','retrospective','legacy_extra']:
        sel=indices(split)
        for k,r in rs.items():
            for ref in ['fusion','rank_only']:
                a,b=hit(r[sel],10),hit(rs[ref][sel],10)
                w,l=int(sum(a&~b)),int(sum(b&~a))
                diff=a/np.maximum(r[sel],1)-b/np.maximum(rs[ref][sel],1)
                lo,hi=np.quantile(diff[np.random.default_rng(12162026).integers(len(sel),size=(10000,len(sel)))].mean(1),[.025,.975])
                table.append(dict(split=split,model=k,n=len(sel),hits10=sum(a),**pool_metrics(r[sel]),ref=ref,wins=w,losses=l,
                    p=binomtest(w,w+l).pvalue if w+l else 1,delta_mrr=diff.mean(),low=lo,high=hi))
                if ref=='fusion':print(split,k,sum(a),round(table[-1]['mrr10'],5),w,l)
    save('rerank_metrics.csv',table)
    save('rerank_queries.csv',[dict(**q,**{k:r[i] for k,r in rs.items()},selected_top=ids[methods[cfg['selected']][i,0]]) for i,q in enumerate(rows)])
    np.save(out/'selected_top10.npy',methods[cfg['selected']][:,:10])

