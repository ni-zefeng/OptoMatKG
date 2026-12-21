"""Score the frozen Top100 models at 500. Reuse original BM25 ordering."""
from scripts.rank_v2_eval import *
from collections import defaultdict
from scripts.holdout_features import pairs,labels
from time import perf_counter

class Reranker:
    def __init__(self):
        self.graph=LabelGraph()
        config=json.loads((OUT/'offline100_selection.json').read_text())
        self.models={}
        for item in config['results']:
            if item['name'] in ('card',config['selected']):
                path=OUT/('offline100_'+item['name']+'.txt')
                assert digest(path)==item['sha256']
                self.models[item['name']]=lgb.Booster(model_file=str(path))
        self.selected=config['selected']
        self.names=base+sum(blocks.values(),[])

    def score(self,query,idx,original):
        aug=self.graph.features(query,idx)
        data=np.column_stack((original,aug)).astype(np.float32)
        return {name:model.predict(data[:,[self.names.index(f) for f in model.feature_name()]],num_threads=2)
                for name,model in self.models.items()}

    def retrieve(self,query,index,depth=500):
        from scripts.live_graph_benchmark import tokens
        cards,vocab,x=index
        keys=sorted({vocab[t] for t in tokens(query) if t in vocab})
        if not keys:return []
        y=x[keys].sum(axis=0).A1
        ids=np.flatnonzero((y>=np.partition(y,-depth)[-depth])&(y>0))
        idx=ids[np.argsort(-y[ids],kind='stable')[:depth]]
        text=' '+canonical(query)+' '
        words=set(text.split())
        b=pairs(text.split())
        data=[]
        for rank,j in enumerate(idx,1):
            card=cards[j]
            assert card['sys_id']==self.graph.ids[j]
            w=canonical(card['text']).split()
            f=[sum(' '+s+' ' in text for s in group) for group in labels(card['text'])]
            data.append([rank,y[j],y[j]/y[idx[0]],len(words.intersection(w)),len(b & pairs(w)),*f])
        scores=self.score(query,idx,data)[self.selected]
        return [dict(system=self.graph.ids[idx[i]],bm25_rank=int(i+1),score=float(scores[i]))
                for i in np.argsort(-scores,kind='stable')[:10]]

def run():
    engine=Reranker()
    a=np.load(ROOT/'features.npy')
    groups=np.split(a,np.flatnonzero(np.diff(a[:,0]))+1)
    records=[]
    for q,g in zip(rows,groups):
        if q['split'] in ('train','validation'):continue
        d=g[:500]
        idx=d[:,1].astype(int)
        t=perf_counter()
        pred=engine.score(q['query'],idx,d[:,4:])
        times=perf_counter()-t
        record=dict(split=q['split'],id=q['id'],gold=q['gold'],bm25=int(d[:,2]@d[:,4]),seconds=times)
        for name,p in pred.items():
            order=np.argsort(-p,kind='stable')
            record[name]=int(d[order,2]@np.arange(1,len(d)+1))
            record[name+'_top10']=json.dumps([engine.graph.ids[idx[j]] for j in order[:10]])
        records.append(record)
    save('depth500_queries.csv',records)
    with (OUT/'offline100_queries.csv').open(encoding='utf-8-sig') as f:prev=list(csv.DictReader(f))
    prev={(r['split'],r['id']):r for r in prev}
    tab=[]
    for split in ['new','retrospective','legacy_extra']:
        rr=[r for r in records if r['split']==split]
        scores={k+str(d):np.array([int((r if d==500 else prev[split,r['id']])[k]) for r in rr])
                for k in engine.models for d in [100,500]}
        for key,r in scores.items():
            m=metrics(r)
            for ref in ['card100','card500']:
                b=metrics(scores[ref])
                w=int(sum((m>0)&(b==0)))
                l=int(sum((m==0)&(b>0)))
                lo,hi=np.quantile((m-b)[np.random.default_rng(12162026).integers(len(m),size=(10000,len(m)))].mean(1),[.025,.975])
                tab.append(dict(split=split,model=key,n=len(r),pool_hits=sum(r>0),hit1=np.mean(r==1),hit10=np.mean(m>0),mrr10=m.mean(),
                                reference=ref,wins=w,losses=l,p_hit=binomtest(w,w+l).pvalue if w+l else 1,delta_mrr=(m-b).mean(),low=lo,high=hi))
                if ref=='card500':print(split,key,np.mean(m>0),round(m.mean(),5),w,l,round(lo,5),round(hi,5),flush=True)
    save('depth_summary.csv',tab)

if __name__=='__main__':
    if len(sys.argv)>1:
        from scripts.live_graph_benchmark import build
        print(json.dumps(Reranker().retrieve(sys.argv[1],build()),indent=2))
    else:run()
