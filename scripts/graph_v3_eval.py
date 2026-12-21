from scripts.graph_v3_source import *
from scipy.stats import binomtest
import csv,sys
qfile=Path('revision/dense_v3/qwen_last_ranks.npy')
gfile=out/'graph.npz'
qwen=np.load(qfile).astype(np.int32)
graph=dict(np.load(gfile))
lookup={system(s):i for i,s in enumerate(ids)}
assert len(lookup)==len(ids)
gold=np.array([lookup[system(q['gold'])] for q in rows])
assert all(v.shape==(len(rows),1000) for v in [qwen,*graph.values()])
def save(file,data):
    with (out/file).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def fusion(ix,key,weight):
    result=[]
    for i in ix:
        g=graph[key][i]
        g=g[g>=0]
        unique,inv=np.unique(np.concatenate([qwen[i],g]),return_inverse=True)
        weightvec=np.r_[1/(60+np.arange(1,1001)),weight/(60+np.arange(1,len(g)+1))]
        scores=np.bincount(inv,weights=weightvec)
        result.append(unique[np.argsort(-scores,kind='stable')[:1000]])
    return np.array(result)
def ranks(a,y):
    return (a==y[:,None])@np.arange(1,1001)
def hit(r,d):return (r>0)&(r<=d)
def measure(r):
    return dict(hit1=np.mean(r==1),hit10=hit(r,10).mean(),mrr10=np.mean(hit(r,10)/np.maximum(r,1)),
        **{'recall'+str(d):hit(r,d).mean() for d in [50,100,200,500,1000]})
def indices(s):return np.array([i for i,q in enumerate(rows) if q['split']==s])
def select():
    ix=indices('validation')
    table=[]
    for k,v in graph.items():
        for w in [0,.25,.5,1.,2.,4.]:
            a=v[ix] if not w else fusion(ix,k,w)
            table.append(dict(graph=k,weight=w,**measure(ranks(a,gold[ix]))))
    save('validation.csv',table)
    def best(fused):
        return max((t for t in table if bool(t['weight'])==fused),key=lambda t:(t['recall500'],t['recall100'],t['mrr10']))
    choice=dict(graph=best(False),fusion=best(True),qwen=measure(ranks(qwen[ix],gold[ix])),gsha=digest(gfile),qsha=digest(qfile))
    print(choice)
    (out/'choice.json').write_text(json.dumps(choice,indent=2))
def evaluate():
    cfg=json.loads((out/'choice.json').read_text())
    assert digest(gfile)==cfg['gsha'] and digest(qfile)==cfg['qsha']
    chosen=cfg['graph']['graph']
    spec=cfg['fusion']
    fused=fusion(np.arange(len(rows)),spec['graph'],spec['weight'])
    np.save(out/'fusion.npy',fused)
    methods={'qwen':qwen,**graph,'fusion':fused}
    rs={k:ranks(a,gold) for k,a in methods.items()}
    with (qfile.parent/'queries.csv').open(encoding='utf-8-sig') as f:
        old=list(csv.DictReader(f))
    assert len(old)==len(rows) and all(q['gold']==r['gold'] and q['query']==r['query'] and int(r['qwen_last'])==rs['qwen'][i] for i,(q,r) in enumerate(zip(rows,old)))
    for v in methods.values():
        a=np.sort(v,axis=1)
        assert np.all((np.diff(a,axis=1)>0)|(a[:,1:]==-1))
    stats=[]
    pairs=[]
    for split in ['validation','new','retrospective','legacy_extra']:
        ix=indices(split)
        for k,r in rs.items():
            stats.append(dict(split=split,method=k,n=len(ix),**measure(r[ix])))
            print(split,k,*[round(stats[-1][c],4) for c in ('hit10','mrr10','recall100','recall500')])
        for d in [10,100,500,1000]:
            q,g,h=[hit(rs[k][ix],d) for k in ('qwen',chosen,'fusion')]
            for name,b in [('qwen',q),(chosen,g)]:
                w=int(sum(h&~b))
                l=int(sum(b&~h))
                pairs.append(dict(split=split,depth=d,reference=name,qwen=sum(q),graph=sum(g),fusion=sum(h),
                    only_qwen=sum(q&~g),only_graph=sum(g&~q),both=sum(g&q),neither=sum(~q&~g),wins=w,losses=l,
                    p=binomtest(w,w+l).pvalue if w+l else 1))
    save('metrics.csv',stats)
    save('paired.csv',pairs)
    save('queries.csv',[dict(**q,**{k:r[i] for k,r in rs.items()},fusion_top=ids[fused[i,0]]) for i,q in enumerate(rows)])
if __name__=='__main__':
    if '--test' in sys.argv:evaluate()
    else:select()
