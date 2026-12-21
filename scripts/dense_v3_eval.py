"""Full corpus dense retrieval. Exact target system. No lexical fusion."""
from scripts.holdout_features import rows,ROOT,META,system,np,json
from pathlib import Path
import csv
from scipy.stats import binomtest
out=Path('revision/dense_v3')
def write(name,data):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
ids=[json.loads(l)['sys_id'] for l in META.open(encoding='utf8')]
lookup={system(k):i for i,k in enumerate(ids)}
assert len(lookup)==len(ids)
target=np.array([lookup[system(r['gold'])] for r in rows])
methods={'e5':np.load(ROOT/'e5_full.npz')['ix']}
for k in ['matbert_mean','matbert_cls','matbert_white','qwen_last']:
    p=out/(k+'_ranks.npy')
    if p.exists():methods[k]=np.load(p)
ranks={}
for k,x in methods.items():
    assert x.shape==(len(rows),1000) and x.min()>=0 and x.max()<len(ids)
    ranks[k]=(x==target[:,None])@np.arange(1,1001)
def mrr(r):return ((r>0)&(r<=10))/np.maximum(1,r)
def indices(split):return [i for i,q in enumerate(rows) if q['split']==split]
val=indices('validation')
best=max(['matbert_mean','matbert_cls'],key=lambda k:mrr(ranks[k][val]).mean())
print('validation choice',best)
report=[]
for split in ['validation','new','retrospective','legacy_extra']:
    ix=indices(split)
    for k,v in ranks.items():
        r=v[ix]
        m=mrr(r)
        b=mrr(ranks[best][ix])
        w=int(sum((m>0)&(b==0)))
        l=int(sum((m==0)&(b>0)))
        p=binomtest(w,w+l).pvalue if w+l else 1
        result=dict(split=split,model=k,n=len(ix),hits10=sum(m>0),hit1=np.mean(r==1),hit10=np.mean(m>0),mrr10=m.mean(),
                    **{'recall'+str(d):np.mean((r>0)&(r<=d)) for d in [50,100,200,500,1000]},reference=best,wins=w,losses=l,p_hit=p)
        report.append(result)
        print(split,k,*[round(result[s],4) for s in ['hit10','mrr10','recall100','recall500','recall1000']],w,l,round(p,6))
write('summary.csv',report)
write('queries.csv',[dict(**r,**{k:v[i] for k,v in ranks.items()},**{k+'_top':ids[v[i,0]] for k,v in methods.items()}) for i,r in enumerate(rows)])

