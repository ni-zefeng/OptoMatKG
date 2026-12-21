import scripts.rank_v2_eval as ev
from scripts.rank_v2_graph import *
import csv
ev.OUT=Path('revision/neo100')
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
data=read(ev.OUT/'neo100_queries.csv')
prior=read(OUT/'offline100_queries.csv')
assert len(data)==len(prior)==957
assert all((r['split'],r['id'],r['card'],r['selected_offline'])==(p['split'],p['id'],p['card'],p['all']) for r,p in zip(data,prior))
table=[]
a=np.load(ev.OUT/'relations.npy')
for split in ['new','retrospective','legacy_extra']:
    subset=[r for r in data if r['split']==split]
    ix=[i for i,r in enumerate(rows) if r['split']==split]
    print(split,'query coverage',np.any(a[ix]>0,axis=1).sum(0))
    def score(k):return ev.metrics(np.array([int(r[k]) for r in subset]))
    b=score('selected_offline')
    for k in ['card','selected_offline','one','two','offline_neo','weighted']:
        m=score(k)
        w=int(sum((m>0)&(b==0)))
        l=int(sum((m==0)&(b>0)))
        lo,hi=np.quantile((m-b)[np.random.default_rng(12162026).integers(len(m),size=(10000,len(m)))].mean(1),[.025,.975])
        p=ev.binomtest(w,w+l).pvalue if w+l else 1
        table.append(dict(split=split,model=k,hits=sum(m>0),hit10=np.mean(m>0),mrr10=m.mean(),wins=w,losses=l,p=p,delta_mrr=(m-b).mean(),low=lo,high=hi))
        print(k,sum(m>0),round(m.mean(),5),w,l,round(p,4),round(lo,4),round(hi,4))
ev.save('paired_vs_v2.csv',table)
