"""Controlled reranking on the same 500 candidates. No BM25 features or ranks."""
from scripts.graph_v3_eval import *
from collections import Counter
from math import log
def labelset(groups):
    return [(t,v) for t,group in enumerate(groups[:3]) for v in sorted({canonical(s) for s in group if s}) if len(v)>=3 or v in SHORT_TERMS]
def build():
    docs=[labelset(r) for r in records()]
    freq=Counter(e for doc in docs for e in doc)
    weight={e:log((len(ids)+1)/(n+1)) for e,n in freq.items()}
    fused=np.load(out/'fusion.npy')[:,:500]
    direct=graph['direct']
    held={system(r['gold'])[0] for r in rows if r['split']!='train'}
    keep=np.array([system(s)[0] not in held for s in ids])
    values=np.zeros((len(rows),500,13),np.float32)
    for i,(q,candidates) in enumerate(zip(rows,fused)):
        text=' '+canonical(q['query'])+' '
        a={v:j for j,v in enumerate(qwen[i],1)}
        b={v:j for j,v in enumerate(direct[i],1) if v>=0}
        for j,v in enumerate(candidates):
            count=[0]*3
            score=[0.]*3
            for e in docs[v]:
                if ' '+e[1]+' ' in text:
                    count[e[0]]+=1
                    score[e[0]]+=weight[e]
            p,r,m=score
            values[i,j]=[j+1,a.get(v,1001),b.get(v,1001),int(v in a and v in b),*count,*score,min(p,r),min(m,r),min(m,p)]
    np.savez(out/'rerank_features.npz',x=values,keep=keep[fused])
if __name__=='__main__':build()
