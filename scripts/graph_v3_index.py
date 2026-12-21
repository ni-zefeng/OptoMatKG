"""Independent retrieval from Neo4j label postings only. No BM25 or card text."""
from scripts.graph_v3_source import *
from collections import defaultdict
from math import log
from array import array
import time
N=len(ids)
def parts(words):
    return set(words)|{' '.join(p) for p in zip(words,words[1:])}
def index():
    info=json.loads((out/'source.json').read_text())
    assert info['meta']==digest(META) and all(digest(f)==info['files'][f.name] for f,_ in chunks())
    postings=defaultdict(lambda:array('i'))
    counts=np.zeros(6,int)
    size=np.zeros((2,N),np.float32)
    for j,groups in enumerate(records()):
        sets=[set(),set()]
        for t,group in enumerate(groups):
            names={canonical(s) for s in group if s}
            for name in sorted(names):
                if len(name)<3 and name not in SHORT_TERMS:continue
                postings[t,name].append(j)
                counts[t]+=1
                sets[int(t>=3)].update(parts(name.split()))
        for h,words in enumerate(sets):
            size[h,j]=len(words)
            for w in words:postings[6+h,w].append(j)
    print('typed edges',counts,'keys',len(postings),flush=True)
    (out/'index.json').write_text(json.dumps(dict(systems=N,edge_counts=counts.tolist(),keys=len(postings))))
    return postings,size
def top(s):
    cut=np.partition(s,-1000)[-1000]
    subset=np.flatnonzero((s>=cut)&(s>0))
    ix=subset[np.argsort(-s[subset],kind='stable')[:1000]]
    return np.pad(ix,(0,1000-len(ix)),constant_values=-1)
def retrieve(query,postings,size):
    words=canonical(query).split()
    labels=sorted({' '.join(words[i:j]) for i in range(len(words)) for j in range(i+1,len(words)+1)})
    features=np.zeros((8,N),np.float32)
    fragments=sorted(parts(words))
    for t in range(8):
        for label in labels if t<6 else fragments:
            hits=postings.get((t,label))
            if hits is None:continue
            ix=np.frombuffer(hits,dtype=np.int32)
            features[t,ix]+=log((N+1)/(1+len(ix)))
    p,r,m=features[:3]
    exact=p+r+m+np.minimum(p,r)
    f=features[6]/(1+size[0]/50)**.5
    extra=features[3]+features[4]+features[5]+.5*features[7]/(1+size[1]/50)**.5
    return [top(s) for s in (exact,exact+.5*f,exact+.5*f+.35*extra)]
if __name__=='__main__':
    postings,size=index()
    result=[]
    for i,q in enumerate(rows):
        result.append(retrieve(q['query'],postings,size))
        if i%500==0:print(i,flush=True)
    np.savez_compressed(out/'graph.npz',**dict(zip(['exact','direct','twohop'],np.array(result,dtype=np.int32).transpose(1,0,2))))
