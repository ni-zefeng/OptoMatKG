"""Offline typed system-label graph. No supervision in graph statistics."""
from scripts.holdout_features import ROOT,META,rows,labels,canonical,np,json,digest
from collections import Counter
from itertools import combinations
from math import log
from functools import lru_cache
from pathlib import Path

OUT=Path('revision/rank_v2')
OUT.mkdir(exist_ok=True)
types=['perf','proc','mat','struct']
base='rank score relative unigram bigram performance process material structure'.split()
blocks={'idf':['idf_'+k for k in types],
        'joint':['types_hit','perf_proc','mat_proc','mat_perf','pair_rarity'],
        'soft':['partial_'+k for k in types]+['coverage','precision'],
        'neighbor':['neighbor_mass','neighbor_max']}
def candidates():
    a=np.load(ROOT/'features.npy')
    x=np.stack([g[:100] for g in np.split(a,np.flatnonzero(np.diff(a[:,0]))+1)])
    assert x.shape==(len(rows),100,13) and np.all(x[:,:,0]==np.arange(len(rows))[:,None])
    return x

class LabelGraph:
    def __init__(self):
        self.docs=[]
        self.ids=[]
        self.df=Counter()
        self.tokens=Counter()
        self.pair=Counter()
        with META.open(encoding='utf8') as f:
            for line in f:
                c=json.loads(line)
                self.ids.append(c['sys_id'])
                edges=tuple((t,s) for t,group in enumerate(labels(c['text'])) for s in sorted(group))
                self.docs.append(edges)
                self.df.update(edges)
                self.tokens.update({w for _,s in edges for w in s.split()})
                self.pair.update((a,b) for a,b in combinations(edges,2) if a[0]!=b[0])
        n=len(self.docs)
        self.idf={e:log((n+1)/(v+1)) for e,v in self.df.items()}
        self.weights={w:log((n+1)/(v+1)) for w,v in self.tokens.items()}

    @lru_cache(80000)
    def words(self,s):
        return frozenset(s.split())

    def features(self,query,idx):
        text=' '+canonical(query)+' '
        qw=set(text.split()) & self.weights.keys()
        weight=lambda words:sum(self.weights[w] for w in sorted(words))
        total=weight(qw)
        matched=[]
        mass=Counter()
        for j in idx:
            hits=[e for e in self.docs[j] if ' '+e[1]+' ' in text]
            matched.append(hits)
            for e in hits:mass[e]+=self.idf[e]
        result=[]
        for j,hits in zip(idx,matched):
            exact=[0.]*4
            soft=[0.]*4
            doc=set()
            for e in hits:exact[e[0]]+=self.idf[e]
            for t,s in self.docs[j]:
                w=self.words(s)
                doc.update(w)
                common=w & qw
                if common:soft[t]=max(soft[t],weight(common)/max(weight(w),1e-8))
            rare=max((log((len(self.docs)+1)/(self.pair[a,b]+1)) for a,b in combinations(hits,2) if a[0]!=b[0]),default=0.)
            p,r,m,_=exact
            cross=[sum(v>0 for v in exact),min(p,r),min(m,r),min(m,p),rare]
            share=weight(qw & doc)
            # Support from other candidates sharing the matched typed neighbor.
            support=[(mass[e]-self.idf[e])/self.df[e] for e in hits]
            result.append(exact+cross+soft+[share/max(total,1e-8),share/max(weight(doc),1e-8),sum(support),max(support,default=0.)])
        return result

if __name__=='__main__':
    x=candidates()
    graph=LabelGraph()
    stats=dict(systems=len(graph.docs),labels=len(graph.df),edges=sum(graph.df.values()),pairs=len(graph.pair),
               source=digest(META),candidates=digest(ROOT/'features.npy'),blocks=blocks)
    print(stats,flush=True)
    data=np.array([graph.features(q['query'],g[:,1].astype(int)) for q,g in zip(rows,x)],np.float32)
    assert np.isfinite(data).all()
    np.save(OUT/'signals.npy',data)
    stats['signals']=digest(OUT/'signals.npy')
    (OUT/'graph.json').write_text(json.dumps(stats,indent=2))
