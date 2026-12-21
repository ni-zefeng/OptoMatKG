from scripts.freeze_holdout import ROOT,META,digest,fields,canonical,system
from scripts.live_graph_benchmark import build,tokens
from kg.system_ranker import SHORT_TERMS
import json,re,numpy as np

lock=json.loads((ROOT/'lock.json').read_text())
assert digest(META)==lock['meta']
rows=[]
for name,h in lock['files'].items():
    assert digest(ROOT/name)==h
    rows.extend(dict(split=name[:-6],**json.loads(l)) for l in (ROOT/name).read_text(encoding='utf8').splitlines())

def pairs(w):
    return set(zip(w,w[1:]))

def labels(text):
    d=fields(text)
    return tuple({s for item in re.split('[,;]',d.get(k,'')) if len(s:=canonical(item.partition(':')[0]))>=3 or s in SHORT_TERMS}
                 for k in ['performance','processes','materials','structures'])

def main():
    cards,vocab,x=build()
    keys=[system(c['sys_id']) for c in cards]
    lab=[labels(c['text']) for c in cards]
    words=[canonical(c['text']).split() for c in cards]
    held={system(r['gold'])[0] for r in rows if r['split']!='train'}
    data=[]
    for i,r in enumerate(rows):
        q=r['query']
        w=canonical(q).split()
        qs=' '+' '.join(w)+' '
        b=pairs(w)
        u=set(w)
        y=x[sorted({vocab[t] for t in tokens(q) if t in vocab})].sum(axis=0).A1
        n=100 if r['split'] in ('train','validation') else 1000
        pool=np.flatnonzero((y>=np.partition(y,-n)[-n])&(y>0))
        idx=pool[np.argsort(-y[pool],kind='stable')[:n]]
        gold=system(r['gold'])
        for rank,j in enumerate(idx,1):
            f=[sum(' '+s+' ' in qs for s in group) for group in lab[j]]
            data.append((i,j,keys[j]==gold,keys[j][0] in held,rank,y[j],y[j]/y[idx[0]],len(u.intersection(words[j])),len(b.intersection(zip(words[j],words[j][1:]))),*f))
        if i%500==0:print(i,flush=True)
    np.save(ROOT/'features.npy',np.asarray(data,np.float32))
    print(len(data))
if __name__=='__main__':main()
