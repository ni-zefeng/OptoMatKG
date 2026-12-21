"""Two label-free controls for exact phrase reuse and degree bias."""
import json
import re
import csv
from pathlib import Path
import numpy as np
from scripts.check_revision_systems import system,OUT
from scripts.run_revision_noise import ranks
from scripts.paired_graph_checks import delta
from kg.system_ranker import canonical


def bigrams(t):
    a=canonical(t).split()
    return set(zip(a,a[1:]))


def main():
    cases=json.loads((OUT/'query_manifest.json').read_text(encoding='utf8'))[:2000]
    ids={i for c in cases for i in c[4]}
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        cards={i:json.loads(line) for i,line in enumerate(f) if i in ids}
    data=np.load(OUT/'graph_features.npz')
    assert list(data['ids'])==[c[1] for c in cases]
    target,fields,perf,proc,mat,prop,meas,struct=data['x'].transpose(2,0,1)
    big=np.zeros_like(fields)
    literal=np.zeros_like(fields)
    for j,c in enumerate(cases):
        text=c[2]
        words=bigrams(text)
        query=' '+canonical(text)+' '
        for k,i in enumerate(c[4]):
            doc=cards[i]['text']
            big[j,k]=len(words&bigrams(doc))
            labels=set()
            for part in doc.split('|'):
                field,sep,values=part.strip().partition(':')
                if sep:
                    for fragment in re.split('[,;]',values):
                        token=canonical(fragment.partition(':')[0])
                        if len(token)>=3 and ' '+token+' ' in query:
                            labels.add(token)
            literal[j,k]=len(labels)
    ref=ranks(fields,target)
    variants={'BM25':np.zeros_like(fields),'bigrams':big,'all_card_labels':literal,'fields':fields,
              'graph':fields+.5*(mat+prop+meas+struct)}
    trials={k:ranks(b,target) for k,b in variants.items()}
    raw=trials['BM25']
    summary={}
    text=np.array([canonical(c[2]) for c in cases])
    for name,s in [('main',slice(None)),('first500',slice(500)),('later1500',slice(500,None))]:
        results={}
        for key,arr in trials.items():
            subset=arr[s]
            results[key]=dict(hits=int(sum(subset>0)),mrr=float(((subset>0)/subset.clip(1)).mean()),field_diff=delta(ref[s],subset,text[s]))
        summary[name]=results
        print(name,[(k,r['hits'],round(r['mrr'],4)) for k,r in results.items()])
    diagnostics={}
    for j,k in enumerate(['first500','later1500']):
        s=slice(500) if not j else slice(500,None)
        in_pool=target[s].sum(1)>0
        g=(fields[s]*target[s]).sum(1)
        maxed=fields[s].max(1)==g
        diagnostics[k]=dict(in_pool=int(sum(in_pool)),no_exact_field=int(sum(in_pool&(g==0))),
                         best_or_tied=int(sum(in_pool&maxed)),gains=int(sum((ref[s]>0)&(raw[s]==0))),
                         maxed_gains=int(sum(maxed&(ref[s]>0)&(raw[s]==0))))
    print(diagnostics)
    summary['diagnostics']=diagnostics
    (OUT/'phrase_controls.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    with (OUT/'phrase_ranks.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id',*trials])
        w.writerows(zip(data['ids'],*trials.values()))

if __name__=='__main__':
    main()
