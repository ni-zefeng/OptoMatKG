"""Card identity, document centroid and retrieval hubness diagnostic, without model changes."""
import json
import numpy as np
from pathlib import Path
from collections import Counter

ROOT=Path('kg/embeddings')
OUT=Path('revision')


def main():
    report={}
    with open(ROOT/'e5_index'/'meta.jsonl',encoding='utf8') as f:
        meta=[json.loads(l) for l in f]
    for name,folder in [('matsci','system_index'),('e5','e5_index')]:
        x=np.load(ROOT/folder/'embeddings.npy',mmap_mode='r')
        ix=np.load(OUT/f'{name}_full.npz')['ix']
        mean=x.mean(axis=0,dtype=np.float64).astype(np.float32)
        rng=np.random.default_rng(2026)
        pairs=rng.integers(0,len(x),size=(20000,2))
        sample=rng.choice(len(x),size=256,replace=False)
        norms=np.linalg.norm(x[sample],axis=1)
        dots=(x[pairs[:,0]]*x[pairs[:,1]]).sum(1)
        top=[]
        for j in range(0,len(sample),32):
            scores=x[sample[j:j+32]]@x.T
            top.extend(scores.argmax(1).tolist())
        result=dict(mean_vector_norm=float(np.linalg.norm(mean)),norm_range=[float(norms.min()),float(norms.max())],
            random_dot_percentiles=np.percentile(dots,[5,50,95]).tolist(),
            self_top1=sum(int(i==t) for i,t in zip(sample,top)),self_n=len(sample))
        for k,a in [('main',ix[:2000]),('extra',ix[2000:])]:
            counts=Counter(int(i) for i in a[:,0])
            result[k]=dict(n=len(a),unique_first=len(counts),unique_top10=len(np.unique(a[:,:10])),
                most_common=[dict(index=i,count=n,sys_id=meta[i]['sys_id'],text_length=len(meta[i]['text'])) for i,n in counts.most_common(5)])
        report[name]=result
        print(name,result['self_top1'],result['random_dot_percentiles'],result['main']['most_common'][0])
    (OUT/'index_diagnostics.json').write_text(json.dumps(report,indent=2),encoding='utf8')

if __name__=='__main__':
    main()
