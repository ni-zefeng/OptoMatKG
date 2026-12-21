"""Additional diagnostic, unsupervised whitening fitted only on card vectors."""
from pathlib import Path
import numpy as np
out=Path('revision/dense_v3')
x=np.vstack([np.load(out/f'matbert_cards_{j}.npz')['mean'] for j in range(0,210619,10000)]).astype('f')
q=np.load(out/'matbert_queries_0.npz')['mean'].astype('f')
mu=x.mean(0)
x-=mu
q-=mu
values,U=np.linalg.eigh(x.T@x/len(x))
print('first 10 variance share',values[-10:].sum()/values.sum())
W=U/np.sqrt(values.clip(min=1.e-6))
np.savez(out/'whitening.npz',mu=mu,W=W)
def project(v):
    z=v@W
    return z/np.linalg.norm(z,axis=1,keepdims=True)
x=project(x)
q=project(q)
result=[]
for i in range(0,len(q),32):
    scores=q[i:i+32]@x.T
    for r in scores:
        ids=np.flatnonzero(r>=np.partition(r,-1000)[-1000])
        result.append(ids[np.argsort(-r[ids],kind='stable')[:1000]])
np.save(out/'matbert_white_ranks.npy',np.stack(result))
