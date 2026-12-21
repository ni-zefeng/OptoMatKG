"""Ablate shared embedding offsets. No relevance feedback or test query centering."""
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer

OUT=Path('revision')


@torch.inference_mode()
def run(name,model_path,folder):
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    net=AutoModel.from_pretrained(model_path,local_files_only=True).eval().cuda()
    def encode(texts,prefix):
        vectors=[]
        for i in range(0,len(texts),16):
            batch=[prefix+s for s in texts[i:i+16]]
            e=tok(batch,return_tensors='pt',padding=True,truncation=True,max_length=512).to('cuda')
            last=net(**e).last_hidden_state
            mask=e.attention_mask.unsqueeze(-1)
            h=(last*mask).sum(1)/mask.sum(1) if name=='e5' else last[:,0,:]
            vectors.append(torch.nn.functional.normalize(h,dim=1))
        return torch.cat(vectors)
    cases=json.loads((OUT/'query_manifest.json').read_text(encoding='utf8'))
    q=encode([r[2] for r in cases],'query: ' if name=='e5' else '')
    root=Path('kg/embeddings')/folder
    x=torch.from_numpy(np.load(root/'embeddings.npy')).cuda()
    sample=np.random.default_rng(42).choice(len(x),64,replace=False)
    with (root/'meta.jsonl').open(encoding='utf8') as f:
        meta=[json.loads(l) for l in f]
    docs=encode([meta[i]['text'] for i in sample],'passage: ' if name=='e5' else '')
    cos=(x[sample]*docs).sum(1).cpu().numpy()
    self_top=(docs@x.T).argmax(1).cpu().numpy()
    summary={'cos_min':float(cos.min()),'cos_mean':float(cos.mean()),'self_top1':int(sum(sample==self_top)),'self_n':len(sample)}
    gold=[v[3].lower().replace('/','') for v in cases]
    keys=[r['sys_id'].lower().replace('/','') for r in meta]
    centroid=x.mean(0)
    means={'document':centroid,'separate':q[:500].mean(0)}
    x=torch.nn.functional.normalize(x-centroid,dim=1)
    ranks={}
    for mode,mu in means.items():
        qs=torch.nn.functional.normalize(q-mu,dim=1)
        pred=[]
        for j in range(0,len(qs),32):
            pred.extend(torch.topk(qs[j:j+32]@x.T,10,dim=1).indices.cpu().tolist())
        ranks[mode]=np.array(pred)
        stats={}
        for k,lo,hi in [('first',0,500),('later',500,2000),('extra',2000,len(cases))]:
            hits=sum(gold[j] in {keys[i] for i in pred[j]} for j in range(lo,hi))
            stats[k]=dict(n=hi-lo,hits=hits,unique_first=len({v[0] for v in pred[lo:hi]}))
        summary[mode]=stats
    (OUT/(name+'_centering.json')).write_text(json.dumps(summary,indent=2),encoding='utf8')
    np.savez_compressed(OUT/(name+'_centering.npz'),**ranks)
    print(name,summary,flush=True)

if __name__=='__main__':
    run('matsci',r'D:\模型\MatSCIBERT','system_index')
    run('e5','e5-base-v2','e5_index')
