"""GPU retrieval with the two local frozen indexes, FP32 and stable card ranks."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModel

OUT=Path('revision')


@torch.inference_mode()
def run(name,path,folder):
    cases=json.loads((OUT/'query_manifest.json').read_text(encoding='utf8'))
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModel.from_pretrained(path,local_files_only=True).eval().cuda()
    x=torch.from_numpy(np.load(Path('kg/embeddings')/folder/'embeddings.npy')).cuda()
    ranks=[]
    latency=[]
    for j in range(0,len(cases),32):
        text=[('query: ' if name=='e5' else '')+q[2] for q in cases[j:j+32]]
        t=perf_counter()
        enc=tok(text,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
        last=model(**enc).last_hidden_state
        if name=='e5':
            mask=enc.attention_mask.unsqueeze(-1)
            h=(last*mask).sum(1)/mask.sum(1)
        else:
            h=last[:,0,:]
        scores=torch.nn.functional.normalize(h,dim=1)@x.T
        indices=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:50].cpu().numpy()
        ranks.extend(indices)
        latency.append(perf_counter()-t)
    np.savez_compressed(OUT/(name+'_full.npz'),ix=np.array(ranks),batch_seconds=latency)
    print(name,len(ranks),sum(latency),torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':
    run('e5','e5-base-v2','e5_index')
    run('matsci',r'D:\模型\MatSCIBERT','system_index')
