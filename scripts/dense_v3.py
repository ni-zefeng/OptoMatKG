import torch, numpy as np, json, sys, hashlib, time
from pathlib import Path
from transformers import AutoTokenizer,AutoModel
import transformers
out=Path('revision/dense_v3')
out.mkdir(exist_ok=True)
root=Path('revision/holdout_v1')
meta=Path('kg/embeddings/e5_index/meta.jsonl')
lock=json.loads((root/'lock.json').read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for piece in iter(lambda:f.read(2**20),b''):h.update(piece)
    return h.hexdigest()
def read(p,digest):
    assert sha(p)==digest
    return [json.loads(l) for l in p.read_text(encoding='utf8').splitlines()]
def rows():
    return [dict(split=f[:-6],**q) for f,h in lock['files'].items() for q in read(root/f,h)]
@torch.inference_mode()
def run(name,folder):
    bert=name=='matbert'
    folder=Path(folder)
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    tok.padding_side='right' if bert else 'left'
    model,info=AutoModel.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float16,output_loading_info=True,**({'add_pooling_layer':False} if bert else {}))
    assert not info['missing_keys'],info
    model=model.eval().cuda()
    methods=['mean','cls'] if bert else ['last']
    instruction='Instruct: Given a materials science query, retrieve the optoelectronic material system matching the specified materials, processes and performance.\nQuery: '
    cfg=dict(name=name,model=sha(folder/'model.safetensors'),meta=lock['meta'],transformers=transformers.__version__,torch=torch.__version__,methods=methods,instruction='' if bert else instruction)
    prev=out/(name+'.json')
    if prev.exists():assert json.loads(prev.read_text())==cfg
    prev.write_text(json.dumps(cfg,indent=2))
    start=time.time()
    for role,text in [('queries',[('' if bert else instruction)+r['query'] for r in rows()]),('cards',[r['text'] for r in read(meta,lock['meta'])])]:
        for off in range(0,len(text),10000):
            file=out/f'{name}_{role}_{off}.npz'
            if file.exists():continue
            part=text[off:off+10000]
            enc=tok(part,truncation=True,max_length=512)
            order=np.argsort([len(x) for x in enc['input_ids']])
            result={k:[] for k in methods}
            bs=64 if bert else 32
            for j in range(0,len(order),bs):
                ids=order[j:j+bs]
                batch=tok.pad({k:[v[i] for i in ids] for k,v in enc.items()},padding=True,return_tensors='pt').to('cuda')
                h=model(**batch,**({} if bert else {'use_cache':False})).last_hidden_state
                if bert:
                    mask=batch.attention_mask.unsqueeze(-1)
                    vectors={'mean':(h*mask).sum(1,dtype=torch.float32)/mask.sum(1),'cls':h[:,0]}
                else:vectors={'last':h[:,-1]}
                for k,v in vectors.items():
                    result[k].append(torch.nn.functional.normalize(v.float(),dim=1).half().cpu().numpy())
            tmp=file.with_suffix('.tmp.npz')
            data={k:np.vstack(v)[np.argsort(order)] for k,v in result.items()}
            assert all(np.isfinite(v).all() for v in data.values())
            np.savez(tmp,**data)
            tmp.replace(file)
            print(name,role,off+len(part),round(time.time()-start,1),flush=True)
    del model
    torch.cuda.empty_cache()
    for k in methods:
        q=torch.from_numpy(np.load(out/f'{name}_queries_0.npz')[k]).cuda().float()
        x=torch.from_numpy(np.vstack([np.load(out/f'{name}_cards_{j}.npz')[k] for j in range(0,len(text),10000)])).cuda().float()
        x=torch.nn.functional.normalize(x)
        ranks=[]
        for chunk in q.split(32):
            scores=torch.nn.functional.normalize(chunk)@x.T
            ranks.append(torch.argsort(scores,dim=1,descending=True,stable=True)[:,:1000].cpu().numpy())
        np.save(out/f'{name}_{k}_ranks.npy',np.vstack(ranks))
        del x
if __name__=='__main__':run(*sys.argv[1:])



