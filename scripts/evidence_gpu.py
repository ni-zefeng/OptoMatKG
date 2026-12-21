from pair_design import *
out=Path('revision/evidence_rank')
import sys,time
sys.path.insert(0,'.experiment_deps/qwen')
import torch,numpy as np
from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
assert sha(out/'cases.csv')==json.loads((out/'lock.json').read_text())['sha']
qs=list(dict.fromkeys(r['query'] for r in load(out/'cases.csv')))
F=torch.nn.functional
@torch.inference_mode()
def dense():
 base=Path('revision/dense_v3');folder=base/'Qwen3-Embedding-0.6B'
 cfg=json.loads((base/'qwen.json').read_text())
 assert sha(folder/'model.safetensors')==cfg['model']
 tok=AutoTokenizer.from_pretrained(folder,local_files_only=True);tok.padding_side='left'
 model=AutoModel.from_pretrained(folder,torch_dtype=torch.float16,local_files_only=True).eval().cuda()
 z=[]
 for j in range(0,len(qs),32):
  e=tok([cfg['instruction']+q for q in qs[j:j+32]],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
  z.append(F.normalize(model(**e,use_cache=False).last_hidden_state[:,-1].float(),dim=1).half())
 del model
 torch.cuda.empty_cache()
 x=torch.from_numpy(np.vstack([np.load(base/f'qwen_cards_{j}.npz')['last'] for j in range(0,210619,10000)]))
 x=F.normalize(x.float(),dim=1).cuda()
 result=[]
 for h in z:
  scores=F.normalize(h.float(),dim=1)@x.T
  assert torch.isfinite(scores).all()
  result.append(torch.argsort(scores,descending=True,dim=1,stable=True)[:,:1000].cpu().numpy())
 np.save(out/'dense.npy',np.vstack(result));print('dense',len(qs),flush=True)
if not (out/'dense.npy').exists():dense()
if '--dense-only' in sys.argv:sys.exit(0)
@torch.inference_mode()
def gte():
 base=Path('revision/rerank_extra');folder=base/'gte';cfg=json.loads((base/'gte.json').read_text())
 assert sha(folder/'model.safetensors')==cfg['model'] and sha(folder/'tokenizer.json')==cfg['tokenizer']
 tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
 model,info=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float16,output_loading_info=True,reference_compile=False)
 assert not info['missing_keys']
 model=model.eval().cuda()
 docs=[json.loads(l)['text'] for l in meta.open(encoding='utf8')]
 dens=np.load(out/'dense.npy')[:,:500]
 for off in range(0,len(qs),20):
  file=out/f'gte_{off}.npz'
  if file.exists():continue
  t=time.time()
  cards=np.load(out/f'pool_{off}.npz')['ltr'];a=dens[off:off+len(cards)]
  both=np.concatenate((cards,a),axis=1)
  unique,inv=np.unique((both+np.arange(len(cards))[:,None]*len(docs)).ravel(),return_inverse=True)
  seq=tok([qs[off+k//len(docs)] for k in unique],[docs[k%len(docs)] for k in unique])['input_ids']
  lengths=np.array(list(map(len,seq)));seq=[s if len(s)<=512 else s[:511]+[s[-1]] for s in seq]
  order=np.argsort(lengths,kind='stable');scores=np.empty(len(seq),np.float32)
  j=0
  while j<len(order):
   bs=64 if lengths[order[min(j+63,len(order)-1)]]<=256 else 32
   ix=order[j:j+bs];j+=bs
   batch=tok.pad(dict(input_ids=[seq[i] for i in ix]),padding=True,return_tensors='pt').to('cuda')
   scores[ix]=model(**batch).logits.float().flatten().cpu().numpy()
  assert np.isfinite(scores).all()
  tmp=file.with_suffix('.tmp.npz')
  np.savez(tmp,scores=scores[inv].reshape(both.shape),n=len(seq),seconds=time.time()-t,truncated=(lengths>512).sum())
  tmp.replace(file)
  print(off,len(seq),round(time.time()-t,2),flush=True)
gte()


