from pathlib import Path
import csv, json,sys,hashlib,time
sys.path.insert(0,'.experiment_deps/qwen')
import torch,numpy as np
from transformers import AutoModel,AutoTokenizer
sys.path.insert(0,'tests/evaluation')
from metrics import normalize_doi
root=Path('revision/dense_v3');out=Path('revision/fig3_dense');out.mkdir(exist_ok=True)
q=[r for r in csv.DictReader(open(root/'queries.csv',encoding='utf-8-sig')) if r['split']!='train']
meta=Path('kg/embeddings/e5_index/meta.jsonl')
assert hashlib.sha256(meta.read_bytes()).hexdigest()==json.loads((root/'qwen.json').read_text())['meta']
cards=[json.loads(l) for l in meta.open(encoding='utf8')]
def key(s):
 doi,t=s.rsplit('#',1);return normalize_doi(doi),t.lower()
idx={key(r['sys_id']):i for i,r in enumerate(cards)}
assert len(idx)==210619
target=torch.tensor([idx[key(r['gold'])] for r in q],device='cuda')
@torch.inference_mode()
def run(name):
 path=Path('.experiment_deps')/name
 if not (path/'revision.txt').exists():print('missing',name);return
 if (out/(name+'.csv')).exists():return
 bge=name.startswith('bge')
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 model=AutoModel.from_pretrained(path,local_files_only=True,use_safetensors=True).eval().half().cuda()
 def encode(txt):
  enc=tok(txt,truncation=True,max_length=512)
  order=np.argsort([len(x) for x in enc['input_ids']]);vs=[]
  for i in range(0,len(txt),128):
   e=tok.pad([{k:enc[k][j] for k in enc.keys()} for j in order[i:i+128]],padding=True,return_tensors='pt').to('cuda')
   h=model(**e).last_hidden_state
   mask=e.attention_mask.unsqueeze(-1)
   v=h[:,0] if bge else (h.float()*mask).sum(1)/mask.sum(1)
   vs.append(torch.nn.functional.normalize(v.float(),dim=1).half())
  x=torch.cat(vs)[np.argsort(order)]
  assert torch.isfinite(x).all() and (x.norm(dim=1)>0).all()
  return x
 prompt='Represent this sentence for searching relevant passages: ' if bge else ''
 query=encode([prompt+r['query'] for r in q])
 start=time.time();xs=[]
 for j in range(0,len(cards),10000):
  cache=out/f'{name}_{j}.npy'
  if not cache.exists():np.save(cache,encode([r['text'] for r in cards[j:j+10000]]).cpu().numpy())
  xs.append(torch.from_numpy(np.load(cache)).cuda());print(name,j,round(time.time()-start),flush=True)
 x=torch.nn.functional.normalize(torch.cat(xs).float(),dim=1)
 ranks=[]
 for j in range(0,len(q),32):
  score=torch.nn.functional.normalize(query[j:j+32].float(),dim=1)@x.T
  ids=score.argsort(dim=1,descending=True,stable=True)[:,:1000]
  ranks.extend(((ids==target[j:j+32,None]).cpu().numpy()@np.arange(1,1001)).tolist())
 with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
  w=csv.writer(f);w.writerow(['split','id','gold','rank'])
  for r,n in zip(q,ranks):w.writerow([r['split'],r['id'],r['gold'],n])
for name in ['bge-small-en-v1.5','all-MiniLM-L6-v2']:run(name)

