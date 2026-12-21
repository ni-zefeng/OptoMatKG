import csv,json,torch,numpy as np,itertools
from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
from pathlib import Path
p=Path('revision/paper')
solar=[r for r in csv.DictReader(open('revision/raw_audit/solar.csv',encoding='utf-8-sig')) if r['four_pass']]
assert len(solar)==555
cards=[json.loads(l) for l in open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8')]
idx={c['sys_id'].lower():i for i,c in enumerate(cards)}
ix=np.array([idx[r['system'].lower()] for r in solar])
docs=[cards[i]['text'] for i in ix]
criteria=[]
for d in range(1,5):
    for j,t in enumerate([(0.5,10,50,5),(0.6,15,60,8),(0.8,20,70,12),(0.9,22,75,15),(1.0,25,80,20),(1.2,30,85,25)]):
        terms=[f'{k} >= {v} {u}' for k,v,u in zip(['Open circuit voltage','Short circuit current density','Fill factor','Power conversion efficiency'],t,['V','mA/cm2','%','%'])]
        criteria.append(dict(d=d,thresholds=t[:d],query='Find photovoltaic systems satisfying '+', '.join(terms[:d])+'.'))
(p/'tasks.json').write_text(json.dumps(criteria,indent=2))
qs=[c['query'] for c in criteria]
torch.set_grad_enabled(False)
out={'ix':ix}
root=Path('revision/dense_v3')
for key,path in [('e5','e5-base-v2'),('qwen',root/'Qwen3-Embedding-0.6B'),('gte','revision/rerank_extra/gte')]:
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left' if key=='qwen' else 'right')
    if key=='gte':
        model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,reference_compile=False,torch_dtype=torch.float16).eval().cuda()
        scores=[]
        for i,q in enumerate(qs):
            a=[]
            for j in range(0,len(docs),24):
                b=docs[j:j+24]
                batch=tokenizer([q]*len(b),b,padding=True,truncation='only_second',max_length=512,return_tensors='pt').to('cuda')
                a.extend(model(**batch).logits.float().flatten().tolist())
            scores.append(a)
        out[key]=np.array(scores)
    else:
        model=AutoModel.from_pretrained(path,local_files_only=True,torch_dtype=torch.float16 if key=='qwen' else torch.float32).eval().cuda()
        prefix='query: ' if key=='e5' else json.loads((root/'qwen.json').read_text())['instruction']
        b=tokenizer([prefix+q for q in qs],padding=True,return_tensors='pt').to('cuda')
        h=model(**b).last_hidden_state
        if key=='e5':
            v=(h*b.attention_mask.unsqueeze(-1)).sum(1)/b.attention_mask.sum(1,keepdim=True)
            x=np.load('kg/embeddings/e5_index/embeddings.npy',mmap_mode='r')[ix]
        else:
            v=h[:,-1].float()
            x=np.vstack([np.load(root/f'qwen_cards_{i}.npz')['last'] for i in range(0,len(cards),10000)])[ix].astype('f')
        out[key]=torch.nn.functional.normalize(v).cpu().numpy()@(x/np.linalg.norm(x,axis=1,keepdims=True)).T
    del model
    print(key,out[key].shape,flush=True)
    np.savez(p/'pv_scores.npz',**out)
