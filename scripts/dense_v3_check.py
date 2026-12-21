from dense_v3 import *
torch.set_num_threads(4)
folder=sys.argv[1]
tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
model=AutoModel.from_pretrained(folder,add_pooling_layer=False,local_files_only=True).eval()
cases=rows()
cards=read(meta,lock['meta'])
indices=[i for i,q in enumerate(cases) if q['split']=='new'][:32]
targets={q['sys_id']:i for i,q in enumerate(cards)}
gold=[targets[cases[i]['gold']] for i in indices]
@torch.inference_mode()
def encode(texts):
    batch=tok(texts,return_tensors='pt',truncation=True,max_length=512,padding=True)
    h=model(**batch).last_hidden_state
    return torch.nn.functional.normalize((h*batch.attention_mask.unsqueeze(-1)).sum(1)).numpy()
q=encode([cases[i]['query'] for i in indices])
g=encode([cards[i]['text'] for i in gold])
saved=np.load(out/'matbert_queries_0.npz')['mean'][indices].astype('f')
x=np.vstack([np.load(out/f'matbert_cards_{j}.npz')['mean'] for j in range(0,len(cards),10000)]).astype('f')
x/=np.linalg.norm(x,axis=1,keepdims=True)
saved/=np.linalg.norm(saved,axis=1,keepdims=True)
pred=np.load(out/'matbert_mean_ranks.npy')[indices,0]
score=q@x.T
ranks=(score>score[np.arange(len(q)),gold,None]).sum(1)+1
report=dict(n=len(q),min_query_cos=float((saved*q).sum(1).min()),min_card_cos=float((g*x[gold]).sum(1).min()),
            cpu_top1_matches=int(((saved@x.T).argmax(1)==pred).sum()),gold_better_than_shifted=int(((q*g).sum(1)>(q*np.roll(g,1,axis=0)).sum(1)).sum()),
            fp32_query_ranks=ranks.tolist(),self_matches=int(((g@x.T).argmax(1)==gold).sum()))
print(report)
(out/'matbert_check.json').write_text(json.dumps(report,indent=2))
