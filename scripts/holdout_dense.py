from scripts.gpu_revision_dense import *
OUT=Path('revision/holdout_v1')


@torch.inference_mode()
def run(name,path,folder):
    cases=[json.loads(l) for file in json.loads((OUT/'lock.json').read_text())['files'] for l in (OUT/file).read_text(encoding='utf8').splitlines()]
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModel.from_pretrained(path,local_files_only=True).eval().cuda()
    x=torch.from_numpy(np.load(Path('kg/embeddings')/folder/'embeddings.npy')).cuda()
    ranks=[]
    latency=[]
    for j in range(0,len(cases),32):
        text=[('query: ' if name=='e5' else '')+q['query'] for q in cases[j:j+32]]
        t=perf_counter()
        enc=tok(text,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
        last=model(**enc).last_hidden_state
        if name=='e5':
            mask=enc.attention_mask.unsqueeze(-1)
            h=(last*mask).sum(1)/mask.sum(1)
        else:
            h=last[:,0,:]
        scores=torch.nn.functional.normalize(h,dim=1)@x.T
        indices=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:1000].cpu().numpy()
        ranks.extend(indices)
        latency.append(perf_counter()-t)
    np.savez_compressed(OUT/(name+'_full.npz'),ix=np.array(ranks),batch_seconds=latency)
    print(name,len(ranks),sum(latency),torch.cuda.max_memory_allocated(),flush=True)


run('e5','e5-base-v2','e5_index')
