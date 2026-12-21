"""Extra classification rerankers, identical V4 input pool and length budget."""
from dense_v3 import sha,rows,meta,lock,read,torch,AutoTokenizer,np,sys,json,Path,time,transformers
from transformers import AutoModelForSequenceClassification
src=Path('revision/rerank_v4')
out=Path('revision/rerank_extra')
@torch.inference_mode()
def run(name):
    assert name in ['gte','granite']
    folder=out/name
    spec=json.loads((src/'protocol.json').read_text())
    assert sha(src/'pool.npz')==spec['pool']
    pool=np.load(src/'pool.npz')
    a=pool['cards']
    cases=rows()
    queries=[cases[i]['query'] for i in pool['ix']]
    cards=[c['text'] for c in read(meta,lock['meta'])]
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model,info=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float16,output_loading_info=True,reference_compile=False)
    assert not info['missing_keys'],info
    model=model.eval().cuda()
    config=dict(model=sha(folder/'model.safetensors'),tokenizer=sha(folder/'tokenizer.json'),pool=spec['pool'],
      torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),batch=24,script=sha(Path(__file__)))
    stamp=out/(name+'.json')
    if stamp.exists():assert config==json.loads(stamp.read_text())
    stamp.write_text(json.dumps(config,indent=2))
    files=[]
    for off in range(0,len(a),50):
        file=out/f'{name}_{off}.npz'
        files.append(file)
        if file.exists():continue
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        pairs=[(queries[i],cards[j]) for i in range(off,min(off+50,len(a))) for j in a[i]]
        seq=tok([u for u,d in pairs],[d for u,d in pairs])['input_ids']
        lengths=np.array(list(map(len,seq)))
        seq=[s if len(s)<=512 else s[:511]+[s[-1]] for s in seq]
        order=np.argsort(lengths,kind='stable')
        result=np.empty(len(seq),dtype='f')
        for j in range(0,len(order),24):
            ix=order[j:j+24]
            batch=tok.pad(dict(input_ids=[seq[i] for i in ix]),padding=True,return_tensors='pt').to('cuda')
            result[ix]=model(**batch).logits.float().flatten().cpu().numpy()
        assert np.isfinite(result).all()
        t=time.perf_counter()-start
        temp=file.with_suffix('.tmp.npz')
        np.savez(temp,scores=result.reshape(-1,50),seconds=t,peak=torch.cuda.max_memory_allocated(),truncated=sum(lengths>512))
        temp.replace(file)
        print(name,off+len(pairs)//50,round(t,1),round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
    full=np.vstack([np.load(f)['scores'] for f in files])
    assert full.shape==a.shape
    np.save(out/(name+'_scores.npy'),full)
if __name__=='__main__':run(sys.argv[1])
