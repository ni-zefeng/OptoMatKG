"""Score unseen pairs once. Reuse identical cached raw logits."""
from dense_v3 import sha,rows,meta,lock,read,torch,AutoTokenizer,np,sys,json,Path,time,transformers
from transformers import AutoModelForSequenceClassification
out=Path('revision/gte_v5')
prev=Path('revision/rerank_extra')
@torch.inference_mode()
def run():
    spec=json.loads((out/'protocol.json').read_text())
    assert sha(out/'pool.npz')==spec['pool'] and sha(prev/'gte_scores.npy')==spec['gte']
    pool=np.load(out/'pool.npz')
    a=pool['cards']
    cases=rows()
    queries=[cases[i]['query'] for i in pool['ix']]
    cards=[c['text'] for c in read(meta,lock['meta'])]
    folder=prev/'gte'
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    model,info=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float16,output_loading_info=True,reference_compile=False)
    assert not info['missing_keys'],info
    model=model.eval().cuda()
    cfg=json.loads((prev/'gte.json').read_text())
    assert sha(folder/'model.safetensors')==cfg['model'] and sha(folder/'tokenizer.json')==cfg['tokenizer']
    def score(pairs):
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
        return result,sum(lengths>512)
    def block(tag,lo,hi,extra=False):
        file=out/f'{tag}_{lo}.npz'
        if file.exists():return np.load(file)['scores']
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        loc=[]
        pairs=[]
        if extra:
            r=np.empty((hi-lo,depth),np.float32)
            for i in range(lo,hi):
                lut=dict(zip(a[i],full[i]))
                for j,k in enumerate(qwen[i,:depth]):
                    if k in lut:r[i-lo,j]=lut[k]
                    else:
                        pairs.append((queries[i],cards[k]))
                        loc.append((i-lo,j))
        else:pairs=[(queries[i],cards[k]) for i in range(lo,hi) for k in a[i,50:]]
        y,tr=score(pairs) if pairs else ([],0)
        if extra:
            for (i,j),v in zip(loc,y):r[i,j]=v
        else:r=y.reshape(hi-lo,450)
        assert np.isfinite(r).all()
        sec=time.perf_counter()-start
        tmp=file.with_suffix('.tmp.npz')
        np.savez(tmp,scores=r,seconds=sec,n=len(pairs),truncated=tr,peak=torch.cuda.max_memory_allocated())
        tmp.replace(file)
        print(tag,hi,len(pairs),round(sec,1),flush=True)
        return r
    old=np.load(prev/'gte_scores.npy')
    full=np.column_stack([old,np.vstack([block('main',i,min(i+20,len(a))) for i in range(0,len(a),20)])])
    assert full.shape==a.shape
    np.save(out/'scores.npy',full)
    if '--control' in sys.argv:
        choice=json.loads((out/'choice.json').read_text())
        depth=choice['depth']
        qwen=pool['qwen']
        alt=np.vstack([block('dense'+str(depth),i,min(i+20,len(a)),True) for i in range(0,len(a),20)])
        assert alt.shape==(len(a),depth)
        np.save(out/'control.npy',alt)
if __name__=='__main__':run()
