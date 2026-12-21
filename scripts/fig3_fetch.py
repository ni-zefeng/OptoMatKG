import requests, pathlib,hashlib
for repo in ['BAAI/bge-small-en-v1.5','sentence-transformers/all-MiniLM-L6-v2']:
 d=pathlib.Path('.experiment_deps')/repo.split('/')[-1];d.mkdir(exist_ok=True)
 try:
  r=requests.get('https://huggingface.co/api/models/'+repo+'?blobs=true',timeout=25);r.raise_for_status();m=r.json()
  for name in ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','model.safetensors']:
   f=next((s for s in m['siblings'] if s['rfilename']==name),None)
   if not f:continue
   p=d/name
   if not p.exists():
    res=requests.get('https://huggingface.co/'+repo+'/resolve/'+m['sha']+'/'+name,timeout=90);res.raise_for_status()
    if 'lfs' in f:assert hashlib.sha256(res.content).hexdigest()==f['lfs']['sha256']
    p.write_bytes(res.content)
  (d/'revision.txt').write_text(m['sha']);print(repo,'ready',flush=True)
 except Exception as e: print(repo,str(e)[:100],flush=True)
