"""Optional neural retrieval and reranking for the released profiles."""
import hashlib
import os
from pathlib import Path
import sys

import lightgbm
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

PREFIX = ("Instruct: Given a materials science query, retrieve the optoelectronic material "
          "system matching the specified materials, processes and performance.\nQuery: ")


class Pipeline:
    def __init__(self,db,path,batch):
        self.batch = batch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.q = os.getenv("OPTOMAT_QWEN","Qwen/Qwen3-Embedding-0.6B")
        self.g = os.getenv("OPTOMAT_GTE","Alibaba-NLP/gte-reranker-modernbert-base")
        self.rank = lightgbm.Booster(model_file=str(Path(__file__).with_name("typed.txt")))
        self.qt = AutoTokenizer.from_pretrained(self.q,padding_side="left")
        self.qm = AutoModel.from_pretrained(self.q,torch_dtype=self.dtype).to(self.device).eval()
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(1048576),b""):
                h.update(chunk)
        h.update((self.q+str(getattr(self.qm.config,"_commit_hash",None))).encode())
        filename = path.with_suffix("."+h.hexdigest()[:16]+".npy")
        n = db.execute("SELECT count(*) FROM doc").fetchone()[0]
        if not filename.exists():
            print("Encoding",n,"profiles on",self.device,file=sys.stderr)
            tmp = filename.with_suffix(".tmp")
            arr = np.lib.format.open_memmap(tmp,mode="w+",dtype="float32",
                                            shape=(n,self.qm.config.hidden_size))
            cursor = db.execute("SELECT profile FROM doc ORDER BY id")
            for i in range(0,n,batch):
                arr[i:i+batch] = self.encode([row[0] for row in cursor.fetchmany(batch)])
                if i%(batch*100)==0:
                    print(i,"/",n,file=sys.stderr)
            del arr
            tmp.replace(filename)
        self.vec = np.load(filename,mmap_mode="r")
        self.gt = AutoTokenizer.from_pretrained(self.g)
        self.gm = AutoModelForSequenceClassification.from_pretrained(
            self.g,torch_dtype=self.dtype).to(self.device).eval()

    @torch.inference_mode()
    def encode(self,texts):
        x = self.qt(texts,return_tensors="pt",padding=True,truncation=True,max_length=512).to(self.device)
        hidden = self.qm(**x).last_hidden_state[:,-1].float()
        return torch.nn.functional.normalize(hidden,dim=-1).cpu().numpy()

    def dense(self,text):
        scores = self.vec @ self.encode([PREFIX+text])[0]
        return np.argsort(-scores,kind="stable")[:1000].tolist()

    @torch.inference_mode()
    def rerank(self,db,text,pool,features):
        order = np.argsort(-self.rank.predict(np.asarray(features,dtype=np.float32)),kind="stable")
        domain = [pool[j] for j in order]
        logits = []
        for i in range(0,len(domain),self.batch):
            profiles = [db.execute("SELECT profile FROM doc WHERE id=?",(j,)).fetchone()[0]
                        for j in domain[i:i+self.batch]]
            ids = self.gt([text]*len(profiles),profiles)["input_ids"]
            ids = [x if len(x)<=512 else x[:511]+x[-1:] for x in ids]
            tokens = self.gt.pad({"input_ids":ids},padding=True,return_tensors="pt").to(self.device)
            logits.extend(self.gm(**tokens).logits.float().reshape(-1).cpu().tolist())
        ranks = np.argsort(np.argsort(-np.asarray(logits),kind="stable"),kind="stable")+1
        scores = .75/(10+ranks)+.25/(11+np.arange(len(domain)))
        return [domain[i] for i in np.argsort(-scores,kind="stable")]

