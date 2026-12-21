import argparse,os,hashlib,datetime,json,urllib.request,re
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("file",type=Path)
p.add_argument("--send",action="store_true")
p.add_argument("--model",default="qwen-plus")
a=p.parse_args()
q=json.loads(a.file.read_text(encoding="utf-8-sig"))["query"]
assert isinstance(q,str) and q.strip()
prompt=Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8-sig")
sha=lambda x:hashlib.sha256(x.encode()).hexdigest()
meta=dict(protocol="R1_reconstructed",requested_model=a.model,text_chars=len(q),text_sha256=sha(q),prompt_sha256=sha(prompt),temperature=0)
print(meta)
if not a.send:raise SystemExit()
base=os.environ["DASHSCOPE_BASE_URL"].rstrip("/")
if not re.fullmatch(r"https://(?:dashscope(?:-intl)?\.aliyuncs\.com|[\w.-]+\.maas\.aliyuncs\.com)/compatible-mode/v1",base):raise ValueError("Check official endpoint")
data=dict(model=a.model,temperature=0,enable_thinking=False,response_format={"type":"json_object"},messages=[dict(role="system",content=prompt),dict(role="user",content=q)])
req=urllib.request.Request(base+"/chat/completions",json.dumps(data).encode(),{"Authorization":"Bearer "+os.environ["DASHSCOPE_API_KEY"],"Content-Type":"application/json"})
with urllib.request.urlopen(req,timeout=240) as r:res=json.load(r)
c=res["choices"][0]
if c["finish_reason"]!="stop":raise ValueError("Incomplete response")
obj=json.loads(c["message"]["content"])
s=obj["structured_output"]
assert isinstance(s["study_summary"],dict) and isinstance(s["synthesis"],list) and isinstance(s["investigated_systems"],list)
issues=[]
for i,x in enumerate(s["investigated_systems"]):
 if not x.get("system_evidence_quote") or x["system_evidence_quote"] not in q:issues.append([i,"system"])
 for j,m in enumerate(x["performance_metrics"]+[v for comp in x["components"] for v in comp["properties"]]):
  if not m.get("evidence_quote") or m["evidence_quote"] not in q:issues.append([i,j])
meta.update(returned_model=res.get("model"),request_id=res.get("id"),usage=res.get("usage"),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),quote_issues=issues)
with Path(a.file.stem+".R1."+os.urandom(4).hex()+".json").open("x",encoding="utf8") as f:json.dump(dict(metadata=meta,content=obj),f,ensure_ascii=False,indent=2)
