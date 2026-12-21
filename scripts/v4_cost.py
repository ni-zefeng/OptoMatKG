"""Post hoc cost ablation. Select two-way mixtures on validation only."""
from scripts.v4_eval import *
ix=indices('validation')
table=[dict(v3=a,bge=b,qwen=c,**metrics(result(ix,(a,b,c))[0])) for a,b,c in grid]
weights=json.loads(choice.read_text())['weights']
report=[]
for name,col in [('v3_bge','qwen'),('v3_qwen','bge'),('bge_qwen','v3')]:
    sub=[r for r in table if not r[col]]
    best=max(sub,key=lambda r:(r['mrr10'],r['hit10']))
    w=[best[k] for k in ['v3','bge','qwen']]
    for split in ['validation','new','retrospective','legacy_extra']:
        ix=indices(split)
        ref=result(ix,weights)[0]
        r=result(ix,w)[0]
        report.append(dict(method=name,split=split,v3=w[0],bge=w[1],qwen=w[2],**metrics(r),**compare(ref,r)))
        print(name,split,w,sum((r>0)&(r<=10)),round(metrics(r)['mrr10'],5))
write('cost_ablation.csv',report)

