"""Show the original list and a separate, explicitly labelled screening list."""
from pair_design import *
import sys,argparse
sys.path.insert(0,'.')
from kg.pv_evidence_rank import Record,MISSING,rerank
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--split',choices=['diagnostic','new'],default='new')
p.add_argument('--qid',type=int,default=0)
p.add_argument('--model',choices=['Qwen3 + GTE','OptoMatKG'],default='OptoMatKG')
args=p.parse_args()
folder=Path('revision/evidence_rank')
data=np.load(folder/f'{args.split}_candidates.npz')
where=np.flatnonzero(data['qid']==args.qid)
if len(where)!=1:p.error('Choose a performance-only qid in the selected cohort')
row=next(r for r in load((folder if args.split=='new' else out)/'cases.csv') if int(r['qid'])==args.qid)
ids=[json.loads(l)['sys_id'] for l in meta.open(encoding='utf8')]
a=[ids[i] for i in data[args.model][where[0]]]
records={r['system']:Record.from_row(r) for r in load('revision/raw_audit/solar.csv')}
v,j=D(row['vmin']),D(row['jmin'])
print(row['query'])
print('Original source ranking:',*a[:10],sep='\n')
print('Screening: threshold matches in top ten. Residual assumes 100 mW/cm2.')
n=0
for s in rerank(a,records,v,j)[:10]:
 r=records.get(s,MISSING)
 if r.status(v,j)!='pass':continue
 print(s,'Voc:',r.voc,'Jsc:',r.jsc,'both localized:',r.located,'consistency:',r.physical)
 n+=1
if not n:print('No qualifying record in this pool.')
