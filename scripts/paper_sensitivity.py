from pathlib import Path
import csv,json
from decimal import Decimal
p=Path('revision/paper')
rows=list(csv.DictReader((p/'physics.csv').open(encoding='utf-8-sig')))
tasks=json.loads((p/'tasks.json').read_text())
with (p/'sensitivity.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['tolerance_pp','gate','systems','selected_case','tasks_with_match','available_slots','eligible_pairs'])
 for e in [.1,.5,1,2]:
  for g in ['any','consistent','anchored','joint','joint_light']:
   def keep(r):
    a=int(r['anchors'])==4
    b=abs(float(r['error_pp']))<=e
    return dict(any=True,consistent=b,anchored=a,joint=a and b,joint_light=a and b and int(r['light_all']))[g]
   s=[r for r in rows if keep(r)]
   n=[sum(all(Decimal(r[k])>=Decimal(str(v)) for k,v in zip(['voc','jsc','ff','pce'],t['thresholds'])) for r in s) for t in tasks]
   line=[e,g,len(s),n[20],sum(bool(i) for i in n),sum(min(i,10) for i in n),sum(n)]
   w.writerow(line)
   if e==1 or g=='joint':print(line)
