from pathlib import Path
import csv,zipfile,runpy
from openpyxl import Workbook,load_workbook
from openpyxl.styles import PatternFill,Font
p=Path('revision/paper')
v=p.parent/'gte_v5'
def trim(src,dest,drop):
 with src.open(encoding='utf-8-sig') as f,(p/dest).open('w',newline='',encoding='utf-8-sig') as g:
  r=csv.DictReader(f)
  w=csv.DictWriter(g,[k for k in r.fieldnames if k not in drop and not k.endswith('_remark')],extrasaction='ignore')
  w.writeheader()
  w.writerows(r)
trim(p/'physics.csv','derived.csv',['method_text','light_excerpt'])
trim(v/'queries.csv','ranks.csv',['query','top10'])
runpy.run_path('scripts/paper_verify.py')
wb=Workbook()
wb.remove(wb.active)
files=[v/(n+'.csv') for n in ['metrics','primary','ablation','validation']]+[p/(n+'.csv') for n in ['screen_stats','physics_stats','sensitivity','screening','derived','ranks']]+[p.parent/'science_audit/complete_pairs.csv']
for path in files+[p/'priority.csv']:
 ws=wb.create_sheet(path.stem)
 with path.open(encoding='utf-8-sig') as f:
  for i,row in enumerate(csv.reader(f)):
   for j,x in enumerate(row,1):
    if i:
     try:x=int(x) if x.isdigit() else float(x)
     except ValueError:pass
    cell=ws.cell(i+1,j,x)
    if cell.data_type=='f':cell.data_type='s'
    if not i:
     cell.fill=PatternFill('solid',fgColor='164965')
     cell.font=Font(bold=True,color='FFFFFF')
     ws.column_dimensions[cell.column_letter].width=38 if x in ['system','gold','query','method','model','doi'] else max(15,len(x)+4)
 ws.freeze_panes='B2'
 ws.auto_filter.ref=ws.dimensions
wb.save(p/'Results.xlsx')
assert load_workbook(p/'Results.xlsx',read_only=True)['priority'].max_row==34
with zipfile.ZipFile(p/'Analysis.zip','w',zipfile.ZIP_DEFLATED) as z:
 for file in files+[p/'tasks.json',p/'pv_scores.npz',p/'photovoltaics.pdf',p/'README.md',v/'README.md',v/'protocol.json',v/'results.tex',p.parent/'raw_audit/README.md',p.parent/'graph_v3/README.md',p.parent/'graph_v3/typed.txt',p.parent/'graph_census.json']:
  z.write(file)
 for pat in ['paper_*.py','raw_*.py','v5_*.py','graph_v3_*.py','replay_bm25_revision.py']:
  for file in Path('scripts').glob(pat):z.write(file)
assert zipfile.ZipFile(p/'Analysis.zip').testzip() is None
