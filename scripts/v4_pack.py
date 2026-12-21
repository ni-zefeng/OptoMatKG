from pathlib import Path
import csv,hashlib,zipfile,json
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill
out=Path('revision/rerank_v4')
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def key(r):return (r['split'],r['id'])
old={key(r):r for r in read(Path('revision/graph_v3/rerank_queries.csv')) if r['split']!='train'}
records=read(out/'queries.csv')
assert len(records)==len(old)==1157
changes=[]
def hit(rank):return 0<int(rank)<=10
for r in records:
    prev=old[key(r)]
    assert r['query']==prev['query'] and r['gold']==prev['gold']
    assert int(r['v3'])==(int(prev['typed']) if int(prev['typed'])<=50 else 0)
    assert len(set(json.loads(r['top10'])))==10
    if hit(r['v3'])!=hit(r['selected']):
        changes.append(dict(change='gain' if hit(r['selected']) else 'loss',**r))
for r in read(out/'metrics.csv'):
    sub=[q for q in records if q['split']==r['split']]
    assert len(sub)==int(r['n'])
    assert int(r['hits'])==sum(hit(q[r['model']]) for q in sub)
    assert int(r['pool'])==sum(int(q[r['model']])>0 for q in sub)
with (out/'changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['change',*records[0]])
    w.writeheader()
    w.writerows(changes)
wb=Workbook()
wb.remove(wb.active)
for name in ['metrics','paired','cost_ablation','validation','timing','changes','queries']:
    sheet=wb.create_sheet(name)
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
        for i,row in enumerate(csv.reader(f)):
            if i:
                for j,v in enumerate(row):
                    try:row[j]=float(v)
                    except ValueError:pass
            sheet.append(row)
    for cell in sheet[1]:
        sheet.column_dimensions[cell.column_letter].width=50 if cell.value in ('query','gold','top10') else max(16,len(cell.value)+3)
        cell.font=Font(color='FFFFFF',bold=True)
        cell.fill=PatternFill('solid',fgColor='19435D')
    sheet.auto_filter.ref=sheet.dimensions
    sheet.freeze_panes='C2'
    for row in sheet.iter_rows(min_row=2):
        for c in row:
            if c.data_type=='f':c.data_type='s'
            if isinstance(c.value,float) and not c.value.is_integer():c.number_format='0.00000' if sheet.cell(1,c.column).value!='p_hit' else '0.00E+00'
wb.save(out/'results.xlsx')
assert load_workbook(out/'results.xlsx',read_only=True)['queries'].max_row==1158
files=[p for p in out.iterdir() if p.suffix in ('.csv','.xlsx','.md','.json','.npy','.npz')]+list(Path('scripts').glob('v4_*.py'))+[Path('scripts/dense_v3.py'),Path('revision/holdout_v1/lock.json')]
with zipfile.ZipFile('revision/rerank_v4.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    z.writestr('manifest.json',json.dumps({p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
with zipfile.ZipFile('revision/rerank_v4.zip') as z:assert z.testzip() is None
print('verified',len(records),'changed',len(changes))

