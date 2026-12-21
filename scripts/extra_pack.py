import hashlib,zipfile,json,csv
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill
root=Path('revision/rerank_extra')
v4=Path('revision/rerank_v4')
wb=Workbook()
wb.remove(wb.active)
for name in ('summary','subgroups','timing','queries'):
    sheet=wb.create_sheet(name)
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
        for i,row in enumerate(csv.reader(f)):
            if i:
                for j,v in enumerate(row):
                    try:row[j]=float(v)
                    except ValueError:pass
            sheet.append(row)
    for cell in sheet[1]:
        sheet.column_dimensions[cell.column_letter].width=52 if cell.value in ('query','gold') else 21
        cell.font=Font(color='FFFFFF',bold=True)
        cell.fill=PatternFill('solid',fgColor='144761')
    sheet.auto_filter.ref=sheet.dimensions
    sheet.freeze_panes='C2'
    for row in sheet.iter_rows(min_row=2):
        for c in row:
            if c.data_type=='f':c.data_type='s'
            if isinstance(c.value,float) and not c.value.is_integer():c.number_format='0.00000' if sheet.cell(1,c.column).value!='p_hit' else '0.00E+00'
wb.save(root/'results.xlsx')
assert load_workbook(root/'results.xlsx',read_only=True)['queries'].max_row==1158
files=[p for p in root.iterdir() if p.suffix in ('.csv','.xlsx','.md','.json','.npy','.npz')]+list(Path('scripts').glob('extra_*.py'))
files+=[Path('scripts/dense_v3.py'),Path('scripts/v4_score.py'),Path('revision/holdout_v1/lock.json')]
files+=[root/k/'repo.json' for k in ['gte','granite']]
files+=[v4/k for k in ['protocol.json','pool.npz','queries.csv','bge_scores.npy','qwen_scores.npy','bge.json','qwen.json']]
files+=list(v4.glob('bge_*.npz'))+list(v4.glob('qwen_*.npz'))
with zipfile.ZipFile('revision/rerank_extra.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    z.writestr('manifest.json',json.dumps({p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
with zipfile.ZipFile('revision/rerank_extra.zip') as z:assert z.testzip() is None
