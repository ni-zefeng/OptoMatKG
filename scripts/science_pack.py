from pathlib import Path
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
import csv,zipfile,random,json,hashlib
from openpyxl import Workbook,load_workbook
from openpyxl.styles import PatternFill,Font
from openpyxl.worksheet.datavalidation import DataValidation
out=Path('revision/science_audit')
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def tab(wb,name,rows):
    s=wb.create_sheet(name)
    s.append(list(rows[0]))
    for r in rows:
        cells=[]
        for k,v in r.items():
            if k not in ['doi','system','value1','value2','input']:
                try:v=float(v)
                except ValueError:pass
            cells.append(ILLEGAL_CHARACTERS_RE.sub(lambda m:repr(m.group())[1:-1],v) if isinstance(v,str) else v)
        s.append(cells)
    for c in s[1]:
        c.font=Font(color='FFFFFF',bold=True)
        c.fill=PatternFill('solid',fgColor='17435A')
        s.column_dimensions[c.column_letter].width=48 if c.value in ('system','doi','spans','value1','value2','system1','system2','input') else 19
    for row in s.iter_rows(min_row=2):
        for c in row:
            if c.data_type=='f':c.data_type='s'
    s.freeze_panes='C2'
    s.auto_filter.ref=s.dimensions
    return s
wb=Workbook()
wb.remove(wb.active)
for name in ['coverage','joint','pairs','complete_pairs','changes','decisions','unit_tests','examples']:
    tab(wb,name,read(name))
wb.save(out/'results.xlsx')
assert load_workbook(out/'results.xlsx',read_only=True)['unit_tests'].max_row==523
rng=random.Random(20261217)
sample=read('changes')+rng.sample([r for r in read('decisions') if r['before']==r['after'] and r['rule']!='current_1V'],39)
rng.shuffle(sample)
for annotator in ['A','B']:
    wb=Workbook()
    wb.remove(wb.active)
    for name,items in [('numeric',sample),('relation',random.Random(17).sample([r for r in read('examples') if r['field2']=='structures' and r['field1']=='materials'],40))]:
        a=[{k:v for k,v in r.items() if k not in ['before','after']} for r in items]
        sheet=tab(wb,name,[dict(case_id=name+str(i+1),**r,verdict='',page='',evidence='',notes='') for i,r in enumerate(a)])
        dv=DataValidation(type='list',formula1='"supported,contradicted,insufficient,unavailable"',allow_blank=True)
        sheet.add_data_validation(dv)
        dv.add(sheet.cell(2,sheet.max_column-3).coordinate+':'+sheet.cell(sheet.max_row,sheet.max_column-3).coordinate)
    wb.save(out/('review_'+annotator+'.xlsx'))
files=list(out.glob('*.*'))+[Path('scripts')/s for s in ['science_audit.py','science_checks.py','science_pack.py','run_card_screening.py']]+[Path('kg/card_screening.py'),Path('kg/constraint_audit.py')]
with zipfile.ZipFile('revision/science_audit.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    z.writestr('manifest.json',json.dumps({p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
with zipfile.ZipFile('revision/science_audit.zip') as z:assert z.testzip() is None

