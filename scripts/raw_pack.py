from pathlib import Path
import csv,json,zipfile,hashlib
from openpyxl import Workbook,load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Font,PatternFill
out=Path('revision/raw_audit')
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)
solar=list(read('solar'))
four=[r for r in solar if r['four_pass']=='1']
for r in four:
    r['all_near']=min(int(r[k+'_anchor']) for k in ('voc','jsc','ff','pce'))==2
    r['difference_pp']=abs(float(r['pce_at_100mW'])-float(r['pce']))
    r['review']=('check conditions' if r['difference_pp']>1 else 'check source')
anchors=[r for r in read('anchors') if r['system'] in {t['system'] for t in four} and r['name'] in ('open circuit voltage','short circuit current density','fill factor','power conversion efficiency')]
assert len(anchors)==64 and len(four)==16
wb=Workbook()
wb.remove(wb.active)
for name,data in [('candidates',four),('contexts',anchors),('solar',solar),('metrics',read('metrics')),('pairs',read('combinations')),('anchors',read('evidence_rates')),('exceptions',read('exceptions')),('invalid',read('invalid_metrics'))]:
    s=wb.create_sheet(name)
    for i,r in enumerate(data):
        if not i:s.append(list(r))
        a=[]
        for k,v in r.items():
            if isinstance(v,str):
                v=ILLEGAL_CHARACTERS_RE.sub(' ',v)
                if k not in ('value','unit','ordinal') and not k.endswith('remark'):
                    try:v=float(v)
                    except ValueError:pass
            a.append(v)
        s.append(a)
    s.freeze_panes='B2'
    s.auto_filter.ref=s.dimensions
    for c in s[1]:
        s.column_dimensions[c.column_letter].width=60 if c.value in ['context','top_units'] else 40 if c.value in ('system','name','file','metric','metric1','metric2') else 19
        c.fill=PatternFill('solid',fgColor='154B58')
        c.font=Font(color='FFFFFF',bold=True)
    for row in s.iter_rows(min_row=2):
        for c in row:
            if c.data_type=='f':c.data_type='s'
wb.save(out/'results.xlsx')
assert load_workbook(out/'results.xlsx',read_only=True)['contexts'].max_row==65
files=list(Path('scripts').glob('raw_*.py'))+[p for p in out.iterdir() if p.suffix in ('.xlsx','.json','.md','.csv')]
with zipfile.ZipFile('revision/raw_audit.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    z.writestr('manifest.json',json.dumps({p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
with zipfile.ZipFile('revision/raw_audit.zip') as z:assert z.testzip() is None
