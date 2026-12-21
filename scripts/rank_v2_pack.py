"""Package results without secrets or the raw card index."""
from pathlib import Path
import csv,json,hashlib,zipfile
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter
out=Path('revision/rank_v2')
wb=Workbook()
wb.remove(wb.active)
def sheet(name,records):
    ws=wb.create_sheet(name)
    ws.append(list(records[0]))
    for d in records:
        row=[]
        for k,v in d.items():
            if isinstance(v,str) and k not in ('query','gold','id','source'):
                try:v=float(v)
                except ValueError:pass
            row.append(v)
        ws.append(row)
    for cell in ws[1]:
        cell.font=Font(color='FFFFFF',bold=True)
        cell.fill=PatternFill('solid',fgColor='174568')
        ws.column_dimensions[cell.column_letter].width=55 if cell.value in ('query','original_top','selected_top','gold','features') else max(15,len(cell.value)+4)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            if isinstance(cell.value,float) and not cell.value.is_integer():cell.number_format='0.000000'
            if cell.data_type=='f':cell.data_type='s'
    ws.freeze_panes='C2'
    ws.auto_filter.ref=ws.dimensions
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
sheet('Depth',read('depth_summary'))
for tag in ['offline100','neo50']:
    data=json.loads((out/(tag+'_selection.json')).read_text())
    sheet(tag+'_validation',[dict(model=r['name'],selected=r['name']==data['selected'],iteration=r['iteration'],hit10=r['hit10'],mrr10=r['mrr10'],features=' '.join(r['features'])) for r in data['results']])
    for suffix in ['summary','queries','importance']:
        key=tag+'_'+suffix
        sheet(key,read(key))
sheet('depth500_queries',read('depth500_queries'))
wb.save(out/'results.xlsx')
assert len(load_workbook(out/'results.xlsx',read_only=True).sheetnames)==10
files=[p for p in out.iterdir() if p.is_file() and p.name!='sha256.json' and not p.name.startswith('~')]
files+=list(Path('scripts').glob('rank_v2*.py'))
files+=[Path('scripts')/(k+'.py') for k in ('holdout_features','holdout_eval','freeze_holdout','check_revision_systems','live_graph_benchmark','replay_bm25_revision')]
files+=[Path(k) for k in ('kg/system_ranker.py','tests/evaluation/metrics.py','revision/graph_features.npz','revision/bm25_indices_2000.csv','revision/holdout_v1/lock.json','revision/holdout_v1/features.npy')]
files+=list(Path('revision/holdout_v1').glob('*.jsonl'))
manifest=out/'sha256.json'
manifest.write_text(json.dumps({str(p.as_posix()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},indent=2))
with zipfile.ZipFile('revision/rank_v2.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files+[manifest]:z.write(p)
with zipfile.ZipFile('revision/rank_v2.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()))
