from pathlib import Path
import csv,zipfile,hashlib,json
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter
out=Path('revision/graph_v3')
wb=Workbook()
wb.remove(wb.active)
for name in ('metrics','paired','rerank_metrics','validation','queries','rerank_queries'):
    sheet=wb.create_sheet(name)
    with (out/(name+'.csv')).open(encoding='utf-8-sig') as f:
        for i,row in enumerate(csv.reader(f)):
            if i:
                for j,v in enumerate(row):
                    try:row[j]=float(v)
                    except ValueError:pass
            sheet.append(row)
    for cell in sheet[1]:
        sheet.column_dimensions[cell.column_letter].width=52 if cell.value in ('query','gold','fusion_top','selected_top') else 17
        cell.font=Font(color='FFFFFF',bold=True)
        cell.fill=PatternFill('solid',fgColor='19435D')
    sheet.auto_filter.ref=sheet.dimensions
    sheet.freeze_panes='C2'
    for row in sheet.iter_rows(min_row=2):
        for c in row:
            if c.data_type=='f':c.data_type='s'
            if isinstance(c.value,float) and not c.value.is_integer():c.number_format='0.0000' if sheet.cell(1,c.column).value!='p' else '0.00E+00'
wb.save(out/'results.xlsx')
assert load_workbook(out/'results.xlsx',read_only=True)['queries'].max_row==2633
files=[p for p in out.iterdir() if p.suffix in ('.csv','.xlsx','.md','.json','.txt')]+list(Path('scripts').glob('graph_v3*.py'))+[Path('revision/holdout_v1/lock.json')]
with zipfile.ZipFile('revision/graph_v3.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    z.writestr('manifest.json',json.dumps({p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
with zipfile.ZipFile('revision/graph_v3.zip') as z:assert z.testzip() is None
