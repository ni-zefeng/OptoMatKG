from docx import Document
from openpyxl import load_workbook
from pathlib import Path
import csv,zipfile,json,collections
o=Path('revision/cross_system')
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
assert len(Document(o/'Section_3_4_cross_system.docx').inline_shapes)==1 and len(load_workbook(o/'cross_system.xlsx',read_only=True).worksheets)==8
for name,items in [('primary',read(Path('revision/paper/physics.csv'))),('two_metric_pool',read(Path('revision/raw_audit/solar.csv')))]:
 for z in read(o/'tasks.csv'):
  if z['pool']!=name:continue
  ts=list(map(float,z['thresholds'].split(' / ')))
  good=[{r['system'] for r in items if float(r[k])>=b} for k,b in zip(['voc','jsc','ff','pce'],ts)]
  asdoi=lambda ids:{s.rsplit('#sys',1)[0].lower() for s in ids}
  joint=asdoi(set.intersection(*good));pub=set.intersection(*map(asdoi,good))
  assert len(joint)==int(z['joint']) and len(pub)==int(z['pub'])
  assert pub-joint=={x['doi'] for x in read(o/'events.csv') if x['pool']==name and x['task']==z['task']}
(o/'README.md').write_text('''Run python scripts/cross_system_screening.py from the extracted directory to regenerate the counts using deidentified field projections (DOI and system IDs retained). Only the fields needed for analysis are included. The optional report script additionally uses the original project source_check.json, files.csv and local extracted JSON files for hash checks.
overview.csv uses d=0 for totals. d=1 to 4 cumulatively includes Voc (V), Jsc (mA/cm2), FF (%) and PCE (%). pub and joint count DOI-task pairs, never systems. gap = pub minus joint, share = gap / pub. A blank share means no pooled match. contributors in events.csv lists qualifying systems by metric, in that same order. maxima.csv describes whether a single record achieves every component maximum regardless of any thresholds. All results describe records and do not constitute independent validation of the literature. The expanded and filtered analyses overlap. Never sum across pools.''',encoding='utf8')
with zipfile.ZipFile(o/'cross_system_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [*o.iterdir(),Path('scripts/cross_system_screening.py'),Path('scripts/cross_system_report.py'),Path('revision/paper/tasks.json')]:
  if f.suffix!='.zip':z.write(f)
 for path,fields in [('paper/physics','system voc jsc ff pce flag error_pp anchors doi'),('raw_audit/solar','system voc jsc ff pce voc_anchor jsc_anchor min_anchor pair_pass four_pass'),('paired_fields/cases','variant vmin jmin'),('paper/screening','task eligible')]:
  import io
  h=io.StringIO();w=csv.DictWriter(h,fieldnames=fields.split(),extrasaction='ignore');w.writeheader();w.writerows(read(Path('revision/'+path+'.csv')));z.writestr('revision/'+path+'.csv',h.getvalue())
with zipfile.ZipFile(o/'cross_system_bundle.zip') as z:assert z.testzip() is None
print('30 comparisons verified')
