from pair_design import *
import numpy as np,sys,zipfile
from docx import Document
from openpyxl import load_workbook
sys.path.insert(0,'.')
from kg.pv_evidence_rank import Record,rerank
p=Path('revision/evidence_rank')
assert len(Document(p/'screening_report.docx').inline_shapes)==1
assert len(load_workbook(p/'screening.xlsx',read_only=True).sheetnames)==6
assert len(load(p/'paired.csv'))==24
data=load(p/'shortlist_audit.csv');summary=load(p/'summary.csv')
audit=[]
for z in summary:
 if z['stage'] not in ['base','physical']:continue
 rows=[r for r in data if all(r[k]==z[k] for k in ('split','method','stage'))]
 assert len(rows)==int(z['unique'])*10
 passed=[r for r in rows if r['status']=='pass']
 for r in passed:assert D(r['voc'])>=D(r['vmin']) and D(r['jsc'])>=D(r['jmin'])
 matched=[r for r in passed if r['pair_located']=='True']
 extra=[r for r in matched if r['ff_pce_located']=='True']
 for a,k in [(passed,'numeric'),(matched,'located'),(extra,'four_text')]:
  assert len(set(r['qid'] for r in a))==int(z[k]) and len(a)==int(z[k+'_slots'])
 audit.append(dict(split=z['split'],method=z['method'],stage=z['stage'],unique_dual_systems=len({r['system'] for r in matched}),unique_dual_dois=len({doi(r['system']) for r in matched})))
print(audit)
import pair_design
pair_design.out=p;save('diversity.csv',audit)
terms=load(out/'cases.csv');oldq={r['qid']:r for r in terms if r['variant']=='performance_only'}
save('diagnostic_queries.csv',[{k:r[k] for k in ['qid','query','vmin','jmin']} for r in oldq.values()])
(p/'README.md').write_text('''# OptoMatKG photovoltaic screening
Run from the original repository root. The experiment is offline. The frozen source-system ranking remains available separately. Never describe unknown slots as eligible. Screening applies to two explicit numeric lower bounds only. All records use normalized V and mA/cm2.
- kg/pv_evidence_rank.py implements the reusable rule. Run python -m unittest discover -s tests -p test_pv_evidence_rank.py
- python scripts/evidence_example.py --split new --qid 0 displays source and screening lists in the original workspace.
- scripts/evidence_design.py locks the fresh queries. For a new run use a clean results folder, the frozen repository and cached models. Run evidence_gpu.py --dense-only, evidence_cpu.py, evidence_gpu.py, evidence_refit.py, evidence_check.py, evidence_eval.py, evidence_report.py and evidence_package.py. GPU uses kg environment. CPU uses vaspilot and .experiment_deps/lightgbm.
- The archive includes cached rankings and tables but not paper texts, the full corpus, GPU weights or original project dependencies. Indices in *_candidates.npz refer to the original e5_index card order. Diagnostic text counts use 331 unique thresholds. Source recovery uses all 500 assignments.
- In summary.csv numeric, located, consistent, four_text and aux are numbers of distinct queries with at least one qualifying top-10 candidate. Four_text requires numeric, both voltage/current anchors and both extra FF/PCE anchors. Aux checks only FF and PCE text matches, irrespective of query constraints. These extra text flags are not ranking inputs. Consistent requires numeric, both anchors and residual <= 1 pp. Unknown denotes unavailable voltage/current. _slots counts candidates, not queries. Paired test delta_pp uses first minus second.
''',encoding='utf8')
with zipfile.ZipFile(p/'evidence_rank_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [Path('kg/pv_evidence_rank.py'),Path('tests/test_pv_evidence_rank.py'),Path('scripts/pair_design.py'),*Path('scripts').glob('evidence_*.py'),*p.iterdir()]:
  if f.is_file() and not f.name.startswith(('gte_','pool_')) and f.suffix not in {'.npy','.zip'}:z.write(f)
with zipfile.ZipFile(p/'evidence_rank_bundle.zip') as z:assert z.testzip() is None
