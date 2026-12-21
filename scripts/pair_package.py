from pair_design import *
import numpy as np,zipfile
from openpyxl import load_workbook
from docx import Document
pv={r['system']:r for r in load('revision/raw_audit/solar.csv')}
ids=[json.loads(l)['sys_id'] for l in meta.open(encoding='utf8')]
cases=load(out/'cases.csv');top=dict(np.load(out/'top.npz'));detail=load(out/'details.csv')
assert len(detail)==20000
for row in detail:
 r=cases[int(row['pair'])*5+['complete','no_material','no_process','no_performance','performance_only'].index(row['variant'])]
 cand=[ids[j] for j in top[row['method']][int(r['qid'])] if j>=0]
 assert (r['system'] in cand)==(1<=int(row['rank'])<=10)
 if r['vmin']:
  assert sum(s in pv and D(pv[s]['voc'])>=D(r['vmin']) and D(pv[s]['jsc'])>=D(r['jmin']) for s in cand)==int(row['satisfied'])
print('checked',len(detail))
assert len(Document(out/'Section_3_3_paired.docx').inline_shapes)==1
assert len(load_workbook(out/'paired_results.xlsx',read_only=True).sheetnames)==8
(out/'README.md').write_text('''# Paired field omission study
Run from the original repository root. Requires frozen graph_v3, dense_v3, gte, holdout, solar audit and e5_index data in their original locations. Do not reuse cached scores after modifying inputs. Use a new output directory for a changed experiment. GPU stages use the kg environment. Other stages use vaspilot and LightGBM 4.6.0.
1. scripts/pair_design.py fixes 500 DOI groups and creates 2500 variants. qid is zero-based, as are card and pair.
2. scripts/pair_gpu.py prepares dense rankings. For a clean run execute pair_gpu.py --dense-only before pair_cpu.py, then pair_gpu.py without the flag to score the GTE batches.
3. Run scripts/pair_audit.py and scripts/pair_refit.py, then scripts/pair_eval.py and scripts/pair_report.py. scripts/pair_package.py verifies all top-10 outcomes against the original repository and builds this archive.
4. metrics and details use 500 targets per condition. numeric and numeric_paired use unique texts. Recall and Hit values are fractions. rank 0 means outside the top 500. The ranking metrics are exact target recovery. Numeric passing means both thresholds in one candidate, not full query validation. Rates are automatic retrospective measures. Original graph targets can occur among training negatives. Refitted model is a sensitivity check.
5. For report regeneration from saved CSVs alone, omit the GPU batch count line in pair_report.py. Original inputs, document text, weights, GPU caches and model dependencies are not bundled. All data files are local research outputs.
''',encoding='utf8')
with zipfile.ZipFile(out/'paired_experiment.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [*Path('scripts').glob('pair_*.py'),*out.iterdir()]:
  if f.name.startswith(('pre_','pool_','gte_')) or f.suffix in ('.zip','.npy'):continue
  if f.is_file():z.write(f)
with zipfile.ZipFile(out/'paired_experiment.zip') as z:print(len(z.namelist()),z.testzip())
