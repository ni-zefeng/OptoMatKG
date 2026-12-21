from docx import Document
from docx.shared import Pt, Inches
from docx.oxml import OxmlElement as O
from docx.oxml.ns import qn
from pathlib import Path
import csv, zipfile
p=Path('revision/paper')
data=list(csv.DictReader(open('revision/fig3_dense/metrics.csv')))
d=Document();style=d.styles['Normal'];style.font.name='Times New Roman';style.font.size=Pt(10)
s=d.sections[0];s.left_margin=s.right_margin=Inches(.8)
d.add_paragraph().add_run('Table S8. Full-index dense retrieval by encoder and pooling configuration.').bold=True
def label(k):return {'e5':'E5-base-v2','qwen_last':'Qwen3-Embedding-0.6B','matbert_mean':'MatBERT (mean)','matbert_cls':'MatBERT ([CLS])','matbert_white':'MatBERT (whitened)','bge-small-en-v1.5':'BGE-small-en-v1.5','all-MiniLM-L6-v2':'all-MiniLM-L6-v2'}[k]
t=d.add_table(rows=1,cols=5);t.autofit=False
for j,w in enumerate([2.1,1.1,1.1,1.25,1.3]):t.columns[j].width=Inches(w)
def row(cells,v,bold=False):
 for j,(c,x) in enumerate(zip(cells,v)):
  c.width=t.columns[j].width;p0=c.paragraphs[0];p0.alignment=int(j>0);p0.paragraph_format.space_after=Pt(4);p0.paragraph_format.space_before=Pt(4)
  r=p0.add_run(x);r.bold=bold;r.font.size=Pt(9)
row(t.rows[0].cells,['Encoder','Validation\n(n = 200)','Synthetic\n(n = 500)','Retrospective\n(n = 300)','Supplementary\n(n = 157)'],True)
for k in ['all-MiniLM-L6-v2','bge-small-en-v1.5','e5','qwen_last','matbert_mean','matbert_cls','matbert_white']:
 row(t.add_row().cells,[label(k)]+[f"{100*float(r['hit10']):.2f} ({r['hits10']})" for r in data if r['model']==k])
for i,side in [(0,'top'),(0,'bottom'),(-1,'bottom')]:
 for c in t.rows[i].cells:
  pr=c._tc.get_or_add_tcPr();b=pr.find(qn('w:tcBorders'))
  if b is None:b=O('w:tcBorders');pr.append(b)
  e=O('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'6');b.append(e)
d.add_paragraph('Values are Hit@10 (%) with counts in parentheses. Each query has one reference DOI–system pair in a fixed collection of 210,619 system profiles. Validation was used during development. The three evaluation cohorts had also been examined during earlier iterations.')
d.add_paragraph('BGE-small-en-v1.5 and all-MiniLM-L6-v2 were added in a retrospective comparison after the OptoMatKG pipeline was fixed. Both used a 512-token cap and cosine similarity over the full index. BGE used the first token with a query-only retrieval instruction. MiniLM used attention-mask-weighted mean pooling. E5 and Qwen3 results were taken from the original per-query rankings. No graph retrieval or reranking was applied.')
d.add_paragraph('MatBERT results are diagnostic. Direct mean and first-token pooling were evaluated separately. Whitening was fitted on profile vectors as a post hoc diagnostic. These results are specific to the local checkpoint and preprocessing settings.')
d.save(p/'Table_S8_dense_v3.docx')
with zipfile.ZipFile(p/'Figure3_v3_source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [*Path('scripts').glob('fig3_*.py'),'scripts/plot_fig3_v3.py',*Path('revision/fig3_dense').glob('*.csv'),'revision/graph_v3/metrics.csv',p/'paired_3_2_final.csv',*Path('.experiment_deps').glob('*/revision.txt')]:z.write(f)
 z.writestr('README.txt','Run python scripts/plot_fig3_v3.py from the extracted folder with numpy, matplotlib and Times New Roman installed. The included CSV files suffice for plotting. Full encoder evaluation requires the original repository, index, queries and weights.')
