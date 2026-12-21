from docx import Document
from docx.shared import Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
base=Path('revision/paper/Table1_double_header')
data=[['Method','Synthetic','','Retrospective','','Supplementary',''],['']+['Hit@10 (%)','MRR@10']*3]
for line in ['BM25|82.20 0.6057 69.33 0.4892 62.42 0.4577','Qwen3|46.60 0.3171 33.33 0.2025 38.22 0.2435','Qwen3 + GTE|72.40 0.5739 64.33 0.4965 63.69 0.4531','DC + LTR|73.60 0.5412 70.33 0.5111 73.25 0.5548','DC + GTE|85.20 0.6527 82.00 0.5882 77.71 0.5441','OptoMatKG|85.80 0.6798 81.67 0.6048 80.25 0.6085']:
 a,b=line.split('|');data.append([a]+b.split())
title='Table 1. Retrieval performance across three query cohorts.'
notes=['The synthetic, retrospective, and supplementary cohorts contain 500, 300, and 157 queries, respectively.',
'Qwen3 denotes Qwen3-Embedding-0.6B, DC denotes dual-channel retrieval, LTR denotes LambdaMART-based',
'learning-to-rank, and GTE denotes cross-encoder reranking. Bold and underlined values indicate the highest and',
'second-highest scores in each column, respectively. Differences use unrounded values. See Table S9 for additional comparisons.']
d=Document();s=d.sections[0];s.page_width=Pt(595);s.left_margin=s.right_margin=Pt(47.5)
style=d.styles['Normal'];style.font.name='Times New Roman';style.font.size=Pt(10);style.paragraph_format.space_after=Pt(0);style.paragraph_format.line_spacing=1
p=d.add_paragraph();p.add_run('Table 1. ').bold=True;p.add_run(title[9:]);p.paragraph_format.space_after=Pt(6)
t=d.add_table(rows=8,cols=7);t.autofit=False;t.alignment=1
for j,c in enumerate(t.columns):
 c.width=Pt(86 if not j else 69)
 for cell in c.cells:cell.width=c.width
t.cell(0,0).merge(t.cell(1,0))
for j in [1,3,5]:t.cell(0,j).merge(t.cell(0,j+1))
def border(c,side,w):
 b=c._tc.get_or_add_tcPr().find(qn('w:tcBorders'))
 if b is None:b=OxmlElement('w:tcBorders')
 e=OxmlElement('w:'+side)
 for k,v in [('val','single'),('sz',str(w)),('color','000000')]:e.set(qn('w:'+k),v)
 b.append(e);c._tc.get_or_add_tcPr().append(b)
mpl.rcParams.update({'font.family':'Times New Roman','pdf.fonttype':42})
fig=plt.figure(figsize=(510/72,231/72));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(-5,505),ylim=(231,0));ax.axis('off')
ax.text(0,10,title,fontsize=11,weight='bold',va='center')
for y,w in [(22,1.2),(60,.65),(174,1.2)]:ax.plot([0,500],[y,y],color='black',lw=w)
for i,row in enumerate(data):
 t.rows[i].height=Pt(19)
 for j,v in enumerate(row):
  if not v:continue
  c=t.cell(i,j);c.vertical_alignment=1;p=c.paragraphs[0];p.alignment=int(j>0)
  rank=sorted([float(z[j]) for z in data[2:]],reverse=True).index(float(v)) if i>=2 and j else -1
  bold=i<2 or rank==0 or (not j and i==7)
  r=p.add_run(v);r.bold=bold;r.underline=rank==1;r.font.size=Pt(9.5 if i==1 else 10)
  if i==0:border(c,'top',10)
  if i==1 or (i,j)==(0,0):border(c,'bottom',5)
  if i==7:border(c,'bottom',10)
  x=5 if not j else 86+(j-1)*69+(69 if i==0 else 34.5)
  y=41 if (i,j)==(0,0) else 31.5+i*19
  ax.text(x,y,v,fontsize=9.5 if i==1 else 10,weight='bold' if bold else 'normal',ha='center' if j else 'left',va='center')
  if rank==1:ax.plot([x-13,x+13],[y+5.2]*2,color='black',lw=.5)
p=d.add_paragraph();p.paragraph_format.space_before=Pt(5);p.add_run(' '.join(notes)).font.size=Pt(8.5)
for i,line in enumerate(notes):ax.text(0,186+11*i,line,fontsize=8.5,va='center')
d.save(base.with_suffix('.docx'))
for ext in ['pdf','png']:fig.savefig(base.with_suffix('.'+ext),dpi=600)
from PIL import Image
im=Image.open(base.with_suffix('.png'));im.thumbnail((960,500));im.save(base.with_name('Table1_preview.png'))

