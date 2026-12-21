from pair_design import *
import numpy as np, zipfile
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches,Pt
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill
p=Path('revision/evidence_rank')
data=load(p/'summary.csv')
S={(z['split'],z['method'],z['stage']):z for z in data}
methods=['Qwen3 + GTE','OptoMatKG']
assert len(data)==20
assert [int(S['diagnostic',m,'base']['located']) for m in methods]==[154,122]
def val(s,m,t,k):
 r=S[s,m,t];return 100*int(r[k])/int(r['targets' if k=='source_hits' else 'unique'])
mpl.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#81929B','axes.linewidth':.65})
fig=plt.figure(figsize=(7.6,3.15))
for i,s in enumerate(['diagnostic','new']):
 a=fig.add_axes([.076+.495*i,.23,.405,.54])
 fig.text(.012+.495*i,.932,['(a)   Original thresholds (n = 331)','(b)   New thresholds (n = 100)'][i],fontsize=10.5,weight='bold',color='#192C36')
 a.set_ylim(0,112);a.set_yticks(range(0,101,20));a.set_axisbelow(True);a.grid(axis='y',lw=.45,color='#d6e1e4')
 a.set_xticks(range(4),['Qwen3\n+ GTE','Qwen3 + GTE\n+ screening','OptoMatKG','OptoMatKG\n+ screening'])
 a.tick_params(length=2,pad=4,labelsize=8.3)
 a.set_ylabel('Queries with a top-10 match (%)')
 for j,(k,c,l) in enumerate([('numeric','#486C92','Numeric'),('located','#00786E','Two metrics'),('four_text','#AB592F','Four metrics')]):
  xx=np.arange(4)+(j-1)*.267
  y=[val(s,m,t,k) for m in methods for t in ('base','physical')]
  a.bar(xx,y,width=.24,color=c,label=l)
  for x,h in zip(xx,y):a.text(x,h+1.4,f'{h:.1f}' if not i else f'{h:.0f}',ha='center',fontsize=7)
 a.legend(loc='lower center',bbox_to_anchor=(.47,1.005),ncol=3,handlelength=1,handletextpad=.3,columnspacing=.8,frameon=False,borderaxespad=0,fontsize=8.2)
for ext in ['png','pdf','svg','preview.png']:fig.savefig(p/('screening.'+ext),dpi=150 if ext=='preview.png' else 600,bbox_inches='tight',pad_inches=.07)
wb=Workbook();wb.remove(wb.active)
for file in ['summary','paired','cases','details','shortlist_audit','source_hits']:
 sh=wb.create_sheet(file);rows=load(p/(file+'.csv'));sh.append(list(rows[0]))
 def conv(x):
  try:return float(x)
  except:return x
 for r in rows:sh.append([conv(x) for x in r.values()])
 for c in sh[1]:
  c.fill=PatternFill('solid',fgColor='125B63');c.font=Font(bold=True,color='FFFFFF')
  sh.column_dimensions[c.column_letter].width=70 if c.value=='query' else 37 if c.value=='system' else 20
 sh.freeze_panes='C2';sh.auto_filter.ref=sh.dimensions
wb.save(p/'screening.xlsx')
d=Document();sec=d.sections[0];sec.left_margin=sec.right_margin=Inches(.75);st=d.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(11)
d.add_heading('Evidence-aware screening for performance-only photovoltaic queries',1)
P=d.add_paragraph
P('We preserved the original source-recovery ranking and constructed a separate shortlist from the same 500 candidates. We first prioritized records meeting both voltage and current-density lower bounds within one system. Among qualifying records, we prioritized those with local text matches for both values, units and metric names or aliases. Within each evidence tier, systems with an absolute power conversion efficiency residual of at most one percentage point under an assumed irradiance of 100 mW/cm² preceded those with unavailable or discordant measurements. Ties retained their original rank. Unverified records did not count as threshold matches.')
P('On the original 331 distinct threshold pairs, the proportion of queries with a qualifying top-ten candidate increased from 83.99% to 99.09% for OptoMatKG. Requiring local text matches for both metrics yielded 36.86% before screening and 93.05% afterwards. Applying identical rules to Qwen3 + GTE yielded 92.75% after screening. Across the 500 original target assignments, the screening list recovered 14 designated targets compared with 31 in the source ranking.')
def n(m,k,t='physical'):return S['new',m,t][k]
m=methods[1];q=methods[0]
P(f"On 100 additional threshold pairs, OptoMatKG returned at least one qualifying top-ten candidate with both text matches for {n(m,'located')} queries after screening and {n(m,'located','base')} before screening. The corresponding count for Qwen3 + GTE after screening was {n(q,'located')}. Requiring additional text matches for fill factor and power conversion efficiency yielded {n(m,'four_text')} and {n(q,'four_text')} queries, respectively. The two additional text flags were withheld from ranking. Their underlying numerical values were used for consistency checks. These are automated coverage measures, not independent estimates of factual accuracy.")
d.add_picture(str(p/'screening.png'),width=Inches(7))
P('Figure. Top-ten coverage for performance-only queries. Numeric requires both lower bounds in one candidate. Two metrics additionally requires local voltage and current-density evidence. Four metrics additionally requires fill factor and efficiency values with local evidence in that system. The original set uses unique threshold pairs. The new set uses a revised template and distinct threshold pairs and target DOIs.')
d.add_page_break();d.add_heading('Ablations and sensitivity analysis',2)
for s in ['diagnostic','new']:
 d.add_paragraph('Original queries' if s=='diagnostic' else 'New queries').runs[0].bold=True
 t=d.add_table(rows=0,cols=6);t.style='Light Shading Accent 1'
 def row(vals):
  for c,v in zip(t.add_row().cells,vals):
   a=c.paragraphs[0];a.paragraph_format.space_after=Pt(2);a.add_run(v).font.size=Pt(9)
 row(['Pipeline','Stage','Numeric','Two metrics','Four metrics','Source hits'])
 for z in data:
  if z['split']==s:row([z['method'],z['stage'],z['numeric'],z['located'],z['four_text'],z['source_hits']])
P('Counts are per distinct query (331 or 100) except source hits (500 or 100 target assignments). Stages add numerical checks, text localization and residual-based prioritization cumulatively. Numeric and two-metric coverage are optimization outcomes. The previous ranker had seen 95 of the 100 new target DOIs among training candidates. The refit excluded all 600 target DOIs from training and early-stopping candidates. All evaluations use the same frozen corpus. Thresholds were derived from recorded values, so every query has a feasible source. Independent human verification remains necessary.')
P('Each set uses a family of 12 exploratory paired exact McNemar tests with Holm adjustment. The spreadsheet reports pointwise 95% paired bootstrap intervals from 10,000 resamples. Different thresholds can retrieve the same records. These tests do not establish transfer to new publications or users.')
d.save(p/'screening_report.docx')
