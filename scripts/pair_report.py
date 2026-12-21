from pair_design import *
import numpy as np,zipfile
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Pt, Inches
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill
from scipy.stats import binomtest
methods=['BM25','Qwen3','Graph','Qwen3 + GTE','OptoMatKG']
names=['BM25','Qwen3','Graph only','Qwen3 + GTE','OptoMatKG']
var=['complete','no_material','no_process','no_performance','performance_only']
def get(t):return {(r['method'],r['variant']):r for r in load(out/(t+'.csv'))}
r=get('metrics');u=get('numeric')
cases=load(out/'cases.csv');details=load(out/'details.csv')
assert len(details)==20000 and len(cases)==2500
checks=[]
for m in ['OptoMatKG','OptoMatKG refit']:
 for v in var:
  if v=='no_performance':continue
  def sat(method):
   x={}
   for row in details:
    if row['method']==method and row['variant']==v:
     q=row['qid'];z=int(row['satisfied']);assert x.setdefault(q,z)==z
   return x
  a,b=sat(m),sat('Qwen3 + GTE');assert a.keys()==b.keys()
  w=sum(a[k]>0==b[k] for k in a);l=sum(b[k]>0==a[k] for k in a)
  assert sum(z>0 for z in a.values())==int(u[m,v]['any_n'])
  checks.append(dict(method=m,variant=v,n=len(a),wins=w,losses=l,p=binomtest(w,w+l).pvalue if w+l else 1))
 gr=sorted(checks[-4:],key=lambda z:z['p']);adj=0
 for i,z in enumerate(gr):adj=max(adj,min(1,(4-i)*z['p']));z['holm']=adj
save('numeric_paired.csv',checks);print(checks[3])
files=list(out.glob('gte_*.npz'));assert len(files)==117
print('pairs',sum(int(np.load(f)['n']) for f in files))
ink='#182D3F';teal='#006F68';blue='#506E92'
mpl.rcParams.update({'font.family':'Times New Roman','font.size':8.7,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(7.55,2.97))
a=fig.add_axes([.123,.25,.39,.55]);b=fig.add_axes([.608,.25,.362,.55])
fig.text(.01,.925,'(a)   Source-system Hit@10 (%)',fontsize=10.3,weight='bold')
fig.text(.546,.925,'(b)   Performance-only queries',fontsize=10.3,weight='bold')
h=np.array([[float(r[m,v]['hit10'])*100 for m in methods] for v in var])
a.imshow(h,aspect='auto',vmin=0,vmax=100,cmap=mpl.colors.LinearSegmentedColormap.from_list('color',['#F2F6F6','#96CBC5','#005954']))
for (i,j),n in np.ndenumerate(h):a.text(j,i,f'{n:.1f}',ha='center',va='center',color='white' if n>=71 else ink,weight='bold' if n==h[i].max() else 'normal')
a.set(yticks=range(5),yticklabels=['Complete','No material','No process','No performance','Performance only'],xticks=range(5),xticklabels=['BM25','Qwen3','Graph\nonly','Qwen3\n+ GTE','OptoMatKG'])
a.set_xticks(np.arange(.5,4.5),minor=True);a.set_yticks(np.arange(.5,4.5),minor=True);a.grid(which='minor',color='white',lw=1);a.tick_params(which='both',length=0,pad=4,labelsize=8.1);a.spines[:].set_visible(False)
a.set_title('500 paired targets per condition',fontsize=8.8,pad=7)
b.spines[['right','top']].set_visible(False);b.set_axisbelow(True);b.grid(axis='y',color='#dbe3e9',lw=.5)
for j,(k,c,lab) in enumerate([('any_rate',teal,'Both thresholds met'),('anchor_any',blue,'Also text-located')]):
 vals=np.array([float(u[m,'performance_only'][k])*100 for m in methods]);xx=np.arange(5)+(j-.5)*.4
 b.bar(xx,vals,width=.37,color=c,label=lab)
 for x,v in zip(xx,vals):b.text(x,v+1.8,f'{v:.1f}',fontsize=7.2,ha='center')
b.set(ylim=(0,100),ylabel='Distinct queries (%)',xticks=range(5),xticklabels=['BM25','Qwen3','Graph\nonly','Qwen3\n+ GTE','OptoMatKG'],xlim=(-.56,4.58))
b.tick_params(length=2,labelsize=8.1);b.legend(loc='lower center',bbox_to_anchor=(.48,1.02),ncol=2,fontsize=8,frameon=False,handlelength=1.1,handletextpad=.4,columnspacing=.8,borderaxespad=0)
for ext in ['png','pdf','svg','preview.png']:fig.savefig(out/('Figure4_paired.'+ext),dpi=150 if 'preview' in ext else 600,bbox_inches='tight',pad_inches=.07)
wb=Workbook();wb.remove(wb.active)
for f in ['metrics','numeric','paired','numeric_paired','process_coverage','target_audit','cases','details']:
 sh=wb.create_sheet(f);data=load(out/(f+'.csv'));sh.append(list(data[0]))
 def val(x):
  try:return float(x)
  except:return x
 for row in data:sh.append([val(z) for z in row.values()])
 for cell in sh[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='175C64');sh.column_dimensions[cell.column_letter].width=70 if cell.value=='query' else 38 if cell.value in ('system','process','material') else 22
 sh.freeze_panes='B2';sh.auto_filter.ref=sh.dimensions
wb.save(out/'paired_results.xlsx')
d=Document();st=d.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(11)
d.sections[0].left_margin=d.sections[0].right_margin=Inches(.72)
d.add_heading('3.3 Retrieval under incomplete photovoltaic queries',2)
P=d.add_paragraph
P('We constructed five queries for each of 500 photovoltaic systems from distinct DOIs, retaining or omitting material labels, process descriptions and numerical performance constraints. All five variants shared the same reference system. Because the queries reused indexed fields, this paired experiment measures sensitivity to field omission under controlled conditions.')
P('OptoMatKG recovered 493 of 500 reference systems in the top ten for complete queries (98.60%, Figure 4a). Removing material information reduced Hit@10 to 46.20%, a decline of 52.40 percentage points (pointwise 95% paired bootstrap CI 48.00–56.80). Removing process descriptions or numerical constraints reduced Hit@10 to 96.20% or 94.60%, respectively. Without material information, BM25 achieved 48.40% and Qwen3 + GTE achieved 48.20%. An exploratory analysis found that OptoMatKG recovered 80/82 targets with at least one process edge in the graph snapshot and 151/418 without such an edge. These groups differed in composition, so the contrast cannot establish causality.')
P('When only performance thresholds were supplied, OptoMatKG recovered 31/500 designated targets. Each threshold pair admitted multiple systems. Across 331 distinct threshold pairs, 278 (83.99%) returned at least one top-ten candidate meeting both numerical requirements, compared with 290 (87.61%) for Qwen3 + GTE (Figure 4b). Requiring nearby textual cues for both measurements reduced the corresponding counts to 122 (36.86%) and 154 (46.53%). These checks assess extracted values and local text matches. They do not establish correct attribution to a particular device or measurement condition.')
d.add_picture(str(out/'Figure4_paired.png'),width=Inches(7))
P('Figure 4. Retrieval under paired field omissions. (a) Exact DOI–system recovery within the top ten for 500 target systems per condition. Bold values mark row maxima. (b) Fraction of 331 distinct performance-only queries with at least one top-ten candidate satisfying both lower bounds, with and without the additional requirement that both values, units and metric names or aliases be located in retained source text.')
d.add_page_break();d.add_heading('Supplementary methods and limitations',2)
P('We sampled one system per DOI from 576 eligible DOI groups (seed 12162026). We excluded 2,657 normalized target DOIs used in prior query collections. Materials were drawn from the frozen graph and processes from the corresponding indexed system profile. Simple character, placeholder and token-overlap filters reduced explicit field leakage. Material aliases and implicit process cues can remain. The sample is limited to systems with usable material and process fields and normalized open-circuit voltage and short-circuit current density in the existing photovoltaic audit table. Candidate values without usable paired measurements were treated as unverifiable.')
P('Voltage and current-density lower bounds were rounded down to increments of 0.05 V and 1 mA/cm². We evaluated 2,500 target-query pairs using 2,331 distinct query texts against 210,619 systems. Identical queries reused the same rankings. The two reranked pipelines each scored 500 candidates per query. The same document scores were reused for shared candidates. Numerical success requires a single retrieved system to meet both lower bounds. This measure does not test retained material or process requirements. The stricter variant additionally requires level-2 localization for both metrics. No missing value was imputed.')
P('The original model had seen systems from 480 of the selected DOIs among training negatives. We therefore repeated LambdaMART fitting after removing the 500 DOIs from training and early-stopping candidates. This sensitivity check yielded Hit@10 values of 99.00%, 46.20%, 96.40%, 95.00% and 6.20% in the order of Figure 4a. The cohort is a retrospective paired stress test, not an independent external evaluation.')
P('Paired two-sided exact McNemar tests used separate Holm families for four omissions versus complete queries and five configurations versus Qwen3 + GTE for each model. Paired bootstrap intervals used 10,000 target-level resamples. Repeated threshold texts limit independence for performance-only recovery, which is reported descriptively. Numerical tests use unique query texts and a separate four-comparison family. All analyses are exploratory.')
d.save(out/'Section_3_3_paired.docx')
