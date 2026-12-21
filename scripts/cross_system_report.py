from pathlib import Path
import csv,json,hashlib,zipfile
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.shared import Inches,Pt
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill
o=Path('revision/cross_system')
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def data(k):return read(o/(k+'.csv'))
src=Path(json.loads(Path('revision/source_check.json').read_text(encoding='utf8'))['results'][1]['path'])
notes={'10.1016/j.synthmet.2013.02.019':'The retained table suggests 66 belongs in a resistance column and 1.60 under Jsc. Extracted Jsc = 66 is suspect. The four primary discrepancies for this DOI disappear under the consistency restriction.','10.1016/j.tsf.2007.12.097':'HT-8b 1 and HM-19l 6 show different voltage and fill-factor trade-offs. Other devices occur in the retained table. Scope is extracted records only.','10.1016/j.nanoen.2016.08.032':'Device 1 in each of two table panels gives 0.85 V with 12 mA/cm2 and 0.68 V with 29.5 mA/cm2. Other rows also occur in the table.','10.1002/pip.961':'Reference cell and tandem device are different systems. Both contain text location cues.'}
audit=[]
for z in read(Path('revision/raw_audit/files.csv')):
 if z['doi'] not in notes:continue
 f=src/z['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==z['sha256']
 obj=json.loads(f.read_bytes());t=' '.join(obj['query'].split())
 if 'nanoen' in z['doi']:assert '0.85 12 0.64' in t and '0.68 29.5 0.52' in t
 audit.append(dict(doi=z['doi'],file=z['file'],sha256=z['sha256'],systems=len(obj['content']['structured_output']['investigated_systems']),note=notes[z['doi']]))
assert len(audit)==4
with (o/'audit.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=audit[0]);w.writeheader();w.writerows(audit)
r=[z for z in data('tasks') if z['pool']=='two_metric_pool']
ex=[z for z in data('pair_case_records') if 'nanoen.2016.08.032' in z['system']]
assert len(ex)==2 and all(z['pair_pass']=='0' for z in ex)
mpl.rcParams.update({'font.family':'Times New Roman','font.size':9,'mathtext.fontset':'stix','pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#778690','text.color':'#182D3F'})
fig=plt.figure(figsize=(7.45,3.02));a=fig.add_axes([.08,.21,.355,.606]);b=fig.add_axes([.617,.21,.335,.606])
fig.text(.012,.927,'(a)   Cross-system pairing in InP solar cells',weight='bold',fontsize=10.2)
fig.text(.515,.927,'(b)   DOI matches without joint support',weight='bold',fontsize=10.2)
teal='#00796F';blue='#426B92';rust='#A34824'
a.set(xlim=(.60,.93),ylim=(7,36),xticks=[.6,.7,.8,.9],yticks=[10,15,20,25,30,35],xlabel=r'$V_{\mathrm{oc}}$ (V)',ylabel=r'$J_{\mathrm{sc}}$ (mA/cm$^2$)')
a.fill_between([.8,.93],20,36,color='#E0F1EC')
a.axhline(20,color='#578478',ls='--',lw=.8);a.axvline(.8,color='#578478',ls='--',lw=.8)
a.text(.865,21,'Meets both bounds',bbox=dict(fc='#E0F1EC',ec='none',pad=.5),color=teal,ha='center',fontsize=8)
a.plot([.68,.85,.85],[29.5,29.5,12],ls=':',color=rust,lw=1.1)
a.scatter([.68,.85],[29.5,12],c=blue,s=29,zorder=3)
a.scatter(.85,29.5,color=rust,s=50,marker='x',zorder=3)
a.text(.68,31.5,'Coated',ha='center',color=blue)
a.text(.835,9,'Uncoated',ha='center',color=blue)
a.text(.867,31.5,'Pooled maxima',ha='center',color=rust)
y=np.arange(6)[::-1];rates=[100*float(z['share']) for z in r]
b.barh(y,rates,height=.57,color=[teal if j==2 else blue for j in range(6)])
b.set(yticks=y,yticklabels=[z['thresholds'] for z in r],xlim=(0,53),xticks=[0,10,20,30,40,50],xlabel='Share of DOI-level matches (%)',ylabel=r'Bounds: $V_{\mathrm{oc}}$ (V) / $J_{\mathrm{sc}}$ (mA/cm$^2$)')
b.set_axisbelow(True);b.grid(axis='x',lw=.5,color='#E0E6E8')
for i,z in enumerate(r):b.text(rates[i]+.85,y[i],z['gap']+'/'+z['pub'],va='center',fontsize=8.7)
for ax in (a,b):ax.tick_params(length=2.4,pad=3)
for ext in ['png','pdf','svg','preview.png']:fig.savefig(o/('Figure5_cross_system.'+ext),dpi=150 if ext=='preview.png' else 600,bbox_inches='tight',pad_inches=.065)
wb=Workbook();wb.remove(wb.active)
for f in ['overview','tasks','events','case_records','pair_case_records','audit','vectors','maxima']:
 sh=wb.create_sheet(f);ds=data(f);sh.append(list(ds[0]))
 def conv(v):
  try:return float(v)
  except:return v
 for row in ds:sh.append([conv(v) if k not in ('doi','system','thresholds','maxima','contributors','max_sources') else v for k,v in row.items()])
 for c in sh[1]:
  c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='175B68')
  sh.column_dimensions[c.column_letter].width=85 if c.value=='note' else 40 if c.value in ['doi','system','max_sources','thresholds','maxima','contributors','file','sha256'] else 20
  if c.value=='share':
   for cell in sh[c.column_letter][1:]:cell.number_format='0.00%'
 sh.freeze_panes='B2';sh.auto_filter.ref=sh.dimensions
wb.save(o/'cross_system.xlsx')
d=Document();d.sections[0].left_margin=d.sections[0].right_margin=Inches(.78)
st=d.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(11)
d.add_heading('3.4 Effect of cross-system aggregation on photovoltaic screening',2)
P=d.add_paragraph
P('We compared two screening rules on the same extracted records. DOI-level screening accepted a DOI when each lower bound was met by at least one system in that document. System-level screening required one system to meet all bounds and counted each qualifying DOI once. We defined an unsupported match as a DOI–task pair accepted only by the first rule.')
P('Among 159 DOIs with multiple complete systems, 80 (50.31%) had no single system attaining all four within-document maxima. This rarely changed eligibility under the 24 predefined tasks. Across 555 complete systems from 243 DOIs, only 5 of 1,092 DOI–task matches (0.46%) lacked joint support. These cases involved two DOIs and four tasks. No discrepancies occurred in the six four-constraint tasks. Four discrepancies involved one DOI with suspected table extraction errors. Restricting the analysis to 536 systems with absolute PCE residuals at most one percentage point under assumed 100 mW/cm² irradiance left one discrepancy among 1,045 matches.')
P('We separately evaluated the same six two-constraint tasks on 2,365 systems from 1,057 DOIs with usable open-circuit voltage and short-circuit current density. At lower bounds of 0.80 V and 20 mA/cm², 111 DOIs passed the pooled rule, whereas 98 contained a jointly qualifying system. For example, two InP nanowire devices had recorded voltage–current density pairs of (0.85 V, 12 mA/cm²) and (0.68 V, 29.5 mA/cm²). Pooling their maxima produced an apparent match unsupported by either device (Figure 5a). Across all six tasks, 39 of 1,220 DOI–task matches (3.20%) lacked joint support (Figure 5b). These comparisons quantify discrepancies within extracted records. They cannot establish that qualifying devices were absent from the source publications.')
d.add_picture(str(o/'Figure5_cross_system.png'),width=Inches(6.85))
P('Figure 5. Effects of pooling photovoltaic measurements across systems. (a) The shaded region satisfies both lower bounds. The cross denotes a constructed pair of maxima, not an observed device (DOI 10.1016/j.nanoen.2016.08.032). (b) Unsupported matches divided by all pooled DOI matches for each threshold pair in the two-metric cohort. Labels show raw fractions.')
d.add_page_break();d.add_heading('Supplementary results and checks',2)
t=d.add_table(rows=0,cols=6);t.style='Light Shading Accent 1'
for line in [['Analysis','Tasks','DOIs','Pooled','Joint','Gap (%)']]+[[z['pool'] if z['d']=='0' else 'Primary, '+z['d']+' bound(s)',z['tasks'],z['dois'],z['pub'],z['joint'],f"{z['gap']} ({100*float(z['share']):.2f})"] for z in data('overview') if z['pool']=='primary' or z['d']=='0']:
 for c,x in zip(t.add_row().cells,line):c.paragraphs[0].add_run(x).font.size=Pt(9)
P('Pooled and joint counts are DOI–task pairs. Tasks reuse DOIs and thresholds, so counts are descriptive. All thresholds are inclusive. The 331 distinct pairs were reused from the incomplete-query study. The localized subset requires both value–unit matches with a metric name or alias nearby. This filter changes the sample and does not independently validate system attribution. The six two-bound tasks are a subset of the original 24, applied to a larger cohort. Do not add counts across analyses.')
for z in audit:P(z['doi']+' — '+z['note'])
d.save(o/'Section_3_4_cross_system.docx')

