from pathlib import Path
from decimal import Decimal as D
import re,zipfile
src=Path('scripts/cross_system_report.py').read_text(encoding='utf-8-sig')
out=Path('revision/paper/section34_revised')
out.mkdir(exist_ok=True)
exec(src[:src.index('src=Path')]+src[src.index("r=[z for z in data('tasks')"):src.index('wb=Workbook()')].replace('.867,31.5','.854,31.5').replace("fig.savefig(o/","fig.savefig(out/"))
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn
p=Path('revision/paper')
d=Document()
s=d.sections[0];s.page_height=Inches(11.69);s.page_width=Inches(8.27);s.left_margin=s.right_margin=Inches(.61);s.top_margin=s.bottom_margin=Inches(.72)
st=d.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(11)
st.paragraph_format.space_after=Pt(5);st.paragraph_format.line_spacing=1.0
def write(a,text,size=11,bold=False):
 for x in re.split('(Voc|Jsc|PCErep|PCEcalc)',text):
  if not x: continue
  if x in ('Voc','Jsc','PCErep','PCEcalc'):
   k=3 if x.startswith('PCE') else 1
   rr=a.add_run(x[:k]);rr.italic=k==1
   a.add_run(x[k:]).font.subscript=True
  else:a.add_run(x)
 for v in a.runs:v.font.size=Pt(size);v.bold=bold
def P(*args):write(d.add_paragraph(),*args)
d.add_heading('3.4 Evidence-constrained photovoltaic screening',2)
P('We evaluated 24 screening tasks on 555 photovoltaic systems from 243 publications with complete records of open-circuit voltage (Voc), short-circuit current density (Jsc), fill factor (FF) and power conversion efficiency (PCE). Each task specified one to four lower bounds (Table S6, Supporting Information). DOI-level pooling allowed different systems in a publication to satisfy different bounds. System-level screening required one system to satisfy all bounds. We counted each DOI once per task.')
P('In 80 of 159 publications with multiple complete systems (50.31%), no single system attained all four maxima. Yet a system could still meet all specified thresholds without attaining every maximum. Across the 24 tasks, only 5 of 1,092 pooled DOI–task matches (0.46%) lacked support from a single extracted system. None occurred in the six four-constraint tasks. Four involved one publication with a suspected table extraction error. Restricting the analysis to PCE-consistent records left 1 of 1,045 matches (0.096%) without joint support.')
P('To compare record sets under identical constraints, we examined the same six Voc–Jsc tasks. The share of pooled matches without joint support was 2/245 (0.82%) in the complete set and 39/1,220 (3.20%) when we included all 2,365 systems with both values available. This expanded set covered 1,057 publications, including 645 with multiple systems. At Voc ≥ 0.80 V and Jsc ≥ 20 mA/cm², pooling identified 111 publications, of which 98 contained a qualifying system. Of the two extracted InP devices, the uncoated device met only the voltage threshold and the coated device met only the current density threshold (Figure 5(a)).')
P('The unsupported share rose from 2/637 (0.31%) at the lowest thresholds to 3/7 (42.86%) at the highest, with a small reversal at intermediate thresholds (Figure 5(b)). The highest percentage reflects only three discrepancies among seven matches, limiting inference about high-performance devices.')
d.add_picture(str(out/'Figure5_cross_system.png'),width=Inches(6.95))
P('Figure 5. Cross-system aggregation in photovoltaic screening. (a) Points represent two InP nanowire devices (DOI 10.1016/j.nanoen.2016.08.032). The cross combines their separate maxima in the shaded region where both bounds are met. (b) Labels show pooled DOI matches lacking joint support divided by all pooled matches for each task. The teal bar marks the task in (a) with Voc ≥ 0.80 V and Jsc ≥ 20 mA/cm².',9)
d.add_page_break()
P('Assuming an irradiance of 100 mW/cm², calculated and reported PCE differed by at most one percentage point for 536 of 555 systems (96.58%). The median absolute difference was 0.0128 percentage points. We located all four metrics in the retained source text for 109 systems. Three exceeded the PCE tolerance, leaving 106 systems that passed both checks. These provided at least one candidate for each of the 19 tasks with numerical matches. The other five tasks had no numerical matches. Requiring irradiance cues in all four metric records reduced coverage to 12 of 24 tasks.')
P('For Voc ≥ 0.80 V, Jsc ≥ 20 mA/cm², FF ≥ 70% and PCE ≥ 12%, 16 systems from 13 publications met all numerical thresholds. Fourteen passed the PCE check and eight had text matches for all four metrics. Seven systems from six publications passed both checks (Table 2). None of the seven had explicit irradiance cues in all four metric records. Their measurement conditions therefore require verification before direct comparison.')
P('Table 2. Photovoltaic systems meeting all four thresholds and passing both evidence checks.',10,True)
r=[z for z in read(p/'physics.csv') if z['four_pass']=='1' and z['flag']=='0' and z['anchors']=='4']
assert len(r)==7 and len({z['doi'] for z in r})==6
base=Path('scripts/section34_complete.py').read_text(encoding='utf-8-sig')
exec(next(x for x in base.splitlines() if x.startswith('labels=')))
lines=[['System','Voc\n(V)','Jsc\n(mA/cm²)','FF\n(%)','PCErep\n(%)','PCEcalc\n(%)','|ΔPCE|\n(pp)']]
for i,(lab,z) in enumerate(zip(labels,r),1):
 calc=D(z['voc'])*D(z['jsc'])*D(z['ff'])/100
 diff=abs(calc-D(z['pce']))
 assert diff<=D('.21')
 lines.append([f'{i}. {lab}',z['voc'],z['jsc'],z['ff'],z['pce'],f'{calc:.3f}',f'{diff:.3f}'])
t=d.add_table(rows=0,cols=7);t.autofit=False
for c,w in zip(t.columns,[2.16,.61,.87,.66,.83,.88,.88]):c.width=Inches(w)
for i,line in enumerate(lines):
 for j,(c,x) in enumerate(zip(t.add_row().cells,line)):
  c.width=t.columns[j].width;a=c.paragraphs[0];a.alignment=int(j>0);a.paragraph_format.space_before=Pt(4);a.paragraph_format.space_after=Pt(4)
  write(a,x,9,i==0)
  if i in (0,7):
   b=E('w:tcBorders')
   for edge in (['top','bottom'] if not i else ['bottom']):
    u=E('w:'+edge);u.set(qn('w:val'),'single');u.set(qn('w:sz'),'5' if i==0 and edge=='bottom' else '10');b.append(u)
   c._tc.get_or_add_tcPr().append(b)
P('PCErep denotes reported efficiency. PCEcalc was calculated from Voc, Jsc and FF at an assumed irradiance of 100 mW/cm². All seven absolute differences |PCErep − PCEcalc| were ≤ 0.21 percentage points (pp). Calculated values are displayed to three decimal places for comparison. System labels are abbreviated.',9)
P('Source identifiers by row. The suffix #sys identifies the system within the publication.',9,True)
P('    '.join(f'{i}. {z["system"]}' for i,z in enumerate(r,1)),9)
f=out/'Section_3_4_revised.docx';d.save(f)
check=Document(f);assert len(check.inline_shapes)==1 and len(check.tables[0].rows)==8
print(lines)
with zipfile.ZipFile(out.parent/'Section34_revised.zip','w',zipfile.ZIP_DEFLATED) as z:
 for file in out.iterdir():z.write(file,file.name)
 for name in ['overview.csv','tasks.csv','events.csv']:z.write(o/name,name)


