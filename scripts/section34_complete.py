from pathlib import Path
import csv
from docx import Document
from docx.shared import Inches,Pt
from docx.oxml import OxmlElement as E
from docx.oxml.ns import qn
p=Path('revision/paper')
d=Document();s=d.sections[0];s.left_margin=s.right_margin=Inches(.72);s.top_margin=s.bottom_margin=Inches(.75)
st=d.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(11)
P=d.add_paragraph
d.add_heading('3.4 Evidence-constrained photovoltaic screening',2)
P('We evaluated 24 screening tasks on 555 photovoltaic systems from 243 DOIs with complete records of open-circuit voltage, short-circuit current density, fill factor and power conversion efficiency (PCE). Each task imposed one to four lower bounds. DOI-level screening allowed different systems in the same publication to satisfy different bounds. System-level screening required a single system to satisfy all bounds. Each DOI was counted once per task.')
P('Among 159 DOIs with multiple complete systems, 80 (50.31%) had no single system attaining all four within-publication maxima. The effect on threshold-based screening was smaller. Only 5 of 1,092 DOI–task matches (0.46%) lacked joint support in the extracted records, and none occurred in the six four-constraint tasks. Four discrepancies involved one publication with suspected table extraction errors. Restricting the analysis to records meeting the PCE consistency criterion left one discrepancy among 1,045 matches.')
P('We repeated the six voltage–current density tasks on 2,365 systems from 1,057 DOIs with both measurements available. At lower bounds of 0.80 V and 20 mA/cm², 111 DOIs met the pooled criteria, but only 98 contained a jointly qualifying system. Figure 5(a) illustrates how pooling the voltage of an uncoated InP nanowire device with the current density of a coated device produced an apparent match. Across the six tasks, 39 of 1,220 DOI–task matches (3.20%) lacked joint support (Figure 5(b)).')
d.add_picture('revision/cross_system/Figure5_cross_system.png',width=Inches(7))
P('Figure 5. Cross-system aggregation in photovoltaic screening. (a) The shaded region satisfies both thresholds. The cross combines maxima from two different InP nanowire devices (DOI 10.1016/j.nanoen.2016.08.032). (b) Bars show the percentage of pooled DOI matches lacking a jointly qualifying system. Labels give the corresponding counts and denominators.').runs[0].font.size=Pt(9)
d.add_page_break()
P('Assuming an incident irradiance of 100 mW/cm², calculated and reported PCEs agreed within one percentage point for 536 of 555 systems (96.58%). The median absolute deviation was 0.0128 percentage points. All four measurements could be located in the retained source text for 109 systems, of which 106 also met the consistency criterion. These 106 systems provided at least one candidate for each of the 19 tasks with a numerical match. Requiring explicit irradiance cues in all four metric records reduced coverage to 12 tasks.')
P('For the joint requirements of at least 0.80 V, 20 mA/cm², 70% fill factor and 12% PCE, 16 systems from 13 DOIs met all numerical thresholds. Fourteen passed the consistency check, eight had text matches for all four measurements and seven passed both checks (Table 2). None of the seven had explicit irradiance cues in all four metric records. Their measurement conditions therefore require further verification before direct comparison.')
P('Table 2. Photovoltaic systems meeting all four numerical thresholds and both evidence checks.').runs[0].bold=True
r=[z for z in csv.DictReader((p/'physics.csv').open(encoding='utf-8-sig')) if z['four_pass']=='1' and z['flag']=='0' and z['anchors']=='4']
assert len(r)==7
labels=['Control perovskite cell','MA⁺DFA⁻-treated cell','Mn-doped MAPbI₃','PbCl₂ precursor + 1% PbAc₂','NiOₓ/MAPbI₃/PCBM','IOST-based device','WIZO-based device']
t=d.add_table(rows=0,cols=6);t.autofit=False
for c,w in zip(t.columns,[1.64,.58,.66,.57,.61,2.93]):c.width=Inches(w)
for i,line in enumerate([['System','Voc\n(V)','Jsc\n(mA/cm²)','FF\n(%)','PCE\n(%)','DOI and system ID']]+[[n,z['voc'],z['jsc'],z['ff'],z['pce'],z['system']] for n,z in zip(labels,r)]):
 for j,(c,x) in enumerate(zip(t.add_row().cells,line)):
  c.width=t.columns[j].width;a=c.paragraphs[0];a.alignment=int(j not in [0,5]);a.paragraph_format.space_before=Pt(4);a.paragraph_format.space_after=Pt(4)
  for side in ['left','right']:
   pass
  if not i and j in (1,2):
   a.add_run(x[0]).italic=True;a.add_run(x[1:3]).font.subscript=True;a.add_run(x[3:])
  else:a.add_run(x)
  for v in a.runs:v.font.size=Pt(8.5);v.bold=i==0
  if i in (0,7):
   b=E('w:tcBorders')
   for edge in (['top','bottom'] if not i else ['bottom']):
    u=E('w:'+edge);u.set(qn('w:val'),'single');u.set(qn('w:sz'),'5' if i==0 and edge=='bottom' else '10');b.append(u)
   c._tc.get_or_add_tcPr().append(b)
P('System labels are abbreviated from extracted records. The suffix #sys identifies a system within a DOI. Text localization and numerical consistency do not establish common measurement conditions.').runs[0].font.size=Pt(9)
d.save(p/'Section_3_4_complete.docx')
print(len(Document(p/'Section_3_4_complete.docx').tables[0].rows))
