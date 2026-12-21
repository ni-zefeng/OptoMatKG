from docx import Document
from docx.shared import Pt,Inches
from pathlib import Path
from copy import deepcopy
import csv,re
p=Path('revision/paired_fields');out=Path('revision/paper')
def doc():
 d=Document();s=d.sections[0];s.left_margin=s.right_margin=Inches(.75);d.styles['Normal'].font.name='Times New Roman';d.styles['Normal'].font.size=Pt(11);return d
def para(t):
 a=d.add_paragraph()
 for s in re.split(r'\b(p)\b',t):a.add_run(s).italic=s=='p'
d=doc();d.add_heading('3.3 Retrieval robustness under incomplete photovoltaic queries',2)
para('We generated five paired queries for each of 500 photovoltaic systems from distinct DOIs by varying the availability of material, process and performance information (Supplementary Note 3 and Table S11). Each variant retained the same reference system. We used two-sided exact McNemar tests with Holm correction across five source-recovery comparisons and, separately, four comparisons per screening endpoint.')
para('OptoMatKG achieved Hit@10 values of 98.60%, 96.20% and 94.60% for complete queries and queries omitting process or performance information, respectively (Figure 4(a)). These exceeded Qwen3 + GTE by 4.40, 9.80 and 5.60 percentage points (all adjusted p < 0.001). Without material information, Hit@10 was 46.20% versus 48.20%. With performance thresholds alone, it was 6.20% versus 7.60% (both adjusted p = 0.743).')
para('All 500 indexed profiles contained process descriptions, but only 82 systems (16.40%) had an explicit process link in the graph snapshot. When material information was omitted, OptoMatKG recovered 80/82 systems with such links and 151/418 without them. This subgroup comparison does not isolate the effect of process links.')
para('Removing both material and process information left 331 distinct threshold pairs among the 500 queries. We counted each pair once for screening (Figure 4(b)). OptoMatKG returned at least one top-ten system meeting both numerical bounds for 278/331 queries (83.99%), compared with 290/331 (87.61%) for Qwen3 + GTE (adjusted p = 0.146). Requiring local text matches for both measurements widened the gap to 9.67 percentage points (122/331 vs. 154/331, 36.86% vs. 46.53%, adjusted p = 0.0088). At depth 500, the corresponding counts were 308 and 307. Thus, similar candidate coverage translated into fewer top-ten results with locatable evidence for OptoMatKG. Text localization does not verify device attribution or measurement conditions.')
d.add_picture(str(p/'Figure4_paired.png'),width=Inches(6.95))
para('Figure 4. Retrieval under field omission. (a) Exact source-system Hit@10 for 500 targets per condition. Bold values indicate row maxima. (b) Percentage of 331 distinct performance-only queries with at least one top-ten system meeting both lower bounds, with and without local text matches for both measurements.')
d.save(out/'Section_3_3_checked.docx')
d=doc();old=Document(out/'Section32_experiments.docx')
for i,t in enumerate(old.tables):
 if i:d.add_page_break()
 d.add_heading(['Table S10(a). Feature ablations after final rank fusion','Table S10(b). Feature ablations before GTE reranking'][i],2)
 d._element.body.insert(-1,deepcopy(t._tbl))
 para(old.paragraphs[13].text)
 if i==1:para(old.paragraphs[10].text)
d.add_page_break();d.add_heading('Supplementary Note 3. Paired photovoltaic queries',2)
para('We sampled 500 distinct DOI groups from 576 eligible groups (seed 12162026). Each target had material labels in the graph, process descriptions in the indexed profile and usable voltage and current-density measurements. The graph snapshot used for retrieval included process edges for only 82 targets. Absence of an edge does not establish absence of a process description in the publication. Filtering overlapping tokens reduces explicit leakage but cannot remove all implicit clues.')
para('No target DOI was a previous reference DOI. Systems from 480 target DOIs had appeared among training negatives. Refitting LambdaMART after excluding candidates from all 500 target DOIs during training and early stopping yielded Hit@10 of 99.00%, 46.20%, 96.40%, 95.00% and 6.20% in the order of Table S11(a). This retrospective comparison uses indexed fields and synthetic queries.')
para('We rounded voltage and current-density lower bounds down to multiples of 0.05 V and 1 mA/cm². Performance-only queries retained 500 target assignments for source recovery. Repeated threshold pairs accounted for 169 duplicate texts. We used each of the 331 distinct pairs once for numerical screening. Shared rankings across repeated texts limit independence in the performance-only source-recovery test.')
def table(title,rows):
 d.add_paragraph().add_run(title).bold=True
 t=d.add_table(rows=0,cols=len(rows[0]));t.style='Light Shading Accent 1'
 for i,row in enumerate(rows):
  for j,(c,v) in enumerate(zip(t.add_row().cells,row)):
   a=c.paragraphs[0];a.paragraph_format.space_after=Pt(2);a.alignment=int(j>0);r=a.add_run(str(v));r.font.size=Pt(9);r.bold=i==0
def read(f):return list(csv.DictReader((p/f).open(encoding='utf-8-sig')))
def fmt(x):return '<0.001' if float(x)<.001 else f'{float(x):.4f}'
scores={(z['method'],z['variant']):z['hits'] for z in read('metrics.csv')}
labs=dict(complete='Complete',no_material='No material',no_process='No process',no_performance='No performance',performance_only='Performance only')
rows=[['Query','OptoMatKG','Qwen3 + GTE','Wins / losses','Raw p','Holm p']]
for z in read('paired.csv'):
 if z['method']=='OptoMatKG' and z['reference']=='Qwen3 + GTE':
  v=z['variant'];rows.append([labs[v],scores['OptoMatKG',v],scores['Qwen3 + GTE',v],z['wins']+' / '+z['losses'],fmt(z['p']),fmt(z['holm'])])
table('Table S11(a). Source-system hits out of 500 targets per condition.',rows)
para('Wins and losses are discordant paired outcomes from the perspective of OptoMatKG. We applied two-sided exact McNemar tests and Holm adjustment over five comparisons.')
d.add_page_break()
rows=[['Query','Endpoint','n','OptoMatKG','Qwen3 + GTE','Wins / losses','Raw p','Holm (4)','Holm (8)']]
for z in read('S11_evidence_tests.csv'):
 rows.append([labs[z['variant']],z['metric'],z['n'],z['opto'],z['gte'],z['wins']+' / '+z['losses'],fmt(z['p']),fmt(z['holm4']),fmt(z['holm8'])])
table('Table S11(b). Top-ten screening successes per distinct query.',rows)
para('Bounds requires both lower bounds in one candidate. Localized also requires local value, unit and metric-name or alias matches for both measurements. The no-performance condition has no numerical bounds. Holm (4) adjusts separately across four variants per endpoint. Holm (8) pools all eight exploratory comparisons as a sensitivity analysis. The localization comparisons were added after inspection of the results.')
table('Table S11(c). Distinct performance-only queries with a jointly qualifying, text-located system at or above each rank cutoff (n = 331).',[['Pipeline','10','50','100','500'],['OptoMatKG','122','243','269','308'],['Qwen3 + GTE','154','293','305','307']])
para('In an additional diagnostic, ordering the same dual-channel pool by GTE alone recovered 121 qualifying queries at depth 10. Ties followed the incoming LambdaMART order. These comparisons do not identify the reason for the difference in text availability.')
d.save(out/'SI_S10_S11_checked.docx')
print(len(Document(out/'SI_S10_S11_checked.docx').tables))
