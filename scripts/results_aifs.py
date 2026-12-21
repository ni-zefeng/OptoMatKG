from docx import Document
from docx.shared import Pt, Inches
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
from zipfile import ZipFile
import csv
root=Path('revision');p=root/'paper'
def rows(name):
 with (root/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(d,header,body,width):
 t=d.add_table(rows=0,cols=len(width));t.style='Table Grid';t.autofit=False
 for j,v in enumerate(width):t.columns[j].width=Inches(v)
 for i,row in enumerate([header]+body):
  rr=t.add_row();rr._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
  if i==0:rr._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
  for j,z in enumerate(row):
   c=rr.cells[j];c.width=Inches(width[j]);q=c.paragraphs[0];q.paragraph_format.space_before=Pt(4);q.paragraph_format.space_after=Pt(4);q.paragraph_format.line_spacing=1
   x=q.add_run(str(z));x.font.name='Times New Roman';x.font.size=Pt(10);x.bold=i==0 or str(row[0])=='OptoMatKG'
   if i==0:
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E3EDF3');c._tc.get_or_add_tcPr().append(sh)
def save(d,name):
 f=p/(name+'.docx');d.save(f)
 with ZipFile(f) as z:assert z.testzip() is None
 print(name,len(Document(f).tables))
s=Document(p/'Supporting_Information.docx')
s.add_page_break();s.add_heading('Supplementary Note 1. Experimental setup and evaluation',1)
S=s.add_paragraph
S('The source-recovery experiment and the photovoltaic screening experiment use different units of evaluation. Table S8 lists the inputs to each analysis. Tables S1–S3 describe the ranking features, model settings and graph snapshot.')
S('Table S8. Data used for training, validation and evaluation. Counts refer to the units named in the first column.','Caption')
table(s,['Data','Count','Role'],[
('Indexed systems','210,619','Search space for all source-recovery queries'),
('Training queries','1,475','Fit LambdaMART on 1,375 groups with the target in the pool'),
('Validation queries','200','Select retrieval and ranking settings'),
('Synthetic queries','500','Recover sources of profile-derived queries'),
('Retrospective queries','300','Compare methods on previously evaluated queries'),
('Supplementary queries','157','Additional source-recovery comparison'),
('Photovoltaic systems','555','Complete records from 243 DOI keys'),
('Screening tasks','24','Six sets of thresholds with one to four bounds')],[1.88,.84,3.82])
s.add_heading('Reference systems and retrieval metrics',2)
S('A hit requires both the normalized DOI key and the system index to match the single designated reference. Other relevant systems receive no credit. Hit@10 is the fraction of queries with a hit among the first ten positions. Mean reciprocal rank at ten (MRR@10) averages the reciprocal of the one-based reference rank, assigning zero to every miss, including first-stage misses. Recall@500 is the fraction of queries whose reference appears among the first 500 candidates.')
S('The full index includes the target systems. All three evaluation cohorts were examined during development. Synthetic queries can repeat terms from indexed profiles. The comparisons measure source recovery under these conditions and do not establish generalization to independently authored requests.')
s.add_heading('Comparators and statistical analysis',2)
S('BM25 ranks profiles by lexical matching. Table S4 reports dense retrieval alone. For the primary comparison, Qwen3 alone and the two-channel retriever each supply 500 systems to GTE. The dual-channel GTE control omits final rank fusion. The earlier BM25-based pipeline is reported separately as a historical comparator. Its upstream processing differs from the primary comparison.')
S('We used two-sided exact McNemar tests on discordant Hit@10 outcomes and applied Holm correction to the three primary comparisons. We estimated 95% intervals with 10,000 paired query-level bootstrap samples. Queries sharing a study may be correlated. The screening tasks have overlapping bounds and are summarized descriptively in Tables S6 and S7.')
s.add_page_break();s.add_heading('Supplementary Note 2. Selection of reranking settings',1)
V=rows('gte_v5/validation.csv')
assert len(V)==20
best=max(V,key=lambda z:(float(z['mrr10']),float(z['hit10'])))
assert best['depth']=='500' and best['weight']=='0.25'
S('Table S9. Validation results for 200 queries. Each cell reports Hit@10 (%) / MRR@10. Column headings give the weight assigned to the domain rank. The remaining weight is assigned to the GTE rank.','Caption')
def pair(z):return f"{100*float(z['hit10']):.2f} / {float(z['mrr10']):.4f}"
weights=[0,.25,.50,.75,1]
table(s,['Depth','0','0.25','0.50','0.75','1.00'],[[n]+[pair(next(z for z in V if int(z['depth'])==n and float(z['weight'])==w)) for w in weights] for n in [50,100,200,500]],[.65]+[1.18]*5)
S('The highest validation MRR@10 was 0.6213 at a depth of 500 and a domain weight of 0.25. Hit@10 was 83.50%. The reciprocal rank offset was fixed at 10. All results in Table S9 are validation estimates.')
save(s,'Supporting_Information_AIFS')
d=Document();sec=d.sections[0];sec.left_margin=sec.right_margin=Inches(.86)
st=d.styles['Normal'];st.font.name='Times New Roman';st.font.size=Pt(12);st.paragraph_format.line_spacing=1.15
P=d.add_paragraph
def h(t):d.add_heading(t,2)
d.add_heading('3. Results',1)
h('3.1. System-level associations and numerical evidence')
P('OptoMatKG contains 2,625,359 nodes and 3,833,209 relationships. The 76,065 study records with system-level information describe 210,619 investigated systems. We used these identifiers to examine how often a publication-level join combines fields that do not appear together in any single system record. Supplementary Note 1 describes the evaluation protocol.')
P('Across 27,074 studies with at least two systems containing both material and structure descriptions, joining fields by publication produced 175,961 distinct within-study pairs. Of these, 81,692 occurred within an individual system. The remaining 94,269 pairs (53.57%) arose from joining across systems. This difference measures the effect of the join key. Incomplete extraction could also explain why a pair is absent from the system records.')
P('The effect varied by field. All 100,724 material–process pairs and 62,199 process–structure pairs were observed within individual systems under the same inclusion criteria (Table S3).')
P('Of 120,358 performance records containing a scalar value and an explicit unit, 63,883 had a matching value and unit in the retained text. A metric name or recognized alias also appeared nearby for 27,404 records. Such matches help locate evidence but cannot establish which device a passage describes.')
h('3.2. Recovery of reference systems')
P('On 500 synthetic queries, OptoMatKG recovered 429 designated systems in the top ten, compared with 362 for Qwen3 followed by GTE. Both methods scored 500 query–system pairs per query. The difference in Hit@10 was 13.40 percentage points (95% confidence interval 9.80–16.80), with 78 gains and 11 losses. Table 1 reports performance across the three cohorts.')
P('Table 1. Source-system recovery. Each cell gives Hit@10 (%) / mean reciprocal rank at ten (MRR@10). Cohort sizes are shown in parentheses.','Caption').paragraph_format.keep_with_next=True
M={(z['split'],z['method']):z for z in rows('gte_v5/metrics.csv')}
for z in rows('dense_v3/summary.csv'):
 if z['model']=='qwen_last':M[z['split'],'qwen']=z
for z in rows('rank_v2/depth_summary.csv'):
 if z['model']=='all500':M[z['split'],'old']=z
body=[[name]+[pair(M[k,m]) for k in ['new','retrospective','legacy_extra']] for name,m in [('BM25','bm25'),('Qwen3','qwen'),('Qwen3 + GTE','qwen_gte'),('Dual retrieval + GTE','fusion_gte'),('OptoMatKG','selected'),('Earlier BM25 pipeline','old')]]
print(body)
table(d,['Method','Synthetic (500)','Retrospective (300)','Supplementary (157)'],body,[1.85,1.42,1.59,1.74])
P('Against Qwen3 + GTE, the gains were 17.33 percentage points on retrospective queries and 16.56 points on supplementary queries. All three paired comparisons yielded Holm-adjusted p < 0.001 (Table S5). The earlier BM25-based pipeline achieved the highest Hit@10 and MRR@10 in every cohort. Profile-derived wording may favor lexical matching. All three cohorts had been examined during development, limiting conclusions about new user queries.')
h('3.3. Contributions of candidate generation and reranking')
P('Adding typed graph labels increased the number of synthetic targets in the top 500 from 381 to 454, raising Recall@500 from 76.20% to 90.80%. With GTE as the sole reranker, this change raised Hit@10 from 72.40% to 85.20%. Candidate generation therefore accounted for 64 of the 67 net additional hits observed with the full pipeline.')
P('Adding the domain rank to GTE produced four gains and one loss on the synthetic cohort (unadjusted p = 0.375). MRR@10 increased by 0.0270 (95% interval 0.0152–0.0387). On retrospective queries, this step reduced the number of hits by one.')
P('Replacing the learned domain rank with the original fusion rank yielded 86.20% Hit@10 and 0.6744 MRR@10 on synthetic queries. Using four ranking features yielded 85.80% and 0.6757, compared with 85.80% and 0.6798 for all 13 features. The small differences leave the benefit of the additional features uncertain. Tables S4, S5 and S9 report the encoder comparisons, ranking ablations and validation grid.')
h('3.4. Screening under multiple photovoltaic constraints')
P('We examined quantitative screening separately on 555 photovoltaic systems from 243 DOI keys. Nineteen of 24 tasks had at least one eligible system. Across the 190 top-ten positions for these tasks, at most 170 could be filled because several tasks had fewer than ten eligible systems.')
P('GTE returned 79 qualifying results, compared with 60 for BM25, 37 for Qwen3 and 25 for E5. BM25 retrieved at least one eligible system for all 19 answerable tasks, whereas GTE did so for 18. All unfiltered methods returned candidates for the five tasks with no eligible systems. The exact filter filled all 170 feasible positions and abstained on all five empty tasks (Table S6). This ceiling follows from using the same structured fields for filtering and defining eligibility.')
h('3.5. Efficiency consistency and evidence gaps')
P('Assuming an irradiance of 100 mW/cm², calculated and recorded power conversion efficiencies (PCEs) agreed within one percentage point for 536 of 555 systems (96.58%). The median absolute difference was 0.0128 percentage points. Nineteen systems from 15 DOI keys exceeded the tolerance. Standard irradiance cues appeared in the document text for 385 systems, in at least one metric record for 132, and in all four records for only 90. Of the latter, 87 met the tolerance (Table S7).')
P('For example, system 0 under DOI 10.1117/12.2005457 had a recorded PCE of 13.64%. Its voltage of 1.034 V, current density of 22.49 mA/cm² and fill factor of 80.12% implied 18.63% under the assumed irradiance. The record mentions simulation. The discrepancy warrants checking the operating conditions before treating it as an extraction error.')
P('For a query requiring at least 0.8 V open-circuit voltage, 20 mA/cm² short-circuit current density, 70% fill factor and 12% PCE, 16 systems met all four thresholds. Fourteen passed the consistency check and eight had nearby metric names for all four values. Seven passed both checks. None of these seven had standard irradiance cues in all four metric records. The shortlist therefore leaves a key question unresolved for every candidate. Were the four values obtained under comparable illumination?')
P('Across all tasks, tightening the residual tolerance from 2 to 0.1 percentage points while requiring four text matches reduced the pool from 108 to 97 systems. All 19 answerable tasks still had a match. At the primary tolerance of one percentage point, requiring four irradiance cues in an additional sensitivity analysis reduced the pool from 106 to 22 systems and coverage from 19 to 12 tasks. The availability of condition information had a larger effect on task coverage than the tested changes in numerical tolerance.')
save(d,'Section_3_Results_AIFS')
