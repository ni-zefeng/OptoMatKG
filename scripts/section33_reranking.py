import csv,re
from docx import Document
from docx.shared import Pt, Inches
from pathlib import Path
p=Path('revision/paper')
def read(f):return list(csv.DictReader(open('revision/gte_v5/'+f+'.csv',encoding='utf-8-sig')))
d=Document();s=d.sections[0];s.left_margin=s.right_margin=Inches(.7);d.styles['Normal'].font.name='Times New Roman';d.styles['Normal'].font.size=Pt(11)
def P(x):
 a=d.add_paragraph()
 for v in re.split(r'\b(p|w)\b',x):a.add_run(v).italic=v in ['p','w']
d.add_heading('3.3 Reranking ablation and parameter sensitivity',2)
P('Dual-channel retrieval increased Recall@500 from 72.00% to 92.67% on retrospective queries and from 71.34% to 91.08% on supplementary queries (Table S11a). With the same 500 candidates per query, adding GTE to LambdaMART through rank fusion improved Hit@10 over DC + LTR by 12.20, 11.33 and 7.01 percentage points on the synthetic, retrospective and supplementary cohorts, respectively (Table 1). On synthetic queries, adding the LambdaMART ranking to GTE produced a smaller gain of 0.60 percentage points (four gains and one loss, exact McNemar p = 0.375 before correction and p = 1.000 after Holm correction across 12 comparisons, Table S9).')
P('Before cross-encoder reranking, the 13-feature LambdaMART model achieved the highest validation MRR@10 (0.5398), compared with 0.5077 for the four-feature model and 0.4448 for the initial fusion ranking. We therefore used the 13-feature ranker for the parameter search. When combined with GTE on synthetic queries, the initial fusion ranking recovered two more targets than the learned ranking (431 vs. 429, 86.20% vs. 85.80%). The MRR@10 difference favoring the learned ranking was 0.0054 (95% paired bootstrap CI [−0.0024, 0.0134]). This comparison provides no clear evidence of an advantage for the learned ranking on this cohort (Table S11b).')
P('We evaluated 20 configurations on 200 validation queries, crossing reranking depths of 50, 100, 200 and 500 with LambdaMART weights w of 0, 0.25, 0.50, 0.75 and 1.00. GTE received weight 1 − w. The configuration selected by validation MRR@10 (depth 500, w = 0.25) also achieved the highest Hit@10 (83.50%). At this depth, MRR@10 was 0.5943 for GTE alone, 0.6213 for the selected fusion and 0.5398 for LambdaMART alone (Table S11c).')
d.save(p/'Section_3_3_reranking.docx')
d._element.body.clear_content()
def table(title,rows):
 d.add_paragraph().add_run(title).bold=True
 t=d.add_table(rows=0,cols=len(rows[0]));t.style='Light Shading Accent 1'
 for i,row in enumerate(rows):
  for j,(c,x) in enumerate(zip(t.add_row().cells,row)):
   a=c.paragraphs[0];a.alignment=int(j>0);a.paragraph_format.space_after=Pt(3);a.paragraph_format.space_before=Pt(3);r=a.add_run(x);r.font.size=Pt(9);r.bold=i==0 or x=='83.50 / 0.6213'
co=['Synthetic','Retrospective','Supplementary']
rows=[['Cohort','n','Dense','Graph','Dual-channel']]
for name,z in zip(co,[z for z in csv.DictReader(open('revision/section32_ablation/overlap.csv',encoding='utf-8-sig')) if z['k']=='500']):
 rows.append([name,z['n']]+[f"{100*int(z[k])/int(z['n']):.2f}" for k in ['dense','graph','fusion']])
table('Table S11a. Recall@500 (%) before reranking.',rows)
rows=[['Cohort','GTE + initial rank','GTE + learned rank','ΔMRR@10','95% CI']]
for name,z in zip(['Validation']+co,[r for r in read('ablation') if r['method']=='fusion_prior']):
 b=next(r for r in read('metrics') if r['method']=='selected' and r['split']==z['split'])
 rows.append([name]+[f"{100*float(r['hit10']):.2f} / {float(r['mrr10']):.4f}" for r in [z,b]]+[f"{float(z['delta_mrr']):+.4f}",f"[{float(z['low']):.4f}, {float(z['high']):.4f}]"])
table('Table S11b. Comparison of the initial and learned rankings combined with GTE.',rows)
P('Scores are Hit@10 (%) / MRR@10. Both variants use 500 candidates and weights of 0.75 for GTE and 0.25 for the other ranking. Differences are learned minus initial. Intervals are pointwise estimates from 10,000 paired query-level bootstrap resamples.')
rows=[['Depth','0','0.25','0.50','0.75','1.00']]
for k in ['50','100','200','500']:
 rows.append([k]+[f"{100*float(r['hit10']):.2f} / {float(r['mrr10']):.4f}" for r in read('validation') if r['depth']==k])
table('Table S11c. Validation Hit@10 (%) / MRR@10 by reranking depth and LambdaMART weight.',rows)
P('Columns give the LambdaMART weight w. Candidates were truncated in LambdaMART order before GTE scoring. Tied GTE scores retained that order. At depth 500 and w = 0, this tie rule yields MRR@10 of 0.5943, compared with 0.5940 when ties follow the initial fusion order.')
d.save(p/'Table_S11_reranking.docx')
print(rows[3],len(Document(p/'Table_S11_reranking.docx').tables))
