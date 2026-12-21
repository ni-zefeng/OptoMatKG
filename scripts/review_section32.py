from pathlib import Path
import csv,numpy as np
from scipy.stats import binomtest
from docx import Document
from docx.shared import Pt,Inches
p=Path('revision/paper')
def read(path):return list(csv.DictReader(open('revision/'+path+'.csv',encoding='utf-8-sig')))
keys=['new','retrospective','legacy_extra']
labels=['Synthetic','Retrospective','Supplementary']
methods=['bm25','qwen','qwen_gte','fusion_gte','all','selected']
names=['BM25','Qwen3','Qwen3 + GTE','Dual-channel + GTE','BM25 + LambdaMART (V2)','OptoMatKG']
old={(z['split'],z['id']):z for z in read('rank_v2/depth500_queries')}
q=read('gte_v5/queries')
print(read('dense_v3/queries')[0].keys())
def rr(x):return ((x>0)&(x<=10))/np.maximum(x,1)
stats=[];values=[]
for k,label in zip(keys,labels):
 a=[z for z in q if z['split']==k]
 assert len(set(z['id'] for z in a))==len(a)
 for z in a:
  b=old[k,z['id']]
  assert z['gold']==b['gold']
  z['all']=b['all']
 x=rr(np.array([int(z['selected']) for z in a]))
 boot=np.random.default_rng(12162026).integers(len(a),size=(10000,len(a)))
 for m in ['qwen_gte','bm25','fusion_gte','all']:
  y=rr(np.array([int(z[m]) for z in a]))
  dif=(x>0).astype(int)-(y>0).astype(int)
  w,l=int(sum(dif>0)),int(sum(dif<0))
  row=dict(cohort=label,baseline=names[methods.index(m)],n=len(a),wins=w,losses=l,p=binomtest(w,w+l).pvalue)
  for t,v in [('hit_pp',100*dif),('mrr',x-y)]:
   row[t]=v.mean();row[t+'_lo'],row[t+'_hi']=np.percentile(v[boot].mean(1),[2.5,97.5])
  stats.append(row)
 vals=[]
 for m in methods:
  if m=='qwen':
   z=next(z for z in read('dense_v3/summary') if z['split']==k and z['model']=='qwen_last')
   vals.append([100*float(z['hit10']),float(z['mrr10'])])
  else:
   y=rr(np.array([int(z[m]) for z in a]))
   vals.append([100*(y>0).mean(),y.mean()])
 values.append(vals)
adj=0
for i,z in enumerate(sorted(stats,key=lambda z:z['p'])):
 adj=max(adj,min(1,(len(stats)-i)*z['p']));z['holm12']=adj
with (p/'paired_3_2.csv').open('w',newline='',encoding='utf-8-sig') as h:
 wr=csv.DictWriter(h,fieldnames=stats[0]);wr.writeheader();wr.writerows(stats)
for z in stats:print(z['cohort'],z['baseline'],z['wins'],z['losses'],*[round(z[t],5) for t in ['hit_pp','mrr','mrr_lo','mrr_hi','holm12']])
print(np.round(values,4))
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
def init():
 d=Document()
 d.sections[0].left_margin=d.sections[0].right_margin=Inches(.75)
 style=d.styles['Normal'];style.font.name='Times New Roman';style.font.size=Pt(11);style.paragraph_format.line_spacing=1.12
 return d
def tab(d,headers,width):
 t=d.add_table(rows=1,cols=len(headers));t.style='Table Grid';t.autofit=False
 for j,h in enumerate(headers):
  t.columns[j].width=Inches(width[j]);t.cell(0,j).width=Inches(width[j])
  t.cell(0,j).text=h
 return t
def format_table(t):
 for i,row in enumerate(t.rows):
  row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
  for j,c in enumerate(row.cells):
   for p0 in c.paragraphs:
    p0.alignment=1 if i<2 or j else 0
    p0.paragraph_format.space_after=Pt(3);p0.paragraph_format.space_before=Pt(3)
    for run in p0.runs:
     run.font.size=Pt(9.5)
     if i<2:run.bold=True
d=init();P=d.add_paragraph
d.add_heading('3.2. Retrieval performance comparison',2)
P('We evaluated recovery of a single designated source system per query in a fixed index of 210,619 systems. All three cohorts had been examined during development, and the synthetic queries were derived from indexed profiles. We therefore interpret the results as controlled comparisons within these cohorts. Generalization to independently authored queries remains to be evaluated.')
P('On the 500 synthetic queries, E5-base-v2 and Qwen3-Embedding-0.6B achieved Hit@10 values of 48.40% and 46.60%, respectively. Direct mean and CLS pooling of the local MatBERT checkpoint each yielded 0/500 hits (Figure 3(a) and Table S8). This result applies to the checkpoint and pooling strategies evaluated here. In the validation cohort, Qwen3 achieved 34.00% Hit@10 compared with 25.50% for E5.')
P('Before reranking, combining Qwen3 with typed graph retrieval increased synthetic Recall@50 from 57.20% to 77.80%, Recall@100 from 63.40% to 82.60% and Recall@500 from 76.20% to 90.80% (Figure 3(b)). These gains of 20.60, 19.20 and 14.60 percentage points indicate that more reference systems reached the reranker across all three depths.')
P('Table 1. Source-system recovery by cohort. Hit@10 is reported as a percentage. Bold and underlined values indicate the highest and second-highest scores in each column, respectively.').paragraph_format.keep_with_next=True
t=tab(d,['Method']+['']*6,[1.81]+[.85]*6);t.add_row()
t.cell(0,0).merge(t.cell(1,0))
for i,(lab,n) in enumerate(zip(labels,[500,300,157])):
 j=1+i*2;t.cell(0,j).merge(t.cell(0,j+1)).text=f'{lab} (n = {n})'
 t.cell(1,j).text='Hit@10';t.cell(1,j+1).text='MRR@10'
mat=np.hstack(values)
for i,name in enumerate(names):
 cells=t.add_row().cells;cells[0].text=name
 for j,v in enumerate(mat[i]):
  run=cells[j+1].paragraphs[0].add_run(f'{v:.4f}' if j%2 else f'{v:.2f}')
  pos=sum(mat[:,j]>v);run.bold=pos==0;run.underline=bool(pos==1)
format_table(t)
P('The strongest method in Table 1 was our earlier BM25 + LambdaMART pipeline (V2). It retrieves 500 profiles with BM25 and applies a 26-feature ranker using lexical overlap and profile-derived label statistics. V2 achieved the highest Hit@10 and MRR@10 in all three cohorts without a GTE pass. Its Hit@10 lead over OptoMatKG was 10.00, 6.00 and 1.27 percentage points in the synthetic, retrospective and supplementary cohorts, respectively.')
P('The observed Hit@10 range across cohorts was 5.55 percentage points for OptoMatKG, compared with 14.27 for V2 and 19.78 for BM25. The cohorts differ in size and query construction. These ranges alone cannot establish robustness to changes in vocabulary. On the supplementary cohort, OptoMatKG recovered eight targets missed by V2 and missed ten recovered by V2.')
P('We compared paired Hit@10 outcomes using two-sided exact McNemar tests with Holm adjustment across 12 comparisons (four comparators and three cohorts). We estimated pointwise 95% confidence intervals using 10,000 paired query-level bootstrap resamples. The expanded comparisons were exploratory (Table S9).')
P('Qwen3 + GTE isolates the effect of changing the pipeline while holding the number of cross-encoder evaluations at 500 per query. Relative to this baseline, OptoMatKG improved Hit@10 by 13.40, 17.33 and 16.56 percentage points, respectively (all adjusted p < 0.001). Figures 3(c) and 3(d) show the intervals and discordant query counts. Against BM25 alone, the gains were 3.60, 12.33 and 17.83 points. Only the latter two were significant after adjustment (both p < 0.001). V2 significantly outperformed OptoMatKG on the first two cohorts (adjusted p < 0.001 and p = 0.0055), while the supplementary comparison was inconclusive (adjusted p = 1.000).')
P('Dual-channel + GTE uses the same candidate pool as OptoMatKG and ranks it solely by the cross-encoder score. Adding the LambdaMART rank through final fusion changed the number of top-ten hits by +3, −1 and +4, respectively (+0.60, −0.33 and +2.55 percentage points). None of these changes was significant after adjustment. MRR@10 increased by 0.0270, 0.0166 and 0.0645. The main gain over dense retrieval came from expanding candidate coverage, while final fusion primarily affected the positions of recovered targets.')
P('Figure 3. Source recovery across retrieval configurations. (a) Dense encoders on synthetic queries. (b) Recall before reranking at three candidate depths. (c) Hit@10 differences between OptoMatKG and Qwen3 + GTE with pointwise 95% bootstrap intervals. (d) Paired gains and losses for the same comparison.')
s=init();s.add_heading('Table S9. Additional paired comparisons',1)
s.add_paragraph('Differences are OptoMatKG minus the comparator. Wins and losses count discordant top-ten outcomes. Hit differences are in percentage points (pp). Exact two-sided McNemar p values are Holm-adjusted over all 12 comparisons. The 95% intervals for MRR differences are pointwise paired bootstrap intervals (10,000 resamples, seed 12162026). All differences use unrounded values.')
t=tab(s,['Cohort','Comparator','Wins / losses','Δ Hit (pp)','Adjusted p','Δ MRR@10 [95% interval]'],[1.12,1.46,.68,.75,.85,2.04])
for z in stats:
 c=t.add_row().cells
 for cell,v in zip(c,[z['cohort'],z['baseline'],f"{z['wins']} / {z['losses']}",f"{z['hit_pp']:+.2f}",'<0.001' if z['holm12']<.001 else f"{z['holm12']:.4f}",f"{z['mrr']:+.4f} [{z['mrr_lo']:.4f}, {z['mrr_hi']:.4f}]"]):cell.text=v
format_table(t)
for c in t.rows[1].cells:
 for run in c.paragraphs[0].runs:run.bold=False
s.add_paragraph('V2 is an internal comparator. BM25 uses k1 = 1.2 and b = 0.75. LambdaMART scores the 500 candidates using nine base features and 17 profile-derived features covering label rarity, interactions, partial matches and shared neighbors. Both pipelines recover DOI–system keys. No comparative conclusion about evidence quality or end-to-end latency follows from these rankings.')
for doc,file in [(d,'Section_3_2_revised'),(s,'Table_S9_paired_addendum')]:
 f=p/(file+'.docx');doc.save(f);assert len(Document(f).tables)==1
