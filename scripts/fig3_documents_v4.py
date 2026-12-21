from docx import Document
from docx.shared import Inches,Pt
from pathlib import Path
import csv,zipfile
p=Path('revision/paper')
d=Document(p/'Table_S8_dense_v3.docx')
d.paragraphs[1].text=d.paragraphs[1].text.replace('Values are','Table S8a values are')
d.paragraphs[0].text='Table S8a. Full-index Hit@10 by encoder and pooling configuration.'
d.paragraphs[0].runs[0].bold=True
d.add_page_break()
d.add_paragraph().add_run('Table S8b. Source-system recall (%) by candidate depth.').bold=True
rr=list(csv.DictReader((p/'Figure3_recall_v4.csv').open()))
for i in range(0,16,4):
 r=rr[i];d.add_paragraph().add_run(f"{r['cohort']} (n = {r['n']})").bold=True
 t=d.add_table(rows=5,cols=7);t.style='Light Shading Accent 1';t.autofit=False
 for j,col in enumerate(t.columns):
  col.width=Inches(2.1 if j==0 else .78)
  for c in col.cells:c.width=col.width
 for l,values in enumerate([['Encoder']+['@'+str(k) for k in [10,50,100,200,500,1000]]]+[[z['encoder']]+[f'{float(v):.2f}' for v in list(z.values())[3:]] for z in rr[i:i+4]]):
  for j,x in enumerate(values):
   a=t.cell(l,j).paragraphs[0];a.alignment=int(j>0);a.paragraph_format.space_after=Pt(2);a.paragraph_format.space_before=Pt(2)
   a.add_run(x).font.size=Pt(9)
d.add_paragraph('Each query has one reference system. Recall@K counts the fraction of queries whose target DOI and system identifier occur together within the first K candidates. Recall@10 therefore equals Hit@10. All values precede reranking.')
d.save(p/'Table_S8_v4.docx')
d=Document();d.styles['Normal'].font.name='Times New Roman';d.styles['Normal'].font.size=Pt(10)
d.sections[0].left_margin=d.sections[0].right_margin=Inches(.75)
d.add_heading('3.2 Retrieval Performance and Graph Enhancement',2)
d.add_paragraph('We assessed candidate generation by measuring the fraction of queries for which the reference DOI and system identifier appeared together among the top K candidates before reranking. With one reference system per query, Recall@10 equals Hit@10. We compared four dense encoders at six depths on 500 synthetic queries (Figure 3a). At the reranking depth of 500, E5-base-v2 recovered 78.60% of reference systems, followed by Qwen3-Embedding-0.6B (76.20%), BGE-small-en-v1.5 (72.00%) and all-MiniLM-L6-v2 (62.80%). At K = 1,000, E5 and Qwen3 both reached 82.60%. On the separate 200-query validation set, Qwen3 achieved the highest Recall@500 (72.50%). BGE and MiniLM were evaluated after the pipeline was fixed. Table S8 reports Hit@10 and recall across cohorts, together with the MatBERT diagnostics.')
d.add_paragraph('On the same synthetic queries, typed graph retrieval alone recovered 86.20% of reference systems at K = 500 (Figure 3b). Weighted reciprocal rank fusion of the Qwen3 and graph rankings increased Recall@500 to 90.80% (454/500), a net gain of 73 targets over Qwen3 alone (381/500) and 23 over graph retrieval alone (431/500). The dual-channel gains over Qwen3 at K = 50 and 100 were 20.60 and 19.20 percentage points, respectively.')
d.add_picture(str(p/'Figure3_v4.png'),width=Inches(6.8))
d.add_paragraph('Figure 3. Candidate recall and top-ten source-system recovery. (a) Recall@K for four dense encoders on 500 synthetic queries, with K on a logarithmic scale. (b) Recall before reranking for Qwen3, typed graph retrieval and their rank fusion on the same queries. (c) Hit@10 differences between OptoMatKG and Qwen3 + GTE in percentage points (pp), with pointwise 95% paired bootstrap confidence intervals. (d) Query counts for which only OptoMatKG (gained) or only Qwen3 + GTE (lost) recovered the reference system in the top ten.')
d.save(p/'Section_3_2_Figure3_v4.docx')
with zipfile.ZipFile(p/'Figure3_v4_source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in ['scripts/plot_fig3_v4.py','scripts/fig3_prepare_v4.py','revision/fig3_dense/ranks_v4.csv','revision/fig3_dense/metrics.csv','revision/graph_v3/metrics.csv',p/'paired_3_2_final.csv',p/'Figure3_recall_v4.csv']:z.write(f)
 z.writestr('README.txt','Run python scripts/plot_fig3_v4.py with numpy, matplotlib and Times New Roman installed. Ranks are one-based. Zero means outside the first 1000. The optional preparation step needs original project data.')
