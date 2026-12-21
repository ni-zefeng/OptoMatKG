from pathlib import Path
import csv,zipfile
from docx import Document
from docx.shared import Pt, Inches
p=Path('revision/paper');o=Path('revision/section32_ablation')
d=Document();d.sections[0].left_margin=d.sections[0].right_margin=Inches(.75);d.styles['Normal'].font.name='Times New Roman';d.styles['Normal'].font.size=Pt(10)
d.add_heading('3.2 Retrieval performance and graph enhancement',2)
P=d.add_paragraph
P('We evaluated source-system recovery over 210,619 indexed systems. Each query had one reference DOI–system pair. The synthetic (n = 500), retrospective (n = 300) and supplementary (n = 157) cohorts had been examined during development. Synthetic queries reused indexed profile fields. These exploratory comparisons quantify recovery of a designated source and do not establish relevance to independently authored queries. Encoder comparisons are reported in Table S8.')
P('The two retrieval channels recovered complementary sets of targets (Figure 3a). Among 500 synthetic queries, both channels retrieved the reference system in their top 500 for 343 queries. Graph retrieval alone succeeded for 88 queries and dense retrieval alone for 38. Neither succeeded for 31. Weighted reciprocal rank fusion retained all 343 shared hits, 84 of the 88 graph-only hits and 27 of the 38 dense-only hits. The union covered 469 targets across two lists of up to 500 candidates each. The fused list recovered 454 targets at a fixed depth of 500.')
P('Relative to Qwen3 alone, fusion gained 84 hits and lost 11, increasing Recall@500 from 76.20% to 90.80% (Figure 3b). Graph retrieval alone reached 86.20%. At depths of 50 and 100, fusion improved recall over Qwen3 by 20.60 and 19.20 percentage points (pp), respectively. At depth 500, the net gains over Qwen3 were 62/300 and 31/157 on the retrospective and supplementary cohorts.')
P('To isolate ranking effects, we retrained LambdaMART after removing each feature group while holding the dual-channel candidate pool, GTE scores and fusion weights fixed (Figure 3c). Removing all nine typed features retained the three retrieval ranks and channel overlap indicator. The full model minus this four-feature variant yielded final MRR@10 differences of +0.0041, −0.0019 and +0.0021 across the three cohorts. All three pointwise 95% paired bootstrap intervals included zero. The results show no consistent incremental advantage of the nine typed features after final rank fusion.')
P('With 500 GTE evaluations per query, OptoMatKG exceeded Qwen3 + GTE by 13.40, 17.33 and 16.56 pp in Hit@10 (Figure 3d, all Holm-adjusted p < 0.001, Table S9). This comparison includes changes in both candidate generation and ranking. The earlier BM25 + LambdaMART pipeline remained ahead of OptoMatKG by 10.00, 6.00 and 1.27 pp, respectively. The clearest contribution of graph retrieval was improved target coverage at a fixed candidate depth.')
d.add_page_break()
d.add_picture(str(p/'Figure3_v5.png'),width=Inches(6.95))
P('Figure 3. Channel complementarity and feature ablation in OptoMatKG. (a) Synthetic queries grouped by reference-system recovery in the top 500 of each channel. Bar segments show recovery after fusion at the same depth. (b) Synthetic recall before reranking. (c) Final MRR@10 of the full pipeline minus that of each retrained variant. Rows identify omitted features. The last row jointly removes match counts, typed scores and interactions. Positive values favor the full pipeline. (d) Hit@10 differences relative to Qwen3 + GTE with pointwise 95% paired bootstrap confidence intervals.')
d.add_heading('Supplementary methods',2)
P('The original split comprised 1,475 training and 200 validation queries. Training and early stopping used the 1,375 and 191 queries, respectively, with a reference in the fixed top 500. We excluded held-out target DOIs from training negatives. Each model was fitted with the original LambdaMART settings and validation NDCG@10 early stopping (patience 25, maximum 300 rounds). Final rank fusion weighted GTE and LambdaMART by 0.75 and 0.25. Ties followed the preceding order. All evaluation queries contributed to the denominator, with zero reciprocal rank for misses. Confidence intervals used 10,000 paired query-level bootstrap samples (seed 12162026) without multiplicity adjustment for ablations. The dense-rank-only control still used the fused candidate pool. Removing typed scores alone retained interactions derived from those scores.')
for stage in ['Final','LTR']:
 d.add_page_break();d.add_heading('Final fusion' if stage=='Final' else 'LambdaMART before final fusion',2)
 t=d.add_table(rows=0,cols=4);t.style='Light Shading Accent 1'
 def row(vals):
  for c,x in zip(t.add_row().cells,vals):
   pp=c.paragraphs[0];pp.paragraph_format.space_after=Pt(4);pp.add_run(x).font.size=Pt(9)
 row(['Configuration','Synthetic','Retrospective','Supplementary'])
 rows=[r for r in csv.DictReader((o/'ablation.csv').open(encoding='utf-8-sig')) if r['stage']==stage]
 assert len(rows)==27
 for j,name in enumerate(['Full model','Remove ranks','Remove overlap','Remove counts','Remove typed scores','Remove interactions','Remove all nine typed features','Three ranks only','Dense rank only']):
  row([name]+[f"{100*float(r['hit10']):.2f}% / {float(r['mrr']):.4f}"+(f"\n{float(r['delta_mrr']):+.4f}\n[{float(r['lo']):.4f}, {float(r['hi']):.4f}]" if j else '') for r in rows[3*j:3*j+3]])
 P('Cells report Hit@10 / MRR@10, followed by the full-minus-variant MRR@10 difference and its pointwise 95% confidence interval.')
d.save(p/'Section32_experiments.docx')
with zipfile.ZipFile(p/'Section32_experiments.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in [*o.glob('*.csv'),*o.glob('*.txt'),'scripts/section32_ablation.py','scripts/plot_fig3_v5.py','scripts/section32_report.py','revision/graph_v3/metrics.csv',p/'paired_3_2_final.csv',p/'Section32_experiments.docx',p/'Figure3_v5.png',p/'Figure3_v5.pdf',p/'Figure3_v5.svg']:z.write(f)
 z.writestr('README.txt','Plot with python scripts/plot_fig3_v5.py from extracted root. Retraining requires the original project graph_v3 and gte_v5 caches and LightGBM 4.6.0. Run python scripts/section32_ablation.py from repository root. Zero rank means absent. new = Synthetic, legacy_extra = Supplementary.')
