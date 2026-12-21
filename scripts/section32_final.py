from pathlib import Path
src=Path('scripts/review_section32.py').read_text(encoding='utf-8-sig')
exec(src.split('for doc,file in')[0].replace(' (V2)','').replace('paired_3_2.csv','paired_3_2_final.csv').replace('V2 is an internal comparator','BM25 + LambdaMART is an internal comparator'))
import re
def write_para(a,x):
 a.clear()
 for part in re.split(r'\b(p)\b',x):
  r=a.add_run(part)
  if part=='p':r.italic=True
a=d.paragraphs
write_para(a[1],'We evaluated the OptoMatKG retrieval pipeline (hereafter OptoMatKG) on synthetic (n = 500), retrospective (n = 300) and supplementary (n = 157) queries, reported in this order throughout. A hit required the designated DOI and system identifier to appear together in the top ten among 210,619 indexed systems. Other relevant systems received no credit. All three cohorts had been examined during development, and synthetic queries reused terms from indexed profiles. The results therefore measure source recovery under controlled conditions. Generalization to independently authored queries remains untested.')
write_para(a[2],'After excluding 25 duplicate entries from 2,000 historical queries, we stratified the remainder by source into training (n = 1,475), development validation (n = 200) and retrospective evaluation (n = 300) sets. The validation set shared no normalized queries or target DOIs with any Table 1 cohort. On this development set, Qwen3-Embedding-0.6B (Qwen3) recovered 68/200 targets (34.00%) in the top ten, compared with 51/200 (25.50%) for E5-base-v2. On synthetic queries, E5-base-v2 scored higher than Qwen3 (48.40% vs 46.60%). Mean and [CLS] pooling of the local MatBERT checkpoint each yielded 0/500 hits (Figure 3(a)). Table S8 reports checks specific to these configurations.')
write_para(a[3],'On synthetic queries, Recall@50, Recall@100 and Recall@500 were 57.20%, 63.40% and 76.20% for Qwen3 alone and 70.80%, 76.20% and 86.20% for typed graph retrieval alone (Figure 3(b)). Combining both channels raised recall to 77.80%, 82.60% and 90.80%, respectively. At the reranking depth of 500, fusion made 73 additional targets available on balance (454 vs 381).')
write_para(a[5],'Differences were calculated from exact counts or unrounded scores and may differ from differences between displayed values by up to 0.01 percentage points (pp) for Hit@10 or 0.0001 for MRR@10.')
a[5].runs[0].font.size=Pt(9)
write_para(a[6],'Our earlier BM25 + LambdaMART pipeline achieved the highest Hit@10 and MRR@10 in every cohort (Table 1). It reranked 500 BM25 candidates using 26 features without a cross-encoder. Its Hit@10 lead over OptoMatKG narrowed from 10.00 pp on synthetic queries to 6.00 pp on retrospective queries and 1.27 pp on supplementary queries. Across cohorts, Hit@10 varied by 5.55 pp for OptoMatKG, 14.27 pp for BM25 + LambdaMART and 19.78 pp for BM25. Differences in query construction and sample size preclude attributing these ranges to lexical overlap alone.')
write_para(a[7],'We compared OptoMatKG with BM25, Qwen3 + GTE, Dual-channel + GTE and BM25 + LambdaMART using two-sided exact McNemar tests for Hit@10. We applied Holm correction across all 12 exploratory comparisons. Qwen3 alone served as an encoder reference. Table S9 reports discordant counts, adjusted p values and pointwise 95% confidence intervals from 10,000 paired query-level bootstrap resamples.')
write_para(a[8],'With 500 GTE evaluations per query, OptoMatKG improved Hit@10 over Qwen3 + GTE by 13.40, 17.33 and 16.56 pp (all adjusted p < 0.001). On synthetic queries, it recovered 78 targets missed by Qwen3 + GTE and missed 11 recovered by that baseline (Figure 3(c,d)). Gains over BM25 were 3.60, 12.33 and 17.83 pp (adjusted p = 0.2370, p < 0.001 and p < 0.001, respectively). The advantage of BM25 + LambdaMART over OptoMatKG was significant on the first two cohorts (adjusted p < 0.001 and p = 0.0055). On supplementary queries, OptoMatKG gained eight hits and lost ten (adjusted p = 1.000). This result does not establish equivalence.')
write_para(a[9],'Dual-channel + GTE ranked the same candidates solely by GTE score. Fusing the GTE and LambdaMART rankings changed Hit@10 by +0.60, −0.33 and +2.55 pp (adjusted p = 1.000, 1.000 and 0.500, respectively). MRR@10 increased by 0.0270, 0.0166 and 0.0645. Thus, final fusion improved average reciprocal rank in all three cohorts, with little change in top-ten membership. These comparisons do not assess the quality of evidence linked to retrieved systems.')
write_para(a[10],'Figure 3. Source-system recovery. (a) Synthetic Hit@10 by dense encoder and pooling strategy. (b) Synthetic Recall@50, @100 and @500 for dense, graph-only and dual-channel retrieval. (c) Hit@10 differences between OptoMatKG and Qwen3 + GTE with pointwise 95% bootstrap intervals. (d) Top-ten hits gained and lost by OptoMatKG relative to Qwen3 + GTE in each cohort.')
s.paragraphs[0].text='Table S9. Paired comparisons of source recovery'
write_para(s.paragraphs[1],s.paragraphs[1].text.replace('for MRR differences','for Hit@10 and MRR@10 differences'))
t.cell(0,3).text='Δ Hit (pp) [95% interval]'
for i,z in enumerate(stats,1):
 t.cell(i,3).text=f"{z['hit_pp']:+.2f} [{z['hit_pp_lo']:.2f}, {z['hit_pp_hi']:.2f}]"
for row in t.rows:
 for j,w in enumerate([1,1.28,.61,1.32,.72,1.97]):
  row.cells[j].width=Inches(w)
  for r in row.cells[j].paragraphs[0].runs:r.font.size=Pt(9)
write_para(t.cell(0,4).paragraphs[0],'Adjusted p')
s.add_page_break()
s.add_heading('Diagnostic note for Table S8',1)
s.add_paragraph('The evaluation loaded the tokenizer and encoder from the same local MatBERT directory. Inputs were right-padded and truncated at 512 tokens. We evaluated attention-mask-weighted mean pooling and the first token ([CLS]). Cached half-precision embeddings were normalized in single precision for cosine retrieval.')
ar=np.load('revision/dense_v3/matbert_cards_0.npz')
for k in ['mean','cls']:
 x=ar[k].astype('f')
 assert len(x)==10000 and np.isfinite(x).all()
 n=np.linalg.norm(x,axis=1);assert n.min()>0
 x/=n[:,None]
 u,v=np.random.default_rng(12162026).permutation(len(x)).reshape(2,-1)
 y=(x[u]*x[v]).sum(1)
 msg=f'{k.upper()} pooling yielded a mean cosine similarity of {y.mean():.5f} (SD {y.std():.5f}, 5th–95th percentiles {np.percentile(y,5):.5f}–{np.percentile(y,95):.5f}).'
 print(msg)
 if k=='mean':s.add_paragraph('All vectors in the first 10,000-profile shard were finite and nonzero for both pooling methods. We randomly paired distinct profile indices without replacement (5,000 pairs, seed 12162026) and computed cosine similarities after normalization.')
 s.add_paragraph(msg)
s.add_paragraph('For the first 32 synthetic queries, a saved CPU FP32 check of mean pooling reproduced all 32 cached top-ranked identifiers. Minimum cosine agreement between recomputed and cached vectors exceeded 0.99999 for both queries and reference profiles. Only 18/32 queries scored their reference profile above a shifted control. These checks address numerical reproducibility for a subset. They cannot identify the cause of zero top-ten hits or exclude preprocessing errors shared by both runs. The result applies only to the evaluated checkpoint and pooling settings.')
for doc,name in [(d,'Section_3_2_final'),(s,'S9_and_S8_diagnostics')]:
 f=p/(name+'.docx');doc.save(f)
r=Document(p/'Section_3_2_final.docx').tables[0]
for j in range(1,7):
 runs=[row.cells[j].paragraphs[0].runs[-1] for row in r.rows[2:]]
 assert runs[4].bold and sum(bool(v.bold) for v in runs)==sum(bool(v.underline) for v in runs)==1
