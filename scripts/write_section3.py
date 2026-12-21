from pathlib import Path
from docx import Document
from docx.shared import Pt
import json
p=Path('revision/paper')
c=json.loads(Path('revision/graph_census.json').read_text(encoding='utf-8-sig'))
assert sum(c['relations'].values())==c['edges'] and len(c['relations'])==11 and sum(bool(n) for n in c['labels'].values())==9
d=Document()
d.styles['Normal'].font.name='Times New Roman'
d.styles['Normal'].font.size=Pt(11.5)
P=d.add_paragraph
def h(s):d.add_heading(s,2)
def eq(s):
 a=P(s)
 a.alignment=1
 a.runs[0].font.name='Cambria Math'
d.add_heading('3 Methodology',1)
P('OptoMatKG uses the investigated system as the unit of knowledge organization and retrieval. A single publication can describe several devices that differ in composition, fabrication or measurement conditions. We assign each system a distinct identifier and use it to link graph labels, textual profiles and numerical records. We evaluate two tasks separately. Source recovery ranks systems in the full index for a natural-language query. Quantitative screening examines how well ranked results satisfy explicit constraints in a fixed pool of photovoltaic systems.')
h('3.1 Knowledge graph construction and system identification')
P('The corpus covers optoelectronic devices including photodetectors, light-emitting diodes and solar cells. We use structured records from an LLM-based extraction pipeline. Each study record groups the systems investigated in the publication. For each system, we combine the normalized study DOI key with the zero-based position of the system in the exported list. The position distinguishes records within this version of the export. A DOI key provides a route back to a study but does not establish that the study supports a particular numerical claim.')
P('The graph contains nine populated node classes. Study and System represent the publication and the investigated system, respectively. Material, Process, Structure, Property, Characterization, Measurement and Performance describe the associated scientific information. Eleven directed relationship types connect these classes. For example, HAS_SYSTEM associates a study with its investigated systems, and HAS_PERFORMANCE links a system to its performance records.')
P('The snapshot contains 2,625,359 nodes and 3,833,209 relationships. Of 76,079 study records, 14 lack an investigated-system list. The remaining 76,065 study keys yield 210,619 system identifiers. We checked the reconstructed identifier set against the graph snapshot and the profile index. Numerical checks use the retained JSON records, with the system identifier and metric position locating each entry.')
P('To quantify the effect of the join key, we compare two ways of associating fields within a study. For each pair of fields, we retain systems with both fields populated and require at least two such systems per study. We normalize case and whitespace and preserve each complete field string. For study i, let Aᵢ and Bᵢ denote the sets of distinct values of the two fields. The study-level join yields Jᵢ = Aᵢ × Bᵢ. The system-level set Cᵢ contains only pairs observed together in a system. We compute the fraction of additional pairs as follows.')
eq('ρ = Σᵢ |Jᵢ ∖ Cᵢ| / Σᵢ |Jᵢ|.     (1)')
P('We apply this comparison to material–structure, material–process and process–structure pairs. An additional pair has no observed co-occurrence in the same indexed system. Its validity in the original publication remains unresolved.')
h('3.2 Dense retrieval and matching of typed graph labels')
P('We construct one textual profile per investigated system and encode profiles offline with Qwen3-Embedding-0.6B. At query time, we prepend an instruction requesting an optoelectronic system that matches the specified materials, processes and performance. We truncate inputs to 512 tokens and L2-normalize the final hidden state of the last token. The dot product of the normalized query and profile vectors gives their cosine similarity.')
P('The second channel retrieves systems independently from an inverted index of labels attached to each system in Neo4j. We normalize and deduplicate performance, process and material labels within each type. We omit labels shorter than three characters except for selected domain abbreviations. A label matches when its complete normalized token sequence occurs contiguously in the query.')
P('For label l of type t, let dfₜ(l) count the systems carrying that label and let N denote the total number of systems. Each matched label contributes ln[(N + 1)/(dfₜ(l) + 1)]. We sum these weights separately for performance, process and material to obtain P, R and M. We also index distinct words and adjacent word pairs across the three types. Let W be the sum of inverse-frequency weights for matching fragments, computed from their system frequencies, and L the number of distinct indexed fragments for the system. The graph score is')
eq('G = P + R + M + min(P, R) + 0.5 W / √(1 + L/50).     (2)')
P('The minimum term rewards simultaneous process and performance matches. Fragment overlap allows partial matches to longer labels. This score captures lexical agreement with typed labels. It does not test whether a numerical value satisfies a requested inequality.')
h('3.3 Candidate fusion and reranking')
P('We retain up to 1,000 systems from each channel, requiring positive scores for graph matches. We merge results by system identifier so that different systems from the same publication remain eligible. Let r_d and r_g denote the one-based dense and graph ranks. Weighted reciprocal rank fusion assigns the following score, with a missing channel contributing zero.')
eq('F(q,s) = 1/(60 + r_d) + 2/(60 + r_g).     (3)')
P('We retain the 500 highest-ranked systems. A LambdaMART model assigns a domain rank using 13 features. Four describe the two channel ranks, the fusion rank and whether both channels returned the system. We encode a missing channel rank as 1,001. The remaining nine features comprise three matched-label counts, three type-specific weight sums and the three pairwise minima of those sums.')
P('We train the ranker on query groups whose designated source occurs in the candidate pool. This condition holds for 1,375 of 1,475 training queries and 191 of 200 validation queries. We use validation NDCG@10 for early stopping and retain the selected 18-round model. End-to-end evaluation includes queries whose source is absent from the pool.')
P('The GTE-reranker-ModernBERT-base cross-encoder scores query–profile pairs. We combine its rank r_c with the domain rank r_l using')
eq('S(q,s) = (1 − α)/(10 + r_c) + α/(10 + r_l).     (4)')
P('We evaluate reranking depths of 50, 100, 200 and 500 and α values of 0, 0.25, 0.50, 0.75 and 1 on all 200 validation queries. We select the configuration with the highest MRR@10, using Hit@10 to break ties. The selected depth is 500 and α is 0.25. The dense baseline also scores 500 pairs per query with GTE. Candidate generation costs differ between the two pipelines.')
h('3.4 Evidence checks and multi-constraint photovoltaic screening')
P('We evaluate numerical screening separately from full-index source recovery. For each system, we require one unambiguous positive scalar in a supported unit for each of four metrics. We convert open-circuit voltage (Voc) to V and short-circuit current density (Jsc) to mA/cm². Fill factor (FF) and power conversion efficiency (PCE) must be percentages no greater than 100. We exclude missing or ambiguous records from the complete-case pool without imputing values. This yields 555 systems from 243 DOI keys.')
P('We construct 24 queries by taking the first one, two, three or four metrics from each of six lower-bound vectors ordered as (Voc, Jsc, FF, PCE). A system qualifies when every requested value meets or exceeds its bound. We score all 555 profiles per query using BM25, E5-base-v2, Qwen3-Embedding-0.6B and GTE separately. An additional control applies the exact eligibility rule to the GTE ranking. Because the control and evaluation labels use the same fields, its results measure the attainable coverage under those rules. We count qualifying results in ten positions per answerable task and record abstentions on tasks with no qualifying system.')
P('Table 1. Lower bounds for the photovoltaic screening tasks. Each row generates four queries by successive inclusion of metrics from left to right.','Caption')
t=d.add_table(rows=0,cols=4)
t.style='Light Shading Accent 1'
tasks=json.loads((p/'tasks.json').read_text())
for row in [['Voc (V)','Jsc (mA/cm²)','FF (%)','PCE (%)']]+[r['thresholds'] for r in tasks if r['d']==4]:
 for cell,x in zip(t.add_row().cells,row):cell.text=str(x)
P('To locate potential evidence, we normalize Unicode characters, minus signs and whitespace in retained document text. We first search for a literal value and unit, preserving unit case. We then search for the metric name or a supported alias within approximately 180 characters on either side. A nearby name helps locate a passage but cannot disambiguate samples that share the same value.')
P('For a consistency check, we assume an incident power density of 100 mW/cm². With the units defined above and FF entered as a percentage, the calculated efficiency is')
eq('PCEcalc (%) = Voc × Jsc × FF / 100.     (5)')
P('We flag systems when the absolute difference between calculated and recorded PCE exceeds one percentage point. We examine sensitivity to tolerances of 0.1, 0.5, 1 and 2 percentage points. We also search for standard irradiance expressions in the document text, in any metric remark or method field, and in all four metric records. We report these checks separately because numerical agreement alone cannot establish common illumination conditions. Flagged records remain available for inspection.')
file=p/'Section_3_Methodology.docx'
d.save(file)
print(file,len(Document(file).tables[0].rows))
