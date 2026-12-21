from scripts.live_graph_benchmark import *
p=Path('tests/evaluation/results/extractor_compare_20260702_113457/compare_batch.json')
keys=[r['paper_id'] for r in json.loads(p.read_text(encoding='utf8'))['models']['deepseek-chat']['per_paper']]
with driver() as d,d.session(database='test0915',default_access_mode=READ_ACCESS) as s:
 rows=s.run("""MATCH (st:Study)-[:HAS_SYSTEM]->(s:System)-[:HAS_PERFORMANCE]->(p:Performance)
 WHERE toLower(replace(st.studyId,'/','')) IN $keys
 RETURN st.studyId AS doi,s.sysId AS sys,p.perfName AS metric,p.perfValue AS value,p.unit AS unit""",keys=keys).data()
 (OUT/'graph_pdf_points.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
 print(len(rows),len(set(r['doi'] for r in rows)),rows[:2])
