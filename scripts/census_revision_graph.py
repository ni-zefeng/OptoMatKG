"""Count the database snapshot and compare exact-name graph fields with rendered cards."""
import json
from collections import Counter,defaultdict
from scripts.live_graph_benchmark import driver,READ_ACCESS,OUT
from kg.card_screening import measurements,NUMBER
import re

def main():
    stats={}
    with driver() as d,d.session(database='test0915',default_access_mode=READ_ACCESS) as s:
        def scalar(q):
            return s.run(q).single()[0]
        stats['nodes']=scalar('MATCH (n) RETURN count(n)')
        stats['edges']=scalar('MATCH ()-[r]->() RETURN count(r)')
        stats['labels']={r[0]:scalar('MATCH (n:`'+r[0]+'`) RETURN count(n)') for r in s.run('CALL db.labels()').values()}
        stats['relations']={r[0]:scalar('MATCH ()-[r:`'+r[0]+'`]->() RETURN count(r)') for r in s.run('CALL db.relationshipTypes()').values()}
        stats['orphan_studies']=scalar('MATCH (s:Study) WHERE NOT (s)-[:HAS_SYSTEM]->() RETURN count(s)')
        stats['distinct_study_ids']=scalar('MATCH (s:Study) RETURN count(DISTINCT s.studyId)')
        systems={v[0] for v in s.run('MATCH (s:System) RETURN s.sysId').values()}
        entries=s.run("""MATCH (s:System)-[:HAS_PERFORMANCE]->(p:Performance)
            WHERE toLower(trim(p.perfName)) IN ['dark current','response time','wavelength']
            RETURN s.sysId,toLower(trim(p.perfName)),p.perfValue,p.unit,p.perfValueNumeric,p.useCondition""").values()
    stats['system_id_count']=len(systems)
    graph=defaultdict(set)
    summary=defaultdict(Counter)
    for k,name,value,unit,num,cond in entries:
        metric=name.replace(' ','_')
        graph[k].add(metric)
        c=summary[metric]
        c['entries']+=1
        c['numeric_present']+=num is not None
        c['numeric_without_unit']+=num is not None and not unit
        c['numeric_nonliteral']+=num is not None and not re.fullmatch(NUMBER,str(value).strip())
        c['condition_present']+=bool(cond)
    ids=set()
    cardfields=defaultdict(set)
    with open('kg/embeddings/e5_index/meta.jsonl',encoding='utf8') as f:
        for line in f:
            card=json.loads(line)
            ids.add(card['sys_id'])
            for row in measurements(card):
                cardfields[card['sys_id']].add(row['property'])
    stats['graph_only_ids']=len(systems-ids)
    stats['index_only_ids']=len(ids-systems)
    for metric,c in summary.items():
        a={k for k,v in graph.items() if metric in v}
        b={k for k,v in cardfields.items() if metric in v}
        c.update(dict(graph_systems=len(a),card_systems=len(b),only_graph=len(a-b),only_card=len(b-a)))
    stats['metrics']=summary
    stats['all_three_graph']=sum(len(v)==3 for v in graph.values())
    (OUT/'graph_census.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(stats)

if __name__=='__main__':
    main()
