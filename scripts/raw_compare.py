from scripts.raw_scan import *
from collections import Counter,defaultdict
from contextlib import ExitStack
def chunks():
    for f in sorted(out.glob('part_*.gz')):
        with gzip.open(f,'rt',encoding='utf8') as h:
            for line in h:yield json.loads(line)
def norm(s):return ' '.join(s.lower().split())
def num(s):return bool(re.search(r'\d',s))
def main():
    snap=Path('revision/graph_v3')
    spec=json.loads((snap/'source.json').read_text())
    graph={}
    for file,h in spec['files'].items():
        assert hashlib.sha256((snap/file).read_bytes()).hexdigest()==h
        with gzip.open(snap/file,'rt',encoding='utf8') as f:
            for l in f:
                r=json.loads(l)
                graph[r[0].lower()]={norm(v) for v in r[1] if v}
    cards={}
    meta=Path('kg/embeddings/e5_index/meta.jsonl')
    assert hashlib.sha256(meta.read_bytes()).hexdigest()==spec['meta']
    for l in meta.open(encoding='utf8'):
        c=json.loads(l)
        cards[c['sys_id'].lower()]=norm(c['text'].partition('performance:')[2])
    assert cards.keys()==graph.keys()
    stats=Counter()
    counts=defaultdict(Counter)
    units=defaultdict(Counter)
    combos=Counter()
    seen=set()
    with ExitStack() as stack:
        def writer(name,header):
            w=csv.writer(stack.enter_context((out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')))
            w.writerow(header.split())
            return w
        docs=writer('files','file doi sha256 status characters doi_literal systems facts')
        issues=writer('review','file system ordinal issue name value unit value_text')
        keep=writer('usable','file system ordinal name value unit value_text remark source')
        for row,keys,facts in chunks():
            docs.writerow(row)
            stats['files']+=1
            stats[row[3]]+=1
            stats['text_nonempty']+=row[4]>0
            stats['text_10000']+=row[4]>=10000
            stats['doi_literal']+=row[5]
            stats['no_system']+=not keys
            for sid,_,_,n in keys:
                stats['systems']+=1
                stats['over12']+=n>12
                stats['invalid_metrics_container']+=n<0
                seen.add(sid.lower())
            bysys=defaultdict(set)
            dup=set()
            for m in facts:
                sid,i,name,v,u,desc,remark,source=m
                k=sid.lower()
                key=norm(name)
                stats['facts']+=1
                reason=''
                if not key:reason='missing_name'
                elif not (v or desc or remark or source):reason='empty_payload'
                elif (sid,*m[2:]) in dup:reason='same_projected_fields'
                dup.add((sid,*m[2:]))
                if reason:
                    issues.writerow([row[0],sid,i,reason,name,v,u,desc])
                    stats[reason]+=1
                    continue
                keep.writerow([row[0],*m])
                stats['retained']+=1
                card=cards.get(k,'')
                point=bool(re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',v))
                flags=dict(has_number=num(v),unit=bool(u),scalar_unit=point and bool(u),description_numeric=not num(v) and num(desc),in_index=k in cards,graph_name=key in graph.get(k,()),card_name=key+':' in card,card_prefix=bool(v) and norm(name+': '+v+' '+u) in card,numeric_desc_no_card_digits=not num(v) and num(desc) and k in cards and not num(card))
                counts[key]['n']+=1
                for f,b in flags.items():
                    if b:stats[f]+=1;counts[key][f]+=1
                if point and u:
                    units[key][u]+=1
                    if k in cards:bysys[k].add(key)
                if flags['description_numeric']:issues.writerow([row[0],sid,i,'description_numeric',name,v,u,desc])
            for group in bysys.values():
                from itertools import combinations
                combos.update(combinations(sorted(group),2))
        w=writer('metrics','name n numeric unit scalar_unit description_numeric in_index graph_name card_name card_prefix top_units')
        for k,c in sorted(counts.items(),key=lambda x:-x[1]['scalar_unit']):
            w.writerow([k]+[c[f] for f in 'n has_number unit scalar_unit description_numeric in_index graph_name card_name card_prefix'.split()]+[json.dumps(units[k].most_common(5),ensure_ascii=False)])
        w=writer('combinations','metric1 metric2 systems')
        w.writerows([a,b,n] for (a,b),n in combos.most_common())
    stats.update(unique_systems=len(seen),index_missing_source=len(cards.keys()-seen),not_indexed=len(seen-cards.keys()),distinct_names=len(counts))
    assert stats['files']==len(list(src.glob('*.json')))
    print(stats)
    (out/'summary.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
