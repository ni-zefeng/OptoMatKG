"""Non-destructive screening of indexed system cards. Never changes source."""
from pathlib import Path
from collections import Counter,defaultdict
import re,random,json,csv,hashlib
src=Path('kg/embeddings/e5_index/meta.jsonl')
out=Path('revision/quality_v1')
out.mkdir(exist_ok=True)
def read():
    with src.open(encoding='utf8') as f:
        for i,line in enumerate(f):
            c=json.loads(line)
            yield i,c,c.get('doi','').strip().lower(),c.get('sys_id','').strip().lower()
def save(name,rows,keys):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(keys.split())
        w.writerows(rows)
refs=Counter(s for i,c,d,s in read())
flags=Counter()
counts=Counter()
samples=defaultdict(list)
dois=set()
bydoi=defaultdict(list)
safe=set()
rep=defaultdict(list)
ctrl=re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
with (out/'screened.jsonl').open('w',encoding='utf8') as keep,(out/'quarantine.jsonl').open('w',encoding='utf8') as hold,(out/'flags.csv').open('w',encoding='utf-8-sig',newline='') as fp:
    w=csv.writer(fp)
    w.writerow(['index','doi','system','action','flags'])
    for i,c,d,s in read():
        text=c.get('text','')
        dois.add(d)
        bad=[]
        warn=[]
        if not re.fullmatch(r'10\.\d{4,9}/\S+',d):bad.append('doi_format_review')
        if not re.fullmatch(re.escape(d)+r'#sys\d+',s):bad.append('system_key_review')
        if refs[s]>1:bad.append('repeated_system_id')
        head=text.split('|',1)[0].strip().lower()
        if head!='study '+d:bad.append('card_header_review')
        if not text.strip():bad.append('empty_text')
        if ctrl.search(text):warn.append('control_character')
        if '\ufffd' in text:warn.append('replacement_character')
        if len(text)>=2000:warn.append('possible_truncation')
        perf=text.partition('performance:')[2].split('|')[0].strip()
        if not perf:warn.append('no_performance')
        elif not re.search(r'\d',perf):warn.append('no_digit_in_performance')
        if re.search(r'(?i)(?:^|[,;])\s*[^,;:]+:\s*(?:nan|unknown|n/a|null|none|not reported|not specified)?\s*(?=[,;]|$)',perf):warn.append('possible_empty_value')
        action='hold' if bad else 'keep_flagged' if warn else 'keep'
        counts[action]+=1
        flags.update(bad+warn)
        if bad or warn:w.writerow([i,d,s,action,'|'.join(bad+warn)])
        if bad:samples['hold'].append((i,d,s))
        else:
            safe.add(i)
            bydoi[d].append((i,s))
            if warn:samples['flagged'].append((i,d,s))
        (hold if bad else keep).write(json.dumps(c,ensure_ascii=False)+'\n')
rng=random.Random(20261217)
audit=[]
for d in rng.sample(sorted(bydoi),min(200,len(bydoi))):
    i,s=rng.choice(bydoi[d])
    audit.append((i,d,s))
save('doi_sample.csv',audit,'index doi system')
with Path('revision/science_audit/decisions.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        ok=int(r['index']) in safe and r['after'] in ('satisfied','violated')
        rep['eligible' if ok else 'unresolved'].append(list(r.values()))
for k,v in rep.items():save(k+'.csv',v,'index doi system rule before after spans')
info=dict(sha256=hashlib.sha256(src.read_bytes()).hexdigest(),cards=sum(counts.values()),doi_keys=len(dois),kept_dois=len(bydoi),actions=counts,flags=flags,decisions={k:len(v) for k,v in rep.items()})
assert info['sha256']==json.loads(Path('revision/science_audit/meta.json').read_text())['sha256']
assert len(safe)+counts['hold']==info['cards']
(out/'summary.json').write_text(json.dumps(info,indent=2))
print(info)
