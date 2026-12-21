"""Local PDF anchor retrieval. A phrase or number match is not a factual label."""
import ast,csv,json,re,unicodedata,logging
from pathlib import Path
import pymupdf
from pdfminer.high_level import extract_text
from collections import Counter
logging.getLogger('pdfminer').setLevel(logging.ERROR)
OUT=Path('revision')
ROOT=Path(r'D:\2025年文献')


def norm(t):
    t=unicodedata.normalize('NFKC',t).casefold()
    t=re.sub(r'(?<=[a-z])-\s*\n\s*(?=[a-z])','',t)
    return re.sub(r'\s+',' ',t)


def anchors(r):
    text=r['text']
    if r['kind']=='material':
        try:
            text=ast.literal_eval(text)['material_name']
        except (SyntaxError,ValueError,KeyError,TypeError):
            pass
    metric,_,value=text.partition(':')
    token=re.search(r'(?<![\w.])\d+(?:\.\d+)?(?![\d.])',value)
    return norm(metric).strip(),token[0] if token and r['kind']=='performance' else ''


def locate(pages,phrase,number):
    if not phrase:
        return []
    a=re.compile(r'(?<!\w)'+re.escape(phrase)+r'(?!\w)')
    b=re.compile(r'(?<![\d.])'+re.escape(number)+r'(?![\d.])') if number else None
    return [i for i,t in enumerate(pages,1) if any(not b or b.search(t,max(0,m.start()-200),m.end()+200)
                                                 for m in a.finditer(t))]


def main():
    records=json.loads(Path('tests/evaluation/results/manuscript_adjudication/expert_100_fullsource.json').read_text(encoding='utf8'))['rows']
    ids=sorted({r['doi'] for r in records})
    texts={}
    doi_checks={}
    for key in ids:
        path=ROOT/(key+'.pdf')
        with pymupdf.open(path) as doc:
            pages=[norm(page.get_text()) for page in doc]
        other=[norm(p) for p in extract_text(path).rstrip('\x0c').split('\x0c')]
        texts[key]=[pages,other]
        doi_checks[key]=[key in re.sub(r'[/\s]','',''.join(t[:2])) for t in texts[key]]
    counts=Counter()
    with (OUT/'pdf_anchors.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['record','doi','type','anchor','first_number','mupdf_pages','pdfminer_pages','other_papers_matching'])
        for i,r in enumerate(records,1):
            key=r['doi']
            name,n=anchors(r)
            a,b=[locate(t,name,n) for t in texts[key]]
            control=sum(bool(locate(t[0],name,n)) for k,t in texts.items() if k!=key)
            counts['queries']+=1
            counts['numeric']+=bool(n)
            counts['numeric_anchor_found']+=bool(n and a)
            counts['mupdf']+=bool(a)
            counts['pdfminer']+=bool(b)
            counts['both']+=bool(a and b)
            counts['same_page']+=bool(set(a)&set(b))
            counts['other_hits']+=control
            w.writerow([i,key,r['kind'],name,n,str(a),str(b),control])
    (OUT/'pdf_counts.json').write_text(json.dumps(dict(counts=counts,doi_first_two_pages=doi_checks),indent=2),encoding='utf8')
    print(counts,Counter(map(tuple,doi_checks.values())))

if __name__=='__main__':
    main()
