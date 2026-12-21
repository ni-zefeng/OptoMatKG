from pathlib import Path
import pymupdf,json,re,csv,unicodedata
base=Path('revision/quality_v1')
files={p.stem.lower():p for p in Path('D:/2025年文献').glob('*.pdf')}
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).lower().split())
with (base/'anchors.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['system','rule','span','pdf','doi_in_first_page','phrase_pages','number_near_pages'])
    for kind in ['eligible','unresolved']:
        with (base/(kind+'.csv')).open(encoding='utf-8-sig') as source:
            for row in csv.DictReader(source):
                doi=row['doi'].lower()
                file=files.get(doi.replace('/',''))
                if not file:continue
                with pymupdf.open(file) as doc:pages=[norm(page.get_text()) for page in doc]
                for span in json.loads(row['spans']):
                    key,_,val=norm(span).partition(':')
                    number=re.search(r'\d+(?:\.\d+)?',val)
                    matches=[(i,p[max(0,m.start()-200):m.end()+200]) for i,p in enumerate(pages,1) for m in re.finditer(re.escape(key),p)]
                    near=sorted({i for i,s in matches if number and re.search(r'(?<![\d.])'+re.escape(number[0])+r'(?![\d.])',s)})
                    w.writerow([row['system'],row['rule'],span,file.name,doi in pages[0].replace(' ',''),sorted({i for i,s in matches}),near])
