from pathlib import Path
import win32com.client as w
p=Path('revision/paper/SI_final/Supporting_Information.docx').resolve()
a=w.DispatchEx('Word.Application');a.Visible=False;a.DisplayAlerts=0
try:
 d=a.Documents.Open(str(p),False,True,False)
 d.Repaginate()
 print(d.ComputeStatistics(2))
 for pp in d.Paragraphs:
  t=pp.Range.Text.strip()
  if t.startswith(('Table S','Figure S')):print(pp.Range.Information(3),t[:43])
 d.ExportAsFixedFormat(str(p.with_suffix('.pdf')),17)
 d.Close(False)
finally:a.Quit(False)
