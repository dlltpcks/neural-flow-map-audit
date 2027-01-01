"""Build the v1.0.0 research report using Typst, with a fixed document date."""
from pathlib import Path
import typst,sys,hashlib
root=Path(__file__).resolve().parent
fonts=[str(root/'fonts')]
def render(name,output):
    doc=root/(name+'.typ')
    result,warnings=typst.compile_with_warnings(str(doc),root=str(root),ignore_system_fonts=True,
           font_paths=fonts,timestamp=1798761600,format='pdf')
    if warnings:
        for w in warnings[:15]:print(str(w)[:420])
        print(len(warnings),'warnings')
    if warnings and name=='Main':raise RuntimeError('Check typesetting warnings before release')
    with Path(output).open('xb' if name=='Main' else 'wb') as h:h.write(result)
    print('pdf',len(result),hashlib.sha256(result).hexdigest())
    return result
if __name__=='__main__':
    try:render(*sys.argv[1:])
    except typst.TypstError as e:
        print(getattr(e,'diagnostic',str(e)),getattr(e,'trace',''))
        raise SystemExit(1)
