"""Add a Simplified Chinese Type 0 font to the local AcroForm's default resources."""
from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase import pdfmetrics

def enable_chinese(path):
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject as K, TextStringObject as S, DecodedStreamObject
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    buf=BytesIO()
    c=canvas.Canvas(buf,invariant=1)
    c.setFont('STSong-Light',10)
    c.drawString(0,0,'宋体')
    c.save()
    source=PdfReader(buf)
    fonts=source.pages[0]['/Resources']['/Font']
    font=next(fonts.raw_get(key) for key in fonts if fonts[key]['/Subtype']=='/Type0')
    doc=PdfReader(BytesIO(path.read_bytes()))
    w=PdfWriter(clone_from=doc)
    af=w.root_object['/AcroForm']
    song=font.clone(w)
    # UniGB-UCS2-H uses the two-byte Unicode value as character code.
    cmap=DecodedStreamObject()
    ranges=[(0x20,0x7e),(0xA0,0xFF),(0x2000,0x206F),(0x3000,0x303F),
            (0x3400,0x4dbf),(0x4e00,0x9fff),(0xff01,0xff5e)]
    body=[]
    for lo,hi in ranges:
        while lo<=hi:
            end=min(hi,lo|255)
            body.append(f'<{lo:04X}> <{end:04X}> <{lo:04X}>')
            lo=end+1
    cmap.set_data(('''/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /B2-GB-UCS2 def
/CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
'''+''.join(f"{len(body[j:j+80])} beginbfrange\n"+'\n'.join(body[j:j+80])+'\nendbfrange\n'
             for j in range(0,len(body),80))+'''endcmap
CMapName currentdict /CMap defineresource pop
end
end
''').encode('ascii'))
    song.get_object()[K('/ToUnicode')]=w._add_object(cmap)
    af['/DR']['/Font'][K('/Song')]=song
    for ref in af['/Fields']:
        field=ref.get_object()
        if field['/T'] in ('Name','Contributions'):
            field[K('/DA')]=S('/Song 10 Tf 0.067 0.18 0.255 rg')
    w.write(path)
