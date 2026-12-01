from zipfile import ZipFile,ZIP_DEFLATED
from xml.sax.saxutils import escape
from pathlib import Path
import re
import xml.etree.ElementTree as ET

def export(path):
    path=Path(path)
    def p(s,bold=False):
        s=s.replace('**','')
        return '<w:p><w:pPr><w:jc w:val="both"/><w:spacing w:after="120"/>'+('<w:keepNext/>' if bold else '')+'</w:pPr><w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/><w:color w:val="000000"/><w:sz w:val="26"/><w:szCs w:val="26"/>'+('<w:b/>' if bold else '')+'</w:rPr><w:t xml:space="preserve">'+escape(s)+'</w:t></w:r></w:p>'
    lines=path.read_text(encoding='utf-8-sig').splitlines()
    body='';i=0
    while i<len(lines):
        line=lines[i]
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].startswith('|'):
                if not re.fullmatch(r'[| :\-]+',lines[i]):rows.append([c.strip() for c in lines[i].strip('|').split('|')])
                i+=1
            body+='<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders>'+''.join(f'<w:{side} w:val="single" w:sz="4" w:color="000000"/>' for side in ['top','left','bottom','right','insideH','insideV'])+'</w:tblBorders></w:tblPr><w:tblGrid>'+''.join('<w:gridCol w:w="2100"/>' for _ in rows[0])+'</w:tblGrid>'
            for j,row in enumerate(rows):body+='<w:tr><w:trPr><w:cantSplit/>'+('<w:tblHeader/>' if j==0 else '')+'</w:trPr>'+''.join('<w:tc><w:tcPr><w:tcW w:w="2100" w:type="dxa"/></w:tcPr>'+p(c,j==0)+'</w:tc>' for c in row)+'</w:tr>'
            body+='</w:tbl>';continue
        if line.strip():body+=p(line.lstrip('# ').strip(),line.startswith('#'))
        i+=1
    body+='<w:sectPr><w:pgSz w:w="16838" w:h="11906" w:orient="landscape"/><w:pgMar w:top="900" w:right="900" w:bottom="900" w:left="900"/></w:sectPr>'
    document='<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+body+'</w:body></w:document>'
    parts={'[Content_Types].xml':'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
           '_rels/.rels':'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
           'word/document.xml':document}
    out=path.with_suffix('.docx');temp=out.with_suffix('.tmp')
    with ZipFile(temp,'w',ZIP_DEFLATED) as z:
        for name,text in parts.items():ET.fromstring(text);z.writestr(name,text.encode('utf8'))
    temp.replace(out)

if __name__=='__main__':
    import sys
    export(sys.argv[1])
