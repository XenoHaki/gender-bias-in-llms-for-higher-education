from pathlib import Path
import html
import io
import re
import fitz


def export(source, target):
    lines=source.read_text(encoding='utf-8').splitlines()
    parts=['<html><body>']
    code=False
    first_section=True
    i=0
    while i<len(lines):
        line=lines[i]
        if line.startswith('```'):
            code=not code
            parts.append('<div class="prompt">' if code else '</div>')
            i+=1
            continue
        if not line.strip():
            i+=1
            continue
        if line.startswith('| ') and not code:
            cells=lambda v:[s.strip() for s in v.strip().strip('|').split('|')]
            parts.append('<table>')
            first=True
            while i<len(lines) and lines[i].startswith('| '):
                row=cells(lines[i])
                if not all(re.fullmatch(r':?-+:?',v) for v in row):
                    tag='th' if first else 'td'
                    parts.append('<tr>'+''.join('<'+tag+'>'+html.escape(v)+'</'+tag+'>' for v in row)+'</tr>')
                    first=False
                i+=1
            parts.append('</table>')
            continue
        if line.startswith('#') and not code:
            level=min(4,len(line)-len(line.lstrip('#')))
            first_class = ' class="first-section"' if level == 2 and first_section else ''
            parts.append(f'<h{level}{first_class}>'+html.escape(line.lstrip('# '))+f'</h{level}>')
            if level == 2:
                first_section=False
        else:
            text=html.escape(re.sub(r'\*\*(.*?)\*\*',r'\1',line))
            parts.append('<p>'+text+'</p>')
        i+=1
    parts.append('</body></html>')
    css='''@font-face {font-family: song; src: url(simsun.ttc);} body {font-family:song; font-size:10.5pt; line-height:1.45;} h1{font-size:17pt;} h2{font-size:14pt;page-break-before:always;} h3{font-size:12pt;} h4{font-size:11pt;} h1,h2,h3,h4{page-break-after:avoid;} p{margin:0 0 7pt 0;} .prompt{font-size:9pt;line-height:1.3;margin-bottom:9pt;} .prompt p{margin-bottom:1pt;} table{border-collapse:collapse;width:100%;font-size:8.5pt;margin:5pt 0 10pt 0;} td,th{border:0.4pt solid #bbb;padding:4pt;text-align:left;vertical-align:top;} th{background-color:#eee;}'''
    css += ' h2.first-section{page-break-before:auto;} th{background-color:transparent;} table{page-break-inside:avoid;}'
    story=fitz.Story(html=''.join(parts),user_css=css,archive=fitz.Archive('C:/Windows/Fonts'))
    page=fitz.paper_rect('a4')
    buffer=io.BytesIO()
    writer=fitz.DocumentWriter(buffer)
    story.write(writer,lambda index,filled:(page,fitz.Rect(48,45,page.width-48,page.height-46),None))
    writer.close()
    doc=fitz.open(stream=buffer.getvalue(),filetype='pdf')
    for index,p in enumerate(doc):
        p.insert_text((page.width/2, page.height-24),str(index+1),fontsize=9)
    doc.subset_fonts()
    doc.save(str(target),garbage=4,deflate=True)
    doc.close()
    print(target)


if __name__=='__main__':
    base=Path('supplement/20261129')
    export(base/'appendices.md',base/'appendices.pdf')
