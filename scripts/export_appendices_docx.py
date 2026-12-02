"""Export the reviewed Markdown appendices to an editable Word document."""
from pathlib import Path
import re

from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def font(run, size=12, bold=False):
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(size)
    run.bold = bold


def export(source, dest):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.3)
    sec.left_margin = sec.right_margin = Cm(2.4)
    for name in ("Normal", "Title", "Heading 1", "Heading 2", "Heading 3"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.color.rgb = RGBColor(0, 0, 0)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(12)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1
    for name in ("Heading 1", "Heading 2", "Heading 3"):
        doc.styles[name].paragraph_format.keep_with_next = True
    footer = sec.footer.paragraphs[0]
    footer.alignment = 1
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    lines = source.read_text(encoding="utf-8").splitlines()
    i, code = 0, False
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            code = not code
            i += 1
            continue
        if not line.strip():
            i += 1
            continue
        if line.startswith("| ") and not code:
            cells = lambda value: [s.strip().replace("\\|", "|") for s in value.strip().strip("|").split("|")]
            data = [cells(line)]
            i += 1
            while i < len(lines) and lines[i].startswith("| "):
                if not all(re.fullmatch(r":?-+:?", c) for c in cells(lines[i])):
                    data.append(cells(lines[i]))
                i += 1
            t = doc.add_table(rows=0, cols=len(data[0]))
            t.style = "Table Grid"
            for row_index, row in enumerate(data):
                cells_out = t.add_row().cells
                for c, text in zip(cells_out, row):
                    p = c.paragraphs[0]
                    p.paragraph_format.space_after = Pt(3)
                    p.paragraph_format.space_before = Pt(3)
                    font(p.add_run(text), 9 if len(row) > 4 else 10, row_index == 0)
                if row_index == 0:
                    repeat = OxmlElement("w:tblHeader")
                    t.rows[0]._tr.get_or_add_trPr().append(repeat)
                cant_split = OxmlElement("w:cantSplit")
                t.rows[-1]._tr.get_or_add_trPr().append(cant_split)
            continue
        if not code and line.startswith("#"):
            depth = len(line) - len(line.lstrip("#"))
            p = doc.add_paragraph(style="Title" if depth == 1 else f"Heading {min(depth-1,3)}")
            font(p.add_run(line.lstrip("# ")), 18 if depth == 1 else (15 if depth == 2 else 12), True)
        else:
            p = doc.add_paragraph()
            if code:
                p.paragraph_format.space_after = Pt(0)
                font(p.add_run(line), 10)
            else:
                for j, chunk in enumerate(re.split(r"\*\*(.*?)\*\*", line)):
                    font(p.add_run(chunk), 12, bool(j % 2))
        i += 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dest)
    print(dest)


if __name__ == "__main__":
    base = Path("supplement/20261129")
    export(base / "appendices.md", base / "appendices.docx")
