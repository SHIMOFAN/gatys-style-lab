import re
import shutil
from pathlib import Path
from typing import Optional

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


BLACK = RGBColor(0x00, 0x00, 0x00)
MUTED_GRAY = RGBColor(0x44, 0x44, 0x44)


def set_run_fonts(run, ascii_font: str, east_asia_font: str) -> None:
    run.font.name = ascii_font
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:eastAsia"), east_asia_font)
    rFonts.set(qn("w:cs"), ascii_font)


def set_style_fonts(
    style,
    ascii_font: str,
    east_asia_font: str,
    size_pt: Optional[float] = None,
    color: Optional[RGBColor] = None,
    bold: Optional[bool] = None,
) -> None:
    style.font.name = ascii_font
    if size_pt is not None:
        style.font.size = Pt(size_pt)
    if color is not None:
        style.font.color.rgb = color
    if bold is not None:
        style.font.bold = bold
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:eastAsia"), east_asia_font)
    rFonts.set(qn("w:cs"), ascii_font)


def clear_cell_shading(cell) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for shd in tcPr.findall(qn("w:shd")):
        tcPr.remove(shd)


def set_three_line_table_borders(table) -> None:
    """Apply standard Chinese academic three-line table (标准三线表) borders."""
    tblPr = table._tbl.tblPr
    for tag in ("w:tblBorders", "w:tblCellMar"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)

    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    cell_mar = parse_xml(
        f'<w:tblCellMar {nsdecls("w")}>'
        '<w:top w:w="36" w:type="dxa"/>'
        '<w:bottom w:w="36" w:type="dxa"/>'
        '<w:left w:w="55" w:type="dxa"/>'
        '<w:right w:w="55" w:type="dxa"/>'
        "</w:tblCellMar>"
    )
    tblPr.append(cell_mar)


def set_header_row_bottom_border(row) -> None:
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        old = tcPr.find(qn("w:tcBorders"))
        if old is not None:
            tcPr.remove(old)
        bdr = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            "</w:tcBorders>"
        )
        tcPr.append(bdr)


def add_footer_page_number(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld_sep = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))

    r_pg = p.add_run()
    r_pg.font.size = Pt(9)
    r_pg.font.color.rgb = MUTED_GRAY
    set_run_fonts(r_pg, "Times New Roman", "宋体")
    r_pg._r.append(fld_begin)
    r_pg._r.append(instr)
    r_pg._r.append(fld_sep)
    r_pg._r.append(fld_end)


def format_docx(docx_path: Path) -> dict:
    doc = Document(str(docx_path))

    # 1. A4 page setup, 2.0 cm margins (17.0 cm usable width)
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(2.0)
        add_footer_page_number(sec)

    # 2. Base academic styles
    styles = doc.styles
    if "Normal" in styles:
        set_style_fonts(styles["Normal"], "Times New Roman", "宋体", size_pt=10.0, color=BLACK)
        pf = styles["Normal"].paragraph_format
        pf.line_spacing = 1.15
        pf.space_after = Pt(2)
    for hname, hsz in [("Heading 1", 12.0), ("Heading 2", 10.5), ("Heading 3", 10.0)]:
        if hname in styles:
            set_style_fonts(styles[hname], "Times New Roman", "黑体", size_pt=hsz, color=BLACK, bold=True)

    # 3. Format paragraphs
    img_count = 0
    in_references = False
    for idx, p in enumerate(doc.paragraphs):
        sname = p.style.name if p.style else ""
        txt = p.text.strip()

        if txt == "参考文献":
            in_references = True

        # Title (first H1/Title)
        if idx == 0 and (sname in ("Title", "Heading 1")):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            for r in p.runs:
                r.font.size = Pt(15.0)
                r.font.bold = True
                r.font.color.rgb = BLACK
                set_run_fonts(r, "Times New Roman", "黑体")
            continue

        # Author & Affiliation lines right below title
        if idx in (1, 2) and not sname.startswith("Heading"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2 if idx == 1 else 6)
            for r in p.runs:
                r.font.size = Pt(10.5 if idx == 1 else 9.0)
                r.font.color.rgb = BLACK
                set_run_fonts(r, "Times New Roman", "仿宋" if idx == 1 else "宋体")
            continue

        # Headings (black SimHei, no blue underline)
        if sname in ("Heading 1", "Heading 2", "Heading 3"):
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.keep_with_next = True
            if sname == "Heading 1":
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.space_after = Pt(4)
            elif sname == "Heading 2":
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(3)
            else:
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(2)
            for r in p.runs:
                r.font.color.rgb = BLACK
                r.font.bold = True
                set_run_fonts(r, "Times New Roman", "黑体")
            continue

        # Abstract / Keywords
        if txt.startswith("摘要：") or txt.startswith("关键词："):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4 if txt.startswith("关键词") else 2)
            for r in p.runs:
                r.font.size = Pt(9.5)
                r.font.color.rgb = BLACK
                set_run_fonts(r, "Times New Roman", "宋体")
            continue

        # Bilingual table captions (above table) & figure captions (below figure)
        if re.match(r"^(表\s*\d+|Table\s+\d+:)", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            for r in p.runs:
                r.font.size = Pt(9.0)
                r.font.bold = True
                r.font.color.rgb = BLACK
                set_run_fonts(r, "Times New Roman", "黑体")
            continue

        if re.match(r"^(图\s*\d+|Figure\s+\d+:)", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            for r in p.runs:
                r.font.size = Pt(9.0)
                r.font.color.rgb = BLACK
                set_run_fonts(r, "Times New Roman", "宋体")
            continue

        # Embedded images
        drawings = p._p.findall(".//" + qn("w:drawing"))
        if drawings:
            img_count += len(drawings)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            max_w_emu = int(Cm(15.2))
            max_h_emu = int(Cm(11.8))
            for dr in drawings:
                extent = dr.find(".//" + qn("wp:extent"))
                if extent is not None:
                    cx = int(extent.get("cx", "0"))
                    cy = int(extent.get("cy", "0"))
                    if cx > 0 and cy > 0:
                        scale = min(max_w_emu / cx, max_h_emu / cy, 1.0)
                        new_cx = int(cx * scale)
                        new_cy = int(cy * scale)
                        extent.set("cx", str(new_cx))
                        extent.set("cy", str(new_cy))
                        xfrm = dr.find(".//" + qn("a:xfrm"))
                        if xfrm is not None:
                            ext2 = xfrm.find(qn("a:ext"))
                            if ext2 is not None:
                                ext2.set("cx", str(new_cx))
                                ext2.set("cy", str(new_cy))
            continue

        # Display math paragraphs
        if p._p.findall(".//" + qn("m:oMathPara")):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            continue

        # References (hanging indent)
        if in_references and re.match(r"^\[\d+\]", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            for r in p.runs:
                r.font.size = Pt(9.0)
                r.font.color.rgb = BLACK
                set_run_fonts(r, "Times New Roman", "宋体")
            continue

        # Standard body prose: 2-char first-line indent, justified
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(0.74)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(2)
        for r in p.runs:
            r.font.size = Pt(10.0)
            r.font.color.rgb = BLACK
            set_run_fonts(r, "Times New Roman", "宋体")

    # 4. Standard three-line tables
    for tbl in doc.tables:
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = True
        set_three_line_table_borders(tbl)
        num_cols = len(tbl.columns)
        font_pt = 8.0 if num_cols >= 8 else 8.5

        for r_idx, row in enumerate(tbl.rows):
            trPr = row._tr.get_or_add_trPr()
            if trPr.find(qn("w:cantSplit")) is None:
                trPr.append(OxmlElement("w:cantSplit"))
            if r_idx == 0:
                if trPr.find(qn("w:tblHeader")) is None:
                    trPr.append(OxmlElement("w:tblHeader"))
                set_header_row_bottom_border(row)

            for cell in row.cells:
                clear_cell_shading(cell)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                for p in cell.paragraphs:
                    p.paragraph_format.first_line_indent = Cm(0)
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.line_spacing = 1.05
                    for r in p.runs:
                        r.font.size = Pt(font_pt)
                        r.font.color.rgb = BLACK
                        if r_idx == 0:
                            r.font.bold = True
                        set_run_fonts(r, "Times New Roman", "宋体")

    doc.save(str(docx_path))
    return {
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "embedded_images": img_count,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    report_docx = root / "report" / "实验二-图像风格迁移实验报告.docx"
    stats = format_docx(report_docx)
    workspace_copy = root.parent / "实验二-图像风格迁移实验报告.docx"
    shutil.copy2(report_docx, workspace_copy)
    print(f"Formatted {report_docx} -> {stats}")
    print(f"Copied convenience copy to {workspace_copy}")


if __name__ == "__main__":
    main()
