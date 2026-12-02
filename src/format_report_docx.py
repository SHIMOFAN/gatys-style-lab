import shutil
from pathlib import Path
from typing import Optional

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK_TEXT = RGBColor(0x22, 0x22, 0x22)
MUTED_GRAY = RGBColor(0x55, 0x55, 0x55)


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


def set_style_fonts(style, ascii_font: str, east_asia_font: str, size_pt: Optional[float] = None, color: Optional[RGBColor] = None, bold: Optional[bool] = None) -> None:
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


def add_p_bottom_border(paragraph, color_hex: str = "1B365D", sz: str = "8") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/></w:pBdr>'
    )
    pPr.append(pBdr)


def set_table_borders_and_padding(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="9AA8B8"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="E4E8EC"/>'
        "</w:tblBorders>"
    )
    existing = tblPr.find(qn("w:tblBorders"))
    if existing is not None:
        tblPr.remove(existing)
    tblPr.append(borders)

    cell_mar = parse_xml(
        f'<w:tblCellMar {nsdecls("w")}>'
        '<w:top w:w="50" w:type="dxa"/>'
        '<w:bottom w:w="50" w:type="dxa"/>'
        '<w:left w:w="70" w:type="dxa"/>'
        '<w:right w:w="70" w:type="dxa"/>'
        "</w:tblCellMar>"
    )
    existing_mar = tblPr.find(qn("w:tblCellMar"))
    if existing_mar is not None:
        tblPr.remove(existing_mar)
    tblPr.append(cell_mar)


def add_footer_page_number(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("东华大学综合实践实验（2026修订版） · 第 ")
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = MUTED_GRAY
    set_run_fonts(r1, "Calibri", "宋体")

    fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld_sep = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r_pg = p.add_run()
    r_pg.font.size = Pt(8.5)
    r_pg.font.color.rgb = MUTED_GRAY
    r_pg._r.append(fld_begin)
    r_pg._r.append(instr)
    r_pg._r.append(fld_sep)
    r_pg._r.append(fld_end)

    r2 = p.add_run(" 页")
    r2.font.size = Pt(8.5)
    r2.font.color.rgb = MUTED_GRAY
    set_run_fonts(r2, "Calibri", "宋体")


def format_docx(docx_path: Path) -> dict:
    doc = Document(str(docx_path))

    # 1. Page setup: A4, 2.0 cm margins (usable width = 17.0 cm)
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(2.0)
        add_footer_page_number(sec)

    # 2. Base styles
    styles = doc.styles
    if "Normal" in styles:
        set_style_fonts(styles["Normal"], "Calibri", "宋体", size_pt=10.5, color=DARK_TEXT)
        pf = styles["Normal"].paragraph_format
        pf.line_spacing = 1.15
        pf.space_after = Pt(4)
    if "Title" in styles:
        set_style_fonts(styles["Title"], "Calibri", "微软雅黑", size_pt=18, color=NAVY, bold=True)
    if "Heading 1" in styles:
        set_style_fonts(styles["Heading 1"], "Calibri", "微软雅黑", size_pt=14, color=NAVY, bold=True)
    if "Heading 2" in styles:
        set_style_fonts(styles["Heading 2"], "Calibri", "微软雅黑", size_pt=12, color=NAVY, bold=True)
    if "Heading 3" in styles:
        set_style_fonts(styles["Heading 3"], "Calibri", "微软雅黑", size_pt=11, color=NAVY, bold=True)

    # 3. Paragraphs, headings, images & captions
    img_count = 0
    for idx, p in enumerate(doc.paragraphs):
        sname = p.style.name if p.style else ""
        if idx == 0 and (sname in ("Title", "Heading 1")):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(10)
            for r in p.runs:
                r.font.size = Pt(17)
                r.font.bold = True
                r.font.color.rgb = NAVY
                set_run_fonts(r, "Calibri", "微软雅黑")
        elif sname == "Heading 1":
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            add_p_bottom_border(p, "1B365D", "8")
            for r in p.runs:
                set_run_fonts(r, "Calibri", "微软雅黑")
        elif sname == "Heading 2":
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                set_run_fonts(r, "Calibri", "微软雅黑")
        elif sname == "Heading 3":
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                set_run_fonts(r, "Calibri", "微软雅黑")
        elif sname in ("Image Caption", "Caption"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(8)
            for r in p.runs:
                r.font.size = Pt(9)
                r.font.color.rgb = MUTED_GRAY
                set_run_fonts(r, "Calibri", "微软雅黑")

        # Resize & center embedded drawings cleanly within 17.0 cm usable width
        drawings = p._p.findall(".//" + qn("w:drawing"))
        if drawings:
            img_count += len(drawings)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            max_w_emu = int(Cm(15.6))
            max_h_emu = int(Cm(14.5))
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

    # 4. Tables: clean academic borders, header shading, compact font
    for tbl in doc.tables:
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = True
        set_table_borders_and_padding(tbl)
        num_cols = len(tbl.columns)
        font_pt = 8.0 if num_cols >= 9 else 9.0

        for r_idx, row in enumerate(tbl.rows):
            trPr = row._tr.get_or_add_trPr()
            if trPr.find(qn("w:cantSplit")) is None:
                trPr.append(OxmlElement("w:cantSplit"))
            if r_idx == 0 and trPr.find(qn("w:tblHeader")) is None:
                trPr.append(OxmlElement("w:tblHeader"))

            for cell in row.cells:
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                if r_idx == 0:
                    tcPr = cell._tc.get_or_add_tcPr()
                    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="E8EEF5"/>')
                    tcPr.append(shd)
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.line_spacing = 1.08
                    for r in p.runs:
                        r.font.size = Pt(font_pt)
                        if r_idx == 0:
                            r.font.bold = True
                            r.font.color.rgb = NAVY
                        else:
                            r.font.color.rgb = DARK_TEXT
                        set_run_fonts(r, "Calibri", "宋体")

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
