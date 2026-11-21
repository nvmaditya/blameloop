"""Build docs/paper/paper.pdf from docs/paper/paper.md, in pure Python.

    uv run --extra paper python scripts/build_paper.py

- Citations ``[@key]`` / ``[@a; @b]`` become numbered references ``[1]`` / ``[1, 2]``
  in order of first use, with a References section built from references.bib.
- Markdown (headings, paragraphs, lists, tables, images, emphasis, code, links)
  is parsed with markdown-it-py and laid out with reportlab.
- Fonts are the DejaVu TTFs that ship with matplotlib, so Greek letters and
  symbols render the same on every OS. No external program is needed.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import matplotlib
import yaml
from markdown_it import MarkdownIt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    Indenter,
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper"
INK, QUIET, RULE = (
    colors.HexColor("#111111"),
    colors.HexColor("#555555"),
    colors.HexColor("#d6d4ce"),
)
ACCENT = colors.HexColor("#2a78d6")


# ------------------------------------------------------------------ fonts
def register_fonts() -> None:
    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, file in (
        ("Serif", "DejaVuSerif.ttf"),
        ("Serif-Bold", "DejaVuSerif-Bold.ttf"),
        ("Serif-Italic", "DejaVuSerif-Italic.ttf"),
        ("Serif-BoldItalic", "DejaVuSerif-BoldItalic.ttf"),
        ("Mono", "DejaVuSansMono.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(ttf / file)))
    pdfmetrics.registerFontFamily(
        "Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
        boldItalic="Serif-BoldItalic",
    )  # fmt: skip


def styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle("body", fontName="Serif", fontSize=9.6, leading=13.2,
                          textColor=INK, alignment=TA_JUSTIFY, spaceAfter=4)  # fmt: skip
    return {
        "body": base,
        "title": ParagraphStyle("title", parent=base, fontName="Serif-Bold", fontSize=16,
                                leading=20, alignment=TA_CENTER, spaceAfter=6),
        "meta": ParagraphStyle("meta", parent=base, fontSize=9, textColor=QUIET,
                               alignment=TA_CENTER, spaceAfter=2),
        "abstract_h": ParagraphStyle("abstract_h", parent=base, fontName="Serif-Bold",
                                     alignment=TA_CENTER, spaceBefore=6),
        "abstract": ParagraphStyle("abstract", parent=base, fontSize=9, leading=12.4),
        "h1": ParagraphStyle("h1", parent=base, fontName="Serif-Bold", fontSize=12.5,
                             leading=16, alignment=TA_LEFT, spaceBefore=10, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=base, fontName="Serif-Bold", fontSize=10.8,
                             leading=14, alignment=TA_LEFT, spaceBefore=7, spaceAfter=3),
        "cell": ParagraphStyle("cell", parent=base, fontSize=7.8, leading=9.6,
                               alignment=TA_LEFT, spaceAfter=0),
        "cellh": ParagraphStyle("cellh", parent=base, fontName="Serif-Bold", fontSize=7.8,
                                leading=9.6, alignment=TA_LEFT, spaceAfter=0),
        "caption": ParagraphStyle("caption", parent=base, fontSize=8.4, leading=10.6,
                                  textColor=QUIET, alignment=TA_CENTER, spaceAfter=8),
        "ref": ParagraphStyle("ref", parent=base, fontSize=8.2, leading=10.4,
                              alignment=TA_LEFT, leftIndent=7 * mm, firstLineIndent=-7 * mm,
                              spaceAfter=2),
    }  # fmt: skip


# -------------------------------------------------------------- citations
def parse_bib(text: str) -> dict[str, dict[str, str]]:
    """A small BibTeX reader: ``@type{key, field = {value} | "value" | number, ...}``."""
    entries: dict[str, dict[str, str]] = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        start, depth, i = m.end(), 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body = text[start : i - 1]
        fields: dict[str, str] = {"type": m.group(1).lower()}
        pos = 0
        while True:
            fm = re.compile(r"\s*(\w+)\s*=\s*").match(body, pos)
            if not fm:
                break
            key, pos = fm.group(1).lower(), fm.end()
            if pos < len(body) and body[pos] == "{":
                depth, j = 1, pos + 1
                while j < len(body) and depth:
                    depth += {"{": 1, "}": -1}.get(body[j], 0)
                    j += 1
                value, pos = body[pos + 1 : j - 1], j
            elif pos < len(body) and body[pos] == '"':
                j = body.index('"', pos + 1)
                value, pos = body[pos + 1 : j], j + 1
            else:
                vm = re.compile(r"[^,]+").match(body, pos)
                value, pos = (vm.group(0).strip(), vm.end()) if vm else ("", pos)
            fields[key] = re.sub(r"\s+", " ", latex_to_text(value)).strip()
            comma = body.find(",", pos)
            if comma == -1:
                break
            pos = comma + 1
        entries[m.group(2)] = fields
    return entries


ACCENTS = {"'": "́", '"': "̈", "`": "̀", "^": "̂", "~": "̃",
           "c": "̧", "v": "̌"}  # fmt: skip
LATEX_ACCENT = re.compile(r"""\\(['"`^~]|[cv](?= ))\s?\{?([A-Za-z])\}?""")


def latex_to_text(s: str) -> str:
    """LaTeX accent commands to Unicode, e.g. a backslash-quote-a becomes an a with an acute."""
    s = LATEX_ACCENT.sub(lambda m: m.group(2) + ACCENTS[m.group(1)], s)
    return unicodedata.normalize("NFC", s.replace("{", "").replace("}", "").replace("--", "\u2013"))


def authors(raw: str) -> str:
    names = [a.strip() for a in raw.split(" and ") if a.strip()]

    def short(n: str) -> str:
        if "," in n:
            last, first = (p.strip() for p in n.split(",", 1))
            return f"{first} {last}".strip()
        return n

    names = [short(n) for n in names]
    if len(names) > 6 or (names and names[-1].lower() == "others"):
        return f"{names[0]} et al."
    return ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1] if names else ""


def format_ref(e: dict[str, str]) -> str:
    lead = authors(e.get("author", "")) or e.get("organization", "")
    title = e.get("title", "").rstrip(".")
    parts = [lead or title]  # software without named authors leads with its name
    parts[0] += f" ({e['year']})." if e.get("year") else "."
    if lead:
        parts.append(f"{title}.")
    venue = e.get("journal") or e.get("booktitle") or e.get("howpublished") or e.get("publisher")
    if venue:
        parts.append(f"<i>{esc(venue)}</i>.")
    link = (f"https://doi.org/{e['doi']}" if e.get("doi")
            else e.get("url") or (f"arXiv:{e['eprint']}" if e.get("eprint") else ""))  # fmt: skip
    text = " ".join(esc(p) if not p.startswith("<i>") else p for p in parts if p)
    if link:
        text += f' <font color="#2a78d6">{esc(link)}</font>'
    return text


CITE = re.compile(r"\[(@[^\]]+)\]")


def number_citations(md: str) -> tuple[str, list[str]]:
    order: list[str] = []

    def repl(m: re.Match[str]) -> str:
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        nums = []
        for k in keys:
            if k not in order:
                order.append(k)
            nums.append(str(order.index(k) + 1))
        return "[" + ", ".join(nums) + "]"

    return CITE.sub(repl, md), order


# ---------------------------------------------------------------- markdown
# Pandoc's rule for inline math: no space just inside the dollars, and no digit
# right after the closing one, so "$0.08 ... $30.68" stays money.
MATH = re.compile(r"(?<!\\)\$(?=\S)([^$\n]*?\S)\$(?!\d)")


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(tokens: list[Any]) -> str:
    """markdown-it inline children -> reportlab paragraph markup."""
    out: list[str] = []
    for t in tokens:
        if t.type == "text":
            out.append(MATH.sub(r"<i>\1</i>", esc(t.content)))  # inline math as italics
        elif t.type == "code_inline":
            out.append(f'<font face="Mono" size="8.4">{esc(t.content)}</font>')
        elif t.type in ("softbreak", "hardbreak"):
            out.append(" ")
        elif t.type == "strong_open":
            out.append("<b>")
        elif t.type == "strong_close":
            out.append("</b>")
        elif t.type == "em_open":
            out.append("<i>")
        elif t.type == "em_close":
            out.append("</i>")
        elif t.type == "link_open":
            out.append(f'<a href="{esc(t.attrs.get("href", ""))}" color="#2a78d6">')
        elif t.type == "link_close":
            out.append("</a>")
    return "".join(out)


class Builder:
    def __init__(self, st: dict[str, ParagraphStyle]) -> None:
        self.st = st
        self.figure = 0

    def blocks(self, tokens: list[Any], i: int = 0, stop: str | None = None,
               style: str = "body") -> tuple[list[Any], int]:  # fmt: skip
        flow: list[Any] = []
        pending: list[Any] = []  # headings waiting for the block they introduce

        def emit(f: Any) -> None:
            if pending:  # a heading never ends a page alone
                content = list(f._content) if isinstance(f, KeepTogether) else [f]
                flow.append(KeepTogether([*pending, *content]))
                pending.clear()
            else:
                flow.append(f)

        while i < len(tokens):
            t = tokens[i]
            if stop and t.type == stop:
                return flow + pending, i + 1
            if t.type == "heading_open":
                level = "h1" if t.tag == "h1" else "h2"
                pending.append(Paragraph(inline(tokens[i + 1].children), self.st[level]))
                i += 3
            elif t.type == "paragraph_open":
                children = tokens[i + 1].children or []
                images = [c for c in children if c.type == "image"]
                if images and all(c.type in ("image", "softbreak", "text") and
                                  (c.type != "text" or not c.content.strip())
                                  for c in children):  # fmt: skip
                    for img in images:
                        for f in self.image(img):
                            emit(f)
                else:
                    emit(Paragraph(inline(children), self.st[style]))
                i += 3
            elif t.type in ("bullet_list_open", "ordered_list_open"):
                close = t.type.replace("_open", "_close")
                items, i = self.list_items(tokens, i + 1, close, style)
                kind = "bullet" if t.type.startswith("bullet") else "1"
                emit(ListFlowable(items, bulletType=kind, start="•" if kind == "bullet" else 1,
                                  leftIndent=5 * mm, bulletFontSize=8,
                                  bulletFontName="Serif"))  # fmt: skip
            elif t.type == "table_open":
                table, i = self.table(tokens, i + 1)
                emit(table)
            else:
                i += 1
        return flow + pending, i

    def list_items(self, tokens: list[Any], i: int, close: str,
                   style: str = "body") -> tuple[list[Any], int]:  # fmt: skip
        items: list[Any] = []
        while i < len(tokens) and tokens[i].type != close:
            if tokens[i].type == "list_item_open":
                flow, i = self.blocks(tokens, i + 1, stop="list_item_close", style=style)
                items.append(ListItem(flow, leftIndent=5 * mm))
            else:
                i += 1
        return items, i + 1

    def table(self, tokens: list[Any], i: int) -> tuple[Any, int]:
        rows: list[list[Any]] = []
        header = True
        row: list[Any] = []
        while tokens[i].type != "table_close":
            t = tokens[i]
            if t.type == "tbody_open":
                header = False
            elif t.type == "tr_open":
                row = []
            elif t.type in ("th_open", "td_open"):
                style = self.st["cellh" if header else "cell"]
                row.append(Paragraph(inline(tokens[i + 1].children or []), style))
                i += 2
            elif t.type == "tr_close":
                rows.append(row)
            i += 1
        width = 174 * mm
        n = max(len(r) for r in rows)

        def plain(c: Any) -> str:
            return re.sub(r"<[^>]+>", "", c.text)

        cols_text = [[plain(c) for c in col] for col in zip(*rows, strict=False)]
        # long cells wrap, but never inside a word: each column fits its longest word
        weights = [max(min(max(len(x) for x in col), 48),
                       max(len(w) for x in col for w in (x.split() or [""])) * 1.4 + 2)
                   for col in cols_text]  # fmt: skip
        cols = [width * w / sum(weights) for w in weights] if len(weights) == n else None
        tab = Table(rows, colWidths=cols, repeatRows=1, hAlign="LEFT")
        tab.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), 1.0, INK),
            ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
            ("TOPPADDING", (0, 0), (-1, -1), 2.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ]))  # fmt: skip
        return KeepTogether([Spacer(1, 2), tab, Spacer(1, 6)]), i + 1

    def image(self, tok: Any) -> list[Any]:
        path = (PAPER / tok.attrs["src"]).resolve()
        self.figure += 1
        img = Image(str(path))
        scale = (174 * mm) / img.imageWidth
        img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
        caption = esc("".join(c.content for c in tok.children or []) or tok.content)
        return [KeepTogether([Spacer(1, 4), img,
                              Paragraph(f"<b>Figure {self.figure}.</b> {caption}",
                                        self.st["caption"])])]  # fmt: skip


def footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Serif", 8)
    canvas.setFillColor(QUIET)
    canvas.drawCentredString(A4[0] / 2, 10 * mm, str(doc.page))
    canvas.restoreState()


def build(out: Path) -> Path:
    register_fonts()
    st = styles()
    raw = (PAPER / "paper.md").read_text(encoding="utf-8")
    front = re.match(r"\A---\n(.*?)\n---\n", raw, re.S)
    meta = yaml.safe_load(front.group(1)) if front else {}
    body = raw[front.end() :] if front else raw
    body, order = number_citations(body)
    abstract, abs_order = number_citations(str(meta.get("abstract", "")))
    bib = parse_bib(
        (PAPER / meta.get("bibliography", "references.bib")).read_text(encoding="utf-8")
    )
    missing = [k for k in order if k not in bib]
    if missing:
        raise SystemExit(f"citations missing from references.bib: {missing}")
    md = MarkdownIt("commonmark").enable("table")
    builder = Builder(st)
    flow: list[Any] = [Paragraph(esc(str(meta.get("title", ""))), st["title"])]
    for key in ("author", "date"):
        if meta.get(key):
            flow.append(Paragraph(esc(str(meta[key])), st["meta"]))
    if abstract.strip():
        flow.append(Paragraph("Abstract", st["abstract_h"]))
        abs_flow, _ = builder.blocks(md.parse(abstract), style="abstract")
        flow.extend([Indenter(8 * mm, 8 * mm), *abs_flow, Indenter(-8 * mm, -8 * mm)])
        flow.append(Spacer(1, 6))
    body = body.replace("# References", "").rstrip()
    body_flow, _ = builder.blocks(md.parse(body))
    flow.extend(body_flow)
    flow.append(Paragraph("References", st["h1"]))
    for n, key in enumerate(order, 1):
        flow.append(Paragraph(f"[{n}] {format_ref(bib[key])}", st["ref"]))
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title=str(meta.get("title", "")),
                            author=str(meta.get("author", "")))  # fmt: skip
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    assert not abs_order or set(abs_order) <= set(bib)
    return out


if __name__ == "__main__":
    path = build(PAPER / "paper.pdf")
    print(f"wrote {path.relative_to(ROOT)}")
