#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["pymupdf>=1.24", "numpy"]
# ///
"""Convert a PDF (scanned or born-digital) to a reflowable EPUB 3.

Embedded text is used when present; otherwise pages are OCR'd with Tesseract.
Images are kept; on scanned pages, figures are cropped out of the scan.
"""
import argparse
import html
import os
import re
import statistics
import sys
import uuid
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # we parallelise per page instead

import numpy as np
import pymupdf

FULL_PAGE = 0.8  # an image covering this much of the page is the scan itself
MARGIN = 0.12  # top/bottom fraction of the page where page numbers live
_doc = None
_opts = None


def _init(path, opts):
    global _doc, _opts
    _doc, _opts = pymupdf.open(path), opts


def junk(text):
    # ponytail: crude OCR-garbage filter (tesseract reading figures as text); use word confidences if it misfires
    t = text.replace(" ", "")
    return not t or sum(c.isalnum() for c in t) / len(t) < 0.5


def find_figures(page, text_rects):
    """Crop regions of ink on a scanned page that aren't text."""
    # ponytail: coarse ink-blob detection at 36 dpi; swap for a layout model if figures get missed/merged
    scale = 36 / 72
    pix = page.get_pixmap(dpi=36, colorspace=pymupdf.csGRAY)
    a = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.h, pix.stride)[:, : pix.w]
    ink = a < np.median(a) - 40
    h, w = ink.shape
    my, mx = max(2, h // 30), max(2, w // 30)  # ignore scan border shadows
    ink[:my], ink[-my:], ink[:, :mx], ink[:, -mx:] = False, False, False, False
    for r in text_rects:
        ink[max(0, int(r.y0 * scale) - 2): int(r.y1 * scale) + 3,
            max(0, int(r.x0 * scale) - 2): int(r.x1 * scale) + 3] = False
    # dilate so the parts of one figure join up
    k = 3
    p = np.pad(ink, k)
    grown = np.zeros_like(ink)
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            grown |= p[dy: dy + h, dx: dx + w]
    seen = np.zeros_like(ink)
    figs = []
    for y, x in zip(*np.nonzero(grown)):
        if seen[y, x]:
            continue
        stack, y0, y1, x0, x1, n = [(y, x)], y, y, x, x, 0
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            n += 1
            y0, y1, x0, x1 = min(y0, cy), max(y1, cy), min(x0, cx), max(x1, cx)
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < h and 0 <= nx < w and grown[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        r = pymupdf.Rect(x0 / scale, y0 / scale, (x1 + 1) / scale, (y1 + 1) / scale) & page.rect
        if r.width >= 60 and r.height >= 40 and r.get_area() >= 0.015 * page.rect.get_area():
            figs.append(r)
    return figs


def extract(pno):
    """Return (pno, blocks, used_ocr, seen). Block: ('text', str, size, y, nums, indented, caps) or ('img', bytes, ext, y)."""
    page = _doc[pno]
    area = page.rect.get_area()
    tp, ocr = None, False
    if _opts.force_ocr or (not _opts.no_ocr and len(page.get_text().strip()) < 20):
        tp = page.get_textpage_ocr(language=_opts.ocr_lang, dpi=_opts.dpi, full=True)
        ocr = True
    d = page.get_text("dict", textpage=tp)
    scanned = ocr
    texts, imgs = [], []
    for b in d["blocks"]:
        r = pymupdf.Rect(b["bbox"])
        if b["type"] == 1:
            if r.get_area() >= FULL_PAGE * area:
                scanned = True
            elif b["width"] >= 32 and b["height"] >= 32:
                imgs.append(("img", b["image"], b["ext"], r))
            continue
        lines = []
        for ln in b["lines"]:
            t = "".join(s["text"] for s in ln["spans"]).strip()
            if t and (not junk(t) or pagenum(t) is not None):
                size = max(s["size"] for s in ln["spans"])
                lines.append((t, size, pymupdf.Rect(ln["bbox"])))
        if lines:
            texts.append((lines, r))
    if scanned:
        imgs = []
        figs = find_figures(page, [lr for lines, _ in texts for _, _, lr in lines])
        for f in figs:
            pix = page.get_pixmap(clip=f, dpi=_opts.img_dpi)
            imgs.append(("img", pix.tobytes("jpeg", jpg_quality=85), "jpeg", f))
            # labels inside a figure are already in the picture
            texts = [(ls, r) for ls, r in ((
                [l for l in lines if not f.contains(l[2])], r) for lines, r in texts) if ls]
    blocks, seen = [], []  # seen: page numbers spotted on this page, for working out the print offset
    h = page.rect.height
    # body text's left edge; a row starting a little right of it is a paragraph indent
    xs = Counter(round(lr.x0) for lines, _ in texts for _, _, lr in lines)
    left = xs.most_common(1)[0][0] if xs else 0

    def starts_para(ln):  # indented, or a dialogue dash (French/Spanish/Russian typesetting)
        return left + 4 < ln[2].x0 < left + 40 or ln[0][:2] in ("— ", "– ")

    for bi, (lines, r) in enumerate(texts):
        text = join([t for t, _, _ in lines])
        in_top, in_bottom = lines[0][2].y1 < MARGIN * h, lines[-1][2].y0 > (1 - MARGIN) * h
        # first/last block counts too: page numbers often sit outside a fixed margin
        top, bottom = in_top or bi == 0, in_bottom or bi == len(texts) - 1
        whole = pagenum(re.sub(r"(?i)^page\s+", "", text)) if top or bottom else None
        if in_top or in_bottom:
            if whole is not None or re.fullmatch(r"[ivxlc]+", text.strip(" -–—.").lower()):
                if whole is not None:
                    seen.append(whole)
                continue
        # split the block where a new row starts indented (several paragraphs in one block)
        groups, prev = [[]], None
        for ln in lines:
            row = prev is None or ln[2].y0 > prev.y0 + prev.height / 2
            if row and prev is not None and starts_para(ln):
                groups.append([])
            groups[-1].append(ln)
            prev = ln[2]
        for gi, g in enumerate(groups):
            text = join([t for t, _, _ in g])
            # a number fused onto a running header or paragraph; stripped later if it matches the page
            nums = []
            if whole is not None:
                nums.append(("whole", whole, len(text)))
            else:
                if top and gi == 0 and (m := re.match(r"(\S{1,6})\s+", text)) and (v := pagenum(m.group(1))) is not None:
                    nums.append(("head", v, len(m.group(0))))
                if bottom and gi == len(groups) - 1 and (m := re.search(r"\s+(\S{1,6})$", text)) and (v := pagenum(m.group(1))) is not None:
                    nums.append(("tail", v, len(m.group(0))))
            seen += [v for _, v, _ in nums]
            caps = sum(c.isupper() for c in text) >= 0.8 * sum(c.isalpha() for c in text)
            blocks.append(("text", text, statistics.median(s for _, s, _ in g), g[0][2].y0, nums,
                           starts_para(g[0]), caps))
    for _, data, ext, r in imgs:
        # place the image before the first text block that starts below it
        i = next((i for i, b in enumerate(blocks) if b[0] == "text" and b[3] > r.y0), len(blocks))
        blocks.insert(i, ("img", data, ext, r.y0))
    return pno, blocks, ocr, seen


def join(lines):
    """Join a paragraph's lines, undoing end-of-line hyphenation."""
    text = ""
    for t in lines:
        if text.endswith("-") and t[:1].islower():
            text = text[:-1] + t
        else:
            text = f"{text} {t}" if text else t
    return text


def pagenum(tok):
    """Value of a page-number token, tolerating common OCR digit misreads, else None."""
    t = tok.strip(" -–—.,:;()[]|·•*").translate(str.maketrans("lIoO", "1100"))
    return int(t) if t.isdigit() and len(t) <= 4 else None


def strip_pagenums(pages, seen):
    """Find the printed-vs-PDF page offset, strip matching numbers fused into text.

    Returns the offset (printed = pdf_page + offset) or None if no consistent numbering.
    """
    votes = Counter(v - (pno + 1) for pno, vals in seen.items() for v in vals)
    offset, count = votes.most_common(1)[0] if votes else (None, 0)
    if count < max(2, len(pages) // 5):
        return None
    for pno, blocks in pages:
        for i, b in enumerate(blocks):
            if b[0] != "text":
                continue
            text = b[1]
            for side, v, n in b[4]:
                if v - (pno + 1) == offset or side == "whole":  # a lone number at a page edge is a (misread) page number
                    text = "" if side == "whole" else text[n:] if side == "head" else text[:-n]
            blocks[i] = (*b[:1], text, *b[2:])
    for pno, blocks in pages:
        blocks[:] = [b for b in blocks if b[0] != "text" or b[1].strip()]
    return offset


XHTML = """<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{lang}" lang="{lang}">
<head><title>{title}</title><link rel="stylesheet" type="text/css" href="style.css"/></head>
<body>
{body}
</body>
</html>
"""
CSS = """body { margin: 0 2%; } p { text-indent: 1.2em; margin: 0 0 .4em; text-align: justify; }
h2 { text-align: center; margin: 1.2em 0 .6em; } figure { margin: 1em 0; text-align: center; }
img { max-width: 100%; height: auto; } .page { break-before: page; }
.pgnum { text-align: center; text-indent: 0; margin-top: 1.5em; font-size: .85em; }
"""
END = re.compile(r"[.!?:;\"”’»…)\]]$")


def heading(b, body):
    text = b[1].strip()
    if len(text) >= 120 or text[:1] in "—–-|" or re.search(r"[.,;!?|]$|\|", text):
        return False
    letters = sum(c.isalpha() for c in text.replace(" ", ""))
    if letters < 3 or letters < 0.7 * len(text.replace(" ", "")):
        return False
    words = [w for w in text.split() if any(c.isalpha() for c in w)]
    if sum(len(w) <= 2 for w in words) > len(words) / 2:  # OCR noise: "ni pr", "Li EE Re"
        return False
    return b[2] >= 1.35 * body or (b[2] >= 1.15 * body and b[6])


def build(pages, per_page, offset):
    """Turn page blocks into chapters [(title, xhtml_body)], images {name: bytes}, page targets."""
    sizes = [b[2] for _, blocks in pages for b in blocks if b[0] == "text" for _ in b[1].split()]
    body = statistics.median(sizes) if sizes else 10
    chapters, images, pagelist = [], {}, []
    cur, cur_title, start = [], None, None

    def flush(end):
        nonlocal cur, cur_title
        if cur:
            label = cur_title or (f"Page {start}" if start == end else f"Pages {start}–{end}")
            chapters.append((label, "\n".join(cur)))
        cur, cur_title = [], None

    open_p, prev = False, ""  # last element of cur is a <p> (with text prev) that a later block may continue
    for pno, blocks in pages:
        n = pno + 1
        # printed page number; front matter before page 1 (roman numerals) gets none
        label = n if offset is None else (n + offset if n + offset > 0 else None)
        if per_page or (not cur) or (len(cur) > 400 and not open_p):
            flush(n - 1)
            start = n
            open_p = False
        marker = f'<span epub:type="pagebreak" role="doc-pagebreak" id="p{n}" title="{label or ''}"/>'
        first = True
        for b in blocks:
            if b[0] == "img":
                name = f"img{len(images):05d}.{'jpg' if b[2] in ('jpeg', 'jpg') else b[2]}"
                images[name] = b[1]
                el = f'<figure><img src="{name}" alt=""/></figure>'
                open_p = False
            elif heading(b, body):
                if not per_page and cur and not first:
                    flush(n)
                    start = n
                elif not per_page and cur and first:
                    flush(n - 1)
                    start = n
                cur_title = cur_title or b[1]
                el = f"<h2>{html.escape(b[1])}</h2>"
                open_p = False
            else:
                t = html.escape(b[1])
                # an unindented block continues the previous paragraph if that one didn't finish
                if open_p and cur[-1].endswith("</p>") and not b[5] and not b[6] and (not first or not per_page) and (
                        t[:1].islower() or not END.search(prev)):
                    m = marker if first else ""
                    if prev.endswith("-") and t[:1].islower():
                        cur[-1] = cur[-1][:-5] + f"{m}{t}</p>"
                    else:
                        cur[-1] = cur[-1][:-4] + f" {m}{t}</p>"
                    prev = prev + t
                    marker, first = "", False
                    continue
                el = f"<p>{t}</p>"
                open_p, prev = not b[6], b[1]  # all-caps lines (running headers, labels) stand alone
            if first:
                el = (f'<div class="page">{marker}</div>' if per_page else marker) + el
                first = False
            cur.append(el)
        if first:  # empty page still gets a page-list target
            cur.append(f'<div class="page">{marker}</div>' if per_page else marker)
        if per_page and label:
            cur.append(f'<p class="pgnum">{label}</p>')
            open_p = False
        if label:
            pagelist.append((n, label))
    flush(pages[-1][0] + 1 if pages else 0)
    return chapters, images, pagelist


def write_epub(out, chapters, images, pagelist, meta, cover):
    lang, title, author = meta["lang"], meta["title"], meta["author"]
    e = html.escape
    page_file = {}
    for i, (_, body) in enumerate(chapters):
        for m in re.finditer(r'id="p(\d+)"', body):
            page_file[int(m.group(1))] = f"c{i:04d}.xhtml"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("OEBPS/style.css", CSS)
        manifest = ['<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
                    '<item id="css" href="style.css" media-type="text/css"/>']
        spine = []
        for i, (label, body) in enumerate(chapters):
            z.writestr(f"OEBPS/c{i:04d}.xhtml", XHTML.format(lang=lang, title=e(label), body=body))
            manifest.append(f'<item id="c{i}" href="c{i:04d}.xhtml" media-type="application/xhtml+xml"/>')
            spine.append(f'<itemref idref="c{i}"/>')
        mt = {"jpg": "image/jpeg", "png": "image/png", "gif": "image/gif", "jpx": "image/jp2"}
        for name, data in images.items():
            z.writestr(f"OEBPS/{name}", data)
            ext = name.rsplit(".", 1)[1]
            manifest.append(f'<item id="{name.replace(".", "_")}" href="{name}" media-type="{mt.get(ext, "image/" + ext)}"/>')
        cover_meta = ""
        if cover:
            z.writestr("OEBPS/cover.jpg", cover)
            manifest.append('<item id="cover" href="cover.jpg" media-type="image/jpeg" properties="cover-image"/>')
            cover_meta = '<meta name="cover" content="cover"/>'
        toc = "".join(f'<li><a href="c{i:04d}.xhtml">{e(label)}</a></li>' for i, (label, _) in enumerate(chapters))
        plist = "".join(f'<li><a href="{page_file[n]}#p{n}">{label}</a></li>' for n, label in pagelist if n in page_file)
        nav = (f'<nav epub:type="toc" id="toc"><h1>Contents</h1><ol>{toc}</ol></nav>'
               f'<nav epub:type="page-list" hidden=""><ol>{plist}</ol></nav>')
        z.writestr("OEBPS/nav.xhtml", XHTML.format(lang=lang, title="Contents", body=nav))
        z.writestr("OEBPS/content.opf", f"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid" xml:lang="{lang}">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="uid">urn:uuid:{uuid.uuid4()}</dc:identifier>
<dc:title>{e(title)}</dc:title>
<dc:creator>{e(author)}</dc:creator>
<dc:language>{lang}</dc:language>
<meta property="dcterms:modified">{meta["modified"]}</meta>
{cover_meta}
</metadata>
<manifest>{"".join(manifest)}</manifest>
<spine>{"".join(spine)}</spine>
</package>""")


LANGS = {"en": "eng", "fr": "fra", "de": "deu", "es": "spa", "it": "ita", "pt": "por", "nl": "nld"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="output .epub (default: next to the PDF)")
    ap.add_argument("--per-page", action="store_true", help="keep page boundaries: one section per PDF page")
    ap.add_argument("--ocr-lang", help="tesseract language(s), e.g. fra or eng+deu (default: from --lang, else eng)")
    ap.add_argument("--lang", help="book language code for the EPUB, e.g. fr (default: from --ocr-lang, else en)")
    ap.add_argument("--dpi", type=int, default=300, help="OCR resolution (default: 300)")
    ap.add_argument("--img-dpi", type=int, default=150, help="resolution for figures cropped from scans (default: 150)")
    ap.add_argument("--force-ocr", action="store_true", help="OCR every page even if it has embedded text")
    ap.add_argument("--no-ocr", action="store_true", help="never OCR; embedded text only")
    ap.add_argument("--no-cover", action="store_true", help="don't use page 1 as the cover image")
    ap.add_argument("--title")
    ap.add_argument("--author")
    ap.add_argument("--pages", help="page range, 1-based, e.g. 1-20")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count(), help="parallel workers (default: all cores)")
    a = ap.parse_args(argv)

    a.ocr_lang = a.ocr_lang or LANGS.get(a.lang or "en", "eng")
    a.lang = a.lang or {v: k for k, v in LANGS.items()}.get(a.ocr_lang.split("+")[0], "en")
    doc = pymupdf.open(a.pdf)
    if doc.needs_pass:
        sys.exit("PDF is encrypted")
    out = a.output or a.pdf.with_suffix(".epub")
    lo, hi = 1, doc.page_count
    if a.pages:
        lo, _, hi = a.pages.partition("-")
        lo, hi = int(lo), int(hi or lo)
    pnos = range(max(lo, 1) - 1, min(hi, doc.page_count))
    if not a.no_ocr and pymupdf.get_tessdata() is None:
        sys.exit("Tesseract language data not found: install tesseract or set TESSDATA_PREFIX")

    if not a.force_ocr and not a.no_ocr:
        # ponytail: whole-document vote; a born-digital PDF with a few scanned pages inserted loses their text
        if sum(len(doc[p].get_text().strip()) >= 20 for p in pnos) > len(pnos) / 2:
            a.no_ocr = True  # pages without text are blank or pictures, OCR would only add garbage
    results, seen = {}, {}
    with ProcessPoolExecutor(max(1, a.jobs), initializer=_init, initargs=(str(a.pdf), a)) as ex:
        for i, (pno, blocks, ocr, nums) in enumerate(ex.map(extract, pnos), 1):
            results[pno], seen[pno] = blocks, nums
            print(f"\r[{i}/{len(pnos)}] page {pno + 1}{' (OCR)' if ocr else ''}   ", end="", file=sys.stderr)
    print(file=sys.stderr)

    pages = [(p, results[p]) for p in pnos]
    offset = strip_pagenums(pages, seen)
    chapters, images, pagelist = build(pages, a.per_page, offset)
    md = doc.metadata or {}
    from datetime import datetime, timezone
    meta = {"lang": a.lang,
            "title": a.title or md.get("title") or a.pdf.stem,
            "author": a.author or md.get("author") or "Unknown",
            "modified": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    cover = None if a.no_cover else doc[pnos[0]].get_pixmap(dpi=100).tobytes("jpeg", jpg_quality=85)
    write_epub(out, chapters, images, pagelist, meta, cover)
    print(f"wrote {out} ({len(chapters)} sections, {len(images)} images)", file=sys.stderr)


if __name__ == "__main__":
    main()
