# Run: uv run --with pymupdf --with numpy python test_pdf2epub.py
import re
import tempfile
import zipfile
from pathlib import Path

import pymupdf

import pdf2epub

PAGES = 3
BODY = ("The quick brown fox jumps over the lazy dog while the sun sets slowly behind "
        "the distant hills and the farmer walks home along the dusty road. ") * 6


def make_pdf(path, scanned):
    src = pymupdf.open()
    for i in range(PAGES):
        p = src.new_page()
        printed = i + 7  # printed numbering doesn't match the PDF index
        if i == 2:  # number fused onto a running header (none on the chapter-opening page)
            p.insert_text((72, 45), f"{printed}      THE BOOK TITLE", fontsize=10)
        else:
            p.insert_text((290, 790), f"- {printed} -", fontsize=10)
        if i == 0:
            p.insert_text((72, 90), "Chapter One", fontsize=24)
        p.insert_textbox(pymupdf.Rect(72, 110, 540, 400), BODY, fontsize=12)
        # a "figure": filled shapes, no text
        p.draw_rect(pymupdf.Rect(150, 450, 450, 650), color=(0, 0, 0), fill=(0.3, 0.3, 0.3))
        p.draw_circle((300, 550), 60, color=(0, 0, 0), fill=(0.9, 0.9, 0.9))
    if not scanned:
        # born-digital: embed the figure as a real image
        pix = src[0].get_pixmap(clip=pymupdf.Rect(150, 450, 450, 650), dpi=72)
        for p in src:
            p.add_redact_annot(pymupdf.Rect(140, 440, 460, 660))
            p.apply_redactions()
            p.insert_image(pymupdf.Rect(150, 450, 450, 650), pixmap=pix)
        src.save(path)
        return
    out = pymupdf.open()
    for p in src:
        pix = p.get_pixmap(dpi=200)
        out.new_page(width=p.rect.width, height=p.rect.height).insert_image(p.rect, pixmap=pix)
    out.save(path)


def run(scanned, per_page):
    with tempfile.TemporaryDirectory() as d:
        pdf, epub = Path(d, "t.pdf"), Path(d, "t.epub")
        make_pdf(pdf, scanned)
        pdf2epub.main([str(pdf), "-o", str(epub), "-j", "2"] + (["--per-page"] if per_page else []))
        z = zipfile.ZipFile(epub)
        assert z.namelist()[0] == "mimetype" and z.read("mimetype") == b"application/epub+zip"
        html = "".join(z.read(n).decode() for n in z.namelist() if re.match(r"OEBPS/c\d+\.xhtml", n))
        imgs = [n for n in z.namelist() if "/img" in n]
        text = re.sub(r"<[^>]+>", " ", html)
        assert "<h2>Chapter One</h2>" in html, html[:2000]
        assert text.count("quick brown fox") >= 10, text[:2000]
        assert len(imgs) == PAGES, imgs
        assert all(f'id="p{n}"' in html for n in range(1, PAGES + 1))
        assert re.search(r"<p>THE BOOK ?TITLE</p>", html), "number not stripped from header"
        nums = re.findall(r'<p class="pgnum">(\d+)</p>', html)
        assert nums == (["7", "8", "9"] if per_page else []), nums
        body = re.sub(r'<p class="pgnum">.*?</p>|<[^>]+>', " ", html)
        assert not re.search(r"\b[789]\b", body), "page number leaked"
        nav = z.read("OEBPS/nav.xhtml").decode()
        assert ">7</a>" in nav and ">9</a>" in nav, "page-list should use printed numbers"
        chapters = [n for n in z.namelist() if re.match(r"OEBPS/c\d+\.xhtml", n)]
        assert len(chapters) == (PAGES if per_page else 1), chapters
        print(f"ok scanned={scanned} per_page={per_page}")


if __name__ == "__main__":
    for scanned in (False, True):
        for per_page in (False, True):
            run(scanned, per_page)
