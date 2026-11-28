# pdf2epub

Converts a PDF to a reflowable EPUB 3. Uses the PDF's embedded text when it has some and OCRs the page with Tesseract when it doesn't. Images are kept, and figures on scanned pages are cropped out as images.

## Requirements
- [uv](https://docs.astral.sh/uv/) (installs PyMuPDF + numpy on first run)
- Tesseract language data: `sudo dnf install tesseract` or `brew install tesseract` (add `tesseract-langpack-XXX` / `tesseract-lang` for other languages)

## Install
    uv tool install .            # puts `pdf2epub` on your PATH
    uv tool install --reinstall .   # after editing the code

Or run it without installing: `./pdf2epub.py ...`

## Usage
    pdf2epub book.pdf                 # -> book.epub, continuous text
    pdf2epub book.pdf --per-page      # one section per PDF page
    pdf2epub scan.pdf --lang fr       # French book (OCR uses fra)
    pdf2epub scan.pdf --ocr-lang eng+deu --lang de -o out.epub
    pdf2epub --help

Scans that already carry a text layer (e.g. Internet Archive PDFs) use it and aren't re-OCR'd; `--force-ocr` overrides that, so pass the book's language with it.

Paragraphs are rebuilt from indentation and French/Spanish dialogue dashes, and rejoined across blocks and pages.

Printed page numbers are removed from the text. With `--per-page` they appear at the bottom of each page instead. Either way they are kept as EPUB page-list markers (using the printed numbering), so readers can jump to "page 42".

Test: `uv run --with pymupdf --with numpy python test_pdf2epub.py`
