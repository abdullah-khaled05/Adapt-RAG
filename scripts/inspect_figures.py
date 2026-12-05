
import pymupdf

PDF_PATH = "data/report.pdf"

doc = pymupdf.open(PDF_PATH)

for page_index, page in enumerate(doc):
    text = page.get_text("text")

    if "1.2" in text or "Figure" in text or "Fig." in text:
        print(f"\n{'=' * 60}")
        print(f"PDF page: {page_index + 1}")
        print(text[:3000])

doc.close()
