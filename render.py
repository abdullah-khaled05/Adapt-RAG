import pymupdf
import os

PDF_PATH = "data/report.pdf"
OUTPUT_DIR = "screenshots"

os.makedirs(OUTPUT_DIR, exist_ok=True)

doc = pymupdf.open(PDF_PATH)

print(f"Total pages: {len(doc)}")

for page_number, page in enumerate(doc):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))

    output_path = os.path.join(
        OUTPUT_DIR,
        f"page_{page_number + 1}.png"
    )

    pix.save(output_path)

    print(f"Saved: {output_path}")

doc.close()

print("Done.")