from pypdf import PdfReader

reader = PdfReader("hr_policy.pdf")
with open("pages.txt", "w", encoding="utf-8") as f:
    for i, page in enumerate(reader.pages, start=1):
        f.write(f"\n===== PAGE {i} =====\n{page.extract_text()}\n")
print("Saved pages.txt")