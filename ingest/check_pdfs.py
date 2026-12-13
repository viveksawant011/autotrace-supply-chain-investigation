import pymupdf
import pathlib
import json

# Keywords targeting supply chain risks, components, and recalls
KEYWORDS = ["semiconductor", "supplier", "battery", "recall", "shortage", "chip", "supply chain"]

RAW_PDF_DIR = pathlib.Path("data/raw/pdf")
PROCESSED_DIR = pathlib.Path("data/processed/pdf_extracts")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

for pdf_path in sorted(RAW_PDF_DIR.glob("*.pdf")):
    doc = pymupdf.open(pdf_path)
    
    # Extract company and year automatically from filename (e.g., bmw_report_2025.pdf)
    parts = pdf_path.stem.split("_")
    company = parts[0].upper()
    year = parts[-1] if parts[-1].isdigit() else "unknown"
    
    relevant_pages = []
    
    for page_num, page in enumerate(doc, start=1):
        # sort=True ensures top-left to bottom-right reading order across multi-column pages
        text = page.get_text("text", sort=True)
        text_lower = text.lower()
        
        # Find which target keywords appear on this specific page
        matched = [kw for kw in KEYWORDS if kw in text_lower]
        
        # Keep pages that mention at least 1 keyword and aren't just blank/title pages
        if matched and len(text.strip()) > 200:
            relevant_pages.append({
                "page_number": page_num,
                "matched_keywords": matched,
                "text": text.strip()
            })
            
    output_data = {
        "source_file": pdf_path.name,
        "company": company,
        "report_year": year,
        "total_pdf_pages": len(doc),
        "kept_pages_count": len(relevant_pages),
        "pages": relevant_pages
    }
    
    out_file = PROCESSED_DIR / f"{pdf_path.stem}_filtered.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
        
    print(f"{pdf_path.name}: kept {len(relevant_pages)} / {len(doc)} pages -> {out_file}")