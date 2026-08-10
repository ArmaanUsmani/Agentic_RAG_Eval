import os
import fitz  # PyMuPDF 
from typing import List, Dict, Any

def parse_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extracts clean text and metadata page-by-page from a PDF file.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Cannot find PDF at path: {os.path.abspath(pdf_path)}")

    doc = fitz.open(pdf_path)
    extracted_pages: List[Dict[str, Any]] = []

    print(f"[INFO] Opening '{pdf_path}' ({len(doc)} total pages)...")

    for page_index in range(len(doc)):
        page = doc[page_index]
        
        # Explicitly request "text" mode to get a plain string (str)
        raw_text: str = page.get_text("text")  # type: ignore
        
        # Safety check: ensure raw_text is actually a string before calling .split()
        if isinstance(raw_text, str):
            cleaned_text = " ".join(raw_text.split())
        else:
            cleaned_text = ""

        if not cleaned_text:
            continue

        page_record: Dict[str, Any] = {
            "page": page_index + 1,
            "source": os.path.basename(pdf_path),
            "content": cleaned_text,
            "char_count": len(cleaned_text)
        }
        
        extracted_pages.append(page_record)

    print(f"[SUCCESS] Extracted text from {len(extracted_pages)} non-empty pages.")
    return extracted_pages


if __name__ == "__main__":
    sample_pdf_path = "data/sample.pdf"
    
    try:
        pages_data = parse_pdf(sample_pdf_path)
        
        print("\n" + "="*40)
        print("         INSPECTING PAGE 1 OUTPUT        ")
        print("="*40)
        print(f"Page Number:    {pages_data[0]['page']}")
        print(f"Source File:    {pages_data[0]['source']}")
        print(f"Character Size: {pages_data[0]['char_count']} chars")
        print("-" * 40)
        print("Sample Content (First 300 Characters):")
        print(f"{pages_data[0]['content'][:300]}...")
        print("="*40)
        
    except Exception as error:
        print(f"\n[ERROR] Test execution failed: {error}")