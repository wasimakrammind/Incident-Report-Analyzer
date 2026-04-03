import pdfplumber
import fitz  # pymupdf
import os
import pandas as pd
import spacy
import re

nlp = spacy.load("en_core_web_sm")


def extract_text_pdfplumber(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def extract_text_pymupdf(pdf_path):
    # fallback if pdfplumber doesnt work well
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def extract_info_with_ner(text):
    doc = nlp(text[:5000])  # only first 5000 chars to save time
    dates = [ent.text for ent in doc.ents if ent.label_ == "DATE"]
    locations = [ent.text for ent in doc.ents if ent.label_ in ["GPE", "LOC", "FAC"]]
    persons = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
    return dates, locations, persons, orgs


def guess_doc_type(text):
    text_lower = text.lower()
    if "training" in text_lower and "proposal" in text_lower:
        return "Training Proposal"
    elif "incident report" in text_lower:
        return "Incident Report"
    elif "police" in text_lower and "report" in text_lower:
        return "Police Report"
    elif "insurance" in text_lower:
        return "Insurance Form"
    else:
        return "Official Document"


def get_summary(text, max_len=300):
    # just grab first few lines as summary
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    summary = " ".join(lines[:5])
    return summary[:max_len]


def process_pdf_folder(pdf_dir, output_csv="outputs/pdf_output.csv"):
    results = []
    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf")]

    if not pdf_files:
        print("no pdf files found in", pdf_dir)
        return

    for i, fname in enumerate(pdf_files):
        fpath = os.path.join(pdf_dir, fname)
        report_id = f"RPT_{str(i+1).zfill(3)}"
        print(f"processing {fname}...")

        try:
            # try pdfplumber first
            text = extract_text_pdfplumber(fpath)
            if len(text.strip()) < 50:
                # probably scanned, try pymupdf
                text = extract_text_pymupdf(fpath)

            dates, locations, persons, orgs = extract_info_with_ner(text)
            doc_type = guess_doc_type(text)
            summary = get_summary(text)

            # try to find department name
            dept = orgs[0] if orgs else "Unknown"

            results.append({
                "Report_ID": report_id,
                "Filename": fname,
                "Department": dept,
                "Doc_Type": doc_type,
                "Date": dates[0] if dates else "Unknown",
                "Location": locations[0] if locations else "Unknown",
                "Officer/Person": persons[0] if persons else "Unknown",
                "Program": orgs[1] if len(orgs) > 1 else "N/A",
                "Key_Detail": summary
            })

        except Exception as e:
            print(f"error with {fname}: {e}")
            continue

    df = pd.DataFrame(results)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"done, saved to {output_csv}")
    print(df)
    return df


if __name__ == "__main__":
    process_pdf_folder("data/pdfs")
