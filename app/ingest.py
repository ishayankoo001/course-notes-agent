from pypdf import PdfReader
from pathlib import Path
from app.db import get_conn


def extract_text(pdf_path: Path) -> str:
    reader = PdfReader(pdf_path)
    return "\n\n".join(page.extract_text() for page in reader.pages)


def ingest_pdfs(course: str, pdf_dir: Path):
    with get_conn() as conn:
        with conn.cursor() as cur:
            for pdf in pdf_dir.glob("*.pdf"):
                text = extract_text(pdf)
                cur.execute(
                    "INSERT INTO documents (course, source_file, full_text) VALUES (%s, %s, %s) RETURNING id",
                    (course, pdf.name, text),
                )
                doc_id = cur.fetchone()[0]
                print(f"Inserted {pdf.name} as document {doc_id} ({len(text)} chars)")
        conn.commit()


if __name__ == "__main__":
    ingest_pdfs("calculus-2", Path("data/Calculus-2"))