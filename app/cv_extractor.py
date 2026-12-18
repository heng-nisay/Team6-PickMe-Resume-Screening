
from pathlib import Path

import pymupdf

from docx import Document


def extract_cv_text(file_path):
    """
    Extract text from PDF, DOCX, or TXT CV files.

    Returns:
        Extracted CV text as a string.
    """

    if not file_path:
        raise ValueError("Please upload a CV file.")

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError("The uploaded CV file was not found.")

    file_extension = file_path.suffix.lower()

    # Extract text from PDF
    if file_extension == ".pdf":
        extracted_text = []

        with pymupdf.open(file_path) as pdf_document:
            for page in pdf_document:
                extracted_text.append(page.get_text())

        cv_text = "\n".join(extracted_text)

    # Extract text from DOCX
    elif file_extension == ".docx":
        document = Document(file_path)

        extracted_text = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        # Also extract text from tables
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        extracted_text.append(cell.text)

        cv_text = "\n".join(extracted_text)

    # Extract text from TXT
    elif file_extension == ".txt":
        cv_text = file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

    else:
        raise ValueError(
            "Unsupported file format. Please upload PDF, DOCX, or TXT."
        )

    cv_text = cv_text.strip()

    if not cv_text:
        raise ValueError(
            "No readable text found. The CV may be scanned or empty."
        )

    return cv_text
