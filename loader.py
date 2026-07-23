from pathlib import Path
from pypdf import PdfReader


def load_pdf(pdf_path: str) -> str:
    """
    Reads a PDF and returns all text.
    """

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def load_all_pdfs(data_folder):
    """
    Load every PDF inside data folder.
    """

    documents = []

    for pdf in Path(data_folder).glob("*.pdf"):

        print(f"Loading {pdf.name}")

        documents.append(
            {
                "source": pdf.name,
                "text": load_pdf(str(pdf))
            }
        )

    return documents