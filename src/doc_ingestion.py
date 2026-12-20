import os
from pypdf import PdfReader
from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from sentence_transformers import SentenceTransformer
from init_chroma import collection, client
import hashlib


def init_embedding_model(model_name="all-MiniLM-L6-v2"):
    """
    Initialize the embedding model.

    Args:
        model_name (str): Name of the embedding model to use.

    Returns:
        SentenceTransformer: Initialized embedding model.
    """
    return SentenceTransformer(model_name)

def _has_images(page):
    """Return whether a pypdf page contains embedded images."""
    try:
        return bool(page.images)
    except (AttributeError, TypeError, ValueError):
        # Older pypdf versions may not expose ``PageObject.images``.
        return False


def _needs_ocr(page_text, page):
    """Identify image pages with no useful text layer.

    A failed ``PdfReader`` construction is not a scanned-PDF signal: it usually
    indicates a corrupt, encrypted, or otherwise unsupported PDF.  Scanned
    pages generally open successfully but contain an image and little/no text.
    """
    normalized = " ".join((page_text or "").split())
    return _has_images(page) and len(normalized) < 20


def _ocr_page(pdf_path, page_number):
    """Render one PDF page and extract its text with Tesseract.

    Imports are lazy so text-based PDFs do not require OCR dependencies at
    runtime.  ``pdf2image`` requires Poppler and ``pytesseract`` requires the
    Tesseract executable to be installed on the host.
    """
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "OCR dependencies are required for scanned PDFs. Install the "
            "packages from requirements.txt (pdf2image and pytesseract)."
        ) from exc

    images = convert_from_path(
        pdf_path,
        first_page=page_number,
        last_page=page_number,
        dpi=300,
    )
    return pytesseract.image_to_string(images[0]) if images else ""


def pdf_extract_text(pdf_paths):
    """
    Extract text from PDFs, using OCR for image-only pages.

    Args:
        pdf_paths (iterable[str]): Paths to PDF files.

    Returns:
        dict[str, str]: Extracted text keyed by PDF path.
    """
    pdfs = {}
    for pdf_path in pdf_paths:
        print(pdf_path)
        pdf_reader = PdfReader(pdf_path)
        pdf_name = pdf_path.name
        page_text = []
        for page_number, page in enumerate(pdf_reader.pages, start=1):
            extracted = page.extract_text() or ""
            if _needs_ocr(extracted, page):
                extracted = f"{extracted}\n{_ocr_page(pdf_path, page_number)}".strip()
            page_text.append(extracted)
        pdfs[pdf_name] = "\n".join(page_text)

    return pdfs

def docx_extract_text(docx_paths):
    """
    Extract text from DOCX files.

    Args:
        docx_paths (iterable[str]): Paths to DOCX files.
    """
    docs = {}
    for docx_path in docx_paths:
        print(docx_path)
        doc = Document(docx_path)
        doc_name = docx_path.name
        output = []

        for item in doc.iter_inner_content():
            if isinstance(item, Paragraph):
                if item.text.strip():
                    output.append(item.text)
            elif isinstance(item, Table):
                for row in item.rows:
                    # Deduplicate merged cells while keeping row order
                    cells = []
                    for cell in row.cells:
                        text = cell.text.strip().replace("\n", " ")
                        if not cells or cells[-1] != text:
                            cells.append(text)
                    output.append(" | ".join(cells))

        docs[doc_name] = "\n".join(output)

    return docs

def load_documents(file_paths):
    """
    Load documents from the specified file paths and extract their text content.

    Args:
        file_paths (iterable[str]): Paths to document files (PDF or DOCX).
    """
    print(file_paths)
    pdf_paths = [path for path in file_paths if path.suffix.lower() == ".pdf"]
    docx_paths = [path for path in file_paths if path.suffix.lower() == ".docx"]
    print(len(pdf_paths))
    print(len(docx_paths))
    extracted_text = {}
    if pdf_paths:
        extracted_text.update(pdf_extract_text(pdf_paths))
    if docx_paths:
        extracted_text.update(docx_extract_text(docx_paths))

    return extracted_text

def create_embeddings(texts, model):
    """
    Create embeddings for a list of texts using a specified model.

    Args:
        texts (list[str]): List of texts to embed.
        model_name (str): Name of the embedding model to use.
    """
    embeddings = model.encode(texts, convert_to_tensor=True)
    return embeddings

def ingestion():
    """
    Ingests documents from a specified source and processes them for further use.
    This function handles the extraction, transformation, and loading (ETL) of documents.
    """
    dir_path = os.getenv("DOCUMENTS_DIR")  # Get the directory path from an environment variable
    print(dir_path)
    directory = Path(dir_path)  # Create a Path object for the directory
    print(dir_path)
    embedding_model = init_embedding_model()  # Initialize the embedding model
    # Get only files (excludes subfolders)
    files = [p for p in directory.iterdir() if p.is_file()]

    extracted_text = load_documents(files)  # Call the load_documents function to extract text from documents
    print(f"Extracted text from {len(extracted_text)} documents.")
    chunk_size = 500  # Define the chunk size for splitting text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=0
    )
    for doc_name, text in extracted_text.items():
        chunks = text_splitter.split_text(text)
        embeddings = create_embeddings(chunks, embedding_model)  # Create embeddings for the chunked text        
        ids = [
            hashlib.sha256(f"{doc_name}:{i}:{chunk}".encode()).hexdigest()
            for i, chunk in enumerate(chunks)
        ]
        collection.add(
        documents=chunks,
        embeddings=embeddings.tolist(),
        ids=ids,
        metadatas=[
            {
                "source": doc_name,
                "chunk_index": i,
            }
            for i in range(len(chunks))
        ],
    )
    print(f"Successfully ingested {len(extracted_text)} documents into the collection.")
