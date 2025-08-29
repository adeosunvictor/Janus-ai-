import os
import shutil
import io
import fitz  
from typing import List, Dict
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError

# OCR (Tesseract)
import pytesseract

# Vector store + splitter
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from utils import get_logger, ensure_vector_dir
logger = get_logger(__name__)

# Config 
TESSERACT_CMD = os.getenv("TESSERACT_CMD") 
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

OCR_LANGS = os.getenv("OCR_LANGS", "eng")
MIN_TEXT_CHARS = int(os.getenv("MIN_TEXT_CHARS", "50"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
ENABLE_TABLES = os.getenv("ENABLE_TABLES", "0") in ("1", "true", "True")
ENABLE_IMAGE_EMBED = False

#Helpers 
def _vectorstore_path() -> str:
    return os.path.join("vectorstore", "notes_index")

def _load_index(path: str, embeddings):
    if not os.path.isdir(path):
        return None
    try:
        return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        logger.warning(f"Could not load FAISS index (will rebuild). Reason: {e}")
        return None

def _save_index(db: FAISS, path: str):
    os.makedirs(path, exist_ok=True)
    db.save_local(path)
    logger.info(f"Saved FAISS index at {path}")

#Extraction (text + OCR fallback)
def _extract_pdf_text(path: str, max_ocr_pages: int = 5) -> List[Dict]:
    pages: List[Dict] = []
    try:
        doc = fitz.open(path)
    except Exception as e:
        logger.error(f"Could not open PDF: {e}")
        return []

    ocr_used = 0
    for i, page in enumerate(doc):
        try:
            page_text = page.get_text("text") or ""
        except Exception:
            page_text = ""

        if len(page_text.strip()) < MIN_TEXT_CHARS and ocr_used < max_ocr_pages:
            try:
                # Render at 2x scale for better OCR quality
                mat = fitz.Matrix(2, 2)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                page_text = pytesseract.image_to_string(img, lang=OCR_LANGS) or ""
                ocr_used += 1
            except Exception as e:
                logger.warning(f"OCR failed on page {i}: {e}")

        if page_text.strip():
            pages.append({"page": i + 1, "text": page_text})

    doc.close()
    if ocr_used:
        logger.info(f"OCR used on {ocr_used} page(s).")
    return pages

def _extract_image_text(path: str) -> str:
    try:
        img = Image.open(path)
        return pytesseract.image_to_string(img, lang=OCR_LANGS) or ""
    except UnidentifiedImageError:
        return ""
    except Exception:
        return ""

def extract_text(file_path: str) -> List[Dict]:
    ext = file_path.lower()
    if ext.endswith(".pdf"):
        return _extract_pdf_text(file_path)
    elif ext.endswith((".png", ".jpg", ".jpeg")):
        text = _extract_image_text(file_path)
        return [{"page": 1, "text": text}]
    else:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return [{"page": 1, "text": f.read()}]
        except Exception as e:
            logger.error(f"Failed to read text file: {e}")
            return []

def extract_tables(_: str) -> List[Dict]:
    # Disabled by default to avoid heavy dependencies (camelot/tabula/pdfplumber/Java/Ghostscript).
    # Flip ENABLE_TABLES=1 in your .env and implement if/when you want it.
    return []

#Chunking
def chunk_docs(pages: List[Dict]) -> List[Dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks: List[Dict] = []
    for entry in pages:
        parts = splitter.split_text(entry["text"] or "")
        for p in parts:
            chunks.append({"page": entry["page"], "text": p})
    return chunks

#Embeddings (small + local)
def _build_embedder():
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    # quick probe
    _ = emb.embed_query("ping")
    logger.info(f"Embeddings: {EMBED_MODEL}")
    return emb

#  Main
def process_file(file_path: str) -> bool:
    """
    Move file to uploads/, extract+chunk, embed, add to FAISS (text only).
    Returns True on success. Raises on fatal errors.
    """
    uploads_dir = "uploads"
    os.makedirs(uploads_dir, exist_ok=True)
    original = os.path.basename(file_path)
    safe_name = secure_filename(original) or f"file_{int(os.times().elapsed)}"
    dest_path = os.path.join(uploads_dir, safe_name)

    if os.path.abspath(file_path) != os.path.abspath(dest_path):
        try:
            shutil.move(file_path, dest_path)
        except Exception as e:
            logger.error(f"Failed to move file into uploads/: {e}")
            raise

    # Text extraction (plus optional tables)
    pages = extract_text(dest_path)
    if ENABLE_TABLES and dest_path.lower().endswith(".pdf"):
        try:
            pages.extend(extract_tables(dest_path))
        except Exception as e:
            logger.warning(f"Table extraction failed (skipped): {e}")

    if not pages:
        raise ValueError(f"No text extracted from {safe_name}")

    chunks = chunk_docs(pages)
    if not chunks:
        raise ValueError(f"No chunks generated from {safe_name}")

    embeddings = _build_embedder()

    ensure_vector_dir()
    path = _vectorstore_path()
    db = _load_index(path, embeddings)

    texts = [c["text"] for c in chunks]
    metas = [{"source": dest_path, "page": c["page"]} for c in chunks]

    if db is None:
        db = FAISS.from_texts(texts, embedding=embeddings, metadatas=metas)
    else:
        db.add_texts(texts, metadatas=metas)

    _save_index(db, path)
    logger.info(f"Ingested {safe_name}: {len(chunks)} text chunks.")
    return True
