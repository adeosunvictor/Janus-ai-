# """
# Unisync RAG – Single-file Python implementation
# ------------------------------------------------
# Features
# - User knowledge base: PDFs and snapped notes (images with OCR)
# - External research: Semantic Scholar, PubMed, Google Books (and Wikipedia optional)
# - LLM: Gemini Pro for answer synthesis
# - Vector store: Chroma (local, lightweight)
# - Single-file design with simple CLI for quick testing

# Requirements (pip)
# - google-generativeai
# - chromadb
# - python-dotenv
# - pymupdf (a.k.a. PyMuPDF)
# - pytesseract  (system dep: Tesseract OCR must be installed)
# - Pillow
# - requests9

# System dependencies
# - Install Tesseract OCR:
#   - macOS (brew):  brew install tesseract
#   - Ubuntu/Debian:  sudo apt-get install tesseract-ocr
#   - Windows:       https://github.com/UB-Mannheim/tesseract/wiki

# .env keys used
# - GEMINI_API_KEY
# - GOOGLE_BOOKS_API_KEY
# - WIKIPEDIA_API_BASE, SEMANTIC_SCHOLAR_API_BASE, PUBMED_API_BASE, GOOGLE_BOOKS_API_BASE

# Run
# - python unisync_rag.py ingest --pdf "/path/to/COS201.pdf" --course "COS 201 - Intro to Computing" --ns default
# - python unisync_rag.py ingest --img "/path/to/note.jpg" --course "COS 201 - Intro to Computing" --ns default
# - python unisync_rag.py ask --q "Explain pointers in C" --ns default
# - python unisync_rag.py ask --q "Latest on CRISPR therapy for SCD" --deep --ns default
# """
# from __future__ import annotations
# import os
# import sys
# import json
# import time
# import argparse
# import textwrap
# from typing import List, Dict, Optional, Tuple
# import xml.etree.ElementTree as ET
# import re

# import requests
# from dotenv import load_dotenv

# # OCR & parsing
# import fitz  # PyMuPDF
# from PIL import Image
# import pytesseract

# # Vector store (FAISS)
# import faiss
# import pickle
# import numpy as np


# # Gemini
# import google.generativeai as genai

# # ---------------
# # Env & Globals
# # ---------------
# load_dotenv()

# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
# if not GEMINI_API_KEY:
#     raise RuntimeError("GEMINI_API_KEY missing. Add it to your .env")

# # Base URLs
# WIKIPEDIA_API_BASE = os.getenv("WIKIPEDIA_API_BASE", "https://en.wikipedia.org/w/api.php")
# SEMANTIC_SCHOLAR_API_BASE = os.getenv("SEMANTIC_SCHOLAR_API_BASE", "https://api.semanticscholar.org/graph/v1")
# PUBMED_API_BASE = os.getenv("PUBMED_API_BASE", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/")
# GOOGLE_BOOKS_API_BASE = os.getenv("GOOGLE_BOOKS_API_BASE", "https://www.googleapis.com/books/v1/volumes")
# GOOGLE_BOOKS_API_KEY = os.getenv("GOOGLE_BOOKS_API_KEY", "")
# ARXIV_API_BASE = os.getenv("ARXIV_API_BASE", "http://export.arxiv.org/api/query")
# CROSSREF_API_BASE = os.getenv("CROSSREF_API_BASE", "https://api.crossref.org/works")
# ERIC_API_BASE = os.getenv("ERIC_API_BASE", "https://api.ies.ed.gov/eric/")
# OPENLIBRARY_API_BASE = os.getenv("OPENLIBRARY_API_BASE", "https://openlibrary.org")


# # Configure Gemini
# genai.configure(api_key=GEMINI_API_KEY)
# GEMINI_MODEL = "gemini-1.5-pro"
# EMBED_MODEL = "text-embedding-004"

# # ---------------
# # Utility helpers
# # ---------------

# def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> List[str]:
#     """Simple character-based chunker with overlap."""
#     text = text.strip()
#     chunks = []
#     start = 0
#     n = len(text)
#     while start < n:
#         end = min(n, start + chunk_size)
#         chunk = text[start:end]
#         chunks.append(chunk)
#         start = end - overlap
#         if start < 0:
#             start = 0
#         if start >= n:
#             break
#     return [c for c in (c.strip() for c in chunks) if c]

# class GeminiEmbeddingFunction:
#     """Embedding function wrapper for Chroma using Gemini embeddings."""
#     def __init__(self, model: str = EMBED_MODEL):
#         self.model = model

#     def __call__(self, texts: List[str]) -> List[List[float]]:
#         vectors: List[List[float]] = []
#         for t in texts:
#             # gemini embed_content returns dict with 'embedding'
#             resp = genai.embed_content(model=self.model, content=t, task_type="retrieval_document")
#             vectors.append(resp["embedding"])  # type: ignore
#         return vectors

# # ---------------
# # Vector store per user namespace
# # ---------------

# INDEX_DIR = "./unisync_store"

# def get_index_path(namespace: str) -> str:
#     os.makedirs(INDEX_DIR, exist_ok=True)
#     return os.path.join(INDEX_DIR, f"{namespace}.faiss")

# def get_meta_path(namespace: str) -> str:
#     return os.path.join(INDEX_DIR, f"{namespace}_meta.pkl")

# def save_index(index, namespace: str, metadatas: List[Dict], texts: List[str]):
#     faiss.write_index(index, get_index_path(namespace))
#     with open(get_meta_path(namespace), "wb") as f:
#         pickle.dump({"metadatas": metadatas, "texts": texts}, f)

# def load_index(namespace: str):
#     try:
#         index = faiss.read_index(get_index_path(namespace))
#         with open(get_meta_path(namespace), "rb") as f:
#             meta = pickle.load(f)
#         return index, meta
#     except Exception:
#         return None, {"metadatas": [], "texts": []}


# # ---------------
# # Ingestion: PDFs & Images (OCR)
# # ---------------

# def extract_text_from_pdf(pdf_path: str) -> str:
#     doc = fitz.open(pdf_path)
#     texts = []
#     for page in doc:
#         texts.append(page.get_text())
#     doc.close()
#     return "\n\n".join(texts)

# def extract_text_from_image(img_path: str) -> str:
#     img = Image.open(img_path)
#     text = pytesseract.image_to_string(img)
#     return text

# # ---------------------
# # Local KB Ingestion (FAISS)
# # ---------------------

# def ingest_document(file_path: str, course_name: str, namespace: str) -> Dict:
#     ext = os.path.splitext(file_path)[1].lower()
#     if ext in [".pdf"]:
#         raw = extract_text_from_pdf(file_path)
#         dtype = "pdf"
#     elif ext in [".png", ".jpg", ".jpeg", ".webp", ".tiff"]:
#         raw = extract_text_from_image(file_path)
#         dtype = "image_ocr"
#     else:
#         raise ValueError(f"Unsupported file type: {ext}")

#     chunks = chunk_text(raw)

#     # Generate embeddings for each chunk
#     texts = []
#     metadatas = []
#     embeddings = []
#     for i, ch in enumerate(chunks):
#         emb = genai.embed_content(
#             model=EMBED_MODEL,
#             content=ch,
#             task_type="retrieval_document"
#         )["embedding"]
#         embeddings.append(emb)
#         texts.append(ch)
#         metadatas.append({
#             "course": course_name,
#             "source_file": os.path.basename(file_path),
#             "type": dtype,
#         })

#     # Initialize or load FAISS index
#     emb_dim = len(embeddings[0])
#     index, meta = load_index(namespace)
#     if index is None:
#         index = faiss.IndexFlatL2(emb_dim)
#         meta = {"metadatas": [], "texts": []}

#     # Add new vectors and metadata
#     index.add(np.array(embeddings).astype("float32"))
#     meta["metadatas"].extend(metadatas)
#     meta["texts"].extend(texts)

#     # Save updated index
#     save_index(index, namespace, meta["metadatas"], meta["texts"])

#     return {
#         "chunks": len(chunks),
#         "course": course_name,
#         "file": file_path
#     }

# # ---------------------
# # Local KB Retrieval (FAISS)
# # ---------------------

# def search_notes(namespace: str, query: str, k: int = 6) -> List[Dict]:
#     index, meta = load_index(namespace)
#     if index is None:
#         return []

#     # Embed query
#     q_emb = genai.embed_content(
#         model=EMBED_MODEL,
#         content=query,
#         task_type="retrieval_query"
#     )["embedding"]
#     q_emb = np.array([q_emb]).astype("float32")

#     # Search top-k
#     D, I = index.search(q_emb, k)
#     out = []
#     for score, idx in zip(D[0], I[0]):
#         if idx < len(meta["texts"]):
#             out.append({
#                 "id": idx,
#                 "text": meta["texts"][idx],
#                 "meta": meta["metadatas"][idx],
#                 "score": float(score),
#             })
#     return out


# # ---------------
# # External API connectors (no keys for S2 + PubMed; Books uses key)
# # ---------------

# def search_semantic_scholar(query: str, limit: int = 3) -> List[Dict]:
#     url = f"{SEMANTIC_SCHOLAR_API_BASE}/paper/search"
#     params = {"query": query, "limit": limit, "fields": "title,abstract,url,authors,year"}
#     r = requests.get(url, params=params, timeout=30)
#     if r.status_code != 200:
#         return []
#     results = r.json().get("data", [])
#     out = []
#     for item in results:
#         out.append({
#             "title": item.get("title"),
#             "abstract": item.get("abstract"),
#             "url": item.get("url"),
#             "year": item.get("year"),
#             "authors": [a.get("name") for a in item.get("authors", [])],
#             "source": "Semantic Scholar",
#         })
#     return out

# def search_pubmed(query: str, max_results: int = 3) -> List[Dict]:
#     # Search IDs
#     search_url = f"{PUBMED_API_BASE}esearch.fcgi"
#     params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": max_results}
#     s = requests.get(search_url, params=params, timeout=30)
#     if s.status_code != 200:
#         return []
#     ids = s.json().get("esearchresult", {}).get("idlist", [])
#     if not ids:
#         return []
#     # Fetch summaries
#     fetch_url = f"{PUBMED_API_BASE}esummary.fcgi"
#     params = {"db": "pubmed", "id": ",".join(ids), "retmode": "json"}
#     f = requests.get(fetch_url, params=params, timeout=30)
#     if f.status_code != 200:
#         return []
#     data = f.json().get("result", {})
#     out = []
#     for pid in ids:
#         info = data.get(pid, {})
#         if not info:
#             continue
#         out.append({
#             "title": info.get("title"),
#             "authors": [a.get("name") for a in info.get("authors", [])] if info.get("authors") else [],
#             "journal": info.get("fulljournalname"),
#             "pubdate": info.get("pubdate"),
#             "url": f"https://pubmed.ncbi.nlm.nih.gov/{pid}/",
#             "source": "PubMed",
#         })
#     return out

# def search_google_books(query: str, max_results: int = 3) -> List[Dict]:
#     if not GOOGLE_BOOKS_API_KEY:
#         return []
#     params = {"q": query, "maxResults": max_results, "key": GOOGLE_BOOKS_API_KEY}
#     r = requests.get(GOOGLE_BOOKS_API_BASE, params=params, timeout=30)
#     if r.status_code != 200:
#         return []
#     items = r.json().get("items", [])
#     out = []
#     for it in items:
#         info = it.get("volumeInfo", {})
#         out.append({
#             "title": info.get("title"),
#             "authors": info.get("authors", []),
#             "description": info.get("description", ""),
#             "preview_link": info.get("previewLink"),
#             "source": "Google Books",
#         })
#     return out

# # Optional quick Wikipedia snippet

# def search_wikipedia_snippet(query: str) -> Optional[str]:
#     try:
#         params = {
#             "action": "query",
#             "format": "json",
#             "prop": "extracts",
#             "exintro": True,
#             "explaintext": True,
#             "titles": query,
#         }
#         r = requests.get(WIKIPEDIA_API_BASE, params=params, timeout=20)
#         if r.status_code != 200:
#             return None
#         pages = r.json().get("query", {}).get("pages", {})
#         for _, v in pages.items():
#             return v.get("extract")
#     except Exception:
#         return None
#     return None

# def search_arxiv(query: str, max_results: int = 3) -> List[Dict]:
#     """
#     arXiv Atom API. Returns title, abstract, authors, year, url.
#     """
#     try:
#         params = {"search_query": f"all:{query}", "start": 0, "max_results": max_results}
#         r = requests.get(ARXIV_API_BASE, params=params, timeout=30, headers={"User-Agent": "Unisync-RAG/0.1"})
#         if r.status_code != 200:
#             return []
#         root = ET.fromstring(r.text)
#         ns = {"atom": "http://www.w3.org/2005/Atom"}
#         out = []
#         for entry in root.findall("atom:entry", ns)[:max_results]:
#             title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
#             summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
#             # pick an HTML link if available
#             url = None
#             for l in entry.findall("atom:link", ns):
#                 if l.attrib.get("rel") == "alternate" or l.attrib.get("type") == "text/html":
#                     url = l.attrib.get("href")
#             published = entry.findtext("atom:published", default="", namespaces=ns) or ""
#             year = published[:4] if len(published) >= 4 else None
#             authors = [a.findtext("atom:name", default="", namespaces=ns) for a in entry.findall("atom:author", ns)]
#             out.append({
#                 "title": title,
#                 "abstract": summary,
#                 "url": url,
#                 "year": year,
#                 "authors": [a for a in authors if a],
#                 "source": "arXiv",
#             })
#         return out
#     except Exception:
#         return []


# def search_crossref(query: str, max_results: int = 3) -> List[Dict]:
#     """
#     CrossRef Works API. Returns title, abstract (if any), authors, year, journal, url.
#     """
#     try:
#         params = {"query": query, "rows": max_results}
#         r = requests.get(CROSSREF_API_BASE, params=params, timeout=30)
#         if r.status_code != 200:
#             return []
#         items = r.json().get("message", {}).get("items", []) or []
#         out = []
#         for it in items[:max_results]:
#             title = " ".join(it.get("title", [])) if it.get("title") else None
#             # authors
#             authors = []
#             for a in it.get("author", []) or []:
#                 name = " ".join(filter(None, [a.get("given"), a.get("family")]))
#                 if name:
#                     authors.append(name)
#             # year
#             year = None
#             issued = it.get("issued", {}).get("date-parts", [])
#             if issued and issued[0]:
#                 year = issued[0][0]
#             # journal/container
#             container = it.get("container-title", [])
#             journal = container[0] if container else ""
#             # abstract (often JATS XML)
#             abstract = it.get("abstract", "") or ""
#             if abstract.startswith("<"):
#                 abstract = re.sub(r"<[^>]+>", "", abstract)  # strip simple tags
#             url = it.get("URL")
#             out.append({
#                 "title": title or "",
#                 "abstract": abstract,
#                 "authors": authors,
#                 "year": year,
#                 "journal": journal,
#                 "url": url,
#                 "source": "CrossRef",
#             })
#         return out
#     except Exception:
#         return []


# def search_eric(query: str, max_results: int = 3) -> List[Dict]:
#     """
#     ERIC API. Schema varies; we handle common fields defensively.
#     Returns title, abstract/description, authors, year, url.
#     """
#     try:
#         params = {"search": query, "format": "json", "limit": max_results}
#         r = requests.get(ERIC_API_BASE, params=params, timeout=30)
#         if r.status_code != 200:
#             return []
#         data = r.json()
#         # Try a few likely shapes
#         records = (
#             data.get("records")
#             or data.get("ERICRecords")
#             or data.get("response", {}).get("docs", [])
#             or data.get("results", [])
#             or []
#         )
#         out = []
#         for rec in records[:max_results]:
#             title = rec.get("title") or rec.get("Title") or rec.get("recordTitle") or ""
#             authors = rec.get("authors") or rec.get("Authors") or rec.get("author") or []
#             if isinstance(authors, str):
#                 authors = [authors]
#             year = rec.get("publicationDateYear") or rec.get("pubYear") or rec.get("year")
#             abstract = rec.get("description") or rec.get("abstract") or rec.get("Abstract") or ""
#             url = (
#                 rec.get("url") or
#                 rec.get("onlineAvailabilityLink") or
#                 rec.get("link") or
#                 rec.get("pdf_url") or
#                 rec.get("ericNumber") and f"https://eric.ed.gov/?id={rec.get('ericNumber')}"
#             )
#             out.append({
#                 "title": title,
#                 "abstract": abstract,
#                 "authors": authors if isinstance(authors, list) else [],
#                 "year": year,
#                 "url": url,
#                 "source": "ERIC",
#             })
#         # filter empty titles
#         return [x for x in out if x.get("title")]
#     except Exception:
#         return []


# def search_openlibrary(query: str, max_results: int = 3) -> List[Dict]:
#     """
#     OpenLibrary Search API. Returns title, authors, year, url to book page.
#     """
#     try:
#         base = OPENLIBRARY_API_BASE.rstrip("/")
#         url = f"{base}/search.json"
#         params = {"q": query, "limit": max_results}
#         r = requests.get(url, params=params, timeout=30)
#         if r.status_code != 200:
#             return []
#         docs = r.json().get("docs", []) or []
#         out = []
#         for d in docs[:max_results]:
#             title = d.get("title") or ""
#             authors = d.get("author_name", []) or []
#             year = d.get("first_publish_year")
#             key = d.get("key")
#             page_url = f"https://openlibrary.org{key}" if key else None
#             out.append({
#                 "title": title,
#                 "authors": authors,
#                 "year": year,
#                 "url": page_url,
#                 "description": "",
#                 "source": "OpenLibrary",
#             })
#         return out
#     except Exception:
#         return []


# # ---------------
# # Research orchestration
# # ---------------

# def build_context_block(notes: List[Dict], apidata: List[Dict]) -> str:
#     blocks = []
#     if notes:
#         blocks.append(
#             "Notes hits:\n" + "\n\n".join([
#                 f"- {n['meta'].get('course')} :: {n['meta'].get('source_file')}\n{n['text']}"
#                 for n in notes
#             ])
#         )

#     if apidata:
#         src_lines = []
#         for a in apidata:
#             src = a.get("source")
#             title = a.get("title", "")
#             authors = ", ".join(a.get("authors", [])) if isinstance(a.get("authors"), list) else (a.get("authors") or "")
#             year = a.get("year") or a.get("pubdate") or ""
#             url = a.get("url", "") or a.get("preview_link", "")
#             abstract = a.get("abstract", "") or a.get("description", "")
#             journal = a.get("journal", "")

#             if src == "Google Books":
#                 src_lines.append(f"- [Google Books] {title} – {authors}\n{abstract}\n{url}")
#             elif src == "Semantic Scholar":
#                 src_lines.append(f"- [Semantic Scholar] {title} ({year}) – {authors}\n{abstract}\n{url}")
#             elif src == "PubMed":
#                 src_lines.append(f"- [PubMed] {title} – {authors}\n{journal} ({year})\n{url}")
#             elif src == "arXiv":
#                 src_lines.append(f"- [arXiv] {title} ({year}) – {authors}\n{abstract}\n{url}")
#             elif src == "CrossRef":
#                 jpart = f" – {journal}" if journal else ""
#                 src_lines.append(f"- [CrossRef] {title} ({year}) – {authors}{jpart}\n{abstract}\n{url}")
#             elif src == "ERIC":
#                 src_lines.append(f"- [ERIC] {title} ({year}) – {authors}\n{abstract}\n{url}")
#             elif src == "OpenLibrary":
#                 src_lines.append(f"- [OpenLibrary] {title} ({year}) – {authors}\n{url}")
#             elif src == "Wikipedia":
#                 src_lines.append(f"- [Wikipedia] {title}\n{abstract}")
#             else:
#                 src_lines.append(f"- [{src}] {title} – {authors}\n{abstract}\n{url}")

#         blocks.append("External research:\n" + "\n\n".join(src_lines))

#     return "\n\n".join(blocks) if blocks else "(no context)"


# SYSTEM_INSTRUCTIONS = (
#     "You are Unisync, an academic AI assistant.\n"
#     "- Prefer the student's own notes when answering.\n"
#     "- If external research is provided, synthesize it with the notes.\n"
#     "- Cite sources inline with tags like [Notes:course/file] or [PubMed], [Semantic Scholar], [Google Books].\n"
#     "- Be concise, structured, and helpful for students.\n"
# )

# def llm_answer(query: str, context: str) -> str:
#     prompt = f"""
# {SYSTEM_INSTRUCTIONS}

# Question: {query}

# Context:
# {context}

# Write a clear answer with short sections and bullet points where helpful. Include inline citations.
# """
#     chat = genai.GenerativeModel(GEMINI_MODEL)
#     resp = chat.generate_content(prompt)
#     return resp.text if hasattr(resp, "text") and resp.text else "(no answer)"

# # Main pipeline

# def answer_question(namespace: str, query: str, deep: bool = False, image_path: Optional[str] = None) -> Dict:
#     # If an image question is provided, OCR it and prepend to query
#     if image_path:
#         ocr_q = extract_text_from_image(image_path)
#         query = f"Image question OCR: {ocr_q}\n\nUser question: {query}" if query else ocr_q

#     # 1) Search user notes first
#     note_hits = search_notes(namespace, query, k=6)

#     external_data: List[Dict] = []

#     # 2) If deep research or notes are weak, call external APIs
#     if deep or len(note_hits) == 0:
#         s2 = search_semantic_scholar(query, limit=3)
#         pm = search_pubmed(query, max_results=3)
#         gb = search_google_books(query, max_results=3)
#         ax = search_arxiv(query, max_results=3)
#         cr = search_crossref(query, max_results=3)
#         er = search_eric(query, max_results=3)
#         ol = search_openlibrary(query, max_results=3)

#         external_data = s2 + pm + gb + ax + cr + er + ol

#         # Optional Wikipedia intro as a tiny primer (kept light)
#         wiki = search_wikipedia_snippet(query)
#         if wiki:
#             external_data.append({"title": "Wikipedia Intro", "abstract": wiki, "source": "Wikipedia"})


#     # 3) Build context and ask LLM
#     context = build_context_block(note_hits, external_data)
#     answer = llm_answer(query, context)

#     return {
#         "query": query,
#         "used_notes": len(note_hits),
#         "used_external": len(external_data),
#         "answer": answer,
#         "notes": note_hits,
#         "external": external_data,
#     }

# # ---------------
# #from flask import Flask, request, jsonify, render_template
# from flask import Flask, request, jsonify, render_template
# from werkzeug.utils import secure_filename


# app = Flask(__name__)

# UPLOAD_FOLDER = "./uploads"
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# @app.route("/")
# def home():
#     return render_template("index.html")  # serve frontend


# @app.route("/ask", methods=["POST"])
# def ask():
#     data = request.json
#     query = data.get("question", "")
#     deep = data.get("deep", False)
#     namespace = data.get("ns", "default")
#     image_path = None

#     res = answer_question(namespace=namespace, query=query, deep=deep, image_path=image_path)
#     return jsonify(res)


# @app.route("/ingest", methods=["POST"])
# def ingest():
#     if "file" not in request.files:
#         return jsonify({"error": "No file uploaded"}), 400
#     file = request.files["file"]
#     course = request.form.get("course", "General")
#     ns = request.form.get("ns", "default")

#     if file.filename == "":
#         return jsonify({"error": "No filename"}), 400

#     filename = secure_filename(file.filename)
#     file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
#     file.save(file_path)

#     info = ingest_document(file_path=file_path, course_name=course, namespace=ns)
#     return jsonify({"status": "ok", **info})


# if __name__ == "__main__":
#     app.run(debug=True, port=5000)
