# app.py — UniSync RAG with templates folder (updated)
import os
import time
from collections import defaultdict, deque
from typing import Deque, Dict

from flask import Flask, jsonify, request, send_from_directory, render_template
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# Local modules
from rag import rag_pipeline         
from ingestion import process_file  
from utils import get_logger

load_dotenv()

#App setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

os.makedirs(UPLOAD_DIR, exist_ok=True)

APP_PORT = int(os.getenv("PORT", "5000"))
DEBUG = os.getenv("DEBUG", "true").lower() == "true"

app = Flask(__name__, template_folder=TEMPLATES_DIR)
logger = get_logger(__name__)

# Modes & naming
AI_NAME = os.getenv("AI_NAME", "Janus-AI")
DEFAULT_MODE = (os.getenv("DEFAULT_MODE") or "study").lower()
MODE_ALIASES = {
    "study": "study", "basic": "study", "auto": "study",
    "research": "research", "advanced": "research", "adv": "research", "deep": "research",
}
def normalize_mode(value: str) -> str:
    return MODE_ALIASES.get((value or DEFAULT_MODE).lower(), "study")

#Memory 
HISTORY: Dict[str, Deque[Dict[str, str]]] = defaultdict(lambda: deque(maxlen=12))

#Helpers
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".png", ".jpg", ".jpeg"}
def _allowed(filename: str) -> bool:
    return os.path.splitext(filename.lower())[1] in ALLOWED_EXTENSIONS

def _unique_filename(filename: str) -> str:
    base = secure_filename(os.path.splitext(filename)[0]) or "file"
    ext = os.path.splitext(filename)[1].lower()
    stamp = int(time.time() * 1000)
    return f"{base}_{stamp}{ext}"

#Routes
@app.route("/", methods=["GET"])
def root():
    """Serve index.html from templates."""
    return render_template("index.html")

@app.route("/uploads/<path:filename>", methods=["GET"])
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename, as_attachment=False)

@app.route("/api/uploads", methods=["GET"])
def api_uploads():
    """List uploaded files."""
    files = []
    try:
        for name in os.listdir(UPLOAD_DIR):
            path = os.path.join(UPLOAD_DIR, name)
            if os.path.isfile(path):
                files.append({
                    "filename": name,
                    "url": f"/uploads/{name}",
                    "size": os.path.getsize(path)
                })
    except Exception as e:
        logger.error(f"List uploads error: {e}")
        return jsonify({"files": [], "error": str(e)}), 200
    files.sort(key=lambda x: x["filename"], reverse=True)
    return jsonify({"files": files}), 200

@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Accept PDFs/images/txt, save to /uploads, ingest synchronously, return URL + ingestion status."""
    if "file" not in request.files:
        return jsonify({"status": "error", "error": "No file part"}), 400

    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"status": "error", "error": "No file selected"}), 400

    if not _allowed(file.filename):
        return jsonify({"status": "error", "error": "Unsupported file type"}), 400

    try:
        filename = _unique_filename(file.filename)
        save_path = os.path.join(UPLOAD_DIR, filename)
        file.save(save_path)
        logger.info(f"File uploaded: {filename}")

        # Ingest (extract + chunk + embed + FAISS)
        try:
            process_file(save_path)
            status = "ingested"     # ✅ vectorized and indexed
        except Exception as ing_e:
            logger.error(f"Ingestion error for {filename}: {ing_e}", exc_info=True)
            status = "saved_only"   # ❌ saved but not vectorized

        return jsonify({
            "status": status,
            "filename": filename,
            "url": f"/uploads/{filename}"
        }), 200

    except Exception as e:
        logger.error(f"Upload error: {e}", exc_info=True)
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route("/ask", methods=["POST"])
def ask():
    """Main Q&A endpoint with conversation memory and mode selection."""
    try:
        data = request.get_json(force=True) or {}
        user_query = (data.get("query") or "").strip()
        mode = normalize_mode(data.get("mode"))
        chat_id = data.get("chat_id") or "default"
        client_history = data.get("history") or []
        # images currently ignored by rag_pipeline; keep for future
        images = data.get("images") or []

        logger.info(f"User query: {user_query or '[no-text]'} (mode={mode})")

        if not user_query and not images:
            return jsonify({"error": "No query or images provided."}), 400

        # merge short client history
        for m in client_history[-20:]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                content = (m.get("content") or "").strip()
                if content:
                    HISTORY[chat_id].append({"role": m["role"], "content": content})

        
        HISTORY[chat_id].append({"role": "user", "content": user_query or "[Image(s) only]"})

        # NOTE: rag_pipeline doesn't accept images, don't pass it
        result = rag_pipeline(user_query, mode=mode, history=list(HISTORY[chat_id]))

        # store assistant turn (for continuity)
        answer_text = (result.get("answer") or "").strip() if isinstance(result, dict) else str(result)
        HISTORY[chat_id].append({"role": "assistant", "content": answer_text})

        return jsonify(result), 200

    except Exception as e:
        logger.error(f"Ask endpoint error: {e}", exc_info=True)
        return jsonify({
            "title": "Temporarily unavailable",
            "answer": f"Generation failed: {str(e)}",
            "key_points": [],
            "study_tip": "Try again later or simplify your question.",
            "follow_up": []
        }), 200

#Debug vectorstore endpoint
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import glob

@app.route("/api/debug/vectorstore", methods=["GET"])
def debug_vectorstore():
    path = os.path.join("vectorstore", "notes_index")
    files = sorted(glob.glob(os.path.join(path, "*")))
    info = {"exists": os.path.isdir(path), "files": [os.path.basename(f) for f in files]}
    try:
        emb = HuggingFaceEmbeddings(model_name=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
        db = FAISS.load_local(path, emb, allow_dangerous_deserialization=True)
        ntotal = getattr(getattr(db, "index", None), "ntotal", None)
        info["faiss_ntotal"] = int(ntotal) if ntotal is not None else None
    except Exception as e:
        info["load_error"] = str(e)
    return jsonify(info)

#Startup 
if __name__ == "__main__":
    logger.info(f"Starting UniSync RAG (UI + API) on port {APP_PORT}, debug={DEBUG}")
    app.run(
        host="0.0.0.0",
        port=APP_PORT,
        debug=DEBUG,
        use_reloader=False,  # prevents watchdog restarts on import churn
        threaded=False       # avoids per-request thread event-loops during ingestion
    )
