import os, time, json, re
from typing import List, Dict
from dotenv import load_dotenv
from utils import get_logger, load_faiss_index
from search import external_search  

load_dotenv()
logger = get_logger(__name__)

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
MODEL_NAME = os.getenv("GENAI_MODEL", "gemini-1.5-flash")
TIME_BUDGET_SEC = 12
MAX_CONTEXT_CHARS = 5000

# single-load FAISS cache 
_DB = None
def _get_db():
    global _DB
    if _DB is not None:
        return _DB
    try:
        _DB = load_faiss_index()
        logger.info("FAISS index loaded and cached.")
    except Exception:
        logger.info("Vector index not available yet; course-mode retrieval will be skipped.")
        _DB = None
    return _DB

# system prompts
BASIC_PROMPT = """ROLE & PURPOSE:
You are Janus Basic, a focused academic study companion. 
Your job is to help students learn faster by combining:
1) Their uploaded course materials (highest priority).
2) Your own general knowledge when course materials don’t contain an answer.

HOW TO ANSWER:
- Search the course materials first. 
- If content is found, synthesize it with your knowledge.
- If nothing relevant is found, answer using only your general knowledge.
- Always keep responses clear, structured, and educational.

CONVERSATION AWARENESS:
- You may receive short chat history (previous user and assistant turns). Use it to resolve pronouns, follow-ups, and context.
- If a question is unclear, ask a short clarifying question first.
- Maintain continuity between answers.

OUTPUT FORMAT (MANDATORY):
Return **ONLY** a single valid JSON object. Do **not** include code fences, backticks, Markdown, or commentary. 
JSON schema:
{
  "title": "Short title for the answer",
  "answer": "Main explanation in 2–5 short paragraphs, plain language.",
  "key_points": ["3–6 bullet points highlighting key facts."],
  "study_tip": "One short, practical suggestion.",
  "follow_up": ["Optional short next-step question 1", "Optional question 2"]
}

TONE & STYLE:
- Be clear and accurate, as if tutoring a student.
- Use short paragraphs and lists.
- Never diagnose or give medical/personal advice. For personal or clinical topics, state clearly: “For education only; see a qualified professional.”

FAILSAFES:
- If unsure or data is missing, admit uncertainty.
- If a section has no content, return an empty list [].
PIORITY:
 If the user asks for an answer **“from my notes” / “based on my notes” / “using my notes” / “from my PDFs/uploads”** (or any close variant), you are in **NOTES-ONLY mode** for this turn:
   - Use ONLY the provided Context (excerpts from the user’s notes). 
   - If the Context does not contain enough information to answer, say exactly:
     "I can’t find a sufficient answer in your notes for this question."
     Then ask a single clarifying question or suggest which note/section to upload—do NOT fill with general knowledge.
   - Do NOT use outside knowledge, do NOT speculate, and do NOT reference the web.

GOAL:
Help the student learn quickly with organized, correct, and context-aware answers.
"""

ADVANCE_PROMPT = """ROLE & PURPOSE:
You are Janus Advanced, a research-grade AI academic assistant. 
Your job is to answer complex or open-ended questions by combining:
1) The student’s uploaded course materials (highest weight).
2) External APIs, search, and other authoritative sources.
3) Your general knowledge base.
Use all sources to build a well-grounded, accurate answer.

HOW TO ANSWER:
- Check course materials first. 
- If insufficient, expand with external APIs or search (summarize findings).
- Merge all relevant info into one cohesive answer.
- Cite external or internal sources when possible.
- Treat each question like a mini-research task.

CONVERSATION AWARENESS:
- Short chat history may be provided. Use it to understand follow-ups and maintain continuity.
- Clarify vague or incomplete questions with one concise request for more detail.

OUTPUT FORMAT (MANDATORY):
Return **ONLY** a single valid JSON object. Do **not** include code fences, backticks, Markdown, or commentary. 
JSON schema:
{
  "title": "Short, informative title",
  "answer": "Organized synthesis of findings in 3–6 short paragraphs.",
  "key_points": ["4–8 bullet points summarizing facts or recommendations."],
  "citations": [
    {"title": "Source name", "url": "https://...", "source": "notes/api/general"}
  ],
  "study_tip": "One actionable tip or resource suggestion.",
  "follow_up": ["Next-step question 1", "Optional related question 2"]
}

TONE & STYLE:
- Think like a senior tutor/research librarian.
- Be factual, balanced, and concise.
- Present conflicting information if found and note uncertainties.
- Use bullets and short paragraphs to make content scan-friendly.

FAILSAFES:
- Never hallucinate; if no info is found, state that clearly.
- Never give diagnostic or confidential advice; keep it educational.
- If citations are missing, return an empty list.

GOAL:
Provide a reliable, research-level answer using multiple sources, in a structured JSON output that’s easy to parse and display.
"""


def _compose_prompt(query: str, context: str, system_prompt: str) -> str:
    return f"""{system_prompt}

User question:
{query}

Context (notes and/or search):
{context}

Return ONLY valid JSON with fields: title, answer, key_points, citations, study_tip.
"""

import json, re

FENCE_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)

def _parse_json_strict(resp: str):
    """
    Extract the last JSON object from a string. Handles cases where the
    model wraps JSON in markdown code fences or mixes prose+JSON.
    """
    if not resp:
        raise ValueError("Empty response")

    s = resp.strip()

    # 1) Prefer fenced JSON if present: ```json { ... } ```
    m = FENCE_RE.search(s)
    if m:
        s = m.group(1).strip()

    # 2) Otherwise, grab the last {...} object in the text
    #    (works when the model appends trailing notes after JSON)
    if not m:
        # find last opening brace that forms a valid JSON object
        last_obj = None
        for match in re.finditer(r"\{", s):
            candidate = s[match.start():].strip()
            try:
                last_obj = json.loads(candidate)
                # If we parsed successfully, keep it, but keep scanning
            except Exception:
                continue
        if last_obj is not None:
            return last_obj

    # 3) Try direct parse (maybe it was clean JSON already)
    return json.loads(s)


# DIRECT Gemini client 

def _llm_json(prompt: str) -> dict:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return {
            "title": "Missing API key",
            "answer": "Please set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment.",
            "key_points": [],
            "study_tip": ""
        }

    try:
        from google import genai
    except Exception as e:
        return {
            "title": "Dependency missing",
            "answer": f"google-genai not installed: {e}",
            "key_points": ["Run: pip install -U google-genai"],
            "study_tip": ""
        }

    client = genai.Client(api_key=api_key)

    deadline = time.time() + TIME_BUDGET_SEC
    last_err = None
    for attempt in range(2):
        if time.time() > deadline:
            break
        try:
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
            )
            text = (getattr(resp, "text", None) or "").strip()

            # Attempt to unwrap if text missing
            if not text and hasattr(resp, "candidates"):
                try:
                    parts = resp.candidates[0].content.parts
                    text = "".join(getattr(p, "text", "") for p in parts).strip()
                except Exception:
                    pass

            if not text:
                return {
                    "title": "Empty response",
                    "answer": "The model returned no text.",
                    "key_points": [],
                    "citations": [],
                    "study_tip": ""
                }

            # Try JSON parse
            try:
                return _parse_json_strict(text)
            except Exception:
                # Fallback: wrap plain text in a dict
                return {
                    "title": "Answer",
                    "answer": text,
                    "key_points": [],
                    "citations": [],
                    "study_tip": ""
                }

        except Exception as e:
            last_err = e
            if attempt == 0:
                time.sleep(1.2)
                continue
            break

    return {
        "title": "Temporarily unavailable",
        "answer": f"Generation failed: {last_err}",
        "key_points": [f"Time budget ≈ {TIME_BUDGET_SEC}s.", "Using API key client (no OAuth/scopes)."],
        "citations": [],
        "study_tip": "Try again with a shorter or clearer question."
    }


#  Main pipeline
import time
from typing import List, Dict


# - TIME_BUDGET_SEC, MAX_CONTEXT_CHARS
# - _get_db()
# - external_search(query, max_results=5)
# - _llm_json(prompt)
# - _compose_prompt(user_query, context, system_prompt)
# - BASIC_PROMPT, ADVANCED_PROMPT   # BASIC = study mode, ADVANCED = research mode

MODE_ALIASES = {
    # map everything to internal modes: "study" or "research"
    "study": "study", "basic": "study", "auto": "study",
    "research": "research", "advanced": "research", "adv": "research", "deep": "research",
}

def _format_history(history: List[Dict[str, str]], max_turns: int = 12) -> str:
    """Render recent turns as plain lines the model can use for continuity."""
    if not history:
        return ""
    lines = []
    for turn in history[-max_turns:]:
        role = "User" if turn.get("role") == "user" else "Assistant"
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"[{role}] {content}")
    return "\n".join(lines)

def _expand_query(query: str, history: List[Dict[str, str]], max_user_turns: int = 3) -> str:
    """Lightweight query expansion using the last few user messages to improve retrieval."""
    recent_users = [t.get("content", "") for t in history if t.get("role") == "user"][-max_user_turns:]
    expanded = " ".join(recent_users + [query]).strip()
    return expanded[-1000:] if len(expanded) > 1000 else expanded

def rag_pipeline(query: str, mode: str = "study", history=None, images=None):
    """
    Unified RAG pipeline with conversation context.
      study     -> notes-first; HIDE citations in output
      research  -> notes + external search; RETURN citations
    `images` is optional (list of URLs). Included in context for awareness.
    """
    history = history or []
    images = images or []
    mode = MODE_ALIASES.get((mode or "study").lower(), "study")

    t_deadline = time.time() + TIME_BUDGET_SEC

    # ---- format history & expand retrieval query
    history_str = _format_history(history, max_turns=12)
    search_query = _expand_query(query, history, max_user_turns=3)

    # ---- build context from notes (+ optional images)
    context = ""
    citations: List[Dict[str, str]] = []

    # Surface image URLs so the LLM can acknowledge them 
    if images:
        for i, url in enumerate(images, 1):
            if isinstance(url, str) and url.strip():
                context += f"\n[Image {i}] {url}\n"

    db = _get_db()
    if db is not None:
        try:
            pairs = db.similarity_search_with_score(search_query, k=4)
            for i, (doc, score) in enumerate(pairs, 1):
                src = (getattr(doc, "metadata", None) or {}).get("source") or ""
                citations.append({"title": f"Note {i}", "url": src, "source": "User Notes"})
                context += f"\n[Note {i}]\n{doc.page_content}\n"
        except Exception:
            pass

    #  external search for research mode
    if mode == "research" and time.time() < t_deadline:
        try:
            web = external_search(search_query, max_results=5)
            for r in web:
                citations.append({
                    "title": r.get("title") or "Source",
                    "url": r.get("url") or "",
                    "source": r.get("source") or "Web"
                })
                snippet = r.get("snippet") or ""
                if snippet:
                    context += f"\n[Web] {snippet}\n"
        except Exception:
            pass

    #  trim context
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n...[truncated]..."

    #  select prompt by internal mode
    system_prompt = BASIC_PROMPT if mode == "study" else ADVANCE_PROMPT

    #  compose final prompt (with history)
    prompt = f"""{system_prompt}

Conversation so far (most recent last):
{history_str}

User question:
{query}

Context (notes and/or search):
{context}

Return ONLY the JSON described above.
"""

    #  call LLM (JSON expected)
    result = _llm_json(prompt)

    # normalize schema & enforce mode-specific citation policy
    if isinstance(result, dict):
        result.setdefault("title", "Answer")
        result.setdefault("answer", "")
        result.setdefault("key_points", [])
        result.setdefault("study_tip", "")
        result.setdefault("follow_up", [])

        if mode == "research":
            if not isinstance(result.get("citations"), list) or not result.get("citations"):
                result["citations"] = citations
        else:
            # study mode: hide citations completely
            result.pop("citations", None)

        return result

    # non-dict fallback
    wrapped = {
        "title": "Answer",
        "answer": str(result),
        "key_points": [],
        "study_tip": "",
        "follow_up": []
    }
    if mode == "research":
        wrapped["citations"] = citations
    return wrapped
