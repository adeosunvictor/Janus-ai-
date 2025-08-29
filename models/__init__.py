import os
from dotenv import load_dotenv
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError(
        "❌ GEMINI_API_KEY not found. Please set it in your environment or .env file."
    )

# Expose it for other modules in the package
__all__ = ["GEMINI_API_KEY"]
