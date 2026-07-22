import os
import google.generativeai as genai
from dotenv import load_dotenv
from pathlib import Path

# Load .env from the project root (same folder as this file)
env_path = Path(__file__).resolve().parent / '.env'
load_dotenv(dotenv_path=env_path)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GEMAPI")


class GeminiQueryFormatter:
    """
    Cleans up the user's raw query (fixes typos/grammar) before it's sent
    into the RAG pipeline, and nudges off-topic questions back toward MATLAB.

    FIX: previously this class had a real, live API key hardcoded as the
    default value of `api_key`. That means the key was committed to the
    repo in plaintext - a serious problem if this repo is public. It now
    requires a key from the environment and raises a clear error if missing,
    instead of silently falling back to someone's exposed key.
    """

    def __init__(self, api_key: str = None, model_name: str = "models/gemini-2.5-flash"):
        key = api_key or GEMINI_API_KEY
        if not key:
            raise RuntimeError(
                "No Gemini API key found. Set GEMINI_API_KEY in your .env file "
                "(see .env.example)."
            )
        genai.configure(api_key=key)
        self.model = genai.GenerativeModel(model_name)

    def format_query(self, query: str) -> str:
        prompt = (
            "Format this user query properly by fixing spelling errors and improving grammar. "
            "If the user query is not related to the MATLAB programming language, "
            "return the query as-is and note that it should be related to MATLAB. "
            "Don't explain, just return the cleaned version.\n\n"
            f"Query: {query}"
        )
        response = self.model.generate_content(prompt)
        return response.text.strip()


if __name__ == "__main__":
    formatter = GeminiQueryFormatter()
    user_input = input("Enter: ")
    formatted = formatter.format_query(user_input)
    print("[Original Query]:", user_input)
    print("[Formatted Query]:", formatted)
