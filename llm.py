import os
import logging
from typing import List

logger = logging.getLogger(__name__)


def build_prompt(query: str, chunks: List[str]) -> str:
    """Manually construct the RAG prompt."""
    context = "\n\n---\n\n".join(chunks) if chunks else "No context available."
    return (
        "Answer the question using the context below. "
        "If the answer is not present in the context, say 'I don't know'.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{query}"
    )


def generate_answer(query: str, chunks: List[str]) -> str:
    """
    Build the prompt and call the configured LLM backend.

    Backends (set via LLM_BACKEND env var):
      openai  — OpenAI Chat API        (needs OPENAI_API_KEY + billing)
      groq    — Groq Cloud API         (free tier, needs GROQ_API_KEY)
      ollama  — Local Ollama instance  (no key needed)

    Default: groq
    """
    prompt = build_prompt(query, chunks)
    backend = os.getenv("LLM_BACKEND", "groq").lower()

    if backend == "openai":
        return _call_openai(prompt)
    elif backend == "groq":
        return _call_groq(prompt)
    elif backend == "ollama":
        return _call_ollama(prompt)
    else:
        raise ValueError(f"Unknown LLM_BACKEND: '{backend}'. Use 'openai', 'groq', or 'ollama'.")


# ---------------------------------------------------------------------------
# Groq backend (free tier — fast inference)
# ---------------------------------------------------------------------------

def _call_groq(prompt: str) -> str:
    """Call Groq Cloud API using the groq SDK."""
    try:
        from groq import Groq
    except ImportError:
        raise RuntimeError("groq package is required. Run: pip install groq")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")

    model = os.getenv("GROQ_MODEL", "llama3-8b-8192")
    client = Groq(api_key=api_key)

    logger.info(f"Calling Groq model: {model}")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=512,
    )

    answer = response.choices[0].message.content.strip()
    logger.info(f"Groq response received ({len(answer)} chars)")
    return answer


# ---------------------------------------------------------------------------
# OpenAI backend
# ---------------------------------------------------------------------------

def _call_openai(prompt: str) -> str:
    """Call OpenAI Chat Completions API."""
    try:
        from openai import OpenAI
    except ImportError:
        raise RuntimeError("openai package is required. Run: pip install openai")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    model = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    client = OpenAI(api_key=api_key)

    logger.info(f"Calling OpenAI model: {model}")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=512,
    )

    answer = response.choices[0].message.content.strip()
    logger.info(f"OpenAI response received ({len(answer)} chars)")
    return answer


# ---------------------------------------------------------------------------
# Ollama backend (local, no API key)
# ---------------------------------------------------------------------------

def _call_ollama(prompt: str) -> str:
    """Call a locally running Ollama instance."""
    import urllib.request
    import json

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3")
    url = f"{base_url}/api/generate"

    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

    logger.info(f"Calling Ollama model: {model} at {url}")
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    answer = result.get("response", "").strip()
    logger.info(f"Ollama response received ({len(answer)} chars)")
    return answer
