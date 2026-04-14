"""
agent/llm_provider.py

Returns a local Ollama LLM for use across the agent graph.
Make sure Ollama is running: https://ollama.com/download

Quick start:
    ollama pull llama3.2       # or mistral, phi3, gemma2, etc.
    ollama serve               # starts the local API at http://localhost:11434
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    for env_path in [
        Path(__file__).parent.parent / ".env",
        Path(os.getcwd()) / ".env",
    ]:
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=True)
            break
except ImportError:
    pass


def get_llm():
    """
    Returns a ChatOllama instance pointing at the local Ollama server.

    Configure via .env:
        OLLAMA_MODEL    = llama3.2        (default)
        OLLAMA_BASE_URL = http://localhost:11434  (default)
    """
    from langchain_ollama import ChatOllama

    model    = os.getenv("OLLAMA_MODEL",    "llama3.2")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0.3,
    )