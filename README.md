# CodeSens AI Chatbot

A Streamlit-based coding chatbot with support for:

- code generation, debugging, and explanation
- image and PDF OCR via Tesseract
- provider routing across Ollama, OpenAI, and Gemini
- LangSmith tracing
- optional Chroma-based retrieval

## Requirements

- Python 3.12+
- Tesseract OCR installed on Windows
- Ollama installed locally if using the default local provider

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and fill in your keys.
4. Start the app:

```bash
streamlit run app.py --server.port 8503
```

## Environment

The app expects configuration through `.env`.

- `LANGSMITH_*` for tracing
- `OPENAI_API_KEY` and `GEMINI_API_KEY` for cloud models
- `OLLAMA_*` for local models
- `TESSERACT_CMD` for OCR
- `CHROMA_*` for retrieval storage

## Notes

- `.env`, `venv`, local Chroma data, and temporary probe files are excluded from git.
- For public publishing, keep secrets only in your local `.env`.
