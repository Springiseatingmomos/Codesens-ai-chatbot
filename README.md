# CodeSens AI Chatbot

A Streamlit-based coding chatbot with support for:

- code generation, debugging, and explanation
- image and PDF OCR via Tesseract
- provider routing across Ollama, OpenAI, and Gemini
- LangSmith tracing
- optional Chroma-based retrieval

## Features

- Upload code files, PDFs, images, and screenshots of coding problems
- Extract text from images and PDFs with OCR
- Route requests across local and cloud providers
- Trace requests in LangSmith for debugging and observability
- Fall back to local code-oriented responses when providers fail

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

5. Open the app in your browser:

```text
http://localhost:8503
```

## Recommended Local Setup

For the current default configuration:

- install Ollama
- pull `qwen2.5-coder:7b`
- install Tesseract OCR
- keep your API keys in `.env`

This lets the chatbot keep working even when OpenAI or Gemini quota is exhausted.

## Deployment

### Local Windows Deployment

Run the app directly with Streamlit:

```bash
streamlit run app.py --server.port 8503
```

Make sure these services are available first:

- Ollama on `http://127.0.0.1:11434`
- Tesseract at the path configured by `TESSERACT_CMD`

### Streamlit Community Cloud

This app can be deployed to Streamlit Community Cloud, but there are tradeoffs:

- OCR requires Tesseract, which is not available by default there
- Ollama local inference will not be available
- you would need cloud model keys configured in Streamlit secrets

Use these deployment settings in Streamlit Community Cloud:

- Repository: `Springiseatingmomos/Codesens-ai-chatbot`
- Branch: `main`
- Main file path: `app.py`

The app now reads top-level Streamlit secrets as environment variables, so add your keys in the app's Secrets settings instead of relying on a local `.env` file.

For a cloud deployment, the simplest approach is:

1. disable Ollama as the primary dependency
2. provide OpenAI and/or Gemini keys securely
3. disable OCR or replace it with a hosted OCR service

## Project Structure

- `app.py`: Streamlit UI and file attachment handling
- `query_router.py`: request routing, provider selection, validation, and fallback logic
- `tracing_setup.py`: LangSmith tracing bootstrap
- `rag_chroma.py`: Chroma-backed retrieval helpers
- `.streamlit/config.toml`: Streamlit configuration

## Environment

The app expects configuration through `.env`.

- `LANGSMITH_*` for tracing
- `OPENAI_API_KEY` and `GEMINI_API_KEY` for cloud models
- `OLLAMA_*` for local models
- `TESSERACT_CMD` for OCR
- `CHROMA_*` for retrieval storage

## Troubleshooting

- If traces are not showing in LangSmith, confirm you are viewing the `default` project.
- If cloud providers fail, check OpenAI and Gemini quota limits in your accounts.
- If OCR fails, verify `TESSERACT_CMD` points to a valid Tesseract installation.
- If the app cannot reach Ollama, confirm the Ollama service is running and the model is pulled locally.

## Notes

- `.env`, `venv`, local Chroma data, and temporary probe files are excluded from git.
- For public publishing, keep secrets only in your local `.env`.
