import base64
import io
import os
from pathlib import Path

import streamlit as st
from pypdf import PdfReader

try:
    from PIL import Image, ImageOps
    import pytesseract
except Exception:
    Image = None
    ImageOps = None
    pytesseract = None

from tracing_setup import configure_langsmith_tracing


configure_langsmith_tracing()
from query_router import get_response


SUPPORTED_FILE_TYPES = [
    "pdf",
    "png",
    "jpg",
    "jpeg",
    "txt",
    "py",
    "js",
    "jsx",
    "ts",
    "tsx",
    "java",
    "c",
    "cpp",
    "h",
    "hpp",
    "go",
    "html",
    "css",
    "json",
    "md",
]

QUICK_ACTIONS = [
    "Debug this code",
    "Generate a solution",
    "Explain this code",
    "Review the attached file",
]

QUICK_ACTION_PROMPTS = {
    "Debug this code": (
        "Task mode: debug. "
        "Use the attached file or screenshot as the primary source. "
        "If it contains code, debug it, explain the root cause, and return corrected full code. "
        "If it contains a coding problem statement, solve it completely with a correct final answer."
    ),
    "Generate a solution": (
        "Task mode: generate. "
        "Use the attached file or screenshot as the primary source. "
        "If it contains a coding problem statement, return a complete correct solution in the most suitable language. "
        "If it contains partial code, finish or correct it so the answer is runnable."
    ),
    "Explain this code": (
        "Task mode: explain. "
        "Use the attached file or screenshot as the primary source. "
        "Explain what the code does step by step, point out important logic, and note any bugs or risky parts."
    ),
    "Review the attached file": (
        "Task mode: review. "
        "Use the attached file or screenshot as the primary source. "
        "If it contains code, review it for correctness, bugs, and edge cases, then provide an improved or corrected full version when needed. "
        "If it contains a coding problem statement, solve it directly with a concrete final answer."
    ),
}

WINDOWS_TESSERACT_PATHS = (
    os.path.expandvars(r"%ProgramFiles%\Tesseract-OCR\tesseract.exe"),
    os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe"),
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
)

LANGSMITH_TRACING_ENABLED = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in {"1", "true", "yes", "on"}


def configure_tesseract() -> bool:
    if pytesseract is None:
        return False

    configured = os.getenv("TESSERACT_CMD", "").strip()
    if configured and Path(configured).exists():
        pytesseract.pytesseract.tesseract_cmd = configured
        return True

    for candidate in WINDOWS_TESSERACT_PATHS:
        if candidate and Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return True

    return False


OCR_READY = configure_tesseract()


def apply_custom_theme() -> None:
    st.markdown(
        """
        <style>
            :root {
                --bg: #0b1f33;
                --panel: #122d4a;
                --panel-2: #173654;
                --border: rgba(245, 241, 232, 0.14);
                --text: #f5f1e8;
                --muted: #c7d2df;
                --user-bubble: #1c4468;
                --assistant-bubble: #17314d;
            }

            .stApp {
                background:
                    radial-gradient(circle at top, rgba(137, 168, 201, 0.14), transparent 32%),
                    linear-gradient(180deg, #081726 0%, var(--bg) 100%);
                color: var(--text);
            }

            .main .block-container {
                max-width: 900px;
                padding-top: 1.2rem;
                padding-bottom: 2rem;
            }

            h1, h2, h3, p, label, span, div {
                color: var(--text);
            }

            .app-shell {
                background: rgba(18, 45, 74, 0.72);
                border: 1px solid var(--border);
                border-radius: 22px;
                padding: 1.1rem 1.1rem 0.85rem 1.1rem;
                box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
                backdrop-filter: blur(10px);
            }

            .title {
                font-size: 2rem;
                font-weight: 700;
                margin: 0;
            }

            .subtitle {
                margin: 0.35rem 0 1rem 0;
                color: var(--muted);
                line-height: 1.5;
                font-size: 0.98rem;
            }

            .status-row {
                display: flex;
                gap: 0.5rem;
                flex-wrap: wrap;
                margin-bottom: 0.9rem;
            }

            .status-pill {
                padding: 0.35rem 0.65rem;
                border-radius: 999px;
                background: rgba(245, 241, 232, 0.06);
                border: 1px solid rgba(245, 241, 232, 0.12);
                color: var(--muted);
                font-size: 0.84rem;
            }

            div[data-testid="stChatMessage"] {
                background: transparent;
                border: none;
                padding-left: 0;
                padding-right: 0;
            }

            div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
                border-radius: 18px;
                padding: 0.15rem 0.2rem;
            }

            div[data-testid="stChatMessage"][aria-label="Chat message from user"] [data-testid="stMarkdownContainer"] {
                background: var(--user-bubble);
                border: 1px solid rgba(245, 241, 232, 0.08);
            }

            div[data-testid="stChatMessage"][aria-label="Chat message from assistant"] [data-testid="stMarkdownContainer"] {
                background: var(--assistant-bubble);
                border: 1px solid rgba(245, 241, 232, 0.08);
            }

            div[data-testid="stFileUploader"] {
                background: rgba(16, 41, 68, 0.82);
                border: 1px solid var(--border);
                border-radius: 18px;
                padding: 0.35rem 0.55rem;
            }

            div[data-testid="stFileUploaderDropzone"] {
                background: rgba(12, 31, 51, 0.92);
                border: 1px dashed rgba(245, 241, 232, 0.18);
                border-radius: 16px;
            }

            div[data-testid="stFileUploaderDropzone"] * {
                color: var(--muted);
            }

            div[data-testid="stButton"] > button {
                min-height: 42px;
                border-radius: 14px;
                border: 1px solid rgba(245, 241, 232, 0.14);
                background: rgba(245, 241, 232, 0.06);
                color: var(--text);
                transition: background-color 0.18s ease, border-color 0.18s ease, transform 0.18s ease;
            }

            div[data-testid="stButton"] > button:hover {
                background: rgba(245, 241, 232, 0.12);
                border-color: rgba(245, 241, 232, 0.24);
                transform: translateY(-1px);
            }

            div[data-testid="stButton"] > button:active {
                transform: translateY(0);
            }

            div[data-testid="stChatInput"] {
                background: rgba(16, 41, 68, 0.85);
                border: 1px solid var(--border);
                border-radius: 18px;
            }

            div[data-testid="stChatInput"] textarea,
            div[data-testid="stChatInput"] input {
                color: var(--text);
            }

            .helper-text {
                color: var(--muted);
                font-size: 0.9rem;
                margin-top: 0.15rem;
                margin-bottom: 0.6rem;
            }

            .stAlert {
                border-radius: 16px;
            }

            @media (max-width: 720px) {
                .main .block-container {
                    padding-top: 0.9rem;
                    padding-left: 0.7rem;
                    padding-right: 0.7rem;
                }

                .app-shell {
                    padding: 0.9rem 0.8rem 0.7rem 0.8rem;
                    border-radius: 18px;
                }

                .title {
                    font-size: 1.65rem;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi, I am CodeSens, your daily code friend and occasional bug therapist. "
                    "I turn stack traces into stories with happy endings, translate mysterious compiler poetry, "
                    "and help you ship code without caffeine-powered panic. "
                    "Drop a prompt, paste code, or upload a PDF/screenshot, and let's make your next commit look effortless."
                ),
            }
        ]
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def clear_uploaded_file() -> None:
    # Rotating the widget key clears the file_uploader selection.
    st.session_state.uploader_key += 1


def extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if text.strip():
        return text.strip()

    if Image is None or pytesseract is None:
        return ""

    ocr_pages: list[str] = []
    for page in reader.pages:
        try:
            images = list(getattr(page, "images", []) or [])
        except Exception:
            images = []

        for image_file in images:
            try:
                page_text = extract_image_text(image_file.data)
                if page_text:
                    ocr_pages.append(page_text)
            except Exception:
                continue

    return "\n\n".join(ocr_pages).strip()


def extract_text_file(file_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("The uploaded file could not be decoded as text.")


def _score_ocr_text(text: str) -> int:
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    alnum_count = sum(char.isalnum() for char in cleaned)
    line_count = sum(1 for line in cleaned.splitlines() if line.strip())
    return alnum_count + (line_count * 12)


def extract_image_text(file_bytes: bytes) -> str:
    if Image is None or pytesseract is None:
        return ""

    try:
        base_image = Image.open(io.BytesIO(file_bytes))
    except Exception:
        return ""

    images_to_try = [base_image]
    if ImageOps is not None:
        try:
            grayscale = ImageOps.grayscale(base_image)
            images_to_try.append(grayscale)
            images_to_try.append(ImageOps.autocontrast(grayscale))
        except Exception:
            pass

    configs = ("--oem 3 --psm 6", "--oem 3 --psm 4", "--oem 3 --psm 11", "")
    best_text = ""
    best_score = 0

    for image in images_to_try:
        for config in configs:
            try:
                text = (pytesseract.image_to_string(image, config=config) or "").strip()
            except Exception:
                continue
            score = _score_ocr_text(text)
            if score > best_score:
                best_text = text
                best_score = score

    return best_text


def build_attachment(uploaded_file) -> dict | None:
    if uploaded_file is None:
        return None

    file_bytes = uploaded_file.getvalue()
    file_name = uploaded_file.name
    suffix = Path(file_name).suffix.lower()
    mime_type = uploaded_file.type or "application/octet-stream"

    if mime_type.startswith("image/") or suffix in {".png", ".jpg", ".jpeg"}:
        ocr_text = extract_image_text(file_bytes)

        return {
            "kind": "image",
            "name": file_name,
            "mime_type": mime_type if mime_type.startswith("image/") else "image/png",
            "data": base64.b64encode(file_bytes).decode("ascii"),
            "preview": f"Attached image: {file_name}",
            "image_bytes": file_bytes,
            "ocr_text": ocr_text,
        }

    if mime_type == "application/pdf" or suffix == ".pdf":
        extracted_text = extract_pdf_text(file_bytes)
        if not extracted_text:
            raise ValueError("The PDF was uploaded, but no readable text was found in it.")
        return {
            "kind": "text",
            "name": file_name,
            "mime_type": "application/pdf",
            "text": extracted_text,
            "preview": f"Attached PDF: {file_name}",
        }

    extracted_text = extract_text_file(file_bytes)
    if not extracted_text.strip():
        raise ValueError("The uploaded file is empty.")
    return {
        "kind": "text",
        "name": file_name,
        "mime_type": mime_type,
        "text": extracted_text,
        "preview": f"Attached file: {file_name}",
    }


def build_user_message(prompt: str, attachment: dict | None) -> str:
    text = prompt.strip() if prompt else ""
    if attachment and text:
        return f"{text}\n\n{attachment['preview']}"
    if attachment:
        return attachment["preview"]
    return text


def normalize_prompt(prompt: str, attachment: dict | None) -> str:
    cleaned_prompt = prompt.strip() if prompt else ""
    if cleaned_prompt in QUICK_ACTION_PROMPTS:
        return QUICK_ACTION_PROMPTS[cleaned_prompt]
    if cleaned_prompt:
        return cleaned_prompt
    if attachment and attachment["kind"] == "image":
        return "Please read the attached screenshot or image, explain the issue, and provide a working fix."
    if attachment:
        return "Please review the attached file, explain what matters, and provide the best coding answer or fix."
    raise ValueError("Enter a question or upload a file before sending.")


def add_message(role: str, content: str, attachment: dict | None = None) -> None:
    message = {
        "role": role,
        "content": content,
    }
    if attachment is not None:
        message["attachment_name"] = attachment["name"]
        if attachment["kind"] == "image":
            message["image_bytes"] = attachment["image_bytes"]
    st.session_state.messages.append(message)


def format_runtime_error(exc: Exception) -> str:
    message = str(exc)
    lowered = message.lower()

    if "ollama" in lowered and ("not reachable" in lowered or "pull" in lowered or "local model" in lowered):
        return (
            "The local Ollama model path is not ready yet. Start Ollama and make sure a model is available, "
            "for example `gemma3:4b` or `qwen2.5-coder:7b`."
        )

    if "quota" in lowered or "rate limit" in lowered or "429" in lowered:
        return (
            "I could not answer because the configured ChatGPT and Gemini providers are currently rate-limited or out of quota. "
            "Add a fresh API key or wait for the quota window to reset, then try again."
        )

    if "no provider is configured" in lowered or "api_key" in lowered:
        return (
            "I could not answer because the provider configuration is incomplete. "
            "Check the .env file and make sure at least one working API key is configured."
        )

    return f"I hit a runtime error while processing that request: {message}"


def process_submission(prompt: str, uploaded_file) -> None:
    attachment = build_attachment(uploaded_file)
    normalized_prompt = normalize_prompt(prompt, attachment)

    recent_history = [
        {"role": msg.get("role", ""), "content": msg.get("content", "")}
        for msg in st.session_state.messages
        if msg.get("role") in {"user", "assistant"}
    ]

    display_prompt = prompt.strip() if prompt and prompt.strip() in QUICK_ACTIONS else normalized_prompt
    display_message = build_user_message(display_prompt, attachment)
    add_message("user", display_message, attachment=attachment)

    attachments_for_model = []
    if attachment:
        attachments_for_model.append(attachment)
        if attachment.get("kind") == "image" and attachment.get("ocr_text"):
            attachments_for_model.append(
                {
                    "kind": "text",
                    "name": f"{attachment['name']} (OCR)",
                    "mime_type": "text/plain",
                    "text": attachment["ocr_text"],
                    "preview": f"Extracted text from image: {attachment['name']}",
                }
            )

    with st.spinner("Thinking through your code problem..."):
        answer = get_response(
            normalized_prompt,
            attachments=attachments_for_model or None,
            chat_history=recent_history,
        )

    add_message("assistant", answer)


st.set_page_config(page_title="CodeSens", page_icon="💬", layout="centered")
apply_custom_theme()
init_session_state()

st.markdown('<div class="app-shell">', unsafe_allow_html=True)
st.markdown('<h1 class="title">CodeSens</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">A minimal coding chatbot powered by ChatGPT and Google Gemini, with LangSmith tracing. '
    'Ask for debugging, generation, full-code fixes, refactoring, explanations, or upload a PDF, screenshot, or code file.</p>',
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <div class="status-row">
        <div class="status-pill">Code-first assistant</div>
        <div class="status-pill">PDF and screenshot support</div>
        <div class="status-pill">Human-style answers</div>
        <div class="status-pill">LangSmith tracing: {'ON' if LANGSMITH_TRACING_ENABLED else 'OFF'}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

_, clear_col = st.columns([5, 1.2])
with clear_col:
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = st.session_state.messages[:1]
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("attachment_name"):
            st.caption(f"Attachment: {message['attachment_name']}")
        if message.get("image_bytes"):
            st.image(message["image_bytes"], use_container_width=True)

st.markdown('<p class="helper-text">Optional attachment: PDF, screenshot, or source file.</p>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Attach a file",
    type=SUPPORTED_FILE_TYPES,
    label_visibility="collapsed",
    key=f"attachment_uploader_{st.session_state.uploader_key}",
)

action_columns = st.columns(4)
selected_action = ""
for index, action in enumerate(QUICK_ACTIONS):
    if action_columns[index].button(action, use_container_width=True):
        selected_action = action

if selected_action:
    try:
        process_submission(selected_action, uploaded_file)
        clear_uploaded_file()
        st.rerun()
    except Exception as exc:
        error_message = format_runtime_error(exc)
        add_message("assistant", error_message)
        st.error(error_message)

prompt = st.chat_input("Describe the bug, ask for code, or tell me what to build")
if prompt is not None:
    try:
        process_submission(prompt, uploaded_file)
        clear_uploaded_file()
        st.rerun()
    except Exception as exc:
        error_message = format_runtime_error(exc)
        add_message("assistant", error_message)
        st.error(error_message)

st.markdown('</div>', unsafe_allow_html=True)
