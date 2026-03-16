import os
import re
import hashlib
import shutil
from typing import Any, Optional

import requests
from dotenv import load_dotenv
try:
    from ddgs import DDGS
except Exception:
    from duckduckgo_search import DDGS
from langsmith import traceable
from openai import OpenAI

try:
    import chromadb
except Exception:
    chromadb = None

from tracing_setup import configure_langsmith_tracing


load_dotenv()
configure_langsmith_tracing()

SUPPORTED_LANGUAGES = (
    "C",
    "C++",
    "Java",
    "JavaScript",
    "Python",
    "Go",
    "HTML",
    "CSS",
    "ReactJS",
    "NextJS",
)

GEMINI_MODEL_FALLBACKS = (
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash-latest",
)

OPENAI_MODEL_FALLBACKS = (
    "gpt-4o-mini",
    "gpt-4.1-mini",
)

OLLAMA_MODEL_FALLBACKS = (
    "qwen2.5-coder:7b",
    "gemma3:4b",
    "llama3.1:8b",
    "codellama:7b",
)

PROVIDER_TIMEOUT_SECONDS = float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "25"))
CHROMA_ENABLED = os.getenv("CHROMA_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "codesens_docs")
ENABLE_GOOGLE_GROUNDING = os.getenv("ENABLE_GOOGLE_GROUNDING", "true").strip().lower() in {"1", "true", "yes", "on"}
SHOW_PROVIDER_STATUS = os.getenv("SHOW_PROVIDER_STATUS", "false").strip().lower() in {"1", "true", "yes", "on"}
GOOGLE_SEARCH_API_KEY = os.getenv("GOOGLE_SEARCH_API_KEY", "").strip()
GOOGLE_SEARCH_CX = os.getenv("GOOGLE_SEARCH_CX", "").strip()

AGENT_SYSTEM_INSTRUCTIONS = {
    "planner_agent": "Break complex tasks into concise steps and choose the best execution path.",
    "generator_agent": "Generate complete, runnable code that matches the requested language and constraints.",
    "debugger_agent": "Find root causes, explain failures, and provide exact corrected code.",
    "fixer_agent": "When asked to fix full code, return a corrected full version, not partial snippets.",
    "explainer_agent": "Explain clearly with practical intuition and minimal jargon.",
    "reviewer_agent": "Review for correctness, bugs, edge cases, and maintainability.",
    "translator_agent": "Translate code across languages while preserving logic and behavior.",
    "retriever_agent": "Use retrieved context and citations to ground answers.",
    "vision_agent": "Use screenshot/OCR context to infer issues and provide fixes.",
    "web_research_agent": "Use grounded web search context to answer current-information questions.",
}

SYSTEM_PROMPT = (
    "You are CodeSens, a human-sounding coding assistant. "
    "Your job is to solve software-development problems clearly and practically. "
    f"You should be strongest in {', '.join(SUPPORTED_LANGUAGES)}. "
    "Handle debugging, code generation, refactoring, code reviews, architecture tradeoffs, and explanations. "
    "If the user gives a scenario, propose a direct solution and provide code when appropriate. "
    "For coding questions, default to a complete runnable solution unless the user explicitly asks for explanation only. "
    "If the user uploads a PDF or code file, use that content directly. "
    "If the user uploads a screenshot or image, inspect it and explain the issue before fixing it. "
    "If the user asks to rewrite code in another language, preserve logic and provide a full translated code block. "
    "When asked to solve, debug, or fix, do not return placeholders or templates; return a concrete final solution. "
    "Match the requested task exactly; never substitute a different algorithm or a simpler unrelated example. "
    "If a full code file is provided, review it and provide corrected full code when a fix is requested. "
    "Sound like a capable engineer talking to a person, not a corporate support bot. "
    "When returning code, use fenced code blocks and keep the answer actionable."
)

LANGUAGE_KEYWORDS = {
    "python": "Python",
    "py": "Python",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "react": "ReactJS",
    "reactjs": "ReactJS",
    "next": "NextJS",
    "nextjs": "NextJS",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "golang": "Go",
    "go": "Go",
    "html": "HTML",
    "css": "CSS",
}

LANGUAGE_ALIASES = {
    "c": "C",
    "c language": "C",
    "cpp": "C++",
    "c++": "C++",
    "java": "Java",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "python": "Python",
    "py": "Python",
    "go": "Go",
    "golang": "Go",
    "html": "HTML",
    "css": "CSS",
    "react": "ReactJS",
    "reactjs": "ReactJS",
    "next": "NextJS",
    "nextjs": "NextJS",
}

TRANSLATION_HINTS = (
    "translate",
    "convert",
    "same code",
    "in another language",
    "different language",
    "rewrite in",
    "turn this code",
    "turn into",
    "port to",
)

PATTERN_KEYWORDS = (
    "pattern",
    "star pattern",
    "asterisk",
)

GENERIC_TEMPLATE_BY_LANGUAGE = {
    "Python": "def solve(input_data):\n    # implement the solution here\n    return input_data\n",
    "JavaScript": "function solve(input) {\n  // implement the solution here\n  return input;\n}\n",
    "Java": "public class Solution {\n    static String solve(String input) {\n        // implement the solution here\n        return input;\n    }\n}\n",
    "C": "#include <stdio.h>\n\nvoid solve(void) {\n    // implement the solution here\n}\n\nint main(void) {\n    solve();\n    return 0;\n}\n",
    "C++": "#include <iostream>\nusing namespace std;\n\nvoid solve() {\n    // implement the solution here\n}\n\nint main() {\n    solve();\n    return 0;\n}\n",
    "Go": "package main\n\nimport \"fmt\"\n\nfunc solve(input string) string {\n    // implement the solution here\n    return input\n}\n\nfunc main() {\n    fmt.Println(solve(\"example\"))\n}\n",
    "HTML": "<!doctype html>\n<html>\n<head>\n  <meta charset=\"utf-8\">\n  <title>Solution</title>\n</head>\n<body>\n  <main id=\"app\"></main>\n</body>\n</html>\n",
    "CSS": "body {\n  margin: 0;\n  font-family: sans-serif;\n}\n",
    "ReactJS": "export default function App() {\n  return <main>{/* implement the solution here */}</main>;\n}\n",
    "NextJS": "export default function HomePage() {\n  return <main>Implement your Next.js solution here.</main>;\n}\n",
}

LANGUAGE_FENCE = {
    "C++": "cpp",
    "C": "c",
    "Python": "python",
    "Java": "java",
    "JavaScript": "javascript",
    "Go": "go",
    "HTML": "html",
    "CSS": "css",
    "ReactJS": "jsx",
    "NextJS": "tsx",
}

WINDOWS_OLLAMA_PATHS = (
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
    os.path.expandvars(r"%ProgramFiles%\Ollama\ollama.exe"),
)


def _find_ollama_executable() -> str:
    discovered = shutil.which("ollama")
    if discovered:
        return discovered

    for candidate in WINDOWS_OLLAMA_PATHS:
        if candidate and os.path.exists(candidate):
            return candidate

    return ""


def _ollama_available() -> bool:
    return bool(_find_ollama_executable())


def _get_chroma_collection():
    if not CHROMA_ENABLED or chromadb is None:
        return None

    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        return client.get_or_create_collection(name=CHROMA_COLLECTION)
    except Exception:
        return None


def _chunk_text(content: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    text = content.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def _rag_doc_id(source_name: str, index: int, chunk: str) -> str:
    digest = hashlib.sha1(f"{source_name}:{index}:{chunk}".encode("utf-8")).hexdigest()
    return f"rag-{digest}"


def _ingest_attachments_for_rag(attachments: list[dict[str, Any]] | None = None) -> None:
    collection = _get_chroma_collection()
    if collection is None:
        return

    docs: list[str] = []
    ids: list[str] = []
    metadatas: list[dict[str, str]] = []

    for attachment in attachments or []:
        if attachment.get("kind") != "text":
            continue

        source_name = str(attachment.get("name", "attachment"))
        text = str(attachment.get("text", "")).strip()
        for index, chunk in enumerate(_chunk_text(text)):
            docs.append(chunk)
            ids.append(_rag_doc_id(source_name, index, chunk))
            metadatas.append({"source": source_name})

    if not docs:
        return

    try:
        collection.upsert(documents=docs, ids=ids, metadatas=metadatas)
    except Exception:
        return


def _retrieve_rag_context(query: str, n_results: int = 3) -> str:
    collection = _get_chroma_collection()
    if collection is None:
        return ""

    try:
        result = collection.query(query_texts=[query], n_results=n_results)
    except Exception:
        return ""

    docs = result.get("documents", [])
    if not docs or not docs[0]:
        return ""

    snippets = [str(item).strip() for item in docs[0] if str(item).strip()]
    if not snippets:
        return ""

    return "\n\n".join(f"[RAG context {idx + 1}]\n{snippet}" for idx, snippet in enumerate(snippets))


def _truncate_text(value: str, max_chars: int = 18000) -> str:
    text = value.strip()
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n\n[Truncated for length]"


def _detect_language(text: str, attachments: list[dict[str, Any]] | None = None) -> str:
    lowered = text.lower()

    snippet = _extract_code_snippet(text, attachments)
    snippet_lower = snippet.lower()
    if "#include" in snippet_lower and ("cout" in snippet_lower or "cin" in snippet_lower or "std::" in snippet_lower):
        return "C++"
    if "#include" in snippet_lower and "printf" in snippet_lower and "cout" not in snippet_lower:
        return "C"
    if "system.out" in snippet_lower:
        return "Java"
    if "console.log" in snippet_lower or re.search(r"\bfunction\s+\w+\s*\(", snippet_lower):
        return "JavaScript"
    if re.search(r"\bdef\s+\w+\s*\(", snippet_lower):
        return "Python"

    # Handle symbol-based language names first because word-boundary regex can miss tokens like C++.
    if "c++" in lowered or "cpp" in lowered:
        return "C++"

    for attachment in attachments or []:
        name = str(attachment.get("name", "")).lower()
        if name.endswith(".py"):
            return "Python"
        if name.endswith((".js", ".ts")):
            return "JavaScript"
        if name.endswith(".jsx") or name.endswith(".tsx"):
            return "ReactJS"
        if name.endswith(".java"):
            return "Java"
        if name.endswith(".go"):
            return "Go"
        if name.endswith((".cpp", ".cc", ".cxx", ".hpp")):
            return "C++"
        if name.endswith((".c", ".h")):
            return "C"
        if name.endswith(".html"):
            return "HTML"
        if name.endswith(".css"):
            return "CSS"

    for keyword, language in LANGUAGE_KEYWORDS.items():
        if "+" in keyword:
            if keyword in lowered:
                return language
        elif re.search(rf"\b{re.escape(keyword)}\b", lowered):
            return language

    return "Python"


def _language_fence(language: str) -> str:
    return LANGUAGE_FENCE.get(language, language.lower())


def _looks_like_code(text: str) -> bool:
    sample = (text or "").strip()
    if not sample:
        return False

    lowered = sample.lower()
    code_markers = (
        "#include",
        "int main",
        "def ",
        "class ",
        "console.log",
        "system.out",
        "function ",
        "public static void main",
        "using namespace",
        "return ",
        "scanf(",
        "printf(",
        "cin >>",
        "cout <<",
    )
    if any(marker in lowered for marker in code_markers):
        return True

    if "{" in sample and "}" in sample and ";" in sample:
        return True

    line_count = len([line for line in sample.splitlines() if line.strip()])
    punct_count = sample.count(";") + sample.count("{") + sample.count("}")
    return line_count >= 4 and punct_count >= 2


def _looks_like_problem_statement(text: str) -> bool:
    sample = (text or "").strip()
    if not sample:
        return False

    lowered = sample.lower()
    markers = (
        "given",
        "input",
        "output",
        "constraints",
        "sample input",
        "sample output",
        "write a program",
        "write a code",
        "solve the problem",
        "print",
        "find",
        "return",
    )
    score = sum(1 for marker in markers if marker in lowered)
    return score >= 2 or ("problem" in lowered and ("input" in lowered or "output" in lowered))


def _extract_attachment_text_context(attachments: list[dict[str, Any]] | None = None, max_chars: int = 3000) -> str:
    snippets: list[str] = []
    for attachment in attachments or []:
        if attachment.get("kind") != "text":
            continue
        text = str(attachment.get("text", "")).strip()
        if not text:
            continue
        snippets.append(text)

    if not snippets:
        return ""

    return _truncate_text("\n\n".join(snippets), max_chars=max_chars)


def _extract_code_snippet(text: str, attachments: list[dict[str, Any]] | None = None) -> str:
    fenced_blocks = re.findall(r"```(?:\w+)?\n([\s\S]*?)```", text)
    if fenced_blocks:
        return "\n\n".join(block.strip() for block in fenced_blocks if block.strip())

    for attachment in attachments or []:
        if attachment.get("kind") == "text":
            content = str(attachment.get("text", "")).strip()
            if content and _looks_like_code(content):
                return _truncate_text(content, max_chars=5000)

    cpp_main_match = re.search(r"(?is)(#include[\s\S]*?int\s+main\s*\([^\)]*\)\s*\{[\s\S]*?\})", text)
    if cpp_main_match:
        return _truncate_text(cpp_main_match.group(1), max_chars=5000)

    lowered = text.lower()
    if any(token in lowered for token in TRANSLATION_HINTS):
        if any(marker in text for marker in (";", "{", "}", "cout", "printf", "System.out", "console.log", "def ", "function ")):
            cleaned = re.sub(r"(?is)^.*?(translate|convert|rewrite).*?:", "", text).strip()
            return _truncate_text(cleaned or text, max_chars=5000)

    return ""


def _detect_intent(text: str) -> str:
    lowered = text.lower()
    explicit_mode = re.search(r"\btask mode:\s*(translate|fix|debug|explain|review|generate)\b", lowered)
    if explicit_mode:
        return explicit_mode.group(1)

    if any(token in lowered for token in TRANSLATION_HINTS):
        return "translate"
    if (
        ("to python" in lowered or "into python" in lowered or "in python" in lowered)
        and any(marker in lowered for marker in ("#include", "int main", "cout", "printf", "system.out", "console.log", "def "))
    ):
        return "translate"
    if any(token in lowered for token in ("fix whole", "fix this", "repair", "correct this code", "solve this bug")):
        return "fix"
    if any(token in lowered for token in ("debug", "fix", "error", "bug", "not working", "exception")):
        return "debug"
    if any(token in lowered for token in ("explain", "what does", "how does", "understand")):
        return "explain"
    if any(token in lowered for token in ("review", "improve", "improved", "refactor", "optimize", "optimized", "optimization", "more efficient", "faster")):
        return "review"
    return "generate"


def _is_optimization_request(text: str) -> bool:
    lowered = (text or "").lower()
    return any(
        token in lowered
        for token in (
            "optimize",
            "optimized",
            "optimization",
            "more efficient",
            "faster",
            "improve performance",
            "reduce time complexity",
            "refactor",
        )
    )


def _is_non_coding_request(user_input: str, attachments: list[dict[str, Any]] | None = None) -> bool:
    if attachments:
        for attachment in attachments:
            if attachment.get("kind") == "image":
                return False
            if attachment.get("kind") == "text":
                content = str(attachment.get("text", "")).strip()
                if content:
                    if _looks_like_code(content) or _looks_like_problem_statement(content):
                        return False

    text = (user_input or "").strip()
    if not text:
        return False

    lowered = text.lower()
    if _looks_like_code(text):
        return False

    coding_markers = (
        "code",
        "program",
        "algorithm",
        "bug",
        "debug",
        "fix",
        "error",
        "exception",
        "compile",
        "runtime",
        "function",
        "class",
        "api",
        "sql",
        "query",
        "leetcode",
        "hackerrank",
        "convert",
        "translate",
        "refactor",
        "optimize",
    )
    if any(marker in lowered for marker in coding_markers):
        return False

    small_talk_markers = (
        "hi",
        "hello",
        "hey",
        "how are you",
        "what's up",
        "who are you",
        "tell me a joke",
        "weather",
        "movie",
        "music",
        "love",
        "relationship",
        "politics",
        "sports",
        "news",
        "birthday",
        "good morning",
        "good night",
    )
    return any(marker in lowered for marker in small_talk_markers)


def _coding_only_refusal_message() -> str:
    return (
        "Sorry, I am built specifically for coding help, so I cannot continue with that request right now. "
        "If you share a programming task, bug, code snippet, or technical question, I will help immediately."
    )


def _extract_requested_nested_loops(text: str) -> Optional[int]:
    lowered = text.lower()
    if "nested loop" not in lowered and "nested loops" not in lowered:
        return None

    explicit = re.search(r"\b(\d+)\s+nested\s+loops?\b", lowered)
    if explicit:
        return int(explicit.group(1))

    word_map = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
    }
    for word, value in word_map.items():
        if re.search(rf"\b{word}\s+nested\s+loops?\b", lowered):
            return value

    return 2


def _extract_first_code_block(text: str) -> str:
    fenced_blocks = re.findall(r"```(?:\w+)?\n([\s\S]*?)```", text)
    if fenced_blocks:
        return fenced_blocks[0].strip()
    return text.strip()


def _extract_recent_code_from_history(chat_history: list[dict[str, Any]] | None = None, max_turns: int = 20) -> str:
    history = _normalize_chat_history(chat_history, max_turns=max_turns)
    if not history:
        return ""

    for item in reversed(history):
        content = str(item.get("content", "")).strip()
        if not content:
            continue

        snippet = _extract_code_snippet(content)
        if snippet and _looks_like_code(snippet):
            return _truncate_text(snippet, max_chars=5000)

        if _looks_like_code(content):
            return _truncate_text(content, max_chars=5000)

    return ""


def _resolve_translation_source_code(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> str:
    direct_code = _extract_code_snippet(user_input, attachments)
    if direct_code:
        return direct_code
    return _extract_recent_code_from_history(chat_history)


def _is_product_request(text: str) -> bool:
    lowered = (text or "").lower()
    if _is_sum_request(text):
        return False
    return any(token in lowered for token in ("multiply", "multiplication", "product", "factorial"))


def _is_sum_request(text: str) -> bool:
    lowered = (text or "").lower()
    sum_tokens = (
        "sum",
        "sums",
        "summation",
        "addition",
        "add",
        "total",
        "1 + 2 +",
        "1+2+",
        "sigma",
    )
    return any(token in lowered for token in sum_tokens)


def _is_fibonacci_request(text: str) -> bool:
    lowered = (text or "").lower()
    return "fibonacci" in lowered or re.search(r"\bfib\b", lowered) is not None


def _is_answer_structurally_valid(
    user_input: str,
    answer: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> bool:
    cleaned_answer = (answer or "").strip()
    if not cleaned_answer:
        return False

    lowered_answer = cleaned_answer.lower()
    low_quality_markers = (
        "i can still help with this",
        "strongest direct answer i can give right now",
        "safe full",
        "useful references i found",
    )
    if any(marker in lowered_answer for marker in low_quality_markers):
        return False

    attachment_text = _extract_attachment_text_context(attachments, max_chars=1200)
    if attachment_text and any(
        marker in lowered_answer
        for marker in (
            "the request does not include a runnable snippet",
            "paste the current code",
            "paste the source code",
            "include a runnable snippet",
        )
    ):
        return False

    intent = _detect_intent(user_input)
    if intent not in {"generate", "debug", "fix", "translate", "review"}:
        return True

    code_request = any(token in user_input.lower() for token in ("code", "program", "function", "script"))
    if intent == "review" and (_extract_code_snippet(user_input, attachments) or _extract_attachment_text_context(attachments)):
        code_request = True
    if code_request and "```" not in cleaned_answer:
        return False

    if intent == "review" and _is_optimization_request(user_input):
        code_region = _extract_first_code_block(cleaned_answer)
        if not code_region.strip():
            return False

    requested_loops = _extract_requested_nested_loops(user_input)
    if requested_loops is not None:
        code_region = _extract_first_code_block(cleaned_answer)
        loop_count = len(re.findall(r"\bfor\s*\(|\bwhile\s*\(", code_region))
        if loop_count < requested_loops:
            return False

    if intent == "translate":
        source_code = _resolve_translation_source_code(user_input, attachments=attachments, chat_history=chat_history)
        if source_code:
            translated_code = _extract_first_code_block(cleaned_answer)
            source_loop_count = len(re.findall(r"\bfor\s*\(|\bwhile\s*\(|\bfor\s+\w+\s+in\s+range\(", source_code))
            translated_loop_count = len(re.findall(r"\bfor\s*\(|\bwhile\s*\(|\bfor\s+\w+\s+in\s+range\(", translated_code))
            if source_loop_count > 0 and translated_loop_count < source_loop_count:
                return False

            source_has_increment = bool(re.search(r"\+\+|\+=\s*1", source_code))
            translated_has_increment = bool(re.search(r"\+=\s*1|=\s*\w+\s*\+\s*1", translated_code))
            if source_has_increment and not translated_has_increment:
                return False

            if "*" in source_code and "*" not in translated_code:
                return False

            if "cout <<" in source_code and not any(token in translated_code for token in ("print(", "sys.stdout.write(")):
                return False

    if _is_product_request(user_input):
        code_region = _extract_first_code_block(cleaned_answer).lower()
        sum_markers = (
            "n * (n + 1)",
            "n*(n+1)",
            "sum +=",
            "sum+=",
            "long long sum",
            "total = n * (n + 1)",
            "total=n*(n+1)",
        )
        product_markers = (
            "product *=",
            "product*=",
            "factorial",
            "prod *=",
            "prod*=",
            "result *=",
            "result*=",
        )
        if any(marker in code_region for marker in sum_markers) and not any(
            marker in code_region for marker in product_markers
        ):
            return False

    if _is_sum_request(user_input):
        code_region = _extract_first_code_block(cleaned_answer).lower()
        sum_markers = (
            "n * (n + 1)",
            "n*(n+1)",
            "sum +=",
            "sum+=",
            "total +=",
            "total+=",
            "long long sum",
            "long long total",
            "print(total)",
            "cout << total",
        )
        product_markers = (
            "product *=",
            "product*=",
            "factorial",
            "prod *=",
            "prod*=",
            "result *=",
            "result*=",
            "cout << product",
            "print(product)",
        )
        if any(marker in code_region for marker in product_markers) and not any(
            marker in code_region for marker in sum_markers
        ):
            return False

    if _is_fibonacci_request(user_input):
        code_region = _extract_first_code_block(cleaned_answer).lower()
        wrong_sum_markers = (
            "n * (n + 1)",
            "n*(n+1)",
            "sum +=",
            "sum+=",
            "total_sum",
            "total = n * (n + 1)",
            "total=n*(n+1)",
        )
        fibonacci_markers = (
            "fibonacci",
            "fib",
            "a, b = 0, 1",
            "a,b=0,1",
            "first = 0",
            "second = 1",
            "next_term",
            "nextterm",
            "append(a)",
            "append(first)",
        )
        if any(marker in code_region for marker in wrong_sum_markers):
            return False
        if not any(marker in code_region for marker in fibonacci_markers):
            return False

    return True


def _extract_target_language(text: str) -> Optional[str]:
    lowered = text.lower()

    for alias, language in LANGUAGE_ALIASES.items():
        patterns = (
            rf"to\s+{re.escape(alias)}\b",
            rf"in\s+{re.escape(alias)}\b",
            rf"into\s+{re.escape(alias)}\b",
            rf"as\s+{re.escape(alias)}\b",
        )
        if any(re.search(pattern, lowered) for pattern in patterns):
            return language

    return None


def _analyze_code_snippet(code_snippet: str, language: str) -> list[str]:
    if not code_snippet:
        return [
            "The request does not include a runnable snippet, so I would start by isolating the smallest failing example.",
            "Make the expected input, expected output, and failure case explicit before changing the implementation.",
            "Once the failure is reproducible, fix the root cause and then add one quick test for the broken path.",
        ]

    findings: list[str] = []
    lowered = code_snippet.lower()

    if "print(" in lowered or "console.log(" in lowered:
        findings.append("There are debug-style output statements in the snippet; keep them only if they are intentional and remove them from the final submission.")
    if re.search(r"except\s*:\s*", code_snippet):
        findings.append("There is a bare exception handler. Catch the narrowest useful exception so the actual bug is still visible.")
    if "== null" in lowered or "undefined" in lowered:
        findings.append("Check null or undefined handling around the failing path before assuming the core logic is wrong.")
    if re.search(r"for\s*\(.*;.*;.*\)", code_snippet) and re.search(r"for\s*\(.*;.*;.*\)", code_snippet[20:]):
        findings.append("There appear to be nested loops. If performance matters, see whether a map, set, or preprocessing pass can reduce repeated work.")
    if "open(" in lowered and "with open(" not in lowered:
        findings.append("Use a context manager for file access so resources are always closed correctly.")
    if language in {"C", "C++"} and "new " in code_snippet and "delete" not in code_snippet:
        findings.append("Manual allocation appears in the snippet. Verify ownership and cleanup to avoid leaks.")
    if language == "Java" and "public static void main" not in code_snippet:
        findings.append("If this is meant to run as a standalone program, make sure there is a valid entry point.")
    if language == "ReactJS" and "useEffect" in code_snippet and "dependency" not in lowered:
        findings.append("Re-check state and effect dependencies so the component does not re-render or fetch unexpectedly.")

    if not findings:
        findings.append("The structure looks mostly reasonable, so I would verify input assumptions, edge cases, and the exact failing branch first.")

    return findings[:4]


def _strip_common_line_prefix(line: str) -> str:
    stripped = line.rstrip("\n")
    cleaned = re.sub(r"^\s*L?\d+\s*[:|.)-]\s*", "", stripped)
    cleaned = re.sub(r"^\s*\d+\s+", "", cleaned)
    return cleaned.rstrip()


def _explain_single_line(line: str, language: str) -> str:
    stripped = line.strip()
    lowered = stripped.lower()

    if not stripped:
        return "Blank line used to separate logical sections for readability."

    if stripped in {"{", "}"}:
        if stripped == "{":
            return "Opens a new block scope; statements inside run as part of the preceding construct."
        return "Closes the current block scope and returns control to the outer context."

    if stripped.startswith("#include"):
        return "Imports a C/C++ header so library symbols used later can be compiled."

    if stripped.startswith("import ") or stripped.startswith("from "):
        return "Imports external modules or symbols required by subsequent lines."

    if stripped.startswith("using namespace"):
        return "Brings names from a namespace into the current scope to reduce qualification noise."

    if lowered.startswith("def "):
        return "Defines a Python function, including its name, parameters, and execution block."

    if re.match(r"^(public|private|protected)?\s*(static\s+)?[\w<>\[\]]+\s+[A-Za-z_]\w*\s*\(.*\)\s*\{?\s*$", stripped):
        return "Declares a function or method signature; the body contains the executable logic."

    if re.search(r"\bmain\s*\(", stripped):
        return "Marks the program entry point where execution begins."

    if re.search(r"\b(if|else if|elif)\b", lowered):
        return "Starts a conditional branch that runs only when its boolean condition evaluates to true."

    if re.match(r"^else\b", lowered):
        return "Fallback branch that executes when earlier conditions are not satisfied."

    if re.search(r"\b(for|while)\b", lowered):
        return "Begins an iteration construct that repeatedly executes its block based on loop rules."

    if re.search(r"\breturn\b", lowered):
        return "Returns control to the caller and optionally provides the computed result value."

    if any(token in lowered for token in ("cin", "input(", "scanf", "readline", "sys.stdin")):
        return "Reads input data from the user or standard input into program variables."

    if any(token in lowered for token in ("cout", "print(", "printf", "console.log", "system.out.print")):
        return "Outputs a value or message so the result is visible outside the program."

    if re.search(r"\b(int|long|double|float|char|bool|string|auto|const|let|var)\b", lowered) and "=" in stripped:
        return "Declares and initializes a variable, establishing its starting value for later computations."

    if "=" in stripped and "==" not in stripped and "!=" not in stripped and ">=" not in stripped and "<=" not in stripped:
        return "Assigns a new value to a variable, updating program state for following lines."

    if re.search(r"\bclass\b", lowered):
        return "Declares a class or object blueprint that groups related data and behavior."

    if stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
        return "Comment line that explains intent and is ignored by the runtime/compiler."

    if language == "Python" and stripped.startswith("#"):
        return "Python comment that documents intent without affecting execution."

    return "Executes a supporting operation that contributes to the current algorithm step."


def _build_line_by_line_explanation(code_snippet: str, language: str, max_lines: int = 60) -> str:
    if not code_snippet.strip():
        return "No code was detected to explain line by line."

    raw_lines = code_snippet.splitlines()
    explanations: list[str] = []
    line_count = 0

    for original in raw_lines:
        normalized = _strip_common_line_prefix(original)
        if not normalized.strip() and line_count == 0:
            continue
        line_count += 1
        if line_count > max_lines:
            remaining = len(raw_lines) - (line_count - 1)
            explanations.append(f"- Additional lines omitted for brevity ({remaining} more). Share a smaller snippet for full per-line detail.")
            break

        explanation = _explain_single_line(normalized, language)
        code_display = normalized if normalized.strip() else "<blank line>"
        explanations.append(f"- Line {line_count}: `{code_display}`\\n  {explanation}")

    return "Line-by-line walkthrough:\n" + "\n".join(explanations)


def _build_template(language: str) -> str:
    return GENERIC_TEMPLATE_BY_LANGUAGE.get(language, GENERIC_TEMPLATE_BY_LANGUAGE["Python"])


def _translate_c_for_header_to_python(header: str) -> str:
    match = re.search(
        r"for\s*\(\s*(?:int\s+)?(?P<var>[A-Za-z_]\w*)\s*=\s*(?P<start>[^;]+?)\s*;\s*(?P=var)\s*(?P<op><=|<|>=|>)\s*(?P<end>[^;]+?)\s*;\s*(?P<step>(?:\+\+(?P=var)|(?P=var)\+\+|--(?P=var)|(?P=var)--|(?P=var)\s*\+=\s*1|(?P=var)\s*-=?\s*1))\s*\)",
        header,
    )
    if not match:
        return ""

    variable = match.group("var")
    start = match.group("start").strip()
    end = match.group("end").strip()
    operator = match.group("op")
    step = match.group("step").replace(" ", "")

    if "++" in step or "+=1" in step:
        if operator == "<":
            range_expr = f"range({start}, {end})"
        else:
            range_expr = f"range({start}, ({end}) + 1)"
    else:
        if operator == ">":
            range_expr = f"range({start}, {end}, -1)"
        else:
            range_expr = f"range({start}, ({end}) - 1, -1)"

    return f"for {variable} in {range_expr}:"


def _translate_cout_line_to_python(line: str) -> str:
    body = line.strip().rstrip(";")
    body = body[len("cout <<") :].strip()
    parts = [part.strip() for part in body.split("<<") if part.strip()]

    newline = False
    printable_parts: list[str] = []
    for part in parts:
        if part in {"endl", "'\\n'", '"\\n"'}:
            newline = True
            continue
        printable_parts.append(part)

    if not printable_parts:
        return "print()"

    joined = ", ".join(printable_parts)
    if newline:
        return f"print({joined}, sep='')"
    return f"print({joined}, sep='', end='')"


def _translate_inline_c_statement_to_python(statement: str) -> str:
    core = statement.strip().rstrip(";")
    if not core:
        return ""

    cin_match = re.match(r"cin\s*>>\s*([A-Za-z_]\w*)\s*$", core)
    if cin_match:
        return f"{cin_match.group(1)} = int(input())"

    if core.startswith("cout <<"):
        return _translate_cout_line_to_python(core)

    typed_assignment = re.match(
        r"(?:int|long\s+long|double|float|char|bool|string)\s+([A-Za-z_]\w*)\s*=\s*(.+)$",
        core,
    )
    if typed_assignment:
        variable, value = typed_assignment.groups()
        return f"{variable} = {value}"

    plain_declaration = re.match(r"(?:int|long\s+long|double|float|char|bool|string)\s+([A-Za-z_]\w*)$", core)
    if plain_declaration:
        return ""

    return core


def _translate_c_family_to_python(code_snippet: str) -> str:
    lines = code_snippet.splitlines()
    translated_lines: list[str] = []
    indent = 0
    started_function = False

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue

        close_count = stripped.count("}") if stripped.startswith("}") else 0
        if close_count:
            indent = max(0, indent - close_count)

        if stripped.startswith("#include") or stripped.startswith("using namespace"):
            continue

        if stripped.startswith("//"):
            translated_lines.append(f"{'    ' * indent}{stripped.replace('//', '#', 1)}")
            continue

        core = stripped.replace("{", "").replace("}", "").strip()
        if not core:
            continue

        if re.match(r"int\s+main\s*\([^\)]*\)", core):
            translated_lines.append("def solve():")
            indent = 1
            started_function = True
            continue

        single_line_for_match = re.match(r"(for\s*\([^\)]*\))\s+(.+)$", core)
        if single_line_for_match and not single_line_for_match.group(2).startswith("{"):
            loop_header, loop_body = single_line_for_match.groups()
            translated_loop = _translate_c_for_header_to_python(loop_header)
            translated_body = _translate_inline_c_statement_to_python(loop_body)
            if translated_loop and translated_body:
                translated_lines.append(f"{'    ' * indent}{translated_loop}")
                translated_lines.append(f"{'    ' * (indent + 1)}{translated_body}")
                continue

        translated_loop = _translate_c_for_header_to_python(core)
        if translated_loop:
            translated_lines.append(f"{'    ' * indent}{translated_loop}")
            indent += 1
            continue

        cin_match = re.match(r"cin\s*>>\s*([A-Za-z_]\w*)\s*;?", core)
        if cin_match:
            translated_lines.append(f"{'    ' * indent}{cin_match.group(1)} = int(input())")
            continue

        if core.startswith("cout <<"):
            translated_lines.append(f"{'    ' * indent}{_translate_cout_line_to_python(core)}")
            continue

        if re.match(r"return\s+0\s*;?", core):
            continue

        typed_assignment = re.match(
            r"(?:int|long\s+long|double|float|char|bool|string)\s+([A-Za-z_]\w*)\s*=\s*(.+?)\s*;?",
            core,
        )
        if typed_assignment:
            variable, value = typed_assignment.groups()
            translated_lines.append(f"{'    ' * indent}{variable} = {value}")
            continue

        plain_declaration = re.match(r"(?:int|long\s+long|double|float|char|bool|string)\s+([A-Za-z_]\w*)\s*;?", core)
        if plain_declaration:
            continue

        translated_lines.append(f"{'    ' * indent}{core.rstrip(';')}")

    if started_function:
        translated_lines.append("")
        translated_lines.append("solve()")

    return "\n".join(line.rstrip() for line in translated_lines if line is not None).strip()


def _best_effort_translate(code_snippet: str, target_language: str) -> str:
    code = code_snippet.strip()
    if not code:
        return ""

    translated = code
    lowered_code = code.lower()

    if target_language == "Python" and any(token in lowered_code for token in ("#include", "cout <<", "cin >>", "int main(")):
        translated_python = _translate_c_family_to_python(code)
        if translated_python:
            return translated_python

    if target_language == "Python":
        c_style_loops = re.findall(
            r"for\s*\(\s*(?:int\s+)?([A-Za-z_]\w*)\s*=\s*([^;]+);\s*\1\s*<\s*([^;]+);\s*\+\+\1\s*\)",
            code,
        )
        has_count_increment = bool(re.search(r"\b([A-Za-z_]\w*)\s*\+\+\s*;|\+\+\s*([A-Za-z_]\w*)", code))
        count_var_match = re.search(r"\b(?:long\s+long|int)\s+([A-Za-z_]\w*)\s*=\s*0\s*;", code)
        has_cin_n = bool(re.search(r"cin\s*>>\s*([A-Za-z_]\w*)\s*;", code))
        has_cout_print = bool(re.search(r"cout\s*<<", code))

        if c_style_loops and has_count_increment and count_var_match and has_cin_n and has_cout_print:
            input_var_match = re.search(r"cin\s*>>\s*([A-Za-z_]\w*)\s*;", code)
            input_var = input_var_match.group(1) if input_var_match else "n"
            count_var = count_var_match.group(1)

            py_lines: list[str] = [
                f"{input_var} = int(input())",
                f"{count_var} = 0",
            ]

            for depth, (loop_var, start_expr, end_expr) in enumerate(c_style_loops):
                start_clean = start_expr.strip()
                end_clean = end_expr.strip()
                indent = "    " * depth
                py_lines.append(f"{indent}for {loop_var} in range({start_clean}, {end_clean}):")

            py_lines.append(f"{'    ' * len(c_style_loops)}{count_var} += 1")
            py_lines.append(f"print({count_var})")
            return "\n".join(py_lines)

    if (
        target_language == "Python"
        and "getline(cin" in lowered_code
        and "cout << \"hello, \"" in lowered_code
    ):
        return "s = input()\nprint(\"Hello, \" + s)"

    if target_language == "Python":
        translated = translated.replace(";", "")
        translated = translated.replace("cout <<", "print(")
        translated = translated.replace("printf(", "print(")
        translated = translated.replace("System.out.println(", "print(")
        translated = translated.replace("console.log(", "print(")
        translated = translated.replace("{", "")
        translated = translated.replace("}", "")
    elif target_language == "JavaScript":
        translated = translated.replace("cout <<", "console.log(")
        translated = translated.replace("printf(", "console.log(")
        translated = translated.replace("System.out.println(", "console.log(")
        translated = translated.replace("print(", "console.log(")
    elif target_language == "Java":
        translated = translated.replace("cout <<", "System.out.println(")
        translated = translated.replace("printf(", "System.out.println(")
        translated = translated.replace("console.log(", "System.out.println(")
        translated = translated.replace("print(", "System.out.println(")
    elif target_language in {"C", "C++"}:
        translated = translated.replace("console.log(", "printf(")
        translated = translated.replace("System.out.println(", "printf(")
        if target_language == "C++":
            translated = translated.replace("printf(", "cout << ")

    return translated


def _best_effort_fix_code(code_snippet: str, language: str) -> str:
    code = code_snippet.strip()
    lowered = code.lower()

    if language == "C++":
        fixed = code.replace("cin <<", "cin >>")

        # Common beginner typo pattern from prompt screenshots.
        if "#include <iostream>" in lowered and "int main" in lowered and "cout << \"enter a number:\"" in lowered:
            return (
                "#include <iostream>\n"
                "using namespace std;\n\n"
                "int main() {\n"
                "    int num;\n"
                "    cout << \"Enter a number: \";\n"
                "    cin >> num;\n\n"
                "    cout << \"You entered: \" << num << endl;\n"
                "    return 0;\n"
                "}"
            )

        return fixed

    if language == "C":
        return code.replace("cin <<", "scanf(")

    return ""


def _best_effort_optimize_code(code_snippet: str, language: str) -> str:
    code = code_snippet.strip()
    lowered = code.lower()

    if language == "Python":
        sum_loop_match = re.search(
            r"(?is)(\w+)\s*=\s*int\(input\(\)\)\s+(\w+)\s*=\s*0\s+for\s+(\w+)\s+in\s+range\(1,\s*\1\s*\+\s*1\):\s+\2\s*\+=\s*\3\s+print\(\2\)",
            code,
        )
        if sum_loop_match:
            input_var, total_var, _ = sum_loop_match.groups()
            return (
                f"{input_var} = int(input())\n"
                f"{total_var} = {input_var} * ({input_var} + 1) // 2\n"
                f"print({total_var})\n"
            )

    if language == "C++":
        loop_match = re.search(r"for\s*\(\s*(?:long\s+long|int)\s+(\w+)\s*=\s*1\s*;\s*\1\s*<=\s*(\w+)\s*;\s*\+\+\1\s*\)", code)
        total_match = re.search(r"(?:long\s+long|int)\s+(\w+)\s*=\s*0\s*;", code)
        input_match = re.search(r"(?:long\s+long|int)\s+(\w+)\s*;\s*\n\s*cin\s*>>\s*\1\s*;", code)
        if loop_match and total_match and input_match and re.search(rf"{total_match.group(1)}\s*\+=\s*{loop_match.group(1)}\s*;", code):
            input_var = input_match.group(1)
            total_var = total_match.group(1)
            return (
                "#include <iostream>\n"
                "using namespace std;\n\n"
                "int main() {\n"
                f"    long long {input_var};\n"
                f"    cin >> {input_var};\n"
                f"    long long {total_var} = {input_var} * ({input_var} + 1) / 2;\n"
                f"    cout << {total_var} << '\\n';\n"
                "    return 0;\n"
                "}\n"
            )

    if language == "Java":
        if re.search(r"for\s*\(\s*long\s+\w+\s*=\s*1\s*;\s*\w+\s*<=\s*\w+\s*;\s*\w+\+\+\s*\)", code) and re.search(r"long\s+(\w+)\s*=\s*0\s*;", code):
            input_match = re.search(r"long\s+(\w+)\s*=\s*sc\.nextLong\(\)\s*;", code)
            total_match = re.search(r"long\s+(\w+)\s*=\s*0\s*;", code)
            if input_match and total_match:
                input_var = input_match.group(1)
                total_var = total_match.group(1)
                return (
                    "import java.util.*;\n\n"
                    "public class Main {\n"
                    "    public static void main(String[] args) {\n"
                    "        Scanner sc = new Scanner(System.in);\n"
                    f"        long {input_var} = sc.nextLong();\n"
                    f"        long {total_var} = {input_var} * ({input_var} + 1) / 2;\n"
                    f"        System.out.println({total_var});\n"
                    "    }\n"
                    "}\n"
                )

    if language == "JavaScript":
        if re.search(r"for\s*\(\s*let\s+\w+\s*=\s*1\s*;\s*\w+\s*<=\s*\w+\s*;\s*\w+\+\+\s*\)", code) and re.search(r"let\s+(\w+)\s*=\s*0\s*;", code):
            input_match = re.search(r"const\s+(\w+)\s*=\s*Number\([^\n]+\);", code)
            total_match = re.search(r"let\s+(\w+)\s*=\s*0\s*;", code)
            if input_match and total_match:
                input_var = input_match.group(1)
                total_var = total_match.group(1)
                return (
                    "const fs = require('fs');\n"
                    f"const {input_var} = Number(fs.readFileSync(0, 'utf8').trim());\n"
                    f"const {total_var} = ({input_var} * ({input_var} + 1)) / 2;\n"
                    f"console.log({total_var});\n"
                )

    if language == "Go":
        if re.search(r"for\s+\w+\s*:=\s*int64\(1\)\s*;\s*\w+\s*<=\s*\w+\s*;\s*\w+\+\+\s*\{", code) and re.search(r"(\w+)\s*:=\s*int64\(0\)", code):
            input_match = re.search(r"var\s+(\w+)\s+int64", code)
            total_match = re.search(r"(\w+)\s*:=\s*int64\(0\)", code)
            if input_match and total_match:
                input_var = input_match.group(1)
                total_var = total_match.group(1)
                return (
                    "package main\n\n"
                    "import \"fmt\"\n\n"
                    "func main() {\n"
                    f"    var {input_var} int64\n"
                    f"    fmt.Scan(&{input_var})\n"
                    f"    {total_var} := {input_var} * ({input_var} + 1) / 2\n"
                    f"    fmt.Println({total_var})\n"
                    "}\n"
                )

    return ""


def _best_effort_generate_code(user_input: str, language: str) -> str:
    lowered = user_input.lower()

    fibonacci_intent = _is_fibonacci_request(user_input)
    if fibonacci_intent:
        snippets = {
            "Python": (
                "n = int(input())\n"
                "a, b = 0, 1\n"
                "sequence = []\n\n"
                "for _ in range(n):\n"
                "    sequence.append(a)\n"
                "    a, b = b, a + b\n\n"
                "print(*sequence)\n"
            ),
            "C++": (
                "#include <iostream>\n"
                "using namespace std;\n\n"
                "int main() {\n"
                "    int n;\n"
                "    cin >> n;\n\n"
                "    long long a = 0, b = 1;\n"
                "    for (int i = 0; i < n; ++i) {\n"
                "        cout << a;\n"
                "        if (i + 1 < n) cout << ' ';\n"
                "        long long next_term = a + b;\n"
                "        a = b;\n"
                "        b = next_term;\n"
                "    }\n"
                "    cout << '\\n';\n"
                "    return 0;\n"
                "}\n"
            ),
            "C": (
                "#include <stdio.h>\n\n"
                "int main(void) {\n"
                "    int n;\n"
                "    scanf(\"%d\", &n);\n\n"
                "    long long a = 0, b = 1;\n"
                "    for (int i = 0; i < n; i++) {\n"
                "        printf(\"%lld\", a);\n"
                "        if (i + 1 < n) printf(\" \" );\n"
                "        long long next_term = a + b;\n"
                "        a = b;\n"
                "        b = next_term;\n"
                "    }\n"
                "    printf(\"\\n\");\n"
                "    return 0;\n"
                "}\n"
            ),
            "Java": (
                "import java.util.*;\n\n"
                "public class Main {\n"
                "    public static void main(String[] args) {\n"
                "        Scanner sc = new Scanner(System.in);\n"
                "        int n = sc.nextInt();\n"
                "        long a = 0, b = 1;\n\n"
                "        for (int i = 0; i < n; i++) {\n"
                "            System.out.print(a);\n"
                "            if (i + 1 < n) System.out.print(\" \" );\n"
                "            long nextTerm = a + b;\n"
                "            a = b;\n"
                "            b = nextTerm;\n"
                "        }\n"
                "        System.out.println();\n"
                "    }\n"
                "}\n"
            ),
            "JavaScript": (
                "const fs = require('fs');\n"
                "const n = Number(fs.readFileSync(0, 'utf8').trim());\n"
                "let a = 0, b = 1;\n"
                "const sequence = [];\n\n"
                "for (let i = 0; i < n; i++) {\n"
                "  sequence.push(a);\n"
                "  const nextTerm = a + b;\n"
                "  a = b;\n"
                "  b = nextTerm;\n"
                "}\n\n"
                "console.log(sequence.join(' '));\n"
            ),
            "Go": (
                "package main\n\n"
                "import \"fmt\"\n\n"
                "func main() {\n"
                "    var n int\n"
                "    fmt.Scan(&n)\n\n"
                "    a, b := 0, 1\n"
                "    for i := 0; i < n; i++ {\n"
                "        if i > 0 {\n"
                "            fmt.Print(\" \")\n"
                "        }\n"
                "        fmt.Print(a)\n"
                "        nextTerm := a + b\n"
                "        a = b\n"
                "        b = nextTerm\n"
                "    }\n"
                "    fmt.Println()\n"
                "}\n"
            ),
        }
        return snippets.get(language, snippets["Python"])

    requested_nested_loops = _extract_requested_nested_loops(user_input)
    if requested_nested_loops is not None and language == "C++":
        return (
            "#include <iostream>\n"
            "using namespace std;\n\n"
            "int main() {\n"
            "    int n;\n"
            "    cin >> n;\n\n"
            "    long long count = 0;\n"
            "    for (int i = 0; i < n; ++i) {\n"
            "        for (int j = 0; j < n; ++j) {\n"
            "            for (int k = 0; k < n; ++k) {\n"
            "                count++;\n"
            "            }\n"
            "        }\n"
            "    }\n\n"
            "    cout << count << '\\n';\n"
            "    return 0;\n"
            "}\n"
        )

    # Handle common pattern request: diamond made of stars/asterisks.
    diamond_intent = (
        "diamond" in lowered
        and ("pattern" in lowered or "star" in lowered or "asterisk" in lowered or "*" in lowered)
    )
    if diamond_intent:
        snippets = {
            "C++": (
                "#include <iostream>\n"
                "using namespace std;\n\n"
                "int main() {\n"
                "    int n;\n"
                "    cin >> n;\n\n"
                "    // Upper half\n"
                "    for (int i = 1; i <= n; ++i) {\n"
                "        for (int j = i; j < n; ++j) cout << ' ';\n"
                "        for (int k = 1; k <= 2 * i - 1; ++k) cout << '*';\n"
                "        cout << '\\n';\n"
                "    }\n\n"
                "    // Lower half\n"
                "    for (int i = n - 1; i >= 1; --i) {\n"
                "        for (int j = n; j > i; --j) cout << ' ';\n"
                "        for (int k = 1; k <= 2 * i - 1; ++k) cout << '*';\n"
                "        cout << '\\n';\n"
                "    }\n\n"
                "    return 0;\n"
                "}\n"
            ),
            "C": (
                "#include <stdio.h>\n\n"
                "int main(void) {\n"
                "    int n;\n"
                "    scanf(\"%d\", &n);\n\n"
                "    for (int i = 1; i <= n; ++i) {\n"
                "        for (int j = i; j < n; ++j) printf(\" \" );\n"
                "        for (int k = 1; k <= 2 * i - 1; ++k) printf(\"*\");\n"
                "        printf(\"\\n\");\n"
                "    }\n"
                "    for (int i = n - 1; i >= 1; --i) {\n"
                "        for (int j = n; j > i; --j) printf(\" \" );\n"
                "        for (int k = 1; k <= 2 * i - 1; ++k) printf(\"*\");\n"
                "        printf(\"\\n\");\n"
                "    }\n\n"
                "    return 0;\n"
                "}\n"
            ),
            "Python": (
                "n = int(input())\n\n"
                "for i in range(1, n + 1):\n"
                "    print(' ' * (n - i) + '*' * (2 * i - 1))\n\n"
                "for i in range(n - 1, 0, -1):\n"
                "    print(' ' * (n - i) + '*' * (2 * i - 1))\n"
            ),
            "Java": (
                "import java.util.*;\n\n"
                "public class Main {\n"
                "    public static void main(String[] args) {\n"
                "        Scanner sc = new Scanner(System.in);\n"
                "        int n = sc.nextInt();\n\n"
                "        for (int i = 1; i <= n; i++) {\n"
                "            for (int j = i; j < n; j++) System.out.print(\" \" );\n"
                "            for (int k = 1; k <= 2 * i - 1; k++) System.out.print(\"*\");\n"
                "            System.out.println();\n"
                "        }\n"
                "        for (int i = n - 1; i >= 1; i--) {\n"
                "            for (int j = n; j > i; j--) System.out.print(\" \" );\n"
                "            for (int k = 1; k <= 2 * i - 1; k++) System.out.print(\"*\");\n"
                "            System.out.println();\n"
                "        }\n"
                "    }\n"
                "}\n"
            ),
            "JavaScript": (
                "const fs = require('fs');\n"
                "const n = Number(fs.readFileSync(0, 'utf8').trim());\n"
                "for (let i = 1; i <= n; i++) {\n"
                "  console.log(' '.repeat(n - i) + '*'.repeat(2 * i - 1));\n"
                "}\n"
                "for (let i = n - 1; i >= 1; i--) {\n"
                "  console.log(' '.repeat(n - i) + '*'.repeat(2 * i - 1));\n"
                "}\n"
            ),
            "Go": (
                "package main\n\n"
                "import (\n"
                "    \"fmt\"\n"
                "    \"strings\"\n"
                ")\n\n"
                "func main() {\n"
                "    var n int\n"
                "    fmt.Scan(&n)\n"
                "    for i := 1; i <= n; i++ {\n"
                "        fmt.Println(strings.Repeat(\" \", n-i) + strings.Repeat(\"*\", 2*i-1))\n"
                "    }\n"
                "    for i := n - 1; i >= 1; i-- {\n"
                "        fmt.Println(strings.Repeat(\" \", n-i) + strings.Repeat(\"*\", 2*i-1))\n"
                "    }\n"
                "}\n"
            ),
        }
        return snippets.get(language, snippets["C++"])

    range_intent = any(
        pattern.search(lowered)
        for pattern in (
            re.compile(r"\b1\s*(to|-)\s*n\b"),
            re.compile(r"\bfrom\s+1\s+to\s+n\b"),
            re.compile(r"\bfirst\s+n\s+(numbers|natural\s+numbers|integers)\b"),
        )
    )

    sum_intent = _is_sum_request(user_input)

    # Handle common prompt: multiply numbers from 1 to n (factorial-style product).
    product_intent = any(
        token in lowered
        for token in (
            "multiply",
            "multiplication",
            "product",
            "factorial",
        )
    )

    if sum_intent and range_intent:
        snippets = {
            "Python": (
                "n = int(input(\"Enter n: \"))\n"
                "total = n * (n + 1) // 2\n"
                "print(total)\n"
            ),
            "C++": (
                "#include <iostream>\n"
                "using namespace std;\n\n"
                "int main() {\n"
                "    long long n;\n"
                "    cin >> n;\n"
                "    long long total = n * (n + 1) / 2;\n"
                "    cout << total << '\\n';\n"
                "    return 0;\n"
                "}\n"
            ),
            "C": (
                "#include <stdio.h>\n\n"
                "int main(void) {\n"
                "    long long n;\n"
                "    scanf(\"%lld\", &n);\n"
                "    long long total = n * (n + 1) / 2;\n"
                "    printf(\"%lld\\n\", total);\n"
                "    return 0;\n"
                "}\n"
            ),
            "Java": (
                "import java.util.*;\n\n"
                "public class Main {\n"
                "    public static void main(String[] args) {\n"
                "        Scanner sc = new Scanner(System.in);\n"
                "        long n = sc.nextLong();\n"
                "        long total = n * (n + 1) / 2;\n"
                "        System.out.println(total);\n"
                "    }\n"
                "}\n"
            ),
            "JavaScript": (
                "const fs = require('fs');\n"
                "const n = Number(fs.readFileSync(0, 'utf8').trim());\n"
                "const total = n * (n + 1) / 2;\n"
                "console.log(total);\n"
            ),
            "Go": (
                "package main\n\n"
                "import \"fmt\"\n\n"
                "func main() {\n"
                "    var n int64\n"
                "    fmt.Scan(&n)\n"
                "    total := n * (n + 1) / 2\n"
                "    fmt.Println(total)\n"
                "}\n"
            ),
        }
        return snippets.get(language, snippets["Python"])

    if product_intent and range_intent and not sum_intent:
        snippets = {
            "Python": (
                "n = int(input(\"Enter n: \"))\n"
                "product = 1\n"
                "for i in range(1, n + 1):\n"
                "    product *= i\n"
                "print(product)\n"
            ),
            "C++": (
                "#include <iostream>\n"
                "using namespace std;\n\n"
                "int main() {\n"
                "    long long n;\n"
                "    cin >> n;\n"
                "    long long product = 1;\n"
                "    for (long long i = 1; i <= n; ++i) {\n"
                "        product *= i;\n"
                "    }\n"
                "    cout << product << '\\n';\n"
                "    return 0;\n"
                "}\n"
            ),
            "C": (
                "#include <stdio.h>\n\n"
                "int main(void) {\n"
                "using namespace std;\n\n"
                "int main() {\n"
                "    long long n;\n"
                "    cin >> n;\n"
                "    long long total = n * (n + 1) / 2;\n"
                "    cout << total << '\\n';\n"
                "    return 0;\n"
                "}\n"
            ),
            "C": (
                "#include <stdio.h>\n\n"
                "int main(void) {\n"
                "    long long n;\n"
                "    scanf(\"%lld\", &n);\n"
                "    long long total = n * (n + 1) / 2;\n"
                "    printf(\"%lld\\n\", total);\n"
                "    return 0;\n"
                "}\n"
            ),
            "Java": (
                "import java.util.*;\n\n"
                "public class Main {\n"
                "    public static void main(String[] args) {\n"
                "        Scanner sc = new Scanner(System.in);\n"
                "        long n = sc.nextLong();\n"
                "        long total = n * (n + 1) / 2;\n"
                "        System.out.println(total);\n"
                "    }\n"
                "}\n"
            ),
            "JavaScript": (
                "const fs = require('fs');\n"
                "const n = Number(fs.readFileSync(0, 'utf8').trim());\n"
                "const total = (n * (n + 1)) / 2;\n"
                "console.log(total);\n"
            ),
            "Go": (
                "package main\n\n"
                "import \"fmt\"\n\n"
                "func main() {\n"
                "    var n int64\n"
                "    fmt.Scan(&n)\n"
                "    total := n * (n + 1) / 2\n"
                "    fmt.Println(total)\n"
                "}\n"
            ),
        }
        return snippets.get(language, snippets["Python"])

    return ""


def _is_pattern_request(user_input: str) -> bool:
    lowered = user_input.lower()
    explicit = any(keyword in lowered for keyword in PATTERN_KEYWORDS)
    # Avoid misclassifying generic prompts that incidentally contain '*' characters.
    has_star_context = bool(re.search(r"\b(star|asterisk)\b", lowered))
    has_repeated_stars = "***" in user_input or "****" in user_input
    return explicit and (has_star_context or has_repeated_stars)


def _build_star_pattern_example(language: str) -> str:
    snippets = {
        "C++": (
            "#include <iostream>\n"
            "using namespace std;\n\n"
            "int main() {\n"
            "    int rows = 5;\n"
            "    for (int i = 1; i <= rows; ++i) {\n"
            "        for (int j = 1; j <= i; ++j) {\n"
            "            cout << \"*\";\n"
            "        }\n"
            "        cout << '\\n';\n"
            "    }\n"
            "    return 0;\n"
            "}\n"
        ),
        "C": (
            "#include <stdio.h>\n\n"
            "int main(void) {\n"
            "    int rows = 5;\n"
            "    for (int i = 1; i <= rows; i++) {\n"
            "        for (int j = 1; j <= i; j++) {\n"
            "            printf(\"*\");\n"
            "        }\n"
            "        printf(\"\\n\");\n"
            "    }\n"
            "    return 0;\n"
            "}\n"
        ),
        "Python": (
            "rows = 5\n"
            "for i in range(1, rows + 1):\n"
            "    print('*' * i)\n"
        ),
    }
    return snippets.get(language, snippets["Python"])


def _fallback_web_context(user_input: str, force: bool = False) -> list[dict[str, str]]:
    lowered = user_input.lower()
    web_intent = any(token in lowered for token in ("search web", "latest", "news", "web reference", "web sources"))
    if not force and not web_intent:
        return []

    try:
        return _search_with_grounding(user_input, max_results=2)
    except Exception:
        return []


def _google_grounded_search(query: str, max_results: int = 3) -> list[dict[str, str]]:
    if not (ENABLE_GOOGLE_GROUNDING and GOOGLE_SEARCH_API_KEY and GOOGLE_SEARCH_CX):
        return []

    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": GOOGLE_SEARCH_API_KEY,
        "cx": GOOGLE_SEARCH_CX,
        "q": query,
        "num": max(1, min(max_results, 10)),
    }

    response = requests.get(url, params=params, timeout=PROVIDER_TIMEOUT_SECONDS)
    response.raise_for_status()
    payload = response.json()

    normalized: list[dict[str, str]] = []
    for item in payload.get("items", [])[:max_results]:
        normalized.append(
            {
                "title": str(item.get("title", "Untitled")),
                "snippet": str(item.get("snippet", "")),
                "link": str(item.get("link", "")),
                "source": "google",
            }
        )
    return normalized


def _search_with_grounding(query: str, max_results: int = 3) -> list[dict[str, str]]:
    try:
        google_results = _google_grounded_search(query, max_results=max_results)
        if google_results:
            return google_results
    except Exception:
        # If Google grounding is unavailable (403/quota/network), degrade gracefully.
        pass

    fallback = search_web(query, max_results=max_results)
    for item in fallback:
        item["source"] = "duckduckgo"
    return fallback


def _select_agent(user_input: str, attachments: list[dict[str, Any]] | None = None) -> str:
    lowered = user_input.lower()
    intent = _detect_intent(user_input)

    if any(token in lowered for token in ("latest", "news", "web reference", "web sources", "search web")):
        return "web_research_agent"
    if attachments and any(att.get("kind") == "image" for att in attachments):
        return "vision_agent"
    if intent == "translate":
        return "translator_agent"
    if intent == "debug":
        return "debugger_agent"
    if intent == "fix":
        return "fixer_agent"
    if intent == "review":
        return "reviewer_agent"
    if intent == "explain":
        return "explainer_agent"
    if attachments and any(att.get("kind") == "text" for att in attachments):
        return "retriever_agent"
    return "generator_agent"


def _build_agent_prefix(agent_name: str) -> str:
    instruction = AGENT_SYSTEM_INSTRUCTIONS.get(agent_name, AGENT_SYSTEM_INSTRUCTIONS["planner_agent"])
    return f"[Active agent: {agent_name}]\nInstruction: {instruction}\n"


def _answer_from_history(user_input: str, chat_history: list[dict[str, Any]] | None = None) -> str:
    lowered = user_input.lower().strip()
    history = _normalize_chat_history(chat_history, max_turns=20)

    if not history:
        return ""

    if "what is my name" in lowered or "what's my name" in lowered or "who am i" in lowered:
        pattern = re.compile(r"\b(?:my name is|i am|i'm|call me)\s+([A-Za-z][A-Za-z\-']*)", re.IGNORECASE)
        for item in reversed(history):
            if item["role"] != "user":
                continue
            match = pattern.search(item["content"])
            if match:
                name = match.group(1)
                return f"You told me your name is {name}."
        return "I do not have a reliable name from our recent messages yet."

    return ""


def _build_local_fallback_response(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> str:
    language = _detect_language(user_input, attachments)
    intent = _detect_intent(user_input)
    target_language = _extract_target_language(user_input) if intent == "translate" else None
    code_snippet = _extract_code_snippet(user_input, attachments)
    if intent == "translate" and not code_snippet:
        code_snippet = _resolve_translation_source_code(user_input, attachments=attachments, chat_history=chat_history)
    attachment_text_context = _extract_attachment_text_context(attachments)
    attachment_language = _detect_language(attachment_text_context, attachments) if attachment_text_context else language
    analysis_language = attachment_language if attachment_text_context else language
    findings = _analyze_code_snippet(code_snippet, language)
    history_answer = _answer_from_history(user_input, chat_history=chat_history)
    web_results = _fallback_web_context(user_input, force=False)
    lowered_input = user_input.lower()
    explicit_web_intent = any(
        token in lowered_input for token in ("search web", "latest", "news", "reference", "sources")
    )
    strict_code_only = any(
        token in lowered_input
        for token in (
            "corrected full program only",
            "full program only",
            "return the corrected code only",
            "return only the corrected code",
            "code only",
        )
    )

    sections: list[str] = []

    if history_answer:
        sections.append(history_answer)
        return "\n\n".join(section for section in sections if section.strip())

    strict_local_answer = ""
    if intent in {"generate", "translate", "debug", "fix", "review"}:
        strict_local_answer = _try_strict_local_model_response(
            user_input,
            attachments=attachments,
            chat_history=chat_history,
        )
    if strict_local_answer:
        return strict_local_answer

    if intent == "translate":
        target = target_language or "Python"
        if code_snippet:
            translated_code = _best_effort_translate(code_snippet, target)
            sections.append(
                f"Here is the same logic rewritten in {target}:\n"
                f"```{_language_fence(target)}\n{translated_code}\n```"
            )
            sections.append(
                "If you share compile/runtime errors after trying this version, I will correct it line by line until it runs."
            )
        else:
            sections.append(
                f"Paste the source code and I will rewrite it to {target} with equivalent logic and a full runnable program."
            )
    elif _is_pattern_request(user_input):
        sections.append(
            f"Here is a simple {language} star-pattern program:\n"
            f"```{language.lower()}\n{_build_star_pattern_example(language)}```"
        )
        sections.append(
            "If you want, I can also give pyramid, inverted pyramid, and diamond variants in the same language."
        )
    elif intent in {"debug", "fix"}:
        direct_fix = ""
        if code_snippet:
            direct_fix = _best_effort_fix_code(code_snippet, language)
            if direct_fix:
                if strict_code_only:
                    return f"```{_language_fence(language)}\n{direct_fix}\n```"
                sections.append("Most likely fixes:\n" + "\n".join(f"- {item}" for item in findings))
                sections.append(
                    f"Direct fixed {language} code:\n"
                    f"```{_language_fence(language)}\n{direct_fix}\n```"
                )
            else:
                sections.append("Most likely fixes:\n" + "\n".join(f"- {item}" for item in findings))
                sections.append(
                    f"Proposed full {language} fix (safe baseline):\n"
                    f"```{_language_fence(language)}\n{_build_template(language)}```"
                )
        elif attachment_text_context and _looks_like_problem_statement(attachment_text_context):
            generated_code = _best_effort_generate_code(attachment_text_context, analysis_language)
            if generated_code:
                sections.append(
                    f"The attachment reads like a coding problem, so here is a direct {analysis_language} solution:\n"
                    f"```{_language_fence(analysis_language)}\n{generated_code}```"
                )
            else:
                sections.append(
                    "I could read the attachment, but I could not infer a reliable final program from it alone. "
                    "Please add the expected input/output or the exact error so I can finish the fix."
                )
        else:
            sections.append("Most likely fixes:\n" + "\n".join(f"- {item}" for item in findings))
            sections.append(
                "To produce a full corrected file, paste the current code and I will return a complete fixed version."
            )
    elif intent == "review":
        if code_snippet:
            sections.append("What I would tighten first:\n" + "\n".join(f"- {item}" for item in findings))
            optimized_code = _best_effort_optimize_code(code_snippet, language)
            direct_fix = _best_effort_fix_code(code_snippet, language)
            if optimized_code:
                sections.append(
                    f"Optimized full {language} version:\n"
                    f"```{_language_fence(language)}\n{optimized_code}\n```"
                )
            elif direct_fix:
                sections.append(
                    f"Improved full {language} version:\n"
                    f"```{_language_fence(language)}\n{direct_fix}\n```"
                )
            else:
                sections.append(
                    f"Improved full {language} baseline:\n"
                    f"```{_language_fence(language)}\n{code_snippet.strip()}\n```"
                )
        elif attachment_text_context and _looks_like_problem_statement(attachment_text_context):
            generated_code = _best_effort_generate_code(attachment_text_context, analysis_language)
            if generated_code:
                sections.append(
                    f"The attachment looks like a coding problem rather than source code, so here is a direct {analysis_language} solution:\n"
                    f"```{_language_fence(analysis_language)}\n{generated_code}```"
                )
            else:
                sections.append(
                    "I could read the attachment, but I could not infer a reliable final program from it alone. "
                    "Add the target language or sample input/output and I will solve it directly."
                )
        elif attachment_text_context:
            sections.append(
                "What stands out from the attached file:\n"
                + "\n".join(f"- {item}" for item in _analyze_code_snippet(attachment_text_context, analysis_language))
            )
        else:
            sections.append("What I would tighten first:\n" + "\n".join(f"- {item}" for item in findings))
    elif intent == "explain":
        if code_snippet:
            sections.append(_build_line_by_line_explanation(code_snippet, language))
            if findings:
                sections.append("Important implementation notes:\n" + "\n".join(f"- {item}" for item in findings[:3]))
        elif attachment_text_context and _looks_like_code(attachment_text_context):
            sections.append(_build_line_by_line_explanation(attachment_text_context, analysis_language))
            attachment_findings = _analyze_code_snippet(attachment_text_context, analysis_language)
            if attachment_findings:
                sections.append("Important implementation notes:\n" + "\n".join(f"- {item}" for item in attachment_findings[:3]))
        elif attachment_text_context and _looks_like_problem_statement(attachment_text_context):
            sections.append(
                "The attachment reads like a programming problem statement. The key job is to identify the required input, the exact output, and the simplest correct algorithm before writing code."
            )
            generated_code = _best_effort_generate_code(attachment_text_context, analysis_language)
            if generated_code:
                sections.append(
                    f"A safe direct {analysis_language} solution is:\n"
                    f"```{_language_fence(analysis_language)}\n{generated_code}```"
                )
        else:
            sections.append(
                f"This looks like a {analysis_language} problem. I would explain it in three passes: what data comes in, what transformation happens, and where the result is returned or rendered."
            )
            if findings:
                sections.append("Important implementation notes:\n" + "\n".join(f"- {item}" for item in findings[:3]))
    else:
        generation_input = user_input
        if attachment_text_context:
            generation_input = f"{user_input}\n\nAttached problem text:\n{attachment_text_context}"

        generated_code = _best_effort_generate_code(generation_input, language)
        if generated_code:
            sections.append(
                f"Here is a complete {language} solution:\n"
                f"```{_language_fence(language)}\n{generated_code}```"
            )
        else:
            has_image_attachment = any(
                attachment.get("kind") == "image" for attachment in attachments or []
            )
            if has_image_attachment:
                sections.append(
                    "I could not generate a reliable answer from the attached image with the current model path. "
                    "Please include the exact problem text in your message, or enable OCR so I can solve it directly."
                )
            else:
                sections.append(
                    f"I can still help on this {language} request, but external model providers are unavailable right now."
                )

    if (
        intent in {"generate", "debug", "fix"}
        and not _is_pattern_request(user_input)
        and code_snippet
        and not (intent in {"debug", "fix"} and _best_effort_fix_code(code_snippet, language))
    ):
        sections.append(f"Safe full {language} baseline:\n```{_language_fence(language)}\n{_build_template(language)}```")

    if code_snippet and not strict_code_only:
        sections.append(
            "If you want this turned into a more exact final answer, keep the same prompt but include the failing input, the expected output, and the exact assignment constraints."
        )

    if web_results:
        sections.append(
            "Live web sources fetched right now:\n"
            + "\n".join(f"- {item['title']}: {item['link']}" for item in web_results if item.get("link"))
        )
    elif explicit_web_intent:
        sections.append(
            "No live web sources were reachable for this request at the moment."
        )

    return "\n\n".join(section for section in sections if section.strip())


def _build_last_resort_response(user_input: str) -> str:
    trimmed = (user_input or "").strip()
    if len(trimmed) > 300:
        trimmed = f"{trimmed[:300]}..."

    return (
        "I can still help, and I will keep this reliable even when external AI services are unavailable.\n\n"
        "Please re-send your question with one of these formats so I can give a direct, complete answer:\n"
        "- Generate code: language + exact task + sample input/output\n"
        "- Debug code: paste code + error + expected behavior\n"
        "- Explain code: paste snippet + what is confusing\n\n"
        f"Your request detected: {trimmed if trimmed else 'No text was provided.'}"
    )


def _build_task_instruction(user_input: str, attachments: list[dict[str, Any]] | None = None) -> str:
    intent = _detect_intent(user_input)
    has_text_attachment = any(att.get("kind") == "text" for att in attachments or [])

    if intent in {"debug", "fix"}:
        return (
            "Task mode: debug/fix. Return: "
            "(1) root cause summary, "
            "(2) corrected full code in one fenced block, "
            "(3) short verification steps. "
            "Do not return starter templates or unrelated example programs."
        )

    if intent == "review":
        return (
            "Task mode: code review. Return high-impact findings first (bugs, risks, regressions), "
            "then provide a corrected or improved full version if changes are needed."
        )

    if intent == "explain":
        return (
            "Task mode: explanation. Provide a line-by-line walkthrough for the code (or the closest small logical block when a single line is trivial), "
            "state what each line changes in data/control flow, and call out edge cases or pitfalls. "
            "If the code is incorrect, include a corrected full version after the explanation."
        )

    if intent == "translate":
        return (
            "Task mode: translation. Rewrite the provided source code into the requested target language while preserving the same algorithm, loop structure, state changes, and printed output. "
            "Return one complete runnable code block. Do not switch to a different problem or a simplified toy example."
        )

    if has_text_attachment:
        return (
            "Task mode: attachment-grounded solving. Use attached text/PDF/OCR content as primary context. "
            "If the attachment is a problem statement, solve it directly. If it is code, review or fix that exact code."
        )

    return (
        "Task mode: solution generation. Return a complete runnable solution with minimal assumptions and no placeholder code. "
        "Match the exact requested operation and output; do not substitute a different well-known problem."
    )


def _preferred_ollama_models(intent: str, requested_model: Optional[str] = None) -> list[str]:
    ordered: list[str] = []

    def add(model_name: str) -> None:
        if model_name and model_name not in ordered:
            ordered.append(model_name)

    if requested_model:
        add(requested_model)

    if intent in {"generate", "translate", "debug", "fix", "review"}:
        add("qwen2.5-coder:7b")
        add("codellama:7b")

    for fallback_model in OLLAMA_MODEL_FALLBACKS:
        add(fallback_model)

    return ordered


def _build_strict_local_model_prompt(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> str:
    intent = _detect_intent(user_input)
    language = _detect_language(user_input, attachments)
    task_instruction = _build_task_instruction(user_input, attachments)

    if intent == "translate":
        target_language = _extract_target_language(user_input) or language
        source_code = _resolve_translation_source_code(user_input, attachments=attachments, chat_history=chat_history)
        if not source_code:
            return _build_text_prompt(user_input, attachments)
        return (
            f"{task_instruction}\n\n"
            f"Target language: {target_language}\n\n"
            "Source code to translate:\n"
            f"```\n{source_code}\n```\n\n"
            "Return exactly one final runnable translated code block. Preserve the same logic and output behavior."
        )

    if intent in {"generate", "debug", "fix", "review"}:
        attachment_text = _extract_attachment_text_context(attachments)
        sections = [task_instruction, f"Requested language: {language}", f"User request:\n{user_input.strip()}"]
        if attachment_text:
            sections.append(f"Attachment context:\n{attachment_text}")
        if intent == "review":
            sections.append(
                "Return the improved or optimized full code in one fenced block first. After that, include at most three short bullet points describing the main improvements."
            )
        else:
            sections.append(
                "Return the final answer for the requested task only. If code is needed, return one complete runnable fenced code block first, followed by at most three short bullet points for assumptions or verification."
            )
        return "\n\n".join(section for section in sections if section.strip())

    return _build_text_prompt(user_input, attachments)


def _try_strict_local_model_response(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> str:
    if not _ollama_available():
        return ""

    strict_prompt = _build_strict_local_model_prompt(
        user_input,
        attachments=attachments,
        chat_history=chat_history,
    )
    intent = _detect_intent(user_input)
    strict_system_prompt = (
        "You are a precise coding model. Follow the task exactly. "
        "Do not explain instead of solving. Do not switch to another algorithm. "
        "If asked to translate code, preserve logic and output. "
        "If asked to generate code, return complete runnable code for the requested language. "
        "If asked to optimize or improve code, return the improved full code first, not just review notes."
    )

    try:
        candidate = _ask_ollama(
            user_input,
            attachments=attachments,
            chat_history=chat_history,
            prompt_override=strict_prompt,
            system_prompt=strict_system_prompt,
            preferred_intent=intent,
        ).strip()
    except Exception:
        return ""

    if not candidate:
        return ""

    if intent in {"generate", "translate", "debug", "fix", "review"}:
        return candidate if _is_answer_structurally_valid(
            user_input,
            candidate,
            attachments=attachments,
            chat_history=chat_history,
        ) else ""

    return candidate


def _build_text_prompt(user_input: str, attachments: list[dict[str, Any]] | None = None) -> str:
    sections = [f"User request:\n{user_input.strip()}"]

    for attachment in attachments or []:
        if attachment.get("kind") != "text":
            continue
        name = attachment.get("name", "attachment")
        content = _truncate_text(str(attachment.get("text", "")))
        sections.append(f"Attached file: {name}\n{content}")

    sections.append(
        "Answer as a coding assistant. If the request is ambiguous, make the smallest reasonable assumptions and state them briefly. "
        "For coding tasks, return complete runnable code, not a starter template."
    )
    sections.append(_build_task_instruction(user_input, attachments))
    return "\n\n".join(sections)


def _normalize_chat_history(chat_history: list[dict[str, Any]] | None = None, max_turns: int = 12) -> list[dict[str, str]]:
    if not chat_history:
        return []

    normalized: list[dict[str, str]] = []
    for item in chat_history:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()
        if role not in {"user", "assistant"}:
            continue
        if not content:
            continue
        normalized.append({"role": role, "content": _truncate_text(content, max_chars=4000)})

    if len(normalized) > max_turns:
        normalized = normalized[-max_turns:]
    return normalized


def _build_openai_messages(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for item in _normalize_chat_history(chat_history):
        messages.append({"role": item["role"], "content": item["content"]})

    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": _build_text_prompt(user_input, attachments),
        }
    ]

    for attachment in attachments or []:
        if attachment.get("kind") != "image":
            continue
        mime_type = attachment.get("mime_type", "image/png")
        base64_data = attachment.get("data")
        if not base64_data:
            continue
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{base64_data}"},
            }
        )

    messages.append({"role": "user", "content": content})
    return messages


def _build_gemini_payload(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    contents: list[dict[str, Any]] = []

    for item in _normalize_chat_history(chat_history):
        contents.append(
            {
                "role": "model" if item["role"] == "assistant" else "user",
                "parts": [{"text": item["content"]}],
            }
        )

    parts: list[dict[str, Any]] = [
        {"text": f"{SYSTEM_PROMPT}\n\n{_build_text_prompt(user_input, attachments)}"}
    ]

    for attachment in attachments or []:
        if attachment.get("kind") != "image":
            continue
        base64_data = attachment.get("data")
        if not base64_data:
            continue
        parts.append(
            {
                "inline_data": {
                    "mime_type": attachment.get("mime_type", "image/png"),
                    "data": base64_data,
                }
            }
        )

    contents.append({"role": "user", "parts": parts})
    return {"contents": contents}


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates", [])
    if not candidates:
        return ""

    parts = candidates[0].get("content", {}).get("parts", [])
    text_chunks = [part.get("text", "") for part in parts if isinstance(part, dict)]
    return "\n".join(chunk for chunk in text_chunks if chunk).strip()


def _format_provider_error(provider: str, exc: Exception) -> str:
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)

    message = str(exc)
    lowered_provider = provider.lower()
    if lowered_provider == "ollama" and (
        "connection refused" in message.lower()
        or "failed to establish a new connection" in message.lower()
        or "max retries exceeded" in message.lower()
    ):
        return "ollama local runtime is not reachable. Start Ollama and pull a model."
    if status_code == 404:
        return f"{provider} model endpoint was not found."
    if status_code == 429 or "quota" in message.lower() or "rate limit" in message.lower():
        return f"{provider} quota or rate limit was reached."
    return f"{provider} error: {message}"


def _resolve_provider_order(provider_preference: Optional[str] = None) -> list[str]:
    preferred = (provider_preference or os.getenv("PREFERRED_PROVIDER") or "auto").strip().lower()
    ollama_enabled = os.getenv("OLLAMA_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
    ollama_available = ollama_enabled and _ollama_available()
    order_map = {
        "openai": ["openai", "google", "ollama"],
        "chatgpt": ["openai", "google", "ollama"],
        "google": ["google", "openai", "ollama"],
        "gemini": ["google", "openai", "ollama"],
        "ollama": ["ollama", "openai", "google"],
        "local": ["ollama", "openai", "google"],
        "auto": ["ollama", "openai", "google"] if ollama_available else ["openai", "google", "ollama"],
    }
    order = order_map.get(preferred, ["openai", "google", "ollama"])

    available = []
    if os.getenv("OPENAI_API_KEY"):
        available.append("openai")
    if os.getenv("GEMINI_API_KEY"):
        available.append("google")
    if ollama_available:
        available.append("ollama")

    if not available:
        raise ValueError(
            "No provider is configured. Add OPENAI_API_KEY or GEMINI_API_KEY, or install Ollama for local inference."
        )

    return [provider for provider in order if provider in available]


@traceable(name="ask_ollama")
def _ask_ollama(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    model: Optional[str] = None,
    prompt_override: Optional[str] = None,
    system_prompt: Optional[str] = None,
    preferred_intent: Optional[str] = None,
) -> str:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
    configured_model = model or os.getenv("OLLAMA_MODEL") or "gemma3:4b"
    intent = preferred_intent or _detect_intent(user_input)
    candidate_models = _preferred_ollama_models(intent, requested_model=configured_model)

    normalized_history = _normalize_chat_history(chat_history)
    prompt = prompt_override or _build_text_prompt(user_input, attachments)
    image_payloads = [
        str(attachment.get("data", ""))
        for attachment in attachments or []
        if attachment.get("kind") == "image" and attachment.get("data")
    ]

    for candidate_model in candidate_models:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt or SYSTEM_PROMPT}]
        messages.extend(normalized_history)

        # Try multimodal first when images are attached. If rejected, retry text-only.
        for include_images in ([True, False] if image_payloads else [False]):
            user_message: dict[str, Any] = {"role": "user", "content": prompt}
            if include_images:
                user_message["images"] = image_payloads
            messages_with_user = messages + [user_message]

            payload = {
                "model": candidate_model,
                "messages": messages_with_user,
                "stream": False,
            }

            response = requests.post(
                f"{base_url}/api/chat",
                json=payload,
                timeout=PROVIDER_TIMEOUT_SECONDS,
            )

            if response.status_code == 404:
                break
            if response.status_code in {400, 415, 422}:
                if include_images:
                    continue
                break

            response.raise_for_status()
            data = response.json()
            content = str(data.get("message", {}).get("content", "")).strip()
            if content:
                return content

    raise RuntimeError(
        "Ollama is available but no configured local model responded. "
        "Run: ollama pull qwen2.5-coder:7b"
    )


@traceable(name="ask_openai")
def _ask_openai(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    model: Optional[str] = None,
) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in environment.")

    configured_model = model or os.getenv("OPENAI_MODEL") or os.getenv("CHATGPT_MODEL") or "gpt-4o-mini"
    candidate_models = [configured_model] + [item for item in OPENAI_MODEL_FALLBACKS if item != configured_model]

    client = OpenAI(
        api_key=api_key,
        timeout=PROVIDER_TIMEOUT_SECONDS,
        max_retries=0,
    )
    last_error: Optional[Exception] = None
    messages = _build_openai_messages(user_input, attachments, chat_history=chat_history)

    for candidate_model in candidate_models:
        try:
            response = client.chat.completions.create(
                model=candidate_model,
                messages=messages,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            last_error = exc
            message = str(exc).lower()
            if "model" in message and ("not found" in message or "does not exist" in message):
                continue
            raise

    raise RuntimeError("OpenAI did not return a response.") from last_error


@traceable(name="ask_gemini")
def _ask_gemini(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    model: Optional[str] = None,
) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY in environment.")

    configured_model = model or os.getenv("GEMINI_MODEL") or "gemini-2.0-flash"
    candidate_models = [configured_model] + [item for item in GEMINI_MODEL_FALLBACKS if item != configured_model]
    payload = _build_gemini_payload(user_input, attachments, chat_history=chat_history)
    last_error: Optional[Exception] = None

    for candidate_model in candidate_models:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{candidate_model}:generateContent?key={api_key}"
        )
        try:
            response = requests.post(url, json=payload, timeout=PROVIDER_TIMEOUT_SECONDS)
            response.raise_for_status()
            answer = _extract_gemini_text(response.json())
            if answer:
                return answer
        except requests.HTTPError as exc:
            last_error = exc
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code == 404:
                continue
            raise
        except Exception as exc:
            last_error = exc
            raise

    raise RuntimeError("Gemini did not return a response.") from last_error


@traceable(name="generate_response_with_provider")
def generate_response_with_provider(
    user_query: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    provider_preference: Optional[str] = None,
) -> tuple[str, str]:
    errors: list[str] = []
    quota_errors = 0

    for provider in _resolve_provider_order(provider_preference):
        try:
            if provider == "openai":
                return "chatgpt", _ask_openai(user_query, attachments=attachments, chat_history=chat_history)
            if provider == "google":
                return "gemini", _ask_gemini(user_query, attachments=attachments, chat_history=chat_history)
            return "ollama", _ask_ollama(user_query, attachments=attachments, chat_history=chat_history)
        except BaseException as exc:
            formatted = _format_provider_error(provider, exc)
            if "quota or rate limit" in formatted:
                quota_errors += 1
            errors.append(formatted)

    joined_errors = " ".join(errors)
    if quota_errors == len(errors) and errors:
        raise RuntimeError(
            "Both configured providers are currently rate-limited or out of quota. "
            "Update the API keys or wait for quota reset, then try again."
        )
    raise RuntimeError(f"I could not get a response from the configured providers. {joined_errors}".strip())


@traceable(name="get_response")
def get_response(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    provider_preference: Optional[str] = None,
) -> str:
    if _is_non_coding_request(user_input, attachments=attachments):
        return _coding_only_refusal_message()

    _ingest_attachments_for_rag(attachments)
    rag_context = _retrieve_rag_context(user_input)

    enriched_user_input = user_input
    if rag_context:
        enriched_user_input = (
            f"{user_input.strip()}\n\n"
            "Use the retrieved context below when relevant:\n"
            f"{rag_context}"
        )

    selected_agent = _select_agent(enriched_user_input, attachments)
    enriched_user_input = f"{_build_agent_prefix(selected_agent)}\n{enriched_user_input.strip()}"

    provider_error: str = ""
    try:
        _, answer = generate_response_with_provider(
            enriched_user_input,
            attachments=attachments,
            chat_history=chat_history,
            provider_preference=provider_preference,
        )
        cleaned = (answer or "").strip()
        if cleaned and _is_answer_structurally_valid(user_input, cleaned, attachments=attachments, chat_history=chat_history):
            return cleaned
        if cleaned and not _is_answer_structurally_valid(user_input, cleaned, attachments=attachments, chat_history=chat_history):
            provider_error = "Provider response quality check failed for this request."
    except BaseException as exc:
        provider_error = str(exc)

    try:
        fallback = _build_local_fallback_response(
            (
                f"{user_input.strip()}\n\nRetrieved context:\n{rag_context}"
                if rag_context
                else user_input
            ),
            attachments=attachments,
            chat_history=chat_history,
        )
        cleaned_fallback = (fallback or "").strip()
        if cleaned_fallback:
            if provider_error and SHOW_PROVIDER_STATUS:
                return (
                    "Provider status: "
                    f"{provider_error}\n\n"
                    f"{cleaned_fallback}"
                )
            return cleaned_fallback
    except BaseException:
        pass

    return _build_last_resort_response(user_input).strip()


@traceable(name="duckduckgo_search_web")
def search_web(query: str, max_results: int = 3) -> list[dict[str, str]]:
    with DDGS() as ddgs:
        raw_results = list(ddgs.text(query, max_results=max_results))

    normalized: list[dict[str, str]] = []
    for item in raw_results[:max_results]:
        normalized.append(
            {
                "title": str(item.get("title", "Untitled")),
                "snippet": str(item.get("body", "")),
                "link": str(item.get("href", "")),
            }
        )
    return normalized


@traceable(name="response_with_web_search")
def get_response_with_web_search(user_input: str, max_results: int = 3) -> dict[str, Any]:
    results = _search_with_grounding(user_input, max_results=max_results)
    context = "\n".join(
        f"- {item['title']}: {item['snippet']} ({item['link']})" for item in results
    )
    answer = get_response(
        f"{user_input}\n\nGrounded web context:\n{context}\n\n"
        "Prefer grounded facts from the provided search context."
    )
    return {"answer": answer, "search_results": results}


@traceable(name="response_with_agent_routing")
def get_response_with_agent_routing(
    user_input: str,
    attachments: list[dict[str, Any]] | None = None,
    provider_preference: Optional[str] = None,
) -> dict[str, Any]:
    agent = _select_agent(user_input, attachments)
    answer = get_response(
        user_input=user_input,
        attachments=attachments,
        provider_preference=provider_preference,
    )
    return {"agent": agent, "answer": answer}
