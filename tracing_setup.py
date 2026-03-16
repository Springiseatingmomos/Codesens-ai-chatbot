import os

from dotenv import load_dotenv


def _load_streamlit_secrets_into_env() -> None:
    """Mirror top-level Streamlit secrets into os.environ for cloud deployments."""
    try:
        import streamlit as st
    except Exception:
        return

    try:
        items = st.secrets.items()
    except Exception:
        return

    for key, value in items:
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))


def load_runtime_environment() -> None:
    """Load local .env and Streamlit secrets into a single runtime environment."""
    load_dotenv(override=False)
    _load_streamlit_secrets_into_env()


def configure_langsmith_tracing() -> None:
    """Enable LangSmith/LangChain tracing in a single place for all modules."""
    load_runtime_environment()

    tracing_enabled = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in {"1", "true", "yes", "on"}
    if not tracing_enabled:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return

    # Required by LangChain for LangSmith-backed tracing.
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"

    # Support either key name and mirror to both for compatibility.
    langsmith_key = os.getenv("LANGSMITH_API_KEY")
    langchain_key = os.getenv("LANGCHAIN_API_KEY")
    key = langchain_key or langsmith_key
    if key:
        os.environ["LANGCHAIN_API_KEY"] = key
        os.environ["LANGSMITH_API_KEY"] = key

    # Mirror optional endpoint/project vars when only one naming scheme is present.
    endpoint = os.getenv("LANGCHAIN_ENDPOINT") or os.getenv("LANGSMITH_ENDPOINT")
    if endpoint:
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint
        os.environ["LANGSMITH_ENDPOINT"] = endpoint

    project = os.getenv("LANGCHAIN_PROJECT") or os.getenv("LANGSMITH_PROJECT")
    if project:
        os.environ["LANGCHAIN_PROJECT"] = project
        os.environ["LANGSMITH_PROJECT"] = project
