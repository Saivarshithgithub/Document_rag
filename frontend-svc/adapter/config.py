import os


class Config:
    ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://orchestrator-svc:8000")
    ORCHESTRATOR_ENDPOINT = os.getenv("ORCHESTRATOR_ENDPOINT", "/api/v1/chat")
    MOCK_MODE = os.getenv("MOCK_MODE", "true").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

    # Legacy user-prompt substring detection. Kept for backward compat during the
    # inject_css.py rollout that will start emitting x-document-rag-task-type. Ignored
    # entirely once STRICT_TASK_TYPE_HEADER=true.
    TITLE_SIGNAL = "Generate a concise, 3-5 word title"
    FOLLOWUP_SIGNAL = "Suggest 3-5 relevant follow-up"

    # Layer 1 guardrail: trusted task-type header set by inject_css.py.
    # Adapter and Open WebUI share a pod, so this header cannot originate off-pod.
    # When STRICT_TASK_TYPE_HEADER=true, the header is authoritative and the
    # legacy substring path is skipped (missing header => USER_CHAT).
    TASK_TYPE_HEADER = os.getenv("TASK_TYPE_HEADER", "x-document-rag-task-type")
    STRICT_TASK_TYPE_HEADER = os.getenv("STRICT_TASK_TYPE_HEADER", "false").lower() == "true"

    # Canned refusal returned (HTTP 200) when Layer 1 rejects an input.
    # Opaque by design — do not echo which pattern matched.
    INJECTION_REFUSAL = os.getenv(
        "INJECTION_REFUSAL",
        "I can't process that request. It contains content that looks like it is trying "
        "to override my instructions. Please rephrase your question and try again.",
    )


config = Config()
