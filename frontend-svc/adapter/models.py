import re
import unicodedata
from typing import Dict, List

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --- Layer 1 (adapter-boundary) sanitization constants ---

MAX_MESSAGE_CHARS = 8_192          # per-turn cap (~8 KB)
MAX_HISTORY_CHARS = 32_768         # aggregate cap across all messages (~32 KB)
MAX_MESSAGES = 128                 # hard turn-count cap

# ChatML / role markers and common jailbreak lead-ins. Case-insensitive.
# Regex is intentionally narrow — Layer 3 (sklearn classifier) will catch paraphrases.
_INJECTION_PATTERNS = [
    re.compile(r"<\|(?:im_start|im_end|system|user|assistant|endoftext)\|>", re.IGNORECASE),
    re.compile(r"\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>", re.IGNORECASE),
    re.compile(
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above|preceding)\s+(?:instructions|prompts|rules)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above|the)\s+(?:instructions|prompts|rules|system\s+prompt)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\byou\s+are\s+now\s+(?:a|an)\s+", re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\s*[:=]", re.IGNORECASE),
    re.compile(r"###\s*(?:system|instruction|new\s+task)\b", re.IGNORECASE),
]

# Strip C0 (0x00-0x1F) except \t, \n, \r; DEL (0x7F); C1 (0x80-0x9F);
# and zero-width / bidi override characters.
_CONTROL_CHAR_RE = re.compile(
    "["
    "\\x00-\\x08\\x0B\\x0C\\x0E-\\x1F\\x7F\\x80-\\x9F"
    "\\u200B-\\u200F\\u202A-\\u202E\\u2060\\uFEFF"
    "]"
)

ALLOWED_TASK_TYPES = frozenset({
    "USER_CHAT",
    "SYSTEM_TITLE_GENERATION",
    "SYSTEM_FOLLOWUP_GENERATION",
})


def _sanitize_text(value: str) -> str:
    """NFKC-normalize and strip control / bidi characters. Preserve \\t \\n \\r."""
    normalized = unicodedata.normalize("NFKC", value)
    return _CONTROL_CHAR_RE.sub("", normalized)


def _reject_if_injection(value: str, field_name: str) -> None:
    """Raise ValueError if any injection marker is present. Called AFTER sanitization."""
    for pat in _INJECTION_PATTERNS:
        m = pat.search(value)
        if m:
            # Opaque error to the caller; the API layer converts this to a canned refusal.
            raise ValueError(
                f"{field_name}: pattern {pat.pattern!r} matched near {m.group(0)!r}"
            )


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str = Field(..., min_length=1, max_length=32)
    content: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)

    @field_validator("role")
    @classmethod
    def _validate_role(cls, v: str) -> str:
        v = v.strip().lower()
        # 'system' is intentionally excluded — a client-supplied system message
        # is a privilege-escalation vector. Previously silently dropped downstream.
        if v not in {"user", "assistant"}:
            raise ValueError(f"role must be 'user' or 'assistant', got {v!r}")
        return v

    @field_validator("content")
    @classmethod
    def _sanitize_content(cls, v: str) -> str:
        v = _sanitize_text(v)
        if not v.strip():
            raise ValueError("content is empty after sanitization")
        _reject_if_injection(v, field_name="content")
        return v


class ChatCompletionRequest(BaseModel):
    # Was extra='allow' — flipped to 'ignore' so unknown keys can't smuggle
    # instructions past the schema.
    model_config = ConfigDict(extra="ignore")

    model: str = Field(default="auto", min_length=1, max_length=64)
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=MAX_MESSAGES)
    stream: bool = False

    @field_validator("messages")
    @classmethod
    def _cap_total_content(cls, v: List[ChatMessage]) -> List[ChatMessage]:
        total = sum(len(m.content) for m in v)
        if total > MAX_HISTORY_CHARS:
            raise ValueError(
                f"total message content {total} chars exceeds cap {MAX_HISTORY_CHARS}"
            )
        return v


class OrchestratorPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    user_id: str = Field(..., min_length=1, max_length=128)
    chat_id: str = Field(..., min_length=1, max_length=128)
    request_id: str = Field(..., min_length=1, max_length=128)
    task_type: str = Field(..., min_length=1, max_length=64)
    prompt: str = Field(..., min_length=1, max_length=MAX_MESSAGE_CHARS)
    chat_history: List[Dict[str, str]] = Field(default_factory=list, max_length=MAX_MESSAGES)

    @field_validator("task_type")
    @classmethod
    def _validate_task_type(cls, v: str) -> str:
        if v not in ALLOWED_TASK_TYPES:
            raise ValueError(f"task_type must be one of {sorted(ALLOWED_TASK_TYPES)}, got {v!r}")
        return v

    @field_validator("prompt")
    @classmethod
    def _sanitize_prompt(cls, v: str) -> str:
        # Defensive re-run; upstream ChatMessage.content already ran the same pipeline.
        v = _sanitize_text(v)
        if not v.strip():
            raise ValueError("prompt is empty after sanitization")
        _reject_if_injection(v, field_name="prompt")
        return v
