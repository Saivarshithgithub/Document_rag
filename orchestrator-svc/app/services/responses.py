"""
Canned conversational responses keyed by classifier label.

Greeting-family intents (greeting/thanks/farewell/how_are_you/identity) return
a fixed string, short-circuiting before any KB or inference call. Meta-conversational
and task intents have no canned response — they route through the regular pipeline.
"""

from services.classifiers import Classifier

REFUSAL = "I don't know based on the provided information."

_CANNED_RESPONSES: dict[str, str] = {
    Classifier.GREETING:    "Hello! I'm Document RAG, your document assistant. How can I help you today?",
    Classifier.THANKS:      "You're welcome! Is there anything else I can help you with?",
    Classifier.FAREWELL:    "Goodbye! Feel free to come back anytime.",
    Classifier.HOW_ARE_YOU: "I'm doing well, thanks for asking! What can I help you with?",
    Classifier.IDENTITY:    "I'm Document RAG, your document assistant. Ask me anything about your product documentation.",
}


def canned_response_for(label: str) -> str | None:
    """Returns the canned response for greeting-family labels, or None for others."""
    return _CANNED_RESPONSES.get(label)
