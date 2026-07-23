"""
Pydantic models and task-type constants for the Orchestrator Service.
"""

from typing import List

from pydantic import BaseModel, Field


class TaskType:
    USER_CHAT = "USER_CHAT"
    SYSTEM_TITLE_GENERATION = "SYSTEM_TITLE_GENERATION"
    SYSTEM_FOLLOWUP_GENERATION = "SYSTEM_FOLLOWUP_GENERATION"


class ChatMessage(BaseModel):
    role: str
    content: str


class UserQuery(BaseModel):
    prompt: str = Field(..., min_length=1)
    chat_history: List[ChatMessage] = []
    user_id: str = ""
    chat_id: str = ""
    task_type: str = TaskType.USER_CHAT
