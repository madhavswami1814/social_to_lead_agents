"""
agent/state.py
Defines the shared state object that flows through the LangGraph nodes.
"""

from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Shared state for the Social-to-Lead Agentic Workflow.

    Fields:
        messages       : Full conversation history (auto-appended via add_messages).
        intent         : Classified intent of the latest user message.
        awaiting_field : Which lead field we're currently waiting for ("none",
                         "name", "email", "platform", "done").
        lead_name      : Collected lead name.
        lead_email     : Collected lead email.
        lead_platform  : Collected creator platform.
        lead_captured  : Whether the lead was successfully captured.
        rag_context    : The knowledge-base context retrieved for the last query.
    """
    messages: Annotated[list, add_messages]
    intent: str
    awaiting_field: str
    lead_name: str
    lead_email: str
    lead_platform: str
    lead_captured: bool
    rag_context: str
