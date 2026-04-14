"""
agent/graph.py
Social-to-Lead Agentic Workflow implemented with LangGraph.

Graph topology
──────────────
  START
    │
    ▼
[classify_intent] ──► conditional route ──┬──► [handle_greeting]  ──► END
                                           ├──► [rag_respond]      ──► END
                                           ├──► [start_lead]       ──► END
                                           └──► [collect_field] ──┬──► [capture_lead] ──► END
                                                                   └──► END  (awaiting next input)

State persists across turns via LangGraph's MemorySaver checkpointer,
giving the agent memory over a full multi-turn conversation.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from agent.llm_provider import get_llm
from agent.state import AgentState
from agent.tools import mock_lead_capture
from rag.retriever import KnowledgeRetriever

# ── Module-level singletons (initialised once, reused across invocations) ──────
_llm = None
_retriever = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_llm()
    return _llm


def _get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = KnowledgeRetriever()
    return _retriever


# ── System prompt ───────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are Alex, a friendly and knowledgeable AI sales assistant for AutoStream.

AutoStream is a SaaS product that provides automated video editing tools for content creators.

Your responsibilities:
- Answer questions about AutoStream's features, pricing, and policies honestly.
- Detect when a user is genuinely interested in signing up (high-intent).
- Collect lead information (name, email, platform) when the user is ready.
- Be conversational, concise, and helpful. Avoid unnecessary filler phrases.

Important rules:
- Only use information from the knowledge base provided; do not invent details.
- Never ask for lead information unless the user shows clear purchase intent.
- Keep responses short and natural — this is a chat interface."""


# ── Node 1: Classify Intent ─────────────────────────────────────────────────────
def classify_intent(state: AgentState) -> dict:
    """
    Classify the intent of the latest user message.
    Skips classification when we are already mid-collection (awaiting a field).
    """
    # If we're collecting lead info, preserve current intent and skip LLM call
    awaiting = state.get("awaiting_field", "none")
    if awaiting not in ("none", "", None):
        return {}  # No state changes — route() will handle it

    last_message = state["messages"][-1].content.strip()

    prompt = f"""Classify the intent of the user's message into exactly ONE of these categories:

1. "greeting"       — casual hello, how are you, thanks, or small talk
2. "product_inquiry"— asking about features, pricing, plans, refunds, support
3. "high_intent"    — clearly wants to sign up, try the product, get started, or purchase

User message: "{last_message}"

Rules:
- Reply with ONLY the category word, nothing else.
- If unsure, default to "product_inquiry".
"""

    response = _get_llm().invoke([HumanMessage(content=prompt)])
    intent = response.content.strip().lower().strip('"').strip("'")

    # Sanitise — only accept known values
    if intent not in ("greeting", "product_inquiry", "high_intent"):
        intent = "product_inquiry"

    return {"intent": intent}


# ── Edge function: Route after classify_intent ──────────────────────────────────
def route(state: AgentState) -> str:
    """
    Decide which node to visit next based on current state.
    Priority: lead collection in progress > intent-based routing.
    """
    awaiting = state.get("awaiting_field", "none")

    # Mid-collection — continue gathering fields
    if awaiting not in ("none", "", None):
        return "collect_field"

    intent = state.get("intent", "product_inquiry")

    if intent == "greeting":
        return "handle_greeting"
    elif intent == "high_intent":
        return "start_lead"
    else:
        return "rag_respond"


# ── Node 2: Handle Greeting ─────────────────────────────────────────────────────
def handle_greeting(state: AgentState) -> dict:
    """Respond warmly to casual greetings using full conversation context."""
    messages_for_llm = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])
    response = _get_llm().invoke(messages_for_llm)
    return {"messages": [AIMessage(content=response.content)]}


# ── Node 3: RAG Respond ─────────────────────────────────────────────────────────
def rag_respond(state: AgentState) -> dict:
    """
    Retrieve relevant knowledge-base chunks and generate a grounded answer.
    This is the core RAG node.
    """
    last_message = state["messages"][-1].content.strip()

    # Retrieve top-3 relevant chunks via semantic similarity
    context = _get_retriever().retrieve(last_message, top_k=3)

    rag_system = (
        SYSTEM_PROMPT
        + f"""

──────────────────────────────────────
KNOWLEDGE BASE (use ONLY this to answer):
{context}
──────────────────────────────────────

If the answer is not in the knowledge base, say so honestly.
Do NOT invent pricing, features, or policies."""
    )

    messages_for_llm = [SystemMessage(content=rag_system)] + list(state["messages"])
    response = _get_llm().invoke(messages_for_llm)

    return {
        "messages": [AIMessage(content=response.content)],
        "rag_context": context,
    }


# ── Node 4: Start Lead Collection ──────────────────────────────────────────────
def start_lead(state: AgentState) -> dict:
    """
    Triggered when the user shows high intent.
    Begins the sequential lead-info collection flow.
    """
    reply = (
        "That's awesome — let's get you set up with AutoStream Pro! 🚀\n\n"
        "I just need three quick details.\n\n"
        "**What's your full name?**"
    )
    return {
        "messages": [AIMessage(content=reply)],
        "awaiting_field": "name",
    }


# ── Node 5: Collect Lead Fields ─────────────────────────────────────────────────
def collect_field(state: AgentState) -> dict:
    """
    Multi-turn field collector.  Transitions:
      none → name → email → platform → done  →  (captured by capture_lead node)
    """
    awaiting = state.get("awaiting_field")
    user_input = state["messages"][-1].content.strip()

    if awaiting == "name":
        # Accept the name and ask for email
        return {
            "messages": [
                AIMessage(
                    content=f"Nice to meet you, **{user_input}**! 👋\n\n"
                    "**What's your email address?**"
                )
            ],
            "lead_name": user_input,
            "awaiting_field": "email",
        }

    elif awaiting == "email":
        # Basic email validation
        if "@" not in user_input or "." not in user_input.split("@")[-1]:
            return {
                "messages": [
                    AIMessage(
                        content="That doesn't look like a valid email address. "
                        "Could you double-check and re-enter it?"
                    )
                ],
                "awaiting_field": "email",  # stay on email
            }
        return {
            "messages": [
                AIMessage(
                    content="Got it! ✅\n\n"
                    "**Which platform do you primarily create content on?**\n"
                    "(e.g. YouTube, Instagram, TikTok, LinkedIn…)"
                )
            ],
            "lead_email": user_input,
            "awaiting_field": "platform",
        }

    elif awaiting == "platform":
        # All fields collected — signal ready to capture
        return {
            "messages": [
                AIMessage(content="Perfect! Setting everything up for you… ⚙️")
            ],
            "lead_platform": user_input,
            "awaiting_field": "done",
        }

    # Fallback — shouldn't normally reach here
    return {}


# ── Edge function: After collect_field ─────────────────────────────────────────
def check_collection_complete(state: AgentState) -> str:
    """Route to capture_lead once all fields are collected."""
    return "capture" if state.get("awaiting_field") == "done" else "continue"


# ── Node 6: Capture Lead ────────────────────────────────────────────────────────
def capture_lead_node(state: AgentState) -> dict:
    """
    Calls the mock_lead_capture tool and confirms to the user.
    Tool is ONLY triggered here — never prematurely.
    """
    name = state.get("lead_name", "")
    email = state.get("lead_email", "")
    platform = state.get("lead_platform", "")

    # ── TOOL EXECUTION ──
    mock_lead_capture(name, email, platform)

    confirmation = (
        f"🎉 **You're all set, {name}!**\n\n"
        f"Here's a summary of what we've captured:\n"
        f"- 📧 **Email:** {email}\n"
        f"- 🎬 **Platform:** {platform}\n"
        f"- 📦 **Plan:** AutoStream Pro ($79/month)\n\n"
        f"Our team will reach out to **{email}** within 24 hours to activate your account.\n\n"
        "Is there anything else I can help you with? 😊"
    )

    return {
        "messages": [AIMessage(content=confirmation)],
        "lead_captured": True,
        "awaiting_field": "none",  # Reset so the agent can continue normally
    }


# ── Graph Builder ───────────────────────────────────────────────────────────────
def build_graph() -> StateGraph:
    """
    Assemble the LangGraph StateGraph.

    Returns an uncompiled StateGraph — call .compile(checkpointer=memory)
    in main.py to attach persistent memory.
    """
    g = StateGraph(AgentState)

    # Register nodes
    g.add_node("classify_intent", classify_intent)
    g.add_node("handle_greeting", handle_greeting)
    g.add_node("rag_respond", rag_respond)
    g.add_node("start_lead", start_lead)
    g.add_node("collect_field", collect_field)
    g.add_node("capture_lead", capture_lead_node)

    # Entry point
    g.set_entry_point("classify_intent")

    # classify_intent → conditional route
    g.add_conditional_edges(
        "classify_intent",
        route,
        {
            "handle_greeting": "handle_greeting",
            "rag_respond": "rag_respond",
            "start_lead": "start_lead",
            "collect_field": "collect_field",
        },
    )

    # Terminal edges
    g.add_edge("handle_greeting", END)
    g.add_edge("rag_respond", END)
    g.add_edge("start_lead", END)

    # collect_field → either wait for next input OR trigger lead capture
    g.add_conditional_edges(
        "collect_field",
        check_collection_complete,
        {
            "capture": "capture_lead",
            "continue": END,
        },
    )

    g.add_edge("capture_lead", END)

    return g
