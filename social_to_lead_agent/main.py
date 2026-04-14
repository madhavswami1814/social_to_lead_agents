"""
main.py
Entry point for the AutoStream Social-to-Lead AI Agent.

Run:
    python main.py

The agent maintains full conversation memory via LangGraph's MemorySaver
checkpointer, persisting state across all turns of a session.
"""

import sys
import uuid
import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from pathlib import Path
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from agent.graph import build_graph
from rag.retriever import KnowledgeRetriever

# Load .env from project root — works from any working directory
load_dotenv(dotenv_path=Path(__file__).parent / '.env', override=True)


# ── ANSI colour helpers (graceful fallback on Windows) ──────────────────────────
try:
    import colorama
    colorama.init()
    GREEN  = "\033[92m"
    CYAN   = "\033[96m"
    YELLOW = "\033[93m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"
except ImportError:
    GREEN = CYAN = YELLOW = BOLD = RESET = ""


def print_banner():
    print(f"\n{BOLD}{CYAN}{'═' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  🤖  AutoStream AI Agent — Social-to-Lead Workflow{RESET}")
    print(f"{BOLD}{CYAN}      Powered by LangGraph + RAG + Intent Detection{RESET}")
    print(f"{BOLD}{CYAN}{'═' * 60}{RESET}")
    print(f"{YELLOW}  Type 'quit' or 'exit' to end the conversation.{RESET}\n")


def get_last_ai_message(messages: list) -> str | None:
    """Return the content of the most recent AIMessage, or None."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return msg.content
    return None


def main():
    print_banner()

    # Pre-warm the RAG retriever so model loads cleanly before chat starts
    KnowledgeRetriever()

    # Build and compile the graph with in-memory checkpointing
    memory = MemorySaver()
    graph = build_graph().compile(checkpointer=memory)

    # Unique thread ID — all turns in this session share the same thread
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # Default initial state values
    initial_extra = {
        "intent": "none",
        "awaiting_field": "none",
        "lead_name": "",
        "lead_email": "",
        "lead_platform": "",
        "lead_captured": False,
        "rag_context": "",
    }

    while True:
        try:
            user_input = input(f"{GREEN}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            sys.exit(0)

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q", "bye"):
            print(f"\n{CYAN}Agent:{RESET} Thanks for chatting with AutoStream! Goodbye 👋\n")
            break

        # Invoke the graph with the new human message
        try:
            result = graph.invoke(
                {"messages": [HumanMessage(content=user_input)], **initial_extra},
                config=config,
            )
        except Exception as exc:
            print(f"\n{YELLOW}[Error] {exc}{RESET}\n")
            print("Make sure your API key is set correctly in the .env file.")
            sys.exit(1)

        # After first invocation, extra fields come from checkpointed state
        initial_extra = {}

        # Display the agent's reply
        reply = get_last_ai_message(result["messages"])
        if reply:
            # Strip markdown bold markers for plain terminal display
            display_reply = reply.replace("**", "")
            print(f"\n{CYAN}Agent:{RESET} {display_reply}\n")

        # Show a separator after lead capture for clarity
        if result.get("lead_captured"):
            print(f"{YELLOW}{'─' * 60}{RESET}")
            print(f"{YELLOW}  ✅  Lead successfully written to CRM (mock).{RESET}")
            print(f"{YELLOW}{'─' * 60}{RESET}\n")


if __name__ == "__main__":
    main()