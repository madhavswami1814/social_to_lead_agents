# 🤖 AutoStream Social-to-Lead AI Agent

> **Assignment:** Machine Learning Intern — ServiceHive  
> **Project Title:** Social-to-Lead Agentic Workflow  
> **Stack:** Python · LangGraph · RAG · Sentence-Transformers · Gemini 1.5 Flash

---

## 📋 Table of Contents
1. [Quick Start](#quick-start)
2. [Project Structure](#project-structure)
3. [Architecture Explanation](#architecture-explanation)
4. [WhatsApp Deployment via Webhooks](#whatsapp-deployment-via-webhooks)
5. [Demo Walkthrough](#demo-walkthrough)
6. [Evaluation Checklist](#evaluation-checklist)

---

## ⚡ Quick Start

### 1 — Clone & install dependencies
```bash
git clone <your-repo-url>
cd social_to_lead_agent

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> **Note:** On first run, `sentence-transformers` downloads the ~22 MB `all-MiniLM-L6-v2` model. Requires an internet connection.

### 2 — Set your API key
```bash
cp .env.example .env
```
Edit `.env` and paste your **Google Gemini** API key (free at [aistudio.google.com](https://aistudio.google.com/app/apikey)):
```
LLM_PROVIDER=gemini
GOOGLE_API_KEY=AIza...
```

*Alternatively use OpenAI or Anthropic — see `.env.example`.*

### 3 — Run the agent
```bash
python main.py
```

---

## 📁 Project Structure
```
social_to_lead_agent/
├── main.py                        # CLI entry point with MemorySaver
├── agent/
│   ├── graph.py                   # LangGraph nodes + edges
│   ├── state.py                   # Shared TypedDict state
│   ├── tools.py                   # mock_lead_capture() tool
│   └── llm_provider.py            # Gemini / OpenAI / Anthropic factory
├── rag/
│   └── retriever.py               # Semantic RAG with sentence-transformers
├── knowledge_base/
│   └── autostream_kb.json         # AutoStream pricing, features & policies
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🏗️ Architecture Explanation

### Why LangGraph?
LangGraph was chosen over a plain LangChain chain because the lead-qualification workflow is **stateful and multi-path** — the agent must remember whether it is mid-collection, what fields it has gathered, and whether a lead has already been captured. LangGraph's `StateGraph` makes these transitions explicit and auditable, and its `MemorySaver` checkpointer persists the full state across every turn of a conversation without any manual bookkeeping.

### How State is Managed
A single `AgentState` TypedDict travels through every node. Key fields:

| Field | Purpose |
|---|---|
| `messages` | Full conversation history (auto-appended via `add_messages`) |
| `intent` | Latest classified intent (`greeting / product_inquiry / high_intent`) |
| `awaiting_field` | Which lead field we are currently waiting for (`none → name → email → platform → done`) |
| `lead_name/email/platform` | Incrementally populated during collection |
| `lead_captured` | Boolean flag — prevents duplicate tool calls |

### Graph Flow
```
User message
    │
    ▼
[classify_intent]  ← skipped if mid-collection
    │
    ▼ (conditional)
    ├─ greeting    → [handle_greeting]  → reply → END
    ├─ product_inquiry → [rag_respond] → retrieve KB → LLM → END
    ├─ high_intent → [start_lead]       → ask name → END
    └─ mid-collection → [collect_field]
                              │
                        fields done?
                         │         │
                        YES        NO
                         │         │
                   [capture_lead] END (wait for next input)
                         │
                   mock_lead_capture() called
                         │
                        END
```

### RAG Pipeline
The `KnowledgeRetriever` encodes all 8 knowledge-base chunks once using `all-MiniLM-L6-v2` (384-dim sentence embeddings). On each query, the user's message is embedded and dot-product similarity (cosine on unit vectors) ranks chunks. The top-3 chunks are injected into the LLM's system prompt, grounding the answer in factual data.

### Tool Safety
`mock_lead_capture()` is **only** called inside `capture_lead_node`, which is only reachable after `awaiting_field == "done"`. The field-collection nodes enforce sequential ordering: `name → email → platform`. The tool cannot fire prematurely.

---

## 📱 WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp:

### 1. Set up a WhatsApp Business API provider
Use **Meta's Cloud API** (free tier) or a provider like Twilio/360dialog.

### 2. Configure an HTTPS Webhook endpoint
```python
# Example using FastAPI
from fastapi import FastAPI, Request
from main import graph, config  # reuse compiled LangGraph

app = FastAPI()

@app.post("/webhook")
async def whatsapp_webhook(request: Request):
    data = await request.json()
    
    # Parse incoming message from WhatsApp payload
    message_text = data["entry"][0]["changes"][0]["value"]["messages"][0]["body"]
    sender_id    = data["entry"][0]["changes"][0]["value"]["messages"][0]["from"]
    
    # Use sender_id as LangGraph thread_id → per-user memory
    thread_config = {"configurable": {"thread_id": sender_id}}
    
    result = graph.invoke(
        {"messages": [HumanMessage(content=message_text)]},
        config=thread_config
    )
    
    # Extract agent reply and send back via WhatsApp API
    reply = get_last_ai_message(result["messages"])
    send_whatsapp_message(to=sender_id, text=reply)
    
    return {"status": "ok"}
```

### 3. Register the webhook with Meta
- Go to Meta for Developers → WhatsApp → Configuration
- Set your webhook URL and verify token
- Subscribe to the `messages` webhook field

### 4. Thread-per-user memory
Each WhatsApp sender (`from` phone number) maps to a unique LangGraph `thread_id`, giving every user their own isolated conversation history and lead-collection state.

### 5. Deployment options
- **Cloud Run / Railway / Render** — containerise with Docker and deploy the FastAPI app
- **ngrok** — for local testing during development

---

## 🎬 Demo Walkthrough

```
You: Hi!
Agent: Hey there! 👋 I'm Alex, your AutoStream assistant. How can I help you today?

You: What plans do you offer?
Agent: AutoStream has two plans:
  • Basic — $29/month: 10 videos/month, 720p resolution
  • Pro   — $79/month: unlimited videos, 4K resolution, AI captions
  Pro also includes 24/7 support. Which one sounds right for you?

You: I want to try the Pro plan for my YouTube channel.
Agent: That's awesome — let's get you set up! 🚀 What's your full name?

You: Madhav Sharma
Agent: Nice to meet you, Madhav! 👋 What's your email address?

You: madhav@example.com
Agent: Got it! ✅ Which platform do you primarily create content on?

You: YouTube
Agent: Perfect! Setting everything up… ⚙️

═══════════════════════════════════════════════════════
🎯  LEAD CAPTURED SUCCESSFULLY!
   Name     : Madhav Sharma
   Email    : madhav@example.com
   Platform : YouTube
═══════════════════════════════════════════════════════

Agent: 🎉 You're all set, Madhav! Our team will reach out to madhav@example.com within 24 hours.
```

---

## ✅ Evaluation Checklist

| Criterion | Implementation |
|---|---|
| Intent detection | LLM-based classification into 3 categories per turn |
| RAG pipeline | sentence-transformers embeddings + cosine similarity retrieval |
| State management | LangGraph `MemorySaver` checkpointer across 5–6+ turns |
| Tool calling | `mock_lead_capture()` fires only after all 3 fields collected |
| Code clarity | Type-annotated, commented, modular across `agent/` + `rag/` |
| Multi-LLM support | Gemini / OpenAI / Anthropic via env flag |
| WhatsApp deployment | Webhook architecture documented with code example |
