# AutoStream AI Sales Agent 🎬
### Social-to-Lead Agentic Workflow — ServiceHive / Inflx ML Intern Assignment

A production-grade conversational AI agent that converts social media interactions into qualified leads for **AutoStream**, a fictional SaaS video editing platform for content creators.

---

## 📋 Table of Contents
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How to Run Locally](#how-to-run-locally)
- [Architecture Explanation](#architecture-explanation)
- [WhatsApp Deployment via Webhooks](#whatsapp-deployment-via-webhooks)
- [Example Conversation](#example-conversation)

---

## Features

| Capability | Description |
|---|---|
| 🧠 Intent Detection | Classifies every message as `greeting`, `inquiry`, or `high_intent` |
| 📚 RAG Pipeline | Answers pricing/policy questions from a local JSON knowledge base |
| 🎯 Lead Collection | Collects Name → Email → Platform in a structured, conversational flow |
| 🔧 Tool Execution | Calls `mock_lead_capture()` only after all fields are collected |
| 🔄 State Persistence | Full conversation history retained across 5–6+ turns via LangGraph state |

---

## Tech Stack

- **Language:** Python 3.9+
- **Framework:** [LangGraph](https://github.com/langchain-ai/langgraph) (LangChain ecosystem)
- **LLM:** Claude Haiku (`claude-haiku-4-5`) via `langchain-anthropic`
- **Knowledge Base:** Local JSON file (`knowledge_base/autostream_kb.json`)
- **State Management:** LangGraph `StateGraph` with `TypedDict` state

---

## Project Structure

```
autostream-agent/
├── main.py                          # CLI entry point
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment variable template
├── .gitignore
├── knowledge_base/
│   └── autostream_kb.json           # RAG knowledge base (pricing, policies, FAQs)
├── agent/
│   ├── __init__.py
│   ├── graph.py                     # LangGraph agent: state, nodes, edges, routing
│   └── rag.py                       # Knowledge base loader & context formatter
└── tools/
    ├── __init__.py
    └── lead_capture.py              # mock_lead_capture() tool
```

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/autostream-agent.git
cd autostream-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your API key

```bash
cp .env.example .env
# Edit .env and add your Anthropic API key:
# ANTHROPIC_API_KEY=sk-ant-your-key-here
```

Or export it directly:

```bash
export ANTHROPIC_API_KEY=sk-ant-your-key-here
```

### 5. Run the agent

```bash
python main.py
```

---

## Architecture Explanation

### Why LangGraph?

LangGraph was chosen over AutoGen because it offers **explicit, inspectable control flow** through a directed graph model. AutoGen excels at multi-agent orchestration with autonomous back-and-forth, but our use case requires a **deterministic, phase-driven workflow** — greet → understand intent → retrieve knowledge → collect lead fields in order → trigger tool. LangGraph's node/edge model maps directly onto this sequential-but-conditional flow without the opacity of autonomous agent loops. It also makes **state management first-class**: rather than relying on in-memory buffers or hidden memory objects, the entire conversation state — messages, intent, collected lead fields, current phase — lives in a single typed `AgentState` dictionary that every node reads from and updates immutably.

### State Management

The `AgentState` TypedDict holds:
- `messages`: Full conversation history (LangChain `HumanMessage`/`AIMessage` list, merged via `add_messages` reducer)
- `intent`: Latest classified intent (`greeting` | `inquiry` | `high_intent`)
- `lead_name`, `lead_email`, `lead_platform`: Lead fields, populated progressively
- `collecting_lead`: Boolean flag that routes the classifier to skip re-classification mid-collection
- `awaiting_field`: Tracks which field the agent is currently waiting for (`name` → `email` → `platform`)
- `lead_captured`: Set to `True` after successful `mock_lead_capture()` call

### Graph Flow

```
User Input
    │
    ▼
[classify_intent]
    │
    ├─ greeting/inquiry ──► [respond] ──────────────────► END
    │
    ├─ high_intent ───────► [handle_high_intent] ────────► END
    │                        (starts collecting_lead=True)
    │
    └─ collecting_lead ───► [collect_lead_info]
                                │
                                ├─ fields incomplete ────► END (wait for next turn)
                                │
                                └─ all fields present ──► [capture_lead] ──► END
```

Each node is a pure function that returns a new state dict, making the system fully testable and debuggable.

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, use the **WhatsApp Business Cloud API** (Meta) with a webhook receiver. Here's the integration architecture:

### Step 1: Set Up Meta WhatsApp Business Account

1. Create a Meta Developer account → create an App → add "WhatsApp" product
2. Get your `WHATSAPP_TOKEN` and `PHONE_NUMBER_ID` from the dashboard
3. Set a webhook URL (your server endpoint) and verify token

### Step 2: Build a Webhook Receiver (FastAPI example)

```python
# whatsapp_webhook.py
from fastapi import FastAPI, Request
from langchain_core.messages import HumanMessage
from agent.graph import build_graph, initial_state
import httpx, os, json

app = FastAPI()
graph = build_graph()

# In-memory session store (use Redis in production)
sessions: dict[str, dict] = {}

WHATSAPP_TOKEN = os.environ["WHATSAPP_TOKEN"]
PHONE_NUMBER_ID = os.environ["PHONE_NUMBER_ID"]

@app.get("/webhook")
async def verify(request: Request):
    """Meta webhook verification handshake."""
    params = dict(request.query_params)
    if params.get("hub.verify_token") == os.environ["VERIFY_TOKEN"]:
        return int(params["hub.challenge"])
    return {"error": "Forbidden"}, 403

@app.post("/webhook")
async def receive_message(request: Request):
    """Handle incoming WhatsApp messages."""
    body = await request.json()
    
    for entry in body.get("entry", []):
        for change in entry.get("changes", []):
            messages = change.get("value", {}).get("messages", [])
            for msg in messages:
                if msg["type"] == "text":
                    sender = msg["from"]          # WhatsApp phone number
                    text   = msg["text"]["body"]  # User's message
                    
                    # Restore or create session state
                    state = sessions.get(sender, initial_state())
                    state["messages"] = state["messages"] + [HumanMessage(content=text)]
                    
                    # Run agent
                    state = graph.invoke(state)
                    sessions[sender] = state      # Persist updated state
                    
                    # Extract last AI reply
                    from langchain_core.messages import AIMessage
                    reply = next(
                        (m.content for m in reversed(state["messages"]) if isinstance(m, AIMessage)),
                        "Sorry, I couldn't process that."
                    )
                    
                    # Send reply back via WhatsApp API
                    await send_whatsapp_message(sender, reply)
    
    return {"status": "ok"}

async def send_whatsapp_message(to: str, text: str):
    url = f"https://graph.facebook.com/v18.0/{PHONE_NUMBER_ID}/messages"
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}", "Content-Type": "application/json"}
    payload = {"messaging_product": "whatsapp", "to": to, "text": {"body": text}}
    async with httpx.AsyncClient() as client:
        await client.post(url, headers=headers, json=payload)
```

### Step 3: Deploy & Register Webhook

```bash
# Deploy to any cloud (Railway, Render, AWS Lambda, etc.)
# Then register your webhook URL in the Meta Developer Portal
# Meta will send a verification GET request, then POST messages on incoming chats
```

### Key Production Considerations
- **Session Store:** Replace the in-memory `sessions` dict with **Redis** (keyed by phone number) for multi-worker deployments
- **Security:** Validate Meta's `X-Hub-Signature-256` header on every POST to prevent spoofing
- **Rate Limits:** WhatsApp Business API has per-number rate limits — implement a queue (Celery/BullMQ) for high volume
- **Media Messages:** Extend the webhook handler to support voice notes, images (pass to Claude vision), etc.

---

## Example Conversation

```
You: Hi there!
AutoStream: Hi! 👋 Welcome to AutoStream — your AI-powered video editing platform.

You: What plans do you offer?
AutoStream: We have two plans:
  • Basic ($29/month): 10 videos/month, 720p resolution, email support
  • Pro ($79/month): Unlimited videos, 4K, AI captions, 24/7 support + a 14-day free trial!

You: That Pro plan sounds great, I want to sign up for my YouTube channel.
AutoStream: That's awesome! 🎉 Let's get you set up. Could I start with your full name?

You: My name is Ravi Sharma
AutoStream: Nice to meet you, Ravi! 😊 What's your email address?

You: ravi.sharma@gmail.com
AutoStream: Got it! And which creator platform are you primarily on?

You: YouTube
AutoStream: 🎉 You're all set, Ravi! We've registered your interest and our team will 
reach out to ravi.sharma@gmail.com shortly. We're excited to help you grow your 
YouTube channel with AutoStream Pro! 🚀

════════════════════════════════════════════════════════════
🎯 LEAD CAPTURED SUCCESSFULLY
Lead ID   : LEAD-20260421143022
Name      : Ravi Sharma
Email     : ravi.sharma@gmail.com
Platform  : YouTube
════════════════════════════════════════════════════════════
```

---

## Evaluation Criteria Mapping

| Criterion | Implementation |
|---|---|
| Agent reasoning & intent detection | `classify_intent` node with LLM JSON classification |
| Correct use of RAG | `rag.py` loads KB, formats context, injected into system prompt |
| Clean state management | `AgentState` TypedDict, immutable state updates, LangGraph reducers |
| Proper tool calling logic | `capture_lead` node only fires after all 3 fields confirmed |
| Code clarity & structure | Modular: `agent/`, `tools/`, `knowledge_base/` separation |
| Real-world deployability | WhatsApp webhook blueprint, session management, async architecture |
