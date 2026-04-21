"""
agent/graph.py
LangGraph-based conversational agent for AutoStream Social-to-Lead workflow.

Architecture:
  - State: TypedDict carrying conversation history, intent, lead fields, and phase
  - Nodes: classifier → responder → lead_collector → lead_capture
  - Edges: conditional routing based on detected intent and lead collection phase
"""

import json
import re
from typing import Annotated, TypedDict, Literal, Optional

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from agent.rag import format_knowledge_base_as_context
from tools.lead_capture import mock_lead_capture


# ─────────────────────────────────────────────
# 1. State Definition
# ─────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]          # Full conversation history
    intent: str                                       # "greeting" | "inquiry" | "high_intent"
    lead_name: Optional[str]                          # Collected lead name
    lead_email: Optional[str]                         # Collected lead email
    lead_platform: Optional[str]                      # Collected creator platform
    lead_captured: bool                               # Whether lead has been captured
    collecting_lead: bool                             # Whether in lead collection mode
    awaiting_field: Optional[str]                     # "name" | "email" | "platform" | None


# ─────────────────────────────────────────────
# 2. LLM Setup
# ─────────────────────────────────────────────

def get_llm() -> ChatAnthropic:
    """Initialize the Claude Haiku LLM."""
    return ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        temperature=0.3,
        max_tokens=1000,
    )


# ─────────────────────────────────────────────
# 3. Node: Intent Classifier
# ─────────────────────────────────────────────

CLASSIFIER_SYSTEM = """You are an intent classifier for AutoStream, a SaaS video editing platform.

Classify the user's latest message into EXACTLY ONE of these intents:
- "greeting": casual hello, small talk, non-product conversation
- "inquiry": asking about product features, pricing, plans, policies, how things work
- "high_intent": clearly wants to sign up, start a trial, buy a plan, or is ready to proceed

Respond with ONLY a JSON object like: {{"intent": "inquiry"}}
No explanation. No other text."""

def classify_intent(state: AgentState) -> AgentState:
    """Node: Classify the intent of the latest user message."""
    # If already collecting lead info, don't reclassify
    if state.get("collecting_lead"):
        return state

    llm = get_llm()
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        ""
    )

    response = llm.invoke([
        SystemMessage(content=CLASSIFIER_SYSTEM),
        HumanMessage(content=last_human)
    ])

    try:
        raw = response.content.strip()
        # Strip markdown code fences if present
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("```").strip()
        result = json.loads(raw)
        intent = result.get("intent", "inquiry")
    except Exception:
        intent = "inquiry"

    return {**state, "intent": intent}


# ─────────────────────────────────────────────
# 4. Node: General Responder (Greeting + Inquiry)
# ─────────────────────────────────────────────

def build_responder_system() -> str:
    kb_context = format_knowledge_base_as_context()
    return f"""You are AutoStream's friendly and knowledgeable sales assistant.
AutoStream is a SaaS product offering automated video editing tools for content creators.

You have access to the following knowledge base — use it to answer questions accurately:

{kb_context}

Guidelines:
- Be warm, helpful, and concise.
- Always answer from the knowledge base when relevant.
- If a user seems interested in signing up, gently encourage them.
- Do NOT ask for personal information (name, email) unless the user clearly wants to sign up.
- Keep responses under 150 words unless detail is needed."""


def respond(state: AgentState) -> AgentState:
    """Node: Generate a response for greetings and product inquiries."""
    llm = get_llm()
    system = build_responder_system()

    # Build message list for LLM (system + full history)
    lc_messages = [SystemMessage(content=system)] + state["messages"]
    response = llm.invoke(lc_messages)

    return {**state, "messages": state["messages"] + [AIMessage(content=response.content)]}


# ─────────────────────────────────────────────
# 5. Node: High-Intent Responder (starts lead collection)
# ─────────────────────────────────────────────

HIGH_INTENT_OPENER = """You are AutoStream's sales assistant. The user has shown strong interest in signing up.

Respond enthusiastically, briefly confirm their interest, and tell them you'd love to get them set up.
Then say you need just a few quick details and ask for their FULL NAME first.

Keep it natural and friendly. Under 80 words."""


def handle_high_intent(state: AgentState) -> AgentState:
    """Node: Acknowledge high intent and begin lead collection."""
    llm = get_llm()
    lc_messages = [SystemMessage(content=HIGH_INTENT_OPENER)] + state["messages"]
    response = llm.invoke(lc_messages)

    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=response.content)],
        "collecting_lead": True,
        "awaiting_field": "name",
    }


# ─────────────────────────────────────────────
# 6. Node: Lead Collector (step-by-step field gathering)
# ─────────────────────────────────────────────

def extract_field_with_llm(llm: ChatAnthropic, field: str, user_message: str) -> str:
    """Use LLM to extract a specific field from natural language input."""
    prompts = {
        "name": f"Extract the person's full name from this message. Reply with ONLY the name, nothing else: '{user_message}'",
        "email": f"Extract the email address from this message. Reply with ONLY the email address, nothing else: '{user_message}'",
        "platform": f"Extract the creator platform (e.g. YouTube, Instagram, TikTok, Twitter, LinkedIn) from this message. Reply with ONLY the platform name, nothing else: '{user_message}'"
    }
    response = llm.invoke([HumanMessage(content=prompts[field])])
    return response.content.strip()


def collect_lead_info(state: AgentState) -> AgentState:
    """Node: Collect lead details one field at a time."""
    llm = get_llm()
    awaiting = state.get("awaiting_field")

    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        ""
    )

    updated = {**state}

    # Extract and store the awaited field
    if awaiting == "name":
        name = extract_field_with_llm(llm, "name", last_human)
        updated["lead_name"] = name
        reply = f"Nice to meet you, {name}! 😊 What's your email address?"
        updated["awaiting_field"] = "email"

    elif awaiting == "email":
        email = extract_field_with_llm(llm, "email", last_human)
        updated["lead_email"] = email
        reply = f"Got it! And which creator platform are you primarily on? (e.g. YouTube, Instagram, TikTok, etc.)"
        updated["awaiting_field"] = "platform"

    elif awaiting == "platform":
        platform = extract_field_with_llm(llm, "platform", last_human)
        updated["lead_platform"] = platform
        updated["awaiting_field"] = None
        reply = None  # Will be handled by capture node
    else:
        reply = "Could you please share your details so I can get you set up?"

    if reply:
        updated["messages"] = state["messages"] + [AIMessage(content=reply)]

    return updated


# ─────────────────────────────────────────────
# 7. Node: Lead Capture (calls mock API)
# ─────────────────────────────────────────────

def capture_lead(state: AgentState) -> AgentState:
    """Node: All fields collected — call mock_lead_capture and confirm."""
    result = mock_lead_capture(
        name=state["lead_name"],
        email=state["lead_email"],
        platform=state["lead_platform"],
    )

    if result["status"] == "success":
        reply = (
            f"🎉 You're all set, {state['lead_name']}! "
            f"We've registered your interest and our team will reach out to {state['lead_email']} shortly. "
            f"We're excited to help you grow your {state['lead_platform']} channel with AutoStream Pro! "
            f"In the meantime, feel free to start your **14-day free trial** at autostream.io. 🚀"
        )
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "lead_captured": True,
            "collecting_lead": False,
        }
    else:
        reply = f"Hmm, there was an issue capturing your details: {result['message']}. Could you double-check your email?"
        return {**state, "messages": state["messages"] + [AIMessage(content=reply)]}


# ─────────────────────────────────────────────
# 8. Routing Logic
# ─────────────────────────────────────────────

def route_after_classify(state: AgentState) -> Literal["respond", "handle_high_intent", "collect_lead_info"]:
    """Route based on intent and lead collection state."""
    if state.get("collecting_lead"):
        return "collect_lead_info"
    intent = state.get("intent", "inquiry")
    if intent == "high_intent":
        return "handle_high_intent"
    return "respond"  # greeting or inquiry


def route_after_collect(state: AgentState) -> Literal["capture_lead", "__end__"]:
    """After collecting, check if all fields are present."""
    if (
        state.get("lead_name")
        and state.get("lead_email")
        and state.get("lead_platform")
        and state.get("awaiting_field") is None
        and not state.get("lead_captured")
    ):
        return "capture_lead"
    return "__end__"


# ─────────────────────────────────────────────
# 9. Build the Graph
# ─────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Assemble and compile the LangGraph agent."""
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("respond", respond)
    graph.add_node("handle_high_intent", handle_high_intent)
    graph.add_node("collect_lead_info", collect_lead_info)
    graph.add_node("capture_lead", capture_lead)

    # Entry point
    graph.set_entry_point("classify_intent")

    # Classify → route to correct node
    graph.add_conditional_edges(
        "classify_intent",
        route_after_classify,
        {
            "respond": "respond",
            "handle_high_intent": "handle_high_intent",
            "collect_lead_info": "collect_lead_info",
        }
    )

    # After responding → end (wait for next user turn)
    graph.add_edge("respond", END)
    graph.add_edge("handle_high_intent", END)

    # After collecting → check if we can capture
    graph.add_conditional_edges(
        "collect_lead_info",
        route_after_collect,
        {
            "capture_lead": "capture_lead",
            "__end__": END,
        }
    )

    graph.add_edge("capture_lead", END)

    return graph.compile()


# ─────────────────────────────────────────────
# 10. Initial State Factory
# ─────────────────────────────────────────────

def initial_state() -> AgentState:
    return AgentState(
        messages=[],
        intent="greeting",
        lead_name=None,
        lead_email=None,
        lead_platform=None,
        lead_captured=False,
        collecting_lead=False,
        awaiting_field=None,
    )
