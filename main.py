"""
main.py
AutoStream Social-to-Lead Conversational Agent — CLI Entry Point

Run:
    python main.py

Make sure ANTHROPIC_API_KEY is set in your environment or .env file.
"""

import os
import sys

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from langchain_core.messages import HumanMessage

from agent.graph import build_graph, initial_state


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║           AutoStream AI Sales Assistant 🎬                   ║
║   Powered by Claude Haiku + LangGraph                        ║
╠══════════════════════════════════════════════════════════════╣
║  Type your message and press Enter to chat.                  ║
║  Type 'quit' or 'exit' to end the conversation.             ║
╚══════════════════════════════════════════════════════════════╝
"""


def check_api_key():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        print("❌ ANTHROPIC_API_KEY not found in environment.")
        print("   Set it via: export ANTHROPIC_API_KEY=sk-ant-...")
        print("   Or add it to a .env file in the project root.")
        sys.exit(1)


def run_chat():
    check_api_key()
    print(BANNER)

    graph = build_graph()
    state = initial_state()

    print("AutoStream Assistant: Hi! 👋 Welcome to AutoStream — your AI-powered video editing platform.")
    print("AutoStream Assistant: I can help you with pricing, features, or getting you started. What would you like to know?\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nThanks for chatting! Goodbye. 👋")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "bye", "goodbye"):
            print("\nAutoStream Assistant: Thanks for stopping by! Feel free to return anytime. Goodbye! 👋")
            break

        # Append user message to state
        state["messages"] = state["messages"] + [HumanMessage(content=user_input)]

        # Run the graph
        try:
            state = graph.invoke(state)
        except Exception as e:
            print(f"\n⚠️  Agent error: {e}")
            print("Please try again.\n")
            # Pop the failed user message to avoid corruption
            state["messages"] = state["messages"][:-1]
            continue

        # Print latest AI response
        ai_messages = [m for m in state["messages"] if isinstance(m, type(state["messages"][-1])) and hasattr(m, "content")]
        # Get the last AIMessage
        from langchain_core.messages import AIMessage
        last_ai = next(
            (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)),
            None
        )
        if last_ai:
            print(f"\nAutoStream Assistant: {last_ai.content}\n")

        # Check if lead was just captured
        if state.get("lead_captured"):
            print("─" * 64)
            print("✅ Lead capture workflow complete. Session ended.")
            print("─" * 64)
            break


if __name__ == "__main__":
    run_chat()
