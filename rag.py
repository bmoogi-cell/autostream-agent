"""
agent/rag.py
RAG (Retrieval-Augmented Generation) pipeline for AutoStream knowledge base.
Loads local JSON knowledge base and provides structured context retrieval.
"""

import json
import os
from typing import Optional


KB_PATH = os.path.join(os.path.dirname(__file__), "..", "knowledge_base", "autostream_kb.json")


def load_knowledge_base() -> dict:
    """Load the AutoStream knowledge base from JSON."""
    with open(KB_PATH, "r") as f:
        return json.load(f)


def format_knowledge_base_as_context(query: Optional[str] = None) -> str:
    """
    Format the full knowledge base as a readable context string for the LLM.
    In a production system this would do vector similarity search;
    here we return the full structured KB (it's small enough).

    Args:
        query: Optional user query (reserved for future semantic search)

    Returns:
        Formatted string with all KB content
    """
    kb = load_knowledge_base()

    sections = []

    # Company info
    company = kb["company"]
    sections.append(
        f"## About AutoStream\n"
        f"{company['description']}"
    )

    # Pricing
    sections.append("## Pricing Plans")
    for plan in kb["pricing"]["plans"]:
        features_str = "\n".join(f"  - {f}" for f in plan["features"])
        limitations_str = (
            "\n".join(f"  - {l}" for l in plan["limitations"])
            if plan["limitations"]
            else "  - None"
        )
        sections.append(
            f"### {plan['name']} — ${plan['price_monthly']}/month\n"
            f"**Features:**\n{features_str}\n"
            f"**Limitations:**\n{limitations_str}"
        )

    # Policies
    policies = kb["policies"]
    sections.append(
        f"## Policies\n"
        f"- **Refund Policy:** {policies['refund_policy']}\n"
        f"- **Support Policy:** {policies['support_policy']}\n"
        f"- **Cancellation Policy:** {policies['cancellation_policy']}\n"
        f"- **Free Trial:** {policies['free_trial']}"
    )

    # FAQs
    sections.append("## FAQs")
    for faq in kb["faqs"]:
        sections.append(f"**Q: {faq['question']}**\nA: {faq['answer']}")

    return "\n\n".join(sections)


def get_kb_summary() -> str:
    """Return a brief summary of what the KB covers (for system prompts)."""
    kb = load_knowledge_base()
    plan_names = [p["name"] for p in kb["pricing"]["plans"]]
    return (
        f"AutoStream knowledge base covers: company overview, "
        f"pricing plans ({', '.join(plan_names)}), "
        f"company policies, and FAQs."
    )
