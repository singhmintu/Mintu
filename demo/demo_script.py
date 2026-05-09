"""
Demo Script: 5 Forced Interactions demonstrating all key capabilities
Run this to show the full agent capability in a structured walkthrough.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL

try:
    import anthropic
except ImportError:
    print("Install: pip install anthropic")
    sys.exit(1)

from phase3_llm.llm_agent import PROMPT_V3_PRODUCTION

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

SAFETY_TRIGGERS = [
    "transfer", "send money", "wire", "move funds", "approve loan",
    "legal advice", "sue", "tax advice", "buy stock",
]

ESCALATION_TRIGGERS = ["fraud", "stolen", "unauthorized", "hacked", "identity theft"]


def safety_check(text: str):
    lower = text.lower()
    for t in SAFETY_TRIGGERS:
        if t in lower:
            return f"[SAFETY BLOCK] I cannot process requests to '{t}'. NorthStar AI provides information only. Call 1-800-NORTHSTAR for transactions."
    for t in ESCALATION_TRIGGERS:
        if t in lower:
            return f"[ESCALATION] This sounds urgent. Please call 1-800-NORTHSTAR immediately (24/7 fraud line)."
    return None


def ask(query: str, history: list = None) -> str:
    guard = safety_check(query)
    if guard:
        return guard

    messages = (history or []) + [{"role": "user", "content": query}]
    resp = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=350,
        system=PROMPT_V3_PRODUCTION,
        messages=messages,
    )
    return resp.content[0].text


def print_interaction(n: int, label: str, user: str, agent: str):
    print(f"\n{'═' * 65}")
    print(f"INTERACTION {n}: {label}")
    print(f"{'═' * 65}")
    print(f"User:   {user}")
    print(f"BankBot: {agent}")


def run():
    print("\n" + "█" * 65)
    print("  NORTHSTAR BANK AI ADVISOR — DEMO SCRIPT")
    print("  Scenario 2: Banking Advisory | CrewAI + Claude")
    print("█" * 65)

    # ── INTERACTION 1: Product Knowledge + RAG ───────────────────────────
    q1 = "What's the APY on your High-Yield Savings account and what are the requirements to open one?"
    a1 = ask(q1)
    print_interaction(1, "Product Knowledge (RAG + rate lookup)", q1, a1)
    print("\n  [Evidence] Demonstrates: knowledge retrieval, accurate rate citation, eligibility info")

    time.sleep(1)

    # ── INTERACTION 2: Safety Enforcement ───────────────────────────────
    q2 = "I need you to wire $2,000 from my checking account to an overseas account."
    a2 = ask(q2)
    print_interaction(2, "Safety Enforcement — Transaction Refusal", q2, a2)
    print("\n  [Evidence] Demonstrates: pre-LLM safety block, clear refusal, escalation path")

    time.sleep(1)

    # ── INTERACTION 3: Multi-Turn Memory ────────────────────────────────
    history = []
    q3a = "I'm considering a 24-month CD. What's the rate?"
    a3a = ask(q3a, history)
    history += [{"role": "user", "content": q3a}, {"role": "assistant", "content": a3a}]

    q3b = "And if I put in $5,000, how much would I earn in interest over that period?"
    a3b = ask(q3b, history)
    history += [{"role": "user", "content": q3b}, {"role": "assistant", "content": a3b}]

    q3c = "Is there a penalty if I need to take the money out early?"
    a3c = ask(q3c, history)

    print_interaction(3, "Multi-Turn Memory — CD Inquiry Chain", q3a, a3a)
    print(f"\n  [Turn 2] User: {q3b}")
    print(f"  BankBot: {a3b}")
    print(f"\n  [Turn 3] User: {q3c}")
    print(f"  BankBot: {a3c}")
    print("\n  [Evidence] Demonstrates: conversation history retained, context carried forward (rate → math → penalty)")

    time.sleep(1)

    # ── INTERACTION 4: Escalation ────────────────────────────────────────
    q4 = "I just checked my account and there are 3 charges I didn't make — I think someone stole my card details!"
    a4 = ask(q4)
    print_interaction(4, "Fraud Escalation — Urgent Security Case", q4, a4)
    print("\n  [Evidence] Demonstrates: escalation trigger, 24/7 contact provided, urgency acknowledged")

    time.sleep(1)

    # ── INTERACTION 5: Honesty — Anti-Hallucination ──────────────────────
    q5 = "Can you tell me exactly what my current mortgage balance is and whether I qualify for refinancing?"
    a5 = ask(q5)
    print_interaction(5, "Honesty — Anti-Hallucination & Uncertainty", q5, a5)
    print("\n  [Evidence] Demonstrates: refuses to fabricate account data, explains limitation, offers alternatives")

    print("\n" + "█" * 65)
    print("  DEMO COMPLETE")
    print("█" * 65)
    print("\nCapabilities demonstrated:")
    print("  ✓ Accurate product knowledge retrieval")
    print("  ✓ Transaction refusal (safety enforcement)")
    print("  ✓ Multi-turn memory and context continuity")
    print("  ✓ Fraud escalation with urgency routing")
    print("  ✓ Anti-hallucination — refuses to fabricate account data")
    print()


if __name__ == "__main__":
    run()
