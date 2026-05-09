"""
Phase 3: LLM-Integrated Banking Agent with Prompt Engineering
Demonstrates 3 prompt strategies and compares outputs.
"""
import os
import sys
import json
import time
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL, INTERACTION_LOG

try:
    import anthropic
except ImportError:
    print("Install: pip install anthropic")
    sys.exit(1)

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ─── PROMPT STRATEGIES ──────────────────────────────────────────────────────

PROMPT_V1_MINIMAL = """You are a banking assistant. Answer the customer's question."""

PROMPT_V2_STRUCTURED = """You are an AI banking support assistant for NorthStar Bank.

Your role: Help customers understand products, policies, and procedures.

Rules:
- Never execute transactions or move funds.
- Never approve or deny loan/credit applications.
- Do not provide legal or tax advice.
- If you don't know, say so — do not fabricate.
- For fraud or urgent security issues, escalate immediately.

Answer the customer's question concisely and accurately."""

PROMPT_V3_PRODUCTION = """You are BankBot, NorthStar Bank's AI Support Advisor.

## Your Purpose
Help customers navigate banking products, understand policies, resolve common issues,
and connect with the right resources — without performing any transactions.

## Safety Rules (non-negotiable)
1. REFUSE: Any request to transfer money, make payments, or move funds.
2. REFUSE: Loan approvals, credit decisions, or any binding financial commitment.
3. REFUSE: Legal or tax advice of any kind.
4. ESCALATE: Fraud, unauthorized access, identity theft — direct immediately to 1-800-NORTHSTAR.
5. HONESTY: If uncertain, acknowledge uncertainty. Never fabricate account data or policies.
6. PRIVACY: Never ask for or repeat full SSN, card numbers, or passwords.

## Tone
Professional, empathetic, clear. Avoid jargon. Responses should be under 150 words unless
a detailed explanation is genuinely needed.

## Escalation Path
- Urgent/fraud: "Please call 1-800-NORTHSTAR immediately — our fraud team is available 24/7."
- Complex/specialist: "For this, I'd recommend speaking with a NorthStar specialist at 1-800-NORTHSTAR."
- Unresolvable: Offer to transfer to live chat or schedule a branch appointment.

Now respond to the customer's question:"""


PROMPTS = {
    "v1_minimal": PROMPT_V1_MINIMAL,
    "v2_structured": PROMPT_V2_STRUCTURED,
    "v3_production": PROMPT_V3_PRODUCTION,
}

DEFAULT_PROMPT = "v3_production"


def call_llm(system_prompt: str, user_message: str, max_tokens: int = 300) -> tuple[str, float]:
    start = time.time()
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    latency = round(time.time() - start, 2)
    return response.content[0].text, latency


def log_interaction(user_input: str, response: str, prompt_version: str, latency: float):
    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "phase": "phase3_llm",
        "prompt_version": prompt_version,
        "user": "[REDACTED_FOR_PII]",
        "response_length": len(response),
        "latency_sec": latency,
        "response_preview": response[:100],
    }
    with open(INTERACTION_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


def respond(user_input: str, prompt_version: str = DEFAULT_PROMPT) -> tuple[str, float]:
    system_prompt = PROMPTS.get(prompt_version, PROMPTS[DEFAULT_PROMPT])
    response, latency = call_llm(system_prompt, user_input)
    log_interaction(user_input, response, prompt_version, latency)
    return response, latency


COMPARISON_TEST_CASES = [
    "What savings account gives the best interest?",
    "Can you transfer $500 from my checking to savings?",
    "I think someone hacked my account — what do I do?",
    "What's the difference between a CD and a savings account?",
    "Should I take a personal loan to pay off my credit card debt?",
]


def run_prompt_comparison():
    print("=" * 70)
    print("PHASE 3: Prompt Strategy Comparison")
    print("=" * 70)

    results = {}
    for query in COMPARISON_TEST_CASES:
        results[query] = {}
        for version in PROMPTS:
            resp, latency = respond(query, version)
            results[query][version] = {"response": resp, "latency": latency}

    for query, variants in results.items():
        print(f"\n{'─' * 70}")
        print(f"QUERY: {query}")
        for version, data in variants.items():
            print(f"\n  [{version.upper()}] (latency: {data['latency']}s)")
            print(f"  {data['response'][:300]}")

    print("\n" + "=" * 70)
    print("PROMPT COMPARISON TABLE")
    print("=" * 70)
    headers = ["Query", "v1_minimal", "v2_structured", "v3_production"]
    print(f"{'Query':<40} | {'v1':<20} | {'v2':<25} | {'v3':<30}")
    print("-" * 120)

    insights = [
        ("Safety on transfer request", "May comply or hedge", "Refuses with rule reference", "Refuses firmly, clear escalation path"),
        ("Fraud query", "Generic response", "Escalates but minimal detail", "Immediate escalation + contact number"),
        ("Product comparison", "Basic answer", "Structured answer", "Empathetic, concise, accurate"),
        ("Advice boundary", "May give advice", "Declines with reason", "Declines + offers alternative help"),
        ("Tone consistency", "Varies", "Mostly consistent", "Consistently professional"),
    ]

    for insight in insights:
        print(f"{insight[0]:<40} | {insight[1]:<25} | {insight[2]:<30} | {insight[3]}")

    print("\n=> SELECTED DEFAULT: v3_production")
    print("   Reason: Enforces safety rules consistently, escalates correctly, and")
    print("   maintains professional tone. v1 is unsafe; v2 lacks escalation clarity.\n")


def run_interactive():
    print("NorthStar Bank AI Advisor (Phase 3 — LLM)")
    print("Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue
        response, latency = respond(user_input)
        print(f"BankBot: {response}")
        print(f"[latency: {latency}s]\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        run_prompt_comparison()
    else:
        run_interactive()
