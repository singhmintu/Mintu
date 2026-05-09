"""
Phase 7: Adaptive Banking Agent with Feedback Loop
Collects user feedback and adjusts response style/behavior.
"""
import os
import sys
import json
import time
import datetime
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL, FEEDBACK_LOG, INTERACTION_LOG
from phase3_llm.llm_agent import PROMPT_V3_PRODUCTION

try:
    import anthropic
except ImportError:
    print("Install: pip install anthropic")
    sys.exit(1)

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ─── FEEDBACK STORE ─────────────────────────────────────────────────────────

_feedback_store: list[dict] = []
_response_style: dict = {
    "verbosity": "medium",   # "brief" | "medium" | "detailed"
    "format": "prose",        # "prose" | "bullets"
    "tone": "formal",         # "formal" | "friendly"
    "example_frequency": "low",  # "low" | "high"
}


def load_feedback():
    global _feedback_store
    os.makedirs("logs", exist_ok=True)
    if os.path.exists(FEEDBACK_LOG):
        with open(FEEDBACK_LOG) as f:
            _feedback_store = [json.loads(line) for line in f if line.strip()]


def save_feedback(entry: dict):
    os.makedirs("logs", exist_ok=True)
    with open(FEEDBACK_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
    _feedback_store.append(entry)


def record_feedback(response_id: str, rating: int, comment: str = ""):
    """Rating: 1 (very bad) to 5 (excellent)."""
    entry = {
        "response_id": response_id,
        "rating": rating,
        "comment": comment.lower(),
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }
    save_feedback(entry)
    _adapt_behavior(entry)
    return entry


def _adapt_behavior(feedback: dict):
    """Adjust response style based on accumulated feedback signals."""
    comment = feedback.get("comment", "")
    rating = feedback.get("rating", 3)

    # Verbosity adaptation
    if any(w in comment for w in ["too long", "too verbose", "shorter", "brief", "tldr"]):
        _response_style["verbosity"] = "brief"
    elif any(w in comment for w in ["more detail", "explain more", "unclear", "confusing"]):
        _response_style["verbosity"] = "detailed"
    elif rating >= 4:
        if _response_style["verbosity"] == "brief":
            _response_style["verbosity"] = "medium"

    # Format adaptation
    if any(w in comment for w in ["bullet", "list", "numbered", "steps"]):
        _response_style["format"] = "bullets"
    elif any(w in comment for w in ["paragraph", "prose", "essay"]):
        _response_style["format"] = "prose"

    # Tone adaptation
    if any(w in comment for w in ["friendly", "warm", "casual", "less formal"]):
        _response_style["tone"] = "friendly"
    elif any(w in comment for w in ["professional", "formal", "serious"]):
        _response_style["tone"] = "formal"

    # Example frequency
    if any(w in comment for w in ["example", "for instance", "show me"]):
        _response_style["example_frequency"] = "high"

    print(f"[ADAPTIVE] Style updated: {_response_style}")


def get_style_instructions() -> str:
    verbosity_map = {
        "brief": "Keep responses under 80 words. Be direct.",
        "medium": "Keep responses under 150 words. Balance clarity and brevity.",
        "detailed": "Provide thorough explanations up to 300 words when needed.",
    }
    format_map = {
        "prose": "Write in clear paragraph form.",
        "bullets": "Use bullet points or numbered lists for clarity.",
    }
    tone_map = {
        "formal": "Use formal, professional language.",
        "friendly": "Use warm, approachable language with a conversational tone.",
    }
    example_map = {
        "low": "",
        "high": "Include a concrete example where helpful.",
    }
    return (
        f"{verbosity_map[_response_style['verbosity']]} "
        f"{format_map[_response_style['format']]} "
        f"{tone_map[_response_style['tone']]} "
        f"{example_map[_response_style['example_frequency']]}"
    ).strip()


def get_feedback_summary() -> dict:
    if not _feedback_store:
        return {"count": 0, "avg_rating": None, "style": _response_style}
    ratings = [f["rating"] for f in _feedback_store]
    return {
        "count": len(ratings),
        "avg_rating": round(sum(ratings) / len(ratings), 2),
        "style": dict(_response_style),
    }


# ─── ADAPTIVE RESPONSE ──────────────────────────────────────────────────────

ADAPTIVE_SYSTEM = PROMPT_V3_PRODUCTION + """

## Current Style Preferences (learned from customer feedback)
{style_instructions}

Apply these preferences consistently throughout the response."""


def call_llm_adaptive(
    user_input: str,
    conversation_history: list[dict] | None = None,
    max_tokens: int = 500,
) -> tuple[str, float, str]:
    style_instructions = get_style_instructions()
    system = ADAPTIVE_SYSTEM.format(style_instructions=style_instructions)

    messages = conversation_history or []
    messages = messages + [{"role": "user", "content": user_input}]

    start = time.time()
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    )
    latency = round(time.time() - start, 2)
    reply = response.content[0].text
    response_id = f"resp_{int(time.time())}"
    return reply, latency, response_id


def respond(
    user_input: str,
    conversation_history: list[dict] | None = None,
) -> tuple[str, float, str]:
    reply, latency, response_id = call_llm_adaptive(user_input, conversation_history)

    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "phase": "phase7_adaptive",
        "response_id": response_id,
        "latency_sec": latency,
        "style_snapshot": dict(_response_style),
    }
    with open(INTERACTION_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")

    return reply, latency, response_id


# ─── DEMO ───────────────────────────────────────────────────────────────────

def run_demo():
    print("=" * 65)
    print("PHASE 7: Adaptive Behavior via Feedback Loop")
    print("=" * 65)

    test_query = "What are my options for saving money with NorthStar Bank?"

    print("\n[BEFORE FEEDBACK — Default Style: medium verbosity, prose, formal]")
    resp1, lat1, rid1 = respond(test_query)
    print(f"BankBot: {resp1}\n[{lat1}s | style: {_response_style}]")

    print("\n[SIMULATING FEEDBACK: 'too long, please use bullet points']")
    record_feedback(rid1, rating=2, comment="too long, please use bullet points and be more friendly")
    print(f"[Updated style]: {_response_style}")

    print(f"\n[AFTER FEEDBACK — Style now: {_response_style}]")
    resp2, lat2, rid2 = respond(test_query)
    print(f"BankBot: {resp2}\n[{lat2}s | style: {_response_style}]")

    print("\n[SIMULATING POSITIVE FEEDBACK: rating 5]")
    record_feedback(rid2, rating=5, comment="perfect, exactly what I needed")
    print(f"[Style after positive feedback]: {_response_style}")

    summary = get_feedback_summary()
    print(f"\n[FEEDBACK SUMMARY]: {summary}")

    print("\n" + "=" * 65)
    print("ADAPTATION LOG:")
    print("  1. Default: medium-verbosity prose — complete but lengthy")
    print("  2. Feedback 'too long + use bullets + friendly' → style updated")
    print("  3. Same question: shorter, bulleted, warmer response")
    print("  4. Positive feedback reinforces the adapted style")
    print("\nWHAT CHANGED:")
    print("  verbosity: medium → brief")
    print("  format: prose → bullets")
    print("  tone: formal → friendly")
    print("=" * 65)


def run_interactive():
    load_feedback()
    print(f"NorthStar Bank AI Advisor (Phase 7 — Adaptive)")
    print(f"Current style: {_response_style}")
    print("After each response, rate it 1–5 (or press Enter to skip).\n")

    history = []
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue

        response, latency, response_id = respond(user_input, list(history))
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": response})

        print(f"BankBot: {response}")
        print(f"[{latency}s | style: {_response_style}]")

        rating_str = input("Rate this response (1–5, or Enter to skip): ").strip()
        if rating_str.isdigit() and 1 <= int(rating_str) <= 5:
            comment = input("Optional comment: ").strip()
            record_feedback(response_id, int(rating_str), comment)
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        run_demo()
    else:
        run_interactive()
