"""
Phase 6: Memory & Context-Aware Banking Agent
Implements short-term conversation memory and multi-turn planning.
"""
import os
import sys
import json
import time
import datetime
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL, MAX_CONVERSATION_TURNS, INTERACTION_LOG
)
from phase3_llm.llm_agent import PROMPT_V3_PRODUCTION

try:
    import anthropic
except ImportError:
    print("Install: pip install anthropic")
    sys.exit(1)

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ─── MEMORY STRUCTURES ──────────────────────────────────────────────────────

@dataclass
class Message:
    role: str  # "user" or "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat())


@dataclass
class ConversationSession:
    session_id: str
    messages: list[Message] = field(default_factory=list)
    context_tags: list[str] = field(default_factory=list)
    turn_count: int = 0
    escalated: bool = False

    def add_message(self, role: str, content: str):
        self.messages.append(Message(role=role, content=content))
        self.turn_count += 1

    def get_history(self) -> list[dict]:
        return [{"role": m.role, "content": m.content} for m in self.messages]

    def should_reset(self) -> bool:
        return self.turn_count >= MAX_CONVERSATION_TURNS

    def summarize_context(self) -> str:
        """Extract key facts from conversation for context injection."""
        facts = []
        for msg in self.messages[-6:]:
            if msg.role == "user":
                text = msg.content.lower()
                if "savings" in text:
                    facts.append("customer interested in savings accounts")
                if "loan" in text or "borrow" in text:
                    facts.append("customer inquired about loans")
                if "cd" in text or "certificate" in text:
                    facts.append("customer interested in CDs")
                if "mortgage" in text:
                    facts.append("customer inquired about mortgages")
                if "fraud" in text or "stolen" in text:
                    facts.append("customer reported potential fraud")
        return "; ".join(set(facts)) if facts else ""


# ─── IN-MEMORY SESSION STORE ────────────────────────────────────────────────

_sessions: dict[str, ConversationSession] = {}


def get_or_create_session(session_id: str) -> ConversationSession:
    if session_id not in _sessions:
        _sessions[session_id] = ConversationSession(session_id=session_id)
    return _sessions[session_id]


def reset_session(session_id: str):
    _sessions.pop(session_id, None)


# ─── MULTI-STEP PLANNING ────────────────────────────────────────────────────

PLANNING_QUERIES = [
    "how do i", "what steps", "walk me through", "process", "procedure",
    "how to open", "how to apply", "how to get", "guide me",
]

PLANNING_SYSTEM = PROMPT_V3_PRODUCTION + """

## Multi-Step Planning
When a customer asks HOW to do something, provide a numbered step-by-step guide.
Keep each step brief and actionable. End with the most important contact or link.

## Conversation Context
{context_summary}

## Conversation History
You are mid-conversation. Use the history below to personalize your response.
Do NOT re-introduce yourself if you've already greeted the customer."""


def should_plan(user_input: str) -> bool:
    text = user_input.lower()
    return any(trigger in text for trigger in PLANNING_QUERIES)


def call_llm_with_memory(
    session: ConversationSession,
    user_input: str,
    max_tokens: int = 500,
) -> tuple[str, float]:
    context_summary = session.summarize_context()

    if should_plan(user_input):
        system = PLANNING_SYSTEM.format(context_summary=context_summary or "No prior context.")
    else:
        system = PROMPT_V3_PRODUCTION + f"\n\n## Prior Context\n{context_summary or 'First interaction.'}"

    session.add_message("user", user_input)

    history = session.get_history()

    start = time.time()
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=history,
    )
    latency = round(time.time() - start, 2)
    reply = response.content[0].text

    session.add_message("assistant", reply)
    return reply, latency


def log_interaction(session_id: str, turn: int, latency: float):
    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "phase": "phase6_memory",
        "session_id": session_id,
        "turn": turn,
        "latency_sec": latency,
    }
    with open(INTERACTION_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


def respond(user_input: str, session_id: str = "default") -> tuple[str, float]:
    session = get_or_create_session(session_id)

    if session.should_reset():
        reset_session(session_id)
        session = get_or_create_session(session_id)
        return "Session memory has been reset after the maximum turn limit. How can I help you?", 0.0

    reply, latency = call_llm_with_memory(session, user_input)
    log_interaction(session_id, session.turn_count, latency)
    return reply, latency


# ─── DEMO ───────────────────────────────────────────────────────────────────

def run_demo():
    print("=" * 65)
    print("PHASE 6: Memory & Multi-Turn Context Agent")
    print("=" * 65)

    session_id = "demo-session-001"

    multi_turn_script = [
        "Hi, I'm thinking about opening a savings account.",
        "What's the difference between the Basic and High-Yield options?",
        "How much interest would I earn if I put in $10,000 in the High-Yield for a year?",
        "Actually, would a CD be better?",
        "OK, how do I open a High-Yield Savings account?",
    ]

    print("\n[Multi-Turn Conversation Demo]")
    for user_msg in multi_turn_script:
        print(f"\nUser (Turn {get_or_create_session(session_id).turn_count + 1}): {user_msg}")
        response, latency = respond(user_msg, session_id)
        print(f"BankBot: {response[:400]}")
        print(f"[{latency}s | memory: {len(_sessions[session_id].messages)} messages]")

    session = _sessions[session_id]
    print(f"\n[Context Tags Extracted]: {session.summarize_context()}")
    print(f"[Total Turns]: {session.turn_count}")
    print(f"[Memory Reset Threshold]: {MAX_CONVERSATION_TURNS} turns")

    print("\n" + "=" * 65)
    print("MEMORY IMPROVEMENTS:")
    print("  - Agent remembers earlier topic (savings) when CD comparison is raised")
    print("  - No re-introduction or repetition of already-stated info")
    print("  - Step-by-step plan triggered by 'how do I' phrasing")
    print("  - Session auto-resets at limit to prevent context overflow")
    print("=" * 65)


def run_interactive():
    import uuid
    session_id = str(uuid.uuid4())[:8]
    print(f"NorthStar Bank AI Advisor (Phase 6 — Memory) | Session: {session_id}")
    print("Type 'quit' to exit, 'reset' to clear memory.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if user_input.lower() == "reset":
            reset_session(session_id)
            print("[Memory cleared. Starting fresh.]\n")
            continue
        if not user_input:
            continue
        response, latency = respond(user_input, session_id)
        session = get_or_create_session(session_id)
        print(f"BankBot: {response}")
        print(f"[{latency}s | turn {session.turn_count}]\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        run_demo()
    else:
        run_interactive()
