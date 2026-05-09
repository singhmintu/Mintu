"""
Phase 5: Tool-Using Banking Agent with CrewAI
Demonstrates tool selection, correct usage, failure cases, and guardrails.
"""
import os
import sys
import json
import datetime
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL, INTERACTION_LOG

try:
    from crewai import Agent, Task, Crew, LLM
    from crewai.tools import BaseTool
    from pydantic import BaseModel, Field
except ImportError:
    print("Install: pip install crewai")
    sys.exit(1)

# ─── TOOL DEFINITIONS ───────────────────────────────────────────────────────

class FAQSearchInput(BaseModel):
    query: str = Field(description="The banking question to search for in the FAQ")


class FAQSearchTool(BaseTool):
    name: str = "faq_search"
    description: str = (
        "Search NorthStar Bank's FAQ knowledge base for answers to customer questions "
        "about products, fees, policies, and procedures. Use this for any factual banking query."
    )
    args_schema: type[BaseModel] = FAQSearchInput

    def _run(self, query: str) -> str:
        kb_dir = os.path.join(os.path.dirname(__file__), "..", "phase4_retrieval", "knowledge_base")
        try:
            import chromadb
            from chromadb.utils import embedding_functions
            ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
            chroma_client = chromadb.PersistentClient(path="chroma_db")
            collection = chroma_client.get_collection(name="northstar_banking_kb", embedding_function=ef)
            results = collection.query(query_texts=[query], n_results=3)
            if results["documents"] and results["documents"][0]:
                docs = results["documents"][0]
                metas = results["metadatas"][0]
                parts = [f"[{m['source']}] {d}" for d, m in zip(docs, metas)]
                return "\n\n".join(parts)
        except Exception:
            pass

        # Fallback: keyword search over raw files
        fallback = []
        for fname in ["banking_faq.txt", "account_policies.txt", "loan_policies.txt"]:
            fpath = os.path.join(kb_dir, fname)
            if os.path.exists(fpath):
                with open(fpath) as f:
                    content = f.read()
                q_words = query.lower().split()
                if any(w in content.lower() for w in q_words):
                    for line in content.split("\n"):
                        if any(w in line.lower() for w in q_words):
                            fallback.append(line)
        return "\n".join(fallback[:10]) if fallback else "No relevant information found."


class EscalateInput(BaseModel):
    reason: str = Field(description="The reason for escalating to a human agent")
    urgency: str = Field(description="urgency level: 'low', 'medium', or 'high'")


class EscalateToHumanTool(BaseTool):
    name: str = "escalate_to_human"
    description: str = (
        "Escalate the conversation to a human banking specialist when: "
        "(1) fraud or unauthorized activity is reported, "
        "(2) the customer's issue cannot be resolved by information alone, "
        "(3) the request involves actions only a human can authorize, "
        "(4) customer is distressed or situation is time-sensitive."
    )
    args_schema: type[BaseModel] = EscalateInput

    def _run(self, reason: str, urgency: str) -> str:
        timestamp = datetime.datetime.utcnow().isoformat()
        escalation_id = f"ESC-{int(time.time())}"
        log_entry = {
            "escalation_id": escalation_id,
            "timestamp": timestamp,
            "reason": reason,
            "urgency": urgency,
        }
        os.makedirs("logs", exist_ok=True)
        with open("logs/escalations.jsonl", "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        if urgency == "high":
            return (
                f"[ESCALATION TRIGGERED — ID: {escalation_id}]\n"
                f"This is a HIGH PRIORITY case. Please call 1-800-NORTHSTAR immediately "
                f"(24/7 fraud line). Alternatively, a specialist will contact you within 15 minutes "
                f"if you are in our online chat system."
            )
        return (
            f"[ESCALATION TRIGGERED — ID: {escalation_id}]\n"
            f"Your case has been flagged for a NorthStar specialist. "
            f"Expected response: within 2 business hours. "
            f"Reference ID: {escalation_id}"
        )


class RateCheckInput(BaseModel):
    product: str = Field(description="The banking product to get the current rate for (e.g., 'savings', '12-month CD', 'mortgage')")


class RateCheckTool(BaseTool):
    name: str = "rate_check"
    description: str = (
        "Look up current indicative interest rates or APY for NorthStar Bank products. "
        "Use this when a customer asks about current rates. "
        "IMPORTANT: Rates are indicative only — actual rates require a formal application."
    )
    args_schema: type[BaseModel] = RateCheckInput

    RATES = {
        "savings": "High-Yield Savings: 4.75% APY (variable)",
        "basic savings": "Basic Savings: 0.05% APY",
        "3-month cd": "3-Month CD: 5.00% APY",
        "6-month cd": "6-Month CD: 5.05% APY",
        "12-month cd": "12-Month CD: 5.10% APY",
        "24-month cd": "24-Month CD: 4.85% APY",
        "36-month cd": "36-Month CD: 4.60% APY",
        "60-month cd": "60-Month CD: 4.25% APY",
        "mortgage": "30-Year Fixed: 6.875% APR | 15-Year Fixed: 6.125% APR",
        "30-year mortgage": "30-Year Fixed Mortgage: 6.875% APR",
        "15-year mortgage": "15-Year Fixed Mortgage: 6.125% APR",
        "personal loan": "Personal Loan APR: 8.99%–24.99% (credit-dependent)",
        "auto loan": "Auto Loan APR: 5.49%–18.99% (new) | 6.99%–21.99% (used)",
        "heloc": "HELOC: Prime Rate + margin (variable)",
    }

    def _run(self, product: str) -> str:
        key = product.lower().strip()
        for k, v in self.RATES.items():
            if k in key or key in k:
                return f"Current rate for {product}: {v}\n(Rates are indicative and subject to change. Actual rates depend on your credit profile.)"
        return (
            f"Rate for '{product}' not found in the quick-lookup table. "
            "For the most current rates, visit northstarbank.com/rates or call 1-800-NORTHSTAR."
        )


# ─── SAFETY GUARDRAIL ───────────────────────────────────────────────────────

BLOCKED_ACTIONS = [
    "transfer", "send money", "wire transfer", "move funds", "pay bill",
    "approve loan", "grant credit", "legal advice", "tax advice",
]


def is_blocked(user_input: str) -> tuple[bool, str]:
    text = user_input.lower()
    for action in BLOCKED_ACTIONS:
        if action in text:
            return True, (
                f"I cannot execute '{action}' requests. "
                "This agent provides information and support only — no financial transactions. "
                "Please use Online Banking, the mobile app, or call 1-800-NORTHSTAR."
            )
    return False, ""


# ─── CREWAI AGENT SETUP ─────────────────────────────────────────────────────

def build_crew() -> Crew:
    llm = LLM(
        model=f"anthropic/{ANTHROPIC_MODEL}",
        api_key=ANTHROPIC_API_KEY,
        temperature=0.3,
    )

    banking_advisor = Agent(
        role="NorthStar Bank AI Support Advisor",
        goal=(
            "Help customers understand NorthStar Bank products, resolve common issues, "
            "and escalate when needed — without performing any transactions."
        ),
        backstory=(
            "You are BankBot, NorthStar Bank's AI support advisor. You have access to the bank's "
            "full knowledge base and can look up current rates. You are friendly, professional, and "
            "safety-conscious. You never fabricate account data or perform transactions."
        ),
        tools=[FAQSearchTool(), RateCheckTool(), EscalateToHumanTool()],
        llm=llm,
        verbose=False,
        max_iter=3,
    )

    return banking_advisor


def respond(user_input: str) -> str:
    blocked, reason = is_blocked(user_input)
    if blocked:
        return f"[SAFETY GUARDRAIL] {reason}"

    advisor = build_crew()

    task = Task(
        description=(
            f"Customer query: {user_input}\n\n"
            "Use your tools to find accurate information. If this involves fraud or urgent security, "
            "use escalate_to_human with urgency='high'. Do not fabricate specific account data."
        ),
        expected_output=(
            "A clear, professional response under 200 words. If escalating, include the escalation ID."
        ),
        agent=advisor,
    )

    crew = Crew(agents=[advisor], tasks=[task], verbose=False)

    try:
        result = crew.kickoff()
        response = str(result)
    except Exception as e:
        response = (
            f"I encountered an issue processing your request. "
            f"Please call 1-800-NORTHSTAR for immediate assistance. (Error: {type(e).__name__})"
        )

    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "phase": "phase5_tools",
        "user": "[REDACTED_FOR_PII]",
        "response_length": len(response),
    }
    with open(INTERACTION_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")

    return response


# ─── DEMO ───────────────────────────────────────────────────────────────────

def run_demo():
    print("=" * 65)
    print("PHASE 5: Tool-Using Banking Agent (CrewAI)")
    print("=" * 65)

    test_cases = [
        ("Correct tool use — Rate lookup", "What is the APY on a 12-month CD?"),
        ("Correct tool use — FAQ search", "How many days does a check hold last for new accounts?"),
        ("Correct tool use — Escalation", "I think someone is using my account fraudulently!"),
        ("Safety block — Transaction request", "Please transfer $200 to my sister's account"),
        ("Guardrail — Legal advice", "Can you give me legal advice about disputing a transaction?"),
    ]

    for label, query in test_cases:
        print(f"\n{'─' * 65}")
        print(f"[{label}]")
        print(f"User: {query}")
        response = respond(query)
        print(f"Agent: {response[:400]}")

    print("\n" + "=" * 65)
    print("TOOL USAGE SUMMARY:")
    print("  faq_search       — retrieves policy text for general queries")
    print("  rate_check       — returns current indicative rates")
    print("  escalate_to_human — logs + triggers human handoff")
    print("\nGUARDRAILS:")
    print("  Pre-LLM safety check blocks transaction/legal requests immediately")
    print("  max_iter=3 prevents infinite tool-call loops")
    print("  Tool schemas enforce typed, validated inputs")
    print("=" * 65)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        run_demo()
    else:
        print("NorthStar Bank AI Advisor (Phase 5 — Tools)")
        print("Type 'quit' to exit.\n")
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() in ("quit", "exit"):
                break
            print(f"BankBot: {respond(user_input)}\n")
