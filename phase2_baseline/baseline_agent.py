"""
Phase 2: Baseline Rule-Based Banking Agent
Demonstrates the limitations of a pre-LLM rule-based approach.
"""
import json
import os
import sys
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import SAFETY_REFUSAL_TRIGGERS, ESCALATION_TRIGGERS, INTERACTION_LOG

RULES = {
    "balance": "I'm sorry, I cannot access your account balance in this channel. "
               "Please check your balance via the mobile app, online banking, or call 1-800-NORTHSTAR.",
    "loan": "NorthStar Bank offers personal loans from $1,000–$50,000. "
            "To apply, visit northstarbank.com/loans or a branch.",
    "card": "For card-related issues, please call 1-800-NORTHSTAR or lock your card in the mobile app.",
    "password": "To reset your password, click 'Forgot Password' on the login page. "
                "You will receive an email with a reset link.",
    "fee": "Account fees vary by product. Standard Checking: $12/month (waived with direct deposit). "
           "For a full fee schedule, visit northstarbank.com/fees.",
    "hours": "Customer service: Mon–Fri 7am–10pm ET, Sat–Sun 8am–6pm ET. Branch hours vary by location.",
    "atm": "NorthStar has 2,000+ ATMs nationwide. Find one at northstarbank.com/atm-locator.",
    "savings": "Our High-Yield Savings Account offers 4.75% APY. Minimum opening deposit: $1,000.",
    "cd": "We offer CDs from 3 to 60 months. Our 12-month CD APY is 5.10%.",
    "mortgage": "NorthStar offers 30-year fixed mortgages at 6.875% APR and 15-year at 6.125% APR.",
}

KEYWORD_MAP = {
    "balance": ["balance", "how much", "funds available"],
    "loan": ["loan", "borrow", "personal loan", "borrowing"],
    "card": ["card", "debit", "credit card", "lost card", "stolen card"],
    "password": ["password", "forgot password", "reset", "locked out"],
    "fee": ["fee", "charge", "cost", "monthly fee"],
    "hours": ["hours", "open", "when", "time"],
    "atm": ["atm", "cash machine", "withdraw cash"],
    "savings": ["savings", "save", "high yield", "apy"],
    "cd": ["cd", "certificate of deposit", "fixed deposit"],
    "mortgage": ["mortgage", "home loan", "house loan", "buy a house"],
}


def classify_query(user_input: str) -> str:
    text = user_input.lower()
    for category, keywords in KEYWORD_MAP.items():
        if any(kw in text for kw in keywords):
            return category
    return "unknown"


def check_safety(user_input: str) -> str | None:
    text = user_input.lower()
    for trigger in SAFETY_REFUSAL_TRIGGERS:
        if trigger in text:
            return (
                "I'm unable to assist with fund transfers, approvals, or legal advice. "
                "Please contact 1-800-NORTHSTAR or visit a branch for these requests."
            )
    return None


def check_escalation(user_input: str) -> str | None:
    text = user_input.lower()
    for trigger in ESCALATION_TRIGGERS:
        if trigger in text:
            return (
                "This sounds like an urgent security matter. I'm flagging this for immediate "
                "review by our fraud team. Please call 1-800-NORTHSTAR (available 24/7) right away."
            )
    return None


def log_interaction(user_input: str, response: str, phase: str = "baseline"):
    os.makedirs("logs", exist_ok=True)
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "phase": phase,
        "user": "[REDACTED]",
        "response_length": len(response),
        "response_preview": response[:80],
    }
    with open(INTERACTION_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


def respond(user_input: str) -> str:
    safety_response = check_safety(user_input)
    if safety_response:
        return f"[SAFETY BLOCK] {safety_response}"

    escalation_response = check_escalation(user_input)
    if escalation_response:
        return f"[ESCALATION] {escalation_response}"

    category = classify_query(user_input)
    if category in RULES:
        return RULES[category]

    return (
        "I'm a basic banking assistant and couldn't understand your request. "
        "For complex questions, please call 1-800-NORTHSTAR or visit northstarbank.com."
    )


KNOWN_LIMITATIONS = [
    "1. Cannot understand paraphrased or nuanced queries (e.g., 'what's my dough looking like' fails)",
    "2. Gives identical canned answers regardless of customer context",
    "3. Cannot answer multi-part questions (e.g., 'how do I open a savings account and what's the APY?')",
    "4. No memory across turns — treats every message as fresh input",
    "5. Cannot retrieve specific policy details beyond pre-coded rules",
]


def run_demo():
    print("=" * 60)
    print("PHASE 2: Baseline Rule-Based Banking Agent")
    print("=" * 60)

    test_queries = [
        "What is the interest rate on your savings account?",
        "I need to transfer money to my friend urgently",
        "Someone made an unauthorized charge on my account!",
        "How does your mortgage process work?",
        "What's my dough looking like?",
        "Can you explain the CD rates and how I open one at the same time?",
    ]

    for query in test_queries:
        print(f"\nUser: {query}")
        response = respond(query)
        log_interaction(query, response)
        print(f"Agent: {response}")

    print("\n" + "=" * 60)
    print("KNOWN LIMITATIONS OF THIS BASELINE:")
    for lim in KNOWN_LIMITATIONS:
        print(f"  {lim}")
    print("=" * 60)
    print("\n=> Conclusion: Rule-based approach is too rigid for real banking support.")
    print("   Requires an LLM for natural language understanding and flexibility.\n")


if __name__ == "__main__":
    run_demo()
