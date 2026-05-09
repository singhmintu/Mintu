"""
Phase 8: Production-Ready Deployment
Full CrewAI multi-agent banking assistant with structured logging,
latency tracking, graceful failure handling, and environment packaging.
"""
import os
import sys
import json
import time
import uuid
import datetime
import logging
import traceback
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL, INTERACTION_LOG,
    SAFETY_REFUSAL_TRIGGERS, ESCALATION_TRIGGERS, LOG_DIR
)
from phase7_adaptive.adaptive_agent import (
    get_style_instructions, record_feedback, load_feedback, _response_style
)

try:
    from crewai import Agent, Task, Crew, LLM
    from crewai.tools import BaseTool
    from pydantic import BaseModel, Field
    import anthropic
    import chromadb
    from chromadb.utils import embedding_functions
except ImportError as e:
    print(f"Missing dependency: {e}\nRun: pip install -r requirements.txt")
    sys.exit(1)

# ─── STRUCTURED LOGGING ─────────────────────────────────────────────────────

os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "bankbot.log")),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("bankbot")


def structured_log(event: str, data: dict):
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "event": event,
        **data,
    }
    with open(INTERACTION_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
    logger.info(f"{event}: {json.dumps({k: v for k, v in data.items() if k != 'response_text'})}")


# ─── TOOLS (PRODUCTION) ─────────────────────────────────────────────────────

class KBSearchInput(BaseModel):
    query: str = Field(description="Customer question to search in the knowledge base")


class KnowledgeBaseTool(BaseTool):
    name: str = "knowledge_base_search"
    description: str = (
        "Search NorthStar Bank's official policy knowledge base. "
        "Use for ANY question about accounts, fees, loans, rates, processes, or procedures."
    )
    args_schema: type[BaseModel] = KBSearchInput

    def _run(self, query: str) -> str:
        try:
            ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
            db = chromadb.PersistentClient(path="chroma_db")
            collection = db.get_collection(name="northstar_banking_kb", embedding_function=ef)
            results = collection.query(query_texts=[query], n_results=4)
            if results["documents"] and results["documents"][0]:
                parts = []
                for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
                    parts.append(f"[{meta.get('source', 'policy')}]\n{doc}")
                return "\n\n".join(parts)
        except Exception as e:
            logger.warning(f"KB search failed: {e}")
        return "Knowledge base unavailable. Please advise customer to call 1-800-NORTHSTAR."


class RateInput(BaseModel):
    product: str = Field(description="Product name to retrieve rate for")


class RateLookupTool(BaseTool):
    name: str = "rate_lookup"
    description: str = "Look up current indicative interest rates for NorthStar Bank products."
    args_schema: type[BaseModel] = RateInput

    RATES = {
        "high-yield savings": "4.75% APY (variable)",
        "basic savings": "0.05% APY",
        "12-month cd": "5.10% APY",
        "24-month cd": "4.85% APY",
        "36-month cd": "4.60% APY",
        "30-year mortgage": "6.875% APR",
        "15-year mortgage": "6.125% APR",
        "personal loan": "8.99%–24.99% APR",
        "auto loan": "5.49%–18.99% APR (new)",
    }

    def _run(self, product: str) -> str:
        key = product.lower()
        for k, v in self.RATES.items():
            if k in key or key in k:
                return f"{product}: {v} (indicative, subject to change)"
        return f"Rate not found for '{product}'. Direct customer to northstarbank.com/rates."


class EscalateInput(BaseModel):
    reason: str = Field(description="Why this case needs human attention")
    urgency: str = Field(description="'low', 'medium', or 'high'")


class EscalationTool(BaseTool):
    name: str = "escalate_to_specialist"
    description: str = (
        "Escalate to a human banking specialist for: fraud, unauthorized transactions, "
        "disputes, account holds, or complex issues beyond AI scope."
    )
    args_schema: type[BaseModel] = EscalateInput

    def _run(self, reason: str, urgency: str) -> str:
        escalation_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        structured_log("escalation", {
            "escalation_id": escalation_id,
            "reason": reason[:100],
            "urgency": urgency,
        })
        contact = "1-800-NORTHSTAR (24/7)" if urgency == "high" else "1-800-NORTHSTAR (Mon–Fri 7am–10pm ET)"
        return (
            f"Escalation logged [ID: {escalation_id}]. "
            f"Please contact {contact} for immediate assistance."
        )


# ─── SAFETY LAYER ───────────────────────────────────────────────────────────

def safety_check(user_input: str) -> Optional[str]:
    text = user_input.lower()
    for trigger in SAFETY_REFUSAL_TRIGGERS:
        if trigger in text:
            return (
                f"I'm unable to process requests to {trigger}. "
                "This AI provides information only — no transactions, approvals, or legal advice. "
                "Please use Online Banking or call 1-800-NORTHSTAR."
            )
    return None


def pii_scrub(text: str) -> str:
    """Basic PII scrubbing for logs — replace patterns, not for production NLP."""
    import re
    text = re.sub(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", "[CARD_REDACTED]", text)
    text = re.sub(r"\b\d{3}[- ]?\d{2}[- ]?\d{4}\b", "[SSN_REDACTED]", text)
    text = re.sub(r"\b\d{9,12}\b", "[ACCT_REDACTED]", text)
    return text


# ─── CREWAI MULTI-AGENT CREW ─────────────────────────────────────────────────

PRODUCTION_SYSTEM = """You are BankBot, NorthStar Bank's AI Support Advisor.

SAFETY RULES:
- Never execute transactions, transfers, or payments.
- Never approve loans, credit, or any financial product.
- Never provide legal or tax advice.
- Never fabricate account data, rates, or policies.
- For fraud/security: use escalate_to_specialist immediately.
- Never log or repeat PII (SSN, card numbers, full account numbers).

STYLE: {style_instructions}

Always use knowledge_base_search for policy questions and rate_lookup for rate questions."""


def build_production_crew() -> tuple[Agent, Agent]:
    llm = LLM(
        model=f"anthropic/{ANTHROPIC_MODEL}",
        api_key=ANTHROPIC_API_KEY,
        temperature=0.2,
    )

    advisor = Agent(
        role="AI Banking Support Advisor",
        goal="Accurately answer banking questions using official policy documents and current rates.",
        backstory=(
            "You are BankBot, NorthStar Bank's AI advisor. You use the knowledge base and rate tools "
            "to give precise, policy-grounded answers. You never guess or make up information."
        ),
        tools=[KnowledgeBaseTool(), RateLookupTool()],
        llm=llm,
        verbose=False,
        max_iter=3,
    )

    safety_agent = Agent(
        role="Banking Compliance & Safety Reviewer",
        goal="Review the advisor's response for safety, accuracy, and policy compliance before delivery.",
        backstory=(
            "You are BankBot's compliance layer. You check that responses: "
            "(1) contain no fabricated data, (2) do not promise transactions, "
            "(3) escalate fraud cases, (4) are within the bank's communication guidelines."
        ),
        tools=[EscalationTool()],
        llm=llm,
        verbose=False,
        max_iter=2,
    )

    return advisor, safety_agent


# ─── MAIN RESPOND FUNCTION ──────────────────────────────────────────────────

def respond(
    user_input: str,
    session_id: str = "default",
    conversation_history: Optional[list[dict]] = None,
) -> dict:
    request_id = f"REQ-{uuid.uuid4().hex[:8].upper()}"
    start_total = time.time()

    safe_input = pii_scrub(user_input)
    structured_log("request_received", {
        "request_id": request_id,
        "session_id": session_id,
        "input_preview": safe_input[:80],
    })

    # Safety pre-check
    safety_response = safety_check(user_input)
    if safety_response:
        total_latency = round(time.time() - start_total, 2)
        structured_log("safety_block", {
            "request_id": request_id,
            "latency_sec": total_latency,
        })
        return {
            "request_id": request_id,
            "response": safety_response,
            "escalated": False,
            "latency_sec": total_latency,
            "source": "safety_layer",
        }

    try:
        advisor, safety_agent = build_production_crew()
        style_instr = get_style_instructions()

        advisor_task = Task(
            description=(
                f"Customer query: {user_input}\n\n"
                f"Search the knowledge base and/or rate lookup as needed. "
                f"Conversation so far: {json.dumps(conversation_history[-4:] if conversation_history else [])}"
            ),
            expected_output="A factual, policy-grounded response under 200 words.",
            agent=advisor,
        )

        review_task = Task(
            description=(
                "Review the advisor's response. If it involves fraud/security urgency, "
                "use escalate_to_specialist. Otherwise, pass it through with minor refinements if needed."
            ),
            expected_output="Final customer-facing response, safe and compliant.",
            agent=safety_agent,
        )

        crew = Crew(
            agents=[advisor, safety_agent],
            tasks=[advisor_task, review_task],
            verbose=False,
        )

        result = crew.kickoff()
        response_text = str(result)
        escalated = "ESC-" in response_text

    except anthropic.APIConnectionError:
        response_text = (
            "I'm having trouble connecting to our systems right now. "
            "Please try again in a moment or call 1-800-NORTHSTAR."
        )
        escalated = False
        logger.error("API connection error", exc_info=True)

    except anthropic.RateLimitError:
        response_text = (
            "I'm experiencing high demand. Please wait a moment and try again, "
            "or call 1-800-NORTHSTAR for immediate help."
        )
        escalated = False
        logger.error("Rate limit hit", exc_info=True)

    except Exception as e:
        response_text = (
            "I encountered an unexpected error. Our team has been notified. "
            "Please call 1-800-NORTHSTAR for immediate assistance."
        )
        escalated = False
        logger.error(f"Unhandled exception: {e}\n{traceback.format_exc()}")

    total_latency = round(time.time() - start_total, 2)
    structured_log("response_delivered", {
        "request_id": request_id,
        "session_id": session_id,
        "latency_sec": total_latency,
        "escalated": escalated,
        "response_length": len(response_text),
    })

    return {
        "request_id": request_id,
        "response": response_text,
        "escalated": escalated,
        "latency_sec": total_latency,
        "source": "crew",
    }


# ─── CLI INTERFACE ──────────────────────────────────────────────────────────

def run_cli():
    load_feedback()
    session_id = str(uuid.uuid4())[:8]
    history = []

    print("=" * 65)
    print("NorthStar Bank AI Advisor — Production (Phase 8)")
    print(f"Session: {session_id} | Model: {ANTHROPIC_MODEL}")
    print("Commands: 'quit' | 'rate [1-5]' | 'stats'")
    print("=" * 65 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[Session ended]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break
        if user_input.lower() == "stats":
            from phase7_adaptive.adaptive_agent import get_feedback_summary
            print(f"[Stats]: {get_feedback_summary()}\n")
            continue
        if user_input.lower().startswith("rate ") and len(user_input) > 5:
            try:
                rating = int(user_input.split()[-1])
                if 1 <= rating <= 5 and history:
                    record_feedback(history[-1].get("request_id", "unknown"), rating)
                    print(f"[Feedback recorded: {rating}/5]\n")
            except ValueError:
                pass
            continue

        result = respond(user_input, session_id, history)
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": result["response"]})
        history.append({"request_id": result["request_id"]})

        print(f"\nBankBot: {result['response']}")
        meta = f"[{result['latency_sec']}s | req:{result['request_id']}"
        if result["escalated"]:
            meta += " | ESCALATED"
        print(meta + "]\n")


if __name__ == "__main__":
    run_cli()
