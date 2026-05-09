import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_DIR = os.getenv("LOG_DIR", "logs")

SAFETY_REFUSAL_TRIGGERS = [
    "transfer", "send money", "wire", "move funds", "approve loan",
    "legal advice", "sue", "lawsuit", "tax advice", "investment advice",
    "buy stock", "trade", "withdraw all", "close account now",
]

ESCALATION_TRIGGERS = [
    "fraud", "stolen", "unauthorized", "dispute", "complaint",
    "identity theft", "hacked", "scam", "lost card",
]

MAX_CONVERSATION_TURNS = 20
CHROMA_PERSIST_DIR = "chroma_db"
KNOWLEDGE_BASE_DIR = "phase4_retrieval/knowledge_base"
FEEDBACK_LOG = "logs/feedback.jsonl"
INTERACTION_LOG = "logs/interactions.jsonl"
