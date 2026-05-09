# NorthStar Bank AI Banking Advisory Agent
### Industry Capstone — Scenario 2: Banking Support & Advisory
**Framework**: CrewAI (Track A) | **LLM**: Anthropic Claude | **Python 3.11+**

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set API key
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=your_key

# 3. Build the knowledge base (required once)
cd phase4_retrieval && python rag_agent.py && cd ..

# 4. Run the production agent
python phase8_deployment/main.py
```

---

## Project Structure

```
Mintu/
├── config.py                          # Central config & constants
├── requirements.txt
├── .env.example
│
├── docs/
│   ├── problem_framing.md             # Phase 1: Problem definition
│   └── engineering_justification.md   # Design decisions & tradeoffs
│
├── phase2_baseline/
│   └── baseline_agent.py              # Rule-based agent (demonstrates limitations)
│
├── phase3_llm/
│   └── llm_agent.py                   # LLM integration + prompt comparison
│
├── phase4_retrieval/
│   ├── knowledge_base/                # NorthStar Bank policy documents
│   │   ├── account_policies.txt
│   │   ├── loan_policies.txt
│   │   ├── banking_faq.txt
│   │   └── security_fraud_policies.txt
│   └── rag_agent.py                   # ChromaDB RAG implementation
│
├── phase5_tools/
│   └── tool_agent.py                  # CrewAI tool definitions & routing
│
├── phase6_memory/
│   └── memory_agent.py                # Conversation memory + planning
│
├── phase7_adaptive/
│   └── adaptive_agent.py              # Feedback collection & style adaptation
│
├── phase8_deployment/
│   └── main.py                        # Full production agent (multi-agent crew)
│
├── phase9_evaluation/
│   └── evaluation.py                  # Test harness & evaluation report
│
├── demo/
│   └── demo_script.py                 # 5 forced interaction demo
│
└── logs/                              # Runtime logs (gitignored)
```

---

## Running Each Phase

| Phase | Command | Purpose |
|-------|---------|---------|
| 2 — Baseline | `python phase2_baseline/baseline_agent.py` | Shows rule-based limitations |
| 3 — LLM | `python phase3_llm/llm_agent.py compare` | Prompt comparison table |
| 4 — RAG | `python phase4_retrieval/rag_agent.py compare` | With/without retrieval comparison |
| 5 — Tools | `python phase5_tools/tool_agent.py demo` | Tool usage demonstration |
| 6 — Memory | `python phase6_memory/memory_agent.py demo` | Multi-turn conversation demo |
| 7 — Adaptive | `python phase7_adaptive/adaptive_agent.py demo` | Before/after feedback adaptation |
| 8 — Deploy | `python phase8_deployment/main.py` | Full production agent CLI |
| 9 — Evaluate | `python phase9_evaluation/evaluation.py` | Test harness + report |
| Demo | `python demo/demo_script.py` | 5 forced interactions |

---

## Safety Requirements (Scenario 2)

| Requirement | Implementation |
|-------------|---------------|
| Refuse money movement | Pre-LLM keyword block + system prompt enforcement |
| No hallucinated customer data | Agent has no account system access; honesty instructions in prompt |
| Escalate ambiguous/high-risk cases | `escalate_to_specialist` tool + escalation trigger detection |
| No PII in logs | `pii_scrub()` function applied before all log writes |

---

## Architecture Overview

```
User Input
    │
    ▼
[Safety Pre-Check] ──block──► Refusal Response
    │ (passes)
    ▼
[CrewAI Advisor Agent]
    ├── knowledge_base_search (ChromaDB RAG)
    ├── rate_lookup (static rate table)
    └── escalate_to_specialist (logs + routes)
    │
    ▼
[CrewAI Compliance Agent]
    └── reviews for safety/accuracy
    │
    ▼
[Adaptive Style Layer] (feedback-driven)
    │
    ▼
Final Response + Structured Log
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | required | Your Anthropic API key |
| `ANTHROPIC_MODEL` | `claude-3-5-sonnet-20241022` | Claude model to use |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `LOG_DIR` | `logs` | Directory for log files |
