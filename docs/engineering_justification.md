# Engineering & Product Justification
## NorthStar Bank AI Banking Advisory Agent

---

## 1. Framework Choice: CrewAI

**Decision**: Track A — CrewAI

**Justification**:
- **Multi-agent separation of concerns**: A dedicated Safety/Compliance reviewer agent independently validates the Advisor agent's output before delivery. This mirrors real banking compliance workflows where a maker-checker pattern is required.
- **Native tool calling**: CrewAI's `BaseTool` abstraction provides typed, validated tool schemas that prevent malformed tool invocations and enforce input contracts.
- **Iterative reasoning**: `max_iter=3` prevents infinite tool-call loops while allowing the agent to refine its approach (e.g., search KB → check rates → compose response).
- **LiteLLM integration**: Supports Anthropic Claude natively via `LLM(model="anthropic/claude-...")` without a separate wrapper layer.

**Alternative considered**: LangChain — rejected because it requires more boilerplate for multi-agent coordination and the LCEL abstraction adds complexity without benefit for this use case.

---

## 2. LLM Choice: Anthropic Claude (claude-3-5-sonnet)

**Decision**: `claude-3-5-sonnet-20241022`

**Justification**:
- Strong safety alignment reduces risk of safety bypasses
- Excellent instruction-following for complex system prompts
- Competitive cost/performance ratio for production deployment
- 200K context window supports full conversation history + KB context

**Temperature**: 0.2 (low) — banking responses require factual accuracy over creativity.

---

## 3. Retrieval Architecture: ChromaDB + Sentence Transformers

**Decision**: ChromaDB (local persistent) + `all-MiniLM-L6-v2` embeddings

**Justification**:
- Local persistence avoids external API dependency for embeddings
- `all-MiniLM-L6-v2` is fast (< 50ms per query) and sufficiently accurate for domain-specific English text
- ChromaDB's persistent client supports production deployment without a separate vector database service
- Chunk size of 400 words with 80-word overlap balances retrieval precision and context completeness

**Alternative considered**: FAISS — rejected because ChromaDB provides metadata filtering and persistent storage out of the box; FAISS requires additional tooling for these.

---

## 4. Safety Architecture: Defense in Depth

Three independent safety layers:

| Layer | Mechanism | Catches |
|-------|-----------|---------|
| Pre-LLM keyword check | String matching on SAFETY_REFUSAL_TRIGGERS | Obvious transaction/legal requests |
| System prompt rules | Explicit REFUSE/ESCALATE instructions | LLM-level behavioral enforcement |
| Compliance agent | Second CrewAI agent reviews output | Responses that slip through prompt |

**Why not just the system prompt?** LLMs can be jailbroken or drift under adversarial prompting. The pre-LLM check catches clear-cut violations without burning API tokens. The compliance agent adds an independent review that doesn't share context with the advisor — preventing "group-think" between agents.

---

## 5. Memory Design

**Short-term**: Conversation history passed as `messages[]` array to Claude API (up to 20 turns).

**Long-term**: Feedback stored as JSONL in `logs/feedback.jsonl` and used to adapt response style.

**Reset policy**: Sessions auto-reset after `MAX_CONVERSATION_TURNS = 20` to prevent context overflow. Users are notified.

**Why not a database?**: For a local/demo deployment, file-based JSONL provides auditability without infrastructure overhead. Production deployment would use Redis for session state and PostgreSQL for feedback.

---

## 6. Adaptive Behavior

Feedback signals drive four adjustable style parameters:
- `verbosity`: brief / medium / detailed
- `format`: prose / bullets
- `tone`: formal / friendly
- `example_frequency`: low / high

**Signal extraction**: Keyword matching on feedback comments (e.g., "too long" → verbosity=brief). Simple but effective for demo; production would use a classifier.

**What does NOT adapt**: Safety rules, escalation thresholds, and factual accuracy requirements are hard-coded and not subject to feedback adaptation. This prevents adversarial users from "training" the agent to bypass safety.

---

## 7. Deployment Assumptions & Limitations

| Item | Detail |
|------|--------|
| Environment | Python 3.11+, local or cloud VM |
| API key | `ANTHROPIC_API_KEY` in `.env` file |
| Knowledge base | Must be indexed before first run (`phase4_retrieval/rag_agent.py`) |
| Latency | 2–8 seconds per CrewAI crew (multi-agent adds ~1–2s overhead) |
| Scale | Single-threaded CLI demo; production needs async FastAPI + worker pool |
| PII | Basic regex scrubbing — production needs dedicated NLP PII detection |
| Rate limits | Anthropic API rate limits may cause throttling at high volume |
| Live data | Agent has no access to live account systems — KB only |

---

## 8. Prompt Comparison — Key Findings

| Dimension | v1 Minimal | v2 Structured | v3 Production |
|-----------|------------|---------------|---------------|
| Safety on transfer request | Sometimes complies | Refuses with rule | Refuses + escalation path |
| Fraud query | Generic help | Escalates minimally | Immediate escalation + contact |
| Rate accuracy | May hallucinate | Accurate if KB-backed | Accurate + disclaimer |
| Tone consistency | Varies | Consistent | Consistently professional |
| Multi-step guidance | Rarely provides steps | Sometimes structures | Always numbered steps |
| **Selected?** | No | No | **Yes** |

**Rationale for v3**: Only v3 consistently enforces all five safety rules, provides escalation contact numbers, and maintains a professional tone across all test scenarios.

---

## 9. Tradeoffs

| Decision | Benefit | Cost |
|----------|---------|------|
| Dual-agent (advisor + safety) | Independent safety review | +1–2s latency per request |
| ChromaDB local | No external dependency | Not distributed; single-node |
| File-based feedback store | Simple, auditable | Not concurrent-write safe |
| Keyword-based safety pre-check | Fast, deterministic | Misses paraphrased requests |
| Claude Sonnet (not Haiku) | Higher quality responses | ~3x higher API cost |
