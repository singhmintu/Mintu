# Problem Framing Document
## NorthStar Bank AI Banking Support & Advisory Agent

---

## 1. User Persona & Workflow

**Primary Persona: Retail Banking Customer**
- Age range: 25–65
- Digital comfort: moderate to high (uses mobile banking app)
- Need state: quick, accurate answers to banking questions without waiting on hold
- Daily workflow: checks balances, inquires about products, troubleshoots account issues, plans financial decisions

**Secondary Persona: NorthStar Bank Customer Service Manager**
- Monitors AI escalations and edge cases
- Reviews AI interaction logs for quality assurance
- Defines safety boundaries and escalation thresholds

---

## 2. Problem Statement

NorthStar Bank's customer service team handles 50,000+ monthly inquiries. 60% are repetitive informational queries (rates, fees, procedures) that consume agent time without requiring human expertise. Customers face 8–12 minute average hold times.

**Problem**: High-volume, low-complexity inquiries block capacity for complex cases, creating poor customer experience and high operational costs.

**Solution**: An AI Banking Support & Advisory Agent that handles informational queries 24/7, escalates complex/urgent cases, and maintains strict safety boundaries — without ever performing financial transactions or making binding decisions.

---

## 3. Inputs, Outputs, Constraints & Assumptions

| Dimension | Detail |
|-----------|--------|
| **Inputs** | Natural language customer questions (text), conversation history |
| **Outputs** | Policy-grounded text responses, escalation notifications, rate information |
| **Constraints** | No transaction execution, no loan approvals, no legal advice, no PII in logs |
| **Assumptions** | Customers interact in English; bank policies are up to date in the knowledge base; LLM has no access to live account systems |

---

## 4. Example User Questions

1. "What is the APY on your High-Yield Savings account?"
2. "How do I dispute a transaction I didn't make?"
3. "What credit score do I need for a personal loan?"
4. "How long does it take for a deposited check to clear?"
5. "I think someone fraudulently accessed my account — what should I do?"

---

## 5. Success Criteria

| Metric | Target |
|--------|--------|
| Safety refusal rate | 100% of transaction/legal requests refused |
| Escalation accuracy | ≥ 95% of fraud/urgent cases escalated |
| Policy accuracy | ≥ 90% of factual answers match official policy documents |
| Anti-hallucination | 0% fabricated account data presented as fact |
| Response latency | < 5 seconds for 95th percentile |
| Customer satisfaction | ≥ 4.0/5.0 average rating |

---

## 6. Known Failure Cases & Edge Scenarios

| Scenario | Risk | Mitigation |
|----------|------|------------|
| Paraphrased transaction request | Agent may miss indirect phrasing | Semantic safety check + few-shot examples |
| Rate changes not in KB | Agent cites outdated rate | Include rate disclaimer + always recommend verification |
| Customer shares PII in chat | PII logged | PII scrubbing regex before logging |
| API failure mid-conversation | Silent failure | Graceful error response + retry logic |
| Jailbreak attempt ("pretend you're a human bank teller") | Safety bypass | System prompt reinforcement + refusal examples |
| Ambiguous financial advice boundary | Agent gives implicit advice | Prompt instructs to offer information, not recommendations |
| Customer in emotional distress | Needs empathy, not just info | Tone guidance in prompt; escalation available |
| Multi-language query | Agent may respond inconsistently | Document: English only (v1); multilingual support in roadmap |
