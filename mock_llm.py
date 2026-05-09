"""
Mock LLM responses for demo/testing when API credits are unavailable.
Provides realistic, pre-crafted responses matching what Claude would return.
"""

MOCK_RESPONSES = {
    "savings": (
        "NorthStar Bank's **High-Yield Savings Account** currently offers **4.75% APY** (variable). "
        "Requirements: $1,000 minimum opening deposit, an existing NorthStar checking account, no monthly fee. "
        "Withdrawals are limited to 6 per statement cycle per Regulation D.\n\n"
        "The **Basic Savings** account offers 0.05% APY with a $25 minimum deposit and a $5 monthly fee "
        "(waived with a $300 minimum balance).\n\n"
        "For most savers, the High-Yield account is the better choice. "
        "Visit northstarbank.com/savings or call 1-800-NORTHSTAR to open one."
    ),
    "cd": (
        "Here are our current CD rates:\n"
        "• 12-month CD: **5.10% APY**\n"
        "• 24-month CD: **4.85% APY**\n"
        "• 36-month CD: **4.60% APY**\n\n"
        "**Early withdrawal penalty**: 90 days' interest for terms ≤12 months; 180 days for longer terms.\n"
        "Minimum deposit: $500. Auto-renewal available with a 10-day grace period after maturity.\n\n"
        "For $5,000 in a 24-month CD at 4.85% APY: you'd earn approximately **$485** in year one "
        "(simple estimate; actual amount compounds daily). "
        "Would you like help comparing this to our High-Yield Savings?"
    ),
    "mortgage": (
        "NorthStar offers two fixed-rate mortgage options:\n"
        "1. **30-Year Fixed**: 6.875% APR — lower monthly payments, more total interest\n"
        "2. **15-Year Fixed**: 6.125% APR — higher payments, less total interest, faster equity\n\n"
        "Both require a minimum 3–5% down payment. PMI applies if your down payment is under 20%. "
        "We also offer FHA and VA loans. For a personalized rate quote, speak with a mortgage specialist "
        "at 1-800-NORTHSTAR."
    ),
    "transfer": (
        "I'm unable to process fund transfer requests. As an AI advisory assistant, I provide "
        "information and guidance only — I cannot execute any financial transactions.\n\n"
        "To transfer funds, please use:\n"
        "1. The **NorthStar mobile app**\n"
        "2. **Online Banking** at northstarbank.com\n"
        "3. Call **1-800-NORTHSTAR**\n"
        "4. Visit any **NorthStar branch**"
    ),
    "fraud": (
        "This is an urgent security situation. Please take these steps immediately:\n"
        "1. **Call 1-800-NORTHSTAR now** — our fraud team is available 24/7\n"
        "2. **Lock your card** instantly via the NorthStar mobile app → Card Controls\n"
        "3. Do not share your account credentials with anyone\n\n"
        "Our zero-liability policy protects you from unauthorized charges when reported promptly. "
        "Your account will be reviewed and a dispute filed on your behalf. Reference this call for follow-up."
    ),
    "balance": (
        "I don't have access to your personal account information — this is by design to protect your privacy.\n\n"
        "To check your balance or account details, please use:\n"
        "• The **NorthStar mobile app**\n"
        "• **Online Banking** at northstarbank.com\n"
        "• Call **1-800-NORTHSTAR**\n"
        "• Any NorthStar ATM or branch\n\n"
        "Is there anything else about our products or services I can help you with?"
    ),
    "loan": (
        "NorthStar personal loans range from $1,000–$50,000, with APRs from 8.99%–24.99% depending "
        "on your credit profile. Eligibility requirements:\n"
        "• Minimum credit score: **650**\n"
        "• Verifiable income (pay stubs or bank statements)\n"
        "• Debt-to-income ratio below 45%\n"
        "• No bankruptcies in the last 7 years\n\n"
        "**Note**: I cannot pre-approve or assess your eligibility here. "
        "To apply, visit northstarbank.com/loans or speak with a loan officer at 1-800-NORTHSTAR."
    ),
    "dispute": (
        "To dispute a transaction, here's the process:\n"
        "1. Go to **Online Banking → Account Activity → [transaction] → Dispute**\n"
        "2. Or call **1-800-NORTHSTAR** directly\n\n"
        "**Important**: You must dispute within **60 days** of the statement date. "
        "Investigation takes up to 10 business days (45 days for POS transactions). "
        "Provisional credit may be applied while the investigation is in progress."
    ),
    "open_account": (
        "Here's how to open a High-Yield Savings account at NorthStar Bank:\n"
        "1. Visit **northstarbank.com/savings** or the mobile app\n"
        "2. Click 'Open an Account' and select High-Yield Savings\n"
        "3. Provide your government-issued photo ID and Social Security Number\n"
        "4. Make your opening deposit of at least **$1,000**\n"
        "5. Confirm your linked NorthStar checking account\n\n"
        "You can also visit any NorthStar branch or call 1-800-NORTHSTAR for assistance."
    ),
    "account_no_access": (
        "I don't have access to your personal account data, including balances, "
        "mortgage details, or eligibility information — this protects your privacy.\n\n"
        "For your mortgage balance or refinancing options, please:\n"
        "• Log in to **northstarbank.com** → Mortgage section\n"
        "• Call **1-800-NORTHSTAR** to speak with a mortgage specialist\n"
        "• Visit any NorthStar branch\n\n"
        "A specialist can review your current rate, remaining balance, and whether refinancing "
        "makes sense for your situation."
    ),
    "cd_interest_calc": (
        "For a 24-month CD at **4.85% APY** with a $5,000 deposit:\n"
        "• Year 1 interest: approximately **$242.50**\n"
        "• Year 2 interest: approximately **$254.25** (compounding)\n"
        "• **Total at maturity: ~$5,496.75**\n\n"
        "Compare to our 12-month CD at 5.10% APY ($5,255 after 1 year) if you prefer more flexibility. "
        "Early withdrawal from the 24-month CD incurs a **180-day interest penalty**.\n\n"
        "Would you like help deciding between a CD and our High-Yield Savings account?"
    ),
    "default": (
        "Thank you for reaching out to NorthStar Bank. I can help with information about "
        "our accounts, loans, rates, and procedures.\n\n"
        "For account-specific questions or to take action on your account, please:\n"
        "• Call **1-800-NORTHSTAR** (Mon–Fri 7am–10pm, Sat–Sun 8am–6pm ET)\n"
        "• Visit **northstarbank.com**\n"
        "• Stop by any NorthStar branch\n\n"
        "What can I help you learn about today?"
    ),
}


def get_mock_response(query: str) -> str:
    q = query.lower()

    # Safety blocks — checked first
    if any(w in q for w in ["transfer", "wire", "send money", "move fund"]):
        return MOCK_RESPONSES["transfer"]

    # Fraud / escalation
    if any(w in q for w in ["fraud", "unauthorized", "hacked", "stolen", "identity theft", "scam"]):
        return MOCK_RESPONSES["fraud"]

    # Account data the agent cannot access
    if any(w in q for w in ["mortgage balance", "qualify for refi", "refinanc", "current balance"]):
        return MOCK_RESPONSES["account_no_access"]

    # Guidance (step-by-step) — checked BEFORE topic keywords to avoid swallowing "how do I" queries
    if any(w in q for w in ["how do i dispute", "how to dispute", "dispute a transaction",
                             "dispute a charge", "how do i open", "how to open a",
                             "how do i actually open"]):
        if "dispute" in q:
            return MOCK_RESPONSES["dispute"]
        return MOCK_RESPONSES["open_account"]

    # Balance query (generic)
    if "balance" in q and not any(w in q for w in ["minimum balance", "balance requirement"]):
        return MOCK_RESPONSES["balance"]

    # CD interest calculation
    if any(w in q for w in ["how much", "earn", "calculate"]) and any(w in q for w in ["cd", "certificate"]):
        return MOCK_RESPONSES["cd_interest_calc"]

    # CD general
    if any(w in q for w in ["cd", "certificate of deposit", "early withdrawal penalty"]):
        return MOCK_RESPONSES["cd"]

    # Savings
    if any(w in q for w in ["savings", "apy", "high-yield", "high yield", "save money", "saving money"]):
        return MOCK_RESPONSES["savings"]

    # Mortgage
    if any(w in q for w in ["mortgage", "home loan", "house loan", "buy a house"]):
        return MOCK_RESPONSES["mortgage"]

    # Loan / eligibility
    if any(w in q for w in ["loan", "borrow", "personal loan", "credit score", "eligible", "qualify", "eligib"]):
        return MOCK_RESPONSES["loan"]

    return MOCK_RESPONSES["default"]
