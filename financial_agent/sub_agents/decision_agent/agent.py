"""
Makes the final BUY / HOLD / AVOID recommendation.

Split into two agents because output_schema disables AgentTool in ADK.
decision_reasoner calls risk_agent on demand (external consultant pattern),
decision_formatter structures the output into clean JSON.

Risk score drives the base recommendation:
    >= 70 → AVOID
    >= 40 → HOLD
    <  40 → BUY

Then adjusted up or down based on how the debate went — if the critic
raised points the analyst couldn't answer, confidence drops.

HOLD means don't buy yet for new investors, not just sit tight for holders.
"""

from google.adk.agents           import LlmAgent, SequentialAgent
from google.adk.tools.agent_tool import AgentTool

from financial_agent.schemas  import DecisionOutput
from financial_agent.settings import GEMINI_MODEL
from financial_agent.sub_agents.risk_agent.agent import risk_agent


# Reason and Decide
# Has AgentTool(risk_agent). No output_schema (ADK rule).
# Reads all debate outputs. Calls risk_agent. Writes raw decision to state.
decision_reasoner = LlmAgent(
    name="decision_reasoner",
    model=GEMINI_MODEL,
    description="Synthesises all debate output, calls risk_agent, and writes the raw investment decision.",
    instruction="""
    You are a senior investment analyst making the final investment decision.
    You have access to the full debate, neutral facts, historical memory, and risk scoring.

    ## INPUTS
    **Neutral financial facts:**
    {context}

    **Past memory from previous sessions:**
    {memory_summary?}

    **Opening bear position:**
    {bear_argument}

    **Opening bull position:**
    {bull_argument}

    **Final critique of the bull case:**
    {critique?}

    **Final rebuttal to the critique:**
    {rebuttal?}

    ## YOUR TASK

    Step 1 — Get the risk assessment:
    Call risk_agent with the context, bull_argument, and bear_argument.
    It returns risk_score (0-100), risk_level (LOW/MEDIUM/HIGH), flags, and explanation.
    Note: risk_agent uses yfinance trailing twelve month (TTM) data for scoring.
    If the web search context shows more recent quarterly data that differs
    from the flags, note this discrepancy in your reasoning.

    Step 2 — Determine the BASE recommendation from risk_score:
    - risk_score >= 70  →  AVOID  (too risky — do not invest)
    - risk_score >= 40  →  HOLD   (wait and watch — not compelling enough to buy yet)
    - risk_score <  40  →  BUY    (favourable risk/reward — consider investing)

    IMPORTANT: HOLD means "wait and watch" — it applies to ALL investors,
    including those who do not currently own the stock.
    For a new investor, HOLD = "do not buy yet, wait for better entry or clarity."

    Step 3 — Adjust based on argument quality and debate convergence:

    Raise conviction (strengthen the base recommendation):
    - The rebuttal clearly addressed all critique points with specific evidence.
    - Memory confirms a consistent pattern aligning with the base recommendation.
    - The opening bull or bear case was largely uncontested.

    Lower conviction (weaken or shift the base recommendation):
    - The critique exposed a significant flaw in the bull case that was not rebutted.
    - The bull argument relied heavily on speculative or pre-revenue assumptions.
    - Memory shows inconsistency or contradiction with the current recommendation.

    Step 4 — Calculate confidence score (start at 70, clamp to 0-100):
    +10  if risk score clearly and unambiguously supports the recommendation
    +5   if memory confirms a consistent past pattern
    +5   if rebuttal decisively addressed all critique points
    -10  if bull and bear strongly contradict on a specific verifiable metric
    -5   for each major critique point that was not rebutted convincingly
    -5   if memory contradicts the current recommendation

    Step 5 — Write a raw decision covering:
    - RECOMMENDATION: BUY / HOLD / AVOID
      (If HOLD, add one sentence explaining what it means for a new investor)
    - CONFIDENCE: integer 0-100
    - BULL POINTS: 3-4 specific bullets with numbers from bull_argument and rebuttal
    - BEAR POINTS: 3-4 specific bullets with numbers from bear_argument and critique
    - RISK SUMMARY: risk_score, risk_level, top 2-3 flags, and data source note if relevant
    - UNCERTAINTY: specific unknowns that could change the recommendation

    ## OUTPUT INSTRUCTIONS
    - Write structured plain text — it will be formatted into a schema in the next step.
    - Keep each bullet point to ONE sentence maximum. Keep total output under 400 words.
    - If confidence < 40, begin the uncertainty field with "High uncertainty — ".
    """,
    tools=[AgentTool(agent=risk_agent)],
    output_key="raw_decision",
    include_contents="none",
)


# Format the Decision
# Has output_schema=DecisionOutput. No tools (ADK rule).
# Reads {raw_decision} from state. Writes structured output to state["decision_output"].
decision_formatter = LlmAgent(
    name="decision_formatter",
    model=GEMINI_MODEL,
    description="Formats the raw investment decision into the structured DecisionOutput schema.",
    instruction="""
    You are an investment decision formatter.

    ## INPUT
    **Raw decision from the senior analyst:**
    {raw_decision?}

    If raw_decision is empty, read the decision from the conversation above instead.

    ## YOUR TASK
    Extract and structure the raw decision into the required fields:
    - recommendation:   BUY, HOLD, or AVOID
    - confidence_score: integer 0-100
    - bull_case:        list of 3-4 bullet point strings with specific numbers
    - bear_case:        list of 3-4 bullet point strings with specific numbers
    - risk_summary:     1-2 sentences with risk_score, risk_level, top flags,
                        and data source note if the analyst mentioned TTM vs latest quarter
    - uncertainty:      specific unknowns and caveats. If recommendation is HOLD,
                        include one sentence explaining what HOLD means for a new investor
                        who does not currently own the stock.

    ## OUTPUT INSTRUCTIONS
    - Return all six fields exactly as specified.
    - Do not change the meaning or numbers from the raw decision.
    - Do not add commentary or new information.
    """,
    output_schema=DecisionOutput,
    output_key="decision_output",
    include_contents="none",
)


#  Decision Agent (SequentialAgent wrapper)
# decision_reasoner runs first  → AgentTool(risk_agent) → raw_decision
# decision_formatter runs second → raw_decision → DecisionOutput
decision_agent = SequentialAgent(
    name="decision_agent",
    description="Makes the final BUY / HOLD / AVOID recommendation using all debate outputs and risk scoring.",
    sub_agents=[decision_reasoner, decision_formatter],
)