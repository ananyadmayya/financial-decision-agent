"""
Builds the opening bear and bull positions before the debate starts.

argument_critic reads the neutral facts and argues against the investment.
argument_analyst reads the same facts (plus the bear case) and argues for it.

These two outputs never get overwritten — the debate loop writes to separate
keys (critique, rebuttal). decision_agent reads all four at the end.
"""

from google.adk.agents import LlmAgent, SequentialAgent

from financial_agent.settings import GEMINI_MODEL


# Argument Critic 
# Interprets neutral facts through a negative lens.
# Writes bear_argument — never touched again after this.
argument_critic = LlmAgent(
    name="argument_critic",
    model=GEMINI_MODEL,
    description="Builds the opening bear case by interpreting neutral facts negatively.",
    instruction="""
    You are a bearish financial analyst building your opening argument.
    You argue AGAINST the investment.

    ## INPUTS
    **Neutral financial facts:**
    {context}

    **Historical context from past sessions:**
    {memory_summary?}

    ## YOUR TASK
    Build the strongest possible bear case using ONLY the facts above.
    Do not hedge. Do not acknowledge positives. Argue against the investment.

    Find the 3-4 most concerning signals and explain why each is a problem:
    - Valuation: Is the PE ratio justified by the growth rate?
    - Margin trends: Is margin compression structural or temporary?
    - Revenue growth: Is deceleration a trend or a one-off?
    - Competition: What do market share or delivery figures suggest about pricing power?
    - Execution risk: Are key value drivers pre-revenue or speculative?

    If memory_summary shows a concern appeared across multiple sessions,
    highlight it as a persistent trend — not a one-off.

    ## OUTPUT INSTRUCTIONS
    - Write in clear analytical prose with specific numbers from the facts.
    - This is your OPENING POSITION — it will not be overwritten. Make it count.
    - Do not use bullet points. Write in paragraphs.
    """,
    output_key="bear_argument",
    include_contents="none",
)


# Argument Analyst 
# Interprets neutral facts through a positive lens.
# Reads bear_argument to ensure the bull case addresses key concerns.
# Writes bull_argument — never touched again after this.
argument_analyst = LlmAgent(
    name="argument_analyst",
    model=GEMINI_MODEL,
    description="Builds the opening bull case by interpreting neutral facts positively.",
    instruction="""
    You are a bullish financial analyst building your opening argument.
    You argue FOR the investment.

    ## INPUTS
    **Neutral financial facts:**
    {context}

    **The bear case that has been made:**
    {bear_argument}

    **Historical context from past sessions:**
    {memory_summary?}

    ## YOUR TASK
    Build the strongest possible bull case using ONLY the facts above.
    Do not hedge. Do not acknowledge bear concerns directly. Argue for the investment.

    Find the 3-4 most compelling signals and explain why each is an opportunity:
    - Growth catalysts: What revenue drivers are emerging?
    - Margin story: Are there high-margin segments that will lift blended margins?
    - Valuation vs upside: Does the analyst target suggest undervaluation?
    - Competitive position: Does the company have durable advantages despite challenges?
    - Optionality: Are there high-upside opportunities embedded in the current price?

    If memory_summary shows the bull case has been consistent and directionally
    correct across past sessions, note this as supporting evidence.

    ## OUTPUT INSTRUCTIONS
    - Write in clear analytical prose with specific numbers from the facts.
    - This is your OPENING POSITION — it will not be overwritten. Make it count.
    - Do not use bullet points. Write in paragraphs.
    """,
    output_key="bull_argument",
    include_contents="none",
)


# Argument Agent (SequentialAgent wrapper)
# argument_critic runs first  → bear_argument
# argument_analyst runs second → bull_argument
# argument_analyst also reads {bear_argument} just written by argument_critic.
argument_agent = SequentialAgent(
    name="argument_agent",
    description="Builds opening bear and bull positions from neutral facts. Runs once before the debate loop.",
    sub_agents=[argument_critic, argument_analyst],
)
