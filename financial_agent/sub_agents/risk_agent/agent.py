"""
Risk agent — called by decision_reasoner as an AgentTool.

Had to split into two agents because output_schema disables tools in ADK.
risk_scorer has the tools, risk_structurer has the schema.

risk_structurer uses include_contents="default" instead of {raw_risk} —
found out the hard way that state written inside an AgentTool sub-context
isn't reliably visible to the next agent via placeholders.
"""

from google.adk.agents import LlmAgent, SequentialAgent

from financial_agent.schemas  import RiskOutput
from financial_agent.settings import GEMINI_MODEL
from financial_agent.sub_agents.risk_agent.tools import (
    calculate_risk_score,
    get_market_data,
)


# Score the Risk 
# Has tools. No output_schema (ADK rule).
# Reads from state via placeholders. Writes plain text to state["raw_risk"].
risk_scorer = LlmAgent(
    name="risk_scorer",
    model=GEMINI_MODEL,
    description="Fetches live market data and calculates the deterministic risk score.",
    instruction="""
    You are an investment risk specialist.

    ## INPUTS
    **Ticker information:**
    {ticker_output}

    **Neutral financial facts:**
    {context}

    **Opening bull argument:**
    {bull_argument?}

    **Opening bear argument:**
    {bear_argument?}

    ## YOUR TASK
    1. Extract the ticker string from ticker_output (e.g. "TSLA").
    2. Call get_market_data(ticker=<ticker>) to fetch live market metrics.
       The tool returns result (core metrics), stats (alerts), additional_info (metadata).
       Use the values inside result for the next step.
    3. Call calculate_risk_score(metrics=<result_from_step_2>, context=<context>)
       The tool returns result (risk_score, risk_level), stats (flags, breakdown).
    4. Write a detailed plain text summary with ALL of these clearly labelled:
       RISK_SCORE: <number>
       RISK_LEVEL: <LOW / MEDIUM / HIGH>
       FLAGS: <comma-separated list>
       EXPLANATION: <2-3 sentences covering score, level, top flags>

    IMPORTANT: You MUST call both tools in order. Do not make up numbers.
    """,
    tools=[get_market_data, calculate_risk_score],
    output_key="raw_risk",
    include_contents="none",
)


# Structure the Risk Output 
# Has output_schema=RiskOutput. No tools (ADK rule).
# Uses include_contents="default" to read risk_scorer output from conversation.
# Does NOT use {raw_risk} placeholder — unreliable inside AgentTool sub-context.
risk_structurer = LlmAgent(
    name="risk_structurer",
    model=GEMINI_MODEL,
    description="Structures raw risk scoring results into the RiskOutput schema.",
    instruction="""
    You are a risk output formatter.
    Read the risk scoring results from the conversation above.
    The previous agent wrote a summary with RISK_SCORE, RISK_LEVEL, FLAGS, EXPLANATION.

    Extract and structure into the required fields:
    - risk_score:  the integer score (0-100)
    - risk_level:  LOW, MEDIUM, or HIGH
    - flags:       list of triggered flag name strings
    - explanation: the 2-3 sentence explanation

    Return all four fields exactly as specified.
    Do not add commentary or change the meaning.
    """,
    output_schema=RiskOutput,
    output_key="risk_output",
    include_contents="default",  # reads risk_scorer output from conversation — reliable inside AgentTool
)


# Risk Agent (SequentialAgent wrapper) 
# risk_scorer runs first  → tools → writes to conversation + state["raw_risk"]
# risk_structurer runs second → reads from conversation (include_contents="default")
risk_agent = SequentialAgent(
    name="risk_agent",
    description="Scores investment risk 0-100 using live market data. Called as AgentTool by decision_agent.",
    sub_agents=[risk_scorer, risk_structurer],
)