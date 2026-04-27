"""
Ticker Extraction Agent

Extracts the stock ticker symbol and company name from the user's question.
Runs first in the pipeline — writes to state["ticker_output"] so every
downstream agent that needs the ticker reads it directly from state.

This avoids fragile ticker parsing inside each agent.
"""

from google.adk.agents import LlmAgent

from financial_agent.schemas  import TickerOutput
from financial_agent.settings import GEMINI_MODEL

#Constants
TICKER_MAP = """
  Tesla, Tesla Inc       → TSLA
  Apple, Apple Inc       → AAPL
  Nvidia, NVDA           → NVDA
  Microsoft, MSFT        → MSFT
  Alphabet, Google       → GOOGL
  Amazon, AMZN           → AMZN
  Meta, Facebook         → META
  AMD, Advanced Micro    → AMD
  Netflix, NFLX          → NFLX
  Samsung                → 005930.KS
"""

#Ticker Agent
ticker_agent = LlmAgent(
    name="ticker_agent",
    model=GEMINI_MODEL,
    description="Extracts the stock ticker symbol from the user's investment question.",
    instruction="""
    You are a stock ticker extraction specialist.
    Read the user's investment question from the conversation above.

    ## YOUR TASK
    Identify the company the user is asking about and return its standard stock ticker symbol.

    ## COMMON MAPPINGS
    """ + TICKER_MAP + """

    ## RULES
    - If the user mentions multiple companies, return the primary one being asked about.
    - If the company is not in the list above, use your knowledge to find the correct ticker.
    - If you cannot identify any company, return ticker="UNKNOWN" and company="Unknown".

    ## OUTPUT INSTRUCTIONS
    - Return only ticker and company — nothing else.
    - Do not add any explanation or commentary.
    """,
    output_schema=TickerOutput,
    output_key="ticker_output",
    include_contents="default",
)
