"""
Searches the web for neutral financial facts about the stock.

Split into fetcher and formatter because output_schema disables tools in ADK —
can't have google_search and FactsOutput on the same agent.

Facts are intentionally neutral — no bull or bear framing. argument_critic
and argument_analyst then interpret the same facts from opposite directions.
"""

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools  import google_search

from financial_agent.schemas  import FactsOutput
from financial_agent.settings import GEMINI_MODEL


# Fetch Raw Facts
# Has google_search tool. No output_schema.
# Reads question from conversation. Writes raw text to state["raw_facts"].
retrieval_fetcher = LlmAgent(
    name="retrieval_fetcher",
    model=GEMINI_MODEL,
    description="Searches the real web for neutral financial facts about the stock.",
    instruction="""
    You are a financial data retrieval specialist.
    Read the user's investment question from the conversation above.

    ## YOUR TASK
    1. Identify the company and ticker symbol from the question.
    2. Run this google_search:
       "<TICKER> stock financial results revenue margins PE ratio analyst target 2024 2025"
    3. Collect all factual data points from the results.

    ## WHAT TO INCLUDE
    Report only facts — no opinions, no bull or bear framing:
    - Revenue figures and YoY growth rate
    - Gross margin and direction of change
    - PE ratio vs market or sector average
    - Current price vs analyst consensus target
    - Competition facts — market share or delivery data
    - Key recent events — earnings beats/misses, product launches, regulatory news

    ## OUTPUT INSTRUCTIONS
    - Write a clean factual summary with specific numbers and dates.
    - Do NOT write "this is bullish" or "this is a concern" — just the facts.
    - This output will be structured in the next step.

    IMPORTANT: You MUST call the google_search tool. Do not make up information.
    """,
    tools=[google_search],
    output_key="raw_facts",
    include_contents="default",
    before_model_callback=None,  # guard_model_input attached in agent.py
)


# Structure the Raw Facts 
# Has output_schema=FactsOutput. No tools 
# Reads {raw_facts} from state. Writes structured output to state["context"].
retrieval_formatter = LlmAgent(
    name="retrieval_formatter",
    model=GEMINI_MODEL,
    description="Structures raw search results into a clean neutral facts summary.",
    instruction="""
    You are a financial data formatter.

    ## INPUT
    Raw facts from web search:
    {raw_facts}

    ## YOUR TASK
    Structure these raw facts into a single clean facts string.

    ## RULES
    - Include all numerical data points: revenue, margins, PE, price targets, growth rates.
    - Keep it strictly neutral — no bull or bear framing whatsoever.
    - Organise clearly so critic and analyst can independently interpret the same data.

    ## OUTPUT INSTRUCTIONS
    - Return the context field as one comprehensive, well-organised string.
    - Do not add any interpretation or opinion.
    """,
    output_schema=FactsOutput,
    output_key="context",
    include_contents="none",
)


#Retrieval Agent (SequentialAgent wrapper)
# fetcher runs first  → google_search → raw_facts
# formatter runs second → raw_facts → structured FactsOutput
retrieval_agent = SequentialAgent(
    name="retrieval_agent",
    description="Fetches neutral financial facts from the real web and structures them into state.",
    sub_agents=[retrieval_fetcher, retrieval_formatter],
)