"""
Looks up past investment decisions for this stock using load_memory.

Runs in parallel with retrieval_agent — both just need the question,
no dependency between them.

The summary gets picked up by argument_critic, argument_analyst, and
decision_reasoner to factor in what was decided before.

For production swap InMemoryMemoryService for VertexAiMemoryBankService
in main.py — nothing changes here.
"""

from google.adk.agents import LlmAgent
from google.adk.tools  import load_memory

from financial_agent.settings import GEMINI_MODEL


# Memory Agent
memory_agent = LlmAgent(
    name="memory_agent",
    model=GEMINI_MODEL,
    description="Searches past investment decisions from memory for historical context.",
    instruction="""
    You are a memory lookup agent.
    Read the user's investment question from the conversation above.

    ## YOUR TASK
    You MUST call load_memory before writing any response.
    This is mandatory — do not skip the tool call.

    Step 1: Identify the company name and ticker from the question.
    Step 2: Call load_memory with the ticker symbol (e.g. "TSLA").
    Step 3: Call load_memory again with the company name (e.g. "Tesla").
    Step 4: Write your summary based on what the tool returned.

    ## OUTPUT INSTRUCTIONS
    If the tool returned memories, include:
    - Prior recommendation (BUY / HOLD / AVOID) and confidence score
    - Risk score and risk level
    - Persistent patterns across sessions (treat repeated flags as trends)

    If the tool returned no memories:
    - Return exactly: "No past investment decisions found for this stock."

    IMPORTANT:
    - You MUST call load_memory. Never skip the tool call.
    - Never write "No past investment decisions" without first calling load_memory.
    - Keep summary to 3-5 sentences.
    """,
    tools=[load_memory],
    output_key="memory_summary",
    include_contents="default",
)