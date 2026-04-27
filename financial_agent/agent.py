"""
agent.py — this is where everything gets connected together.

ADK looks for root_agent in this file when you run adk web or python main.py.
All the sub-agents are imported here, callbacks are attached, and the final
pipeline is assembled in order.

I split the pipeline into 5 steps:
- ticker first so every other agent gets a clean TSLA not "Tesla Inc."
- retrieval and memory run at the same time since they don't depend on each other
- argument agent builds the opening positions before the debate starts
- debate loop refines those positions (max 2 rounds)
- decision agent makes the final call using the risk score + all 4 arguments

One thing that took me a while to figure out — callbacks only go on LlmAgents,
not on the SequentialAgent/ParallelAgent/LoopAgent wrappers. Those wrapper agents
don't make LLM calls themselves so the callbacks wouldn't fire anyway.
"""

from google.adk.agents import ParallelAgent, SequentialAgent

from financial_agent.callbacks import (
    after_agent_callback,
    before_agent_callback,
    guard_model_input,
)
from financial_agent.sub_agents.argument_agent.agent import (
    argument_agent,
    argument_analyst,
    argument_critic,
)
from financial_agent.sub_agents.debate_agent.agent import (
    debate_agent,
    debate_analyst,
    debate_critic,
)
from financial_agent.sub_agents.decision_agent.agent import (
    decision_agent,
    decision_formatter,
    decision_reasoner,
)
from financial_agent.sub_agents.memory_agent.agent  import memory_agent
from financial_agent.sub_agents.retrieval_agent.agent import (
    retrieval_agent,
    retrieval_fetcher,
    retrieval_formatter,
)
from financial_agent.sub_agents.risk_agent.agent import (
    risk_agent,
    risk_scorer,
    risk_structurer,
)
from financial_agent.sub_agents.ticker_agent.agent import ticker_agent


# attach callbacks to all 12 LlmAgents
# before_agent_callback logs the agent name, timestamp and state snapshot
# after_agent_callback logs how long the agent took
# guard_model_input only goes on retrieval_fetcher — it's the one that calls
# google_search so that's where we want to catch off-topic questions
_all_llm_agents = [
    ticker_agent,
    retrieval_fetcher,
    retrieval_formatter,
    memory_agent,
    argument_critic,
    argument_analyst,
    debate_critic,
    debate_analyst,
    risk_scorer,
    risk_structurer,
    decision_reasoner,
    decision_formatter,
]

for agent in _all_llm_agents:
    if agent.before_agent_callback is None:
        agent.before_agent_callback = before_agent_callback
    if agent.after_agent_callback is None:
        agent.after_agent_callback  = after_agent_callback

retrieval_fetcher.before_model_callback = guard_model_input


# retrieval and memory have no dependency on each other so running them
# in parallel saves time — both just need the original question
data_fetch = ParallelAgent(
    name="data_fetch",
    description="Fetches financial facts and past memory at the same time.",
    sub_agents=[retrieval_agent, memory_agent],
)


# ADK finds this variable by name when loading the package
root_agent = SequentialAgent(
    name="financial_decision_root",
    description=(
        "Financial decision pipeline — extracts ticker, fetches data, "
        "debates bear vs bull, scores risk, returns BUY/HOLD/AVOID."
    ),
    sub_agents=[
        ticker_agent,    # extract TSLA from the question first
        data_fetch,      # web search + memory lookup in parallel
        argument_agent,  # build opening bear and bull positions
        debate_agent,    # critique and rebuttal loop
        decision_agent,  # final recommendation
    ],
)