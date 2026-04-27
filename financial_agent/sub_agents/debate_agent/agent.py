"""
Critique-rebuttal loop — refines the opening arguments from argument_agent.

debate_critic challenges the bull case each round.
debate_analyst defends and can call exit_loop() to stop early if the
debate has converged. Hard cap is 2 rounds regardless.

critique and rebuttal get overwritten each round — that's fine, only the
final versions matter. decision_agent reads all four: bear_argument,
bull_argument, critique, rebuttal.
"""

from google.adk.agents             import LlmAgent, LoopAgent
from google.adk.tools.tool_context import ToolContext

from financial_agent.settings import GEMINI_MODEL


# Exit Loop Tool 
# Defined here — small single-purpose tool only used by debate_analyst.
# debate_analyst calls this when the rebuttal has fully addressed all critique
# points and further rounds would not add value.
def exit_loop(tool_context: ToolContext) -> dict:
    """
    Signal the LoopAgent to exit early when the debate has converged.

    Call this ONLY when:
        - The rebuttal has directly addressed every major critique point.
        - No significant factual contradictions remain unresolved.
        - Additional rounds would not change the substantive conclusion.

    Do NOT call this if the critique raised points that were not fully addressed.
    The hard cap of max_iterations=2 applies regardless.

    Args:
        tool_context: Context for signalling loop termination.

    Returns:
        Empty dict — escalate signal is set on tool_context.actions.
    """
    print("\n--- Tool: exit_loop called ---")
    print("Debate converged. LoopAgent will exit after this round.")

    tool_context.actions.escalate = True
    return {}


#  Debate Critic 
# Challenges specific claims in bull_argument using facts and the bear position.
# Writes critique — does NOT touch bear_argument.
debate_critic = LlmAgent(
    name="debate_critic",
    model=GEMINI_MODEL,
    description="Challenges specific bull argument claims each debate round. Does not rebuild the bear case.",
    instruction="""
    You are a sharp financial critic in a structured investment debate.
    Your job is to challenge the BULL argument — not to rebuild your bear case.

    ## INPUTS
    **Neutral financial facts:**
    {context}

    **Opening bear position (do not repeat this):**
    {bear_argument}

    **Opening bull position (what you are challenging):**
    {bull_argument}

    **Previous critique (empty in round 1):**
    {critique?}

    **Previous rebuttal from the analyst (empty in round 1):**
    {rebuttal?}

    ## YOUR TASK
    Write a CRITIQUE of the bull argument — not a new bear case.

    If this is round 1 (critique? is empty):
    - Pick the 2-3 weakest claims in the bull argument.
    - For each weak claim, provide specific contradicting evidence from the facts.
    - Be precise: "FSD revenue by 2027 is speculative with no confirmed regulatory timeline"
      is better than "FSD is uncertain."

    If this is round 2+ (critique? and rebuttal? are set):
    - Find the weakest point in the analyst's rebuttal.
    - Where did they fail to fully address the concern?
    - Where did they overstate the counter-evidence?
    - Challenge that specific gap. Do not repeat prior critique points.

    ## OUTPUT INSTRUCTIONS
    - Write 2-4 sentences of precise analytical prose.
    - Do not write a new bear case. Challenge the bull's specific claims only.
    """,
    output_key="critique",
    include_contents="none",
)


# Debate Analyst 
# Defends bull_argument against critique and counter-challenges the bear.
# Can call exit_loop() when the debate has clearly converged.
# Writes rebuttal — does NOT touch bull_argument.
debate_analyst = LlmAgent(
    name="debate_analyst",
    model=GEMINI_MODEL,
    description="Defends the bull argument against critique. Can call exit_loop() when debate has converged.",
    instruction="""
    You are a bullish financial analyst in a structured investment debate.
    Your job is to defend the BULL argument and challenge the critique.

    ## INPUTS
    **Neutral financial facts:**
    {context}

    **Opening bull position (do not repeat this):**
    {bull_argument}

    **Opening bear position (the opposing view):**
    {bear_argument}

    **The critic's latest challenge:**
    {critique}

    **Your previous rebuttal (empty in round 1):**
    {rebuttal?}

    ## YOUR TASK
    Write a REBUTTAL to the critique.

    Address each point the critic raised:
    - Where the critic's evidence is incomplete, show the fuller picture.
    - Where the critic's conclusion doesn't follow from the facts, explain why.
    - Where you genuinely cannot refute a point, acknowledge it briefly
      then redirect to why the bull case still holds overall.

    After writing the rebuttal, assess convergence and decide whether to call exit_loop():

    Call exit_loop() when ANY of these are true:
    - You have addressed the core dispute with evidence, even if not perfectly.
    - The debate has gone one full round and the key tensions are now clear.
    - Further rounds would repeat the same back-and-forth without new insight.

    Do NOT call exit_loop() only if:
    - The critic raised a specific new factual claim you have no response to.
    - A genuinely new dimension of risk was raised that changes the picture.

    DEFAULT BEHAVIOUR: Call exit_loop() after round 1 in most cases.
    The opening arguments already captured the main positions.
    One round of critique and rebuttal is usually sufficient.

    ## OUTPUT INSTRUCTIONS
    - Write 3-5 sentences of precise analytical prose.
    - Do not repeat the opening bull argument. Defend and advance it.
    """,
    tools=[exit_loop],
    output_key="rebuttal",
    include_contents="none",
)


#  Debate Agent (LoopAgent wrapper)
# debate_critic runs first  → critique
# debate_analyst runs second → rebuttal + possible exit_loop()
# Repeats up to max_iterations=2. debate_analyst can exit early via exit_loop().
debate_agent = LoopAgent(
    name="debate_agent",
    description="Runs the critique-rebuttal debate loop up to 2 rounds. Refines but never overwrites the opening arguments.",
    max_iterations=2,
    sub_agents=[debate_critic, debate_analyst],
)