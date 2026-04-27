"""
Logging and input validation callbacks.

before_agent_callback and after_agent_callback go on every LlmAgent — logs
agent name, state snapshot, and duration.

guard_model_input goes on retrieval_fetcher only — blocks off-topic questions
before google_search fires.
 before_model_callback returns LlmResponse to block, not types.Content.
Timestamps stored as float not datetime — ADK serializes state to JSON.
"""

from datetime import datetime
from typing   import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models                  import LlmRequest, LlmResponse
from google.genai                        import types


# Before Agent Callback
def before_agent_callback(callback_context: CallbackContext) -> Optional[types.Content]:
    """
    Fires before each agent runs. Logs agent name and state snapshot.

    Args:
        callback_context: Contains agent name and session state.

    Returns:
        None to proceed with normal agent execution.
    """
    state      = callback_context.state
    agent_name = callback_context.agent_name
    timestamp  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n=== AGENT STARTED: {agent_name} ===")
    print(f"Timestamp : {timestamp}")
    print(f"State snapshot:")
    print(f"  ticker        : {state.get('ticker_output', 'empty')}")
    print(f"  context       : {'set' if state.get('context') else 'empty'}")
    print(f"  memory        : {'set' if state.get('memory_summary') else 'empty'}")
    print(f"  bear_argument : {'set' if state.get('bear_argument') else 'empty'}")
    print(f"  bull_argument : {'set' if state.get('bull_argument') else 'empty'}")
    print(f"  critique      : {'set' if state.get('critique') else 'empty'}")
    print(f"  rebuttal      : {'set' if state.get('rebuttal') else 'empty'}")

    # Store as float timestamp — datetime objects are NOT JSON serializable.
    # ADK serializes session state to JSON so only primitive types can be stored.
    state["agent_start_time"] = datetime.now().timestamp()

    # UNKNOWN ticker guard — stops pipeline if ticker_agent could not identify a company.
    # Fires on the SECOND agent (retrieval_fetcher) — by then ticker_output is written.
    # Skips ticker_agent itself since ticker_output is not yet written when it starts.
    if agent_name != "ticker_agent":
        ticker_output = state.get("ticker_output", {})
        if isinstance(ticker_output, dict):
            ticker = ticker_output.get("ticker", "")
        else:
            ticker = str(ticker_output)
        if ticker == "UNKNOWN":
            print(f"\n=== [GUARD] UNKNOWN TICKER — STOPPING PIPELINE ===")
            print("No valid company found in the question. Skipping this agent.")
            return types.Content(
                role="model",
                parts=[types.Part(text=(
                    "I could not identify a company or stock in your question. "
                    "Please ask about a specific investment, for example: "
                    "Should I invest in Tesla? or Is Apple a good buy?"
                ))]
            )

    return None  # Proceed normally


# After Agent Callback 
def after_agent_callback(callback_context: CallbackContext) -> Optional[types.Content]:
    """
    Fires after each agent completes. Logs completion and duration.

    Args:
        callback_context: Contains agent name and session state.

    Returns:
        None to proceed normally.
    """
    state      = callback_context.state
    agent_name = callback_context.agent_name

    # Calculate duration from float timestamp
    duration = None
    if "agent_start_time" in state:
        duration = datetime.now().timestamp() - state["agent_start_time"]

    print(f"\n=== AGENT COMPLETED: {agent_name} ===")
    if duration is not None:
        print(f"Duration: {duration:.2f} seconds")

    return None  # Proceed normally


# Before Model Callback
def guard_model_input(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """
    Fires before the LLM API call on retrieval_fetcher.
    Blocks off-topic questions before triggering a real google_search call.

    Args:
        callback_context: Contains agent name and session state.
        llm_request: The LLM request about to be sent.

    Returns:
        LlmResponse to block the call with an explanation message.
        None to proceed normally with a financial question.
    """
    # Extract the last user message from the request
    last_user_message = ""
    if llm_request.contents:
        for content in reversed(llm_request.contents):
            if content.role == "user" and content.parts:
                if hasattr(content.parts[0], "text") and content.parts[0].text:
                    last_user_message = content.parts[0].text.lower()
                    break

    # Topics clearly unrelated to investment analysis
    off_topic_signals = [
        "weather", "recipe", "sport", "song",
        "movie", "joke", "poem", "game",
        "how are you", "what are you", "who are you",
        "hello", "hi there", "hey", "good morning",
        "good evening", "good afternoon", "tell me a",
        "what is your name", "what can you do",
    ]

    # Also block if the message is very short and has no company/finance keywords
    finance_signals = [
        "invest", "stock", "share", "ticker", "buy", "sell", "hold",
        "market", "price", "portfolio", "trade", "equity", "fund",
        "dividend", "earnings", "revenue", "profit", "loss", "risk",
        "nasdaq", "nyse", "s&p", "etf", "bond", "crypto", "bitcoin",
    ]

    is_off_topic = any(signal in last_user_message for signal in off_topic_signals)
    has_finance  = any(signal in last_user_message for signal in finance_signals)
    is_too_short = len(last_user_message.strip()) < 10

    if is_off_topic or (not has_finance and is_too_short):
        print(f"\n=== [GUARD] OFF-TOPIC REQUEST BLOCKED ===")
        print(f"Message: '{last_user_message[:80]}'")

        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=(
                    "I am a financial analysis agent. "
                    "I can only analyse investment questions about stocks and companies. "
                    "Please ask something like: Should I invest in Tesla? "
                    "or: Is Microsoft a good buy right now?"
                ))],
            )
        )

    print(f"\n[GUARD] Request approved — proceeding with financial question.")
    return None  # Proceed normally