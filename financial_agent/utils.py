"""Utility helpers for the Financial Decision Agent."""

import json
import re
from typing import Optional
from google.genai.types import Content, Part


class Colors:
    RESET    = "\033[0m"
    BOLD     = "\033[1m"
    CYAN     = "\033[36m"
    WHITE    = "\033[37m"
    BG_BLUE  = "\033[44m"
    BG_GREEN = "\033[42m"
    BG_RED   = "\033[41m"
    BLACK    = "\033[30m"


async def display_state(session_service, app_name, user_id, session_id, label="State"):
    """Display session state."""
    try:
        session = await session_service.get_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        )
        print(f"\n{'-'*10} {label} {'-'*10}")
        ticker = session.state.get("ticker_output")
        print(f"📈 Ticker        : {ticker if ticker else 'not yet extracted'}")
        ctx = session.state.get("context", "")
        print(f"📰 Context       : {'set (' + str(len(str(ctx))) + ' chars)' if ctx else 'empty'}")
        mem = session.state.get("memory_summary", "")
        print(f"🧠 Memory        : {'set' if mem else 'empty'}")
        print(f"🐻 Bear argument : {'set' if session.state.get('bear_argument') else 'empty'}")
        print(f"🐂 Bull argument : {'set' if session.state.get('bull_argument') else 'empty'}")
        print(f"🔍 Critique      : {'set' if session.state.get('critique') else 'empty'}")
        print(f"🛡  Rebuttal      : {'set' if session.state.get('rebuttal') else 'empty'}")
        risk = session.state.get("risk_output")
        if risk:
            try:
                r = json.loads(risk) if isinstance(risk, str) else risk
                print(f"⚠️  Risk          : score={r.get('risk_score')} level={r.get('risk_level')}")
            except Exception:
                print(f"⚠️  Risk          : set")
        else:
            print("⚠️  Risk          : empty")
        dec = session.state.get("decision_output")
        if dec:
            try:
                d = json.loads(dec) if isinstance(dec, str) else dec
                print(f"✅ Decision       : {d.get('recommendation')} (confidence={d.get('confidence_score')})")
            except Exception:
                print(f"✅ Decision       : set")
        else:
            print("✅ Decision       : empty")
        print("-" * (22 + len(label)))
    except Exception as e:
        print(f"Error displaying state: {e}")


async def process_agent_response(event) -> Optional[str]:
    """Process agent events."""
    print(f"Event ID: {event.id}, Author: {event.author}")
    if event.content and event.content.parts:
        for part in event.content.parts:
            if hasattr(part, "text") and part.text and not part.text.isspace():
                print(f"  Text: '{part.text.strip()[:200]}'")
    final_response = None
    if event.is_final_response():
        if event.content and event.content.parts and hasattr(event.content.parts[0], "text"):
            final_response = event.content.parts[0].text.strip()
            print(f"\n{Colors.BG_BLUE}{Colors.WHITE}{Colors.BOLD}"
                  f"╔══ AGENT RESPONSE ══════════════════════════════════════{Colors.RESET}")
            print(f"{Colors.CYAN}{Colors.BOLD}{final_response}{Colors.RESET}")
            print(f"{Colors.BG_BLUE}{Colors.WHITE}{Colors.BOLD}"
                  f"╚════════════════════════════════════════════════════════{Colors.RESET}\n")
    return final_response


async def call_agent_async(runner, user_id, session_id, query) -> Optional[dict]:
    """Run agent and return parsed result."""
    content = Content(role="user", parts=[Part(text=query)])
    print(f"\n{Colors.BG_GREEN}{Colors.BLACK}{Colors.BOLD}"
          f"--- Running Query: {query} ---{Colors.RESET}")

    # display_state is async — needs await
    await display_state(runner.session_service, runner.app_name,
                  user_id, session_id, "State BEFORE processing")

    final_response_text = None
    try:
        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=content
        ):
            response = await process_agent_response(event)
            if response:
                final_response_text = response
    except Exception as e:
        print(f"{Colors.BG_RED}{Colors.WHITE}ERROR: {e}{Colors.RESET}")
        return None

    await display_state(runner.session_service, runner.app_name,
                  user_id, session_id, "State AFTER processing")

    if not final_response_text:
        return None
    try:
        return json.loads(final_response_text)
    except (json.JSONDecodeError, TypeError):
        match = re.search(r"\{.*\}", final_response_text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
        return {"raw_response": final_response_text}