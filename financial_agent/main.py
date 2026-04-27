"""
Runs the agent from the command line.

    python main.py                              → interactive mode
    python main.py "Should I invest in Tesla?"  → single question

Sessions saved to SQLite. Memory rebuilds on startup from past sessions.
Delete financial_agent.db to reset everything.
"""

import asyncio
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from google.adk.memory   import InMemoryMemoryService
from google.adk.runners  import Runner
from google.adk.sessions import DatabaseSessionService

from financial_agent.agent    import root_agent
from financial_agent.settings import GOOGLE_API_KEY
from financial_agent.utils    import call_agent_async

APP_NAME = "financial_agent"
USER_ID  = "investor"
DB_URL   = "sqlite+aiosqlite:///./financial_agent.db"

# Memory service — rebuilt from database on startup
memory_service = InMemoryMemoryService()


async def rebuild_memory_from_db(session_service: DatabaseSessionService) -> int:
    """
    On startup: load all past sessions from SQLite and re-ingest into memory.
    This gives persistent memory across restarts without Vertex AI.

    Returns number of sessions re-ingested.
    """
    try:
        existing = await session_service.list_sessions(
            app_name=APP_NAME, user_id=USER_ID
        )
        if not existing or not existing.sessions:
            return 0

        count = 0
        for s in existing.sessions:
            session = await session_service.get_session(
                app_name=APP_NAME,
                user_id=USER_ID,
                session_id=s.id,
            )
            if session and session.events:
                await memory_service.add_session_to_memory(session)
                count += 1
        return count
    except Exception as e:
        print(f"Warning: Could not rebuild memory from database: {e}")
        return 0


async def run_question(
    session_service: DatabaseSessionService,
    question: str,
    run_number: int,
) -> dict:
    """Run one investment question — fresh session each time."""

    # Fresh session per question — prevents old conversation
    # polluting the new web search in retrieval_fetcher
    new_session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        state={"user:last_ticker": ""},
    )
    SESSION_ID = new_session.id

    print(f"\n{'='*60}")
    print(f"RUN {run_number} — Session: {SESSION_ID}")
    print(f"Question: '{question}'")
    print(f"{'='*60}")

    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
        memory_service=memory_service,
    )

    result = await call_agent_async(runner, USER_ID, SESSION_ID, question)

    # Ingest into memory so next question finds this decision
    completed_session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )
    await memory_service.add_session_to_memory(completed_session)
    print(f"\n✓ Run {run_number} saved to database and ingested into memory.")

    return result


async def main_async():

    # DatabaseSessionService — persists sessions to SQLite
    session_service = DatabaseSessionService(DB_URL)

    # Rebuild memory from past sessions in database
    print("\nLoading past sessions from database...")
    count = await rebuild_memory_from_db(session_service)
    if count > 0:
        print(f"✓ Rebuilt memory from {count} past session(s). Memory agent will find past decisions.")
    else:
        print("No past sessions found. Starting fresh.")

    # Single question mode
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        result = await run_question(session_service, question, run_number=1)
        if result:
            print("\nFull JSON:")
            print(json.dumps(result, indent=2))
        return

    # Interactive mode
    print("\n" + "="*60)
    print("Financial Decision Agent — Interactive Mode")
    print("="*60)
    print("Sessions persist across restarts (SQLite).")
    print("Memory rebuilds from past sessions on startup.")
    print("Type 'exit' to quit.\n")

    run_number = 1
    while True:
        try:
            question = input(f"Question {run_number}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if question.lower() in ["exit", "quit", ""]:
            break

        result = await run_question(session_service, question, run_number)
        if result:
            print(f"→ {result.get('recommendation')} "
                  f"(confidence: {result.get('confidence_score')})")
        run_number += 1


def main():
    if not GOOGLE_API_KEY:
        print("ERROR: GOOGLE_API_KEY not set.")
        sys.exit(1)
    asyncio.run(main_async())


if __name__ == "__main__":
    main()