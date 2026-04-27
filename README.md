# Financial Decision Agent

You type "Should I invest in Tesla?" and it returns BUY / HOLD / AVOID with a
bull case, bear case, risk score and confidence — all from live web data.

---

## What's inside

Agents powered by Gemini. The pipeline runs in order:

1. Pulls the ticker out of your question
2. Searches the web for financial facts + checks if this stock was analysed before (both at the same time)
3. One agent argues against the investment, another argues for it — both reading the same neutral facts
4. A debate loop where the critic challenges the bull case and the analyst defends it
5. Risk gets scored deterministically, final recommendation is made

---

## Setup

```bash
git clone https://github.com/ananyadmayya/financial-decision-agent.git
cd financial-decision-agent

python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

Create a `.env` file inside the `financial_agent/` folder:
```
GOOGLE_API_KEY=your_key_here
```

---

## Run

```bash
# single question
python financial_agent/main.py "Should I invest in Tesla?"

# interactive mode — ask multiple stocks, memory works across questions
python financial_agent/main.py

# browser UI with traces and state viewer
adk web
```

---

## Sample output

**Tesla → AVOID**
```json
{
  "recommendation": "AVOID",
  "confidence_score": 55,
  "bull_case": ["Energy segment up 25% YoY", "FSD subscriptions +51%"],
  "bear_case": ["PE 365 — well above historical average", "Revenue declined 3% in 2025"],
  "risk_summary": "Risk score 85, HIGH.",
  "uncertainty": "Cybercab and Optimus revenue timeline unconfirmed."
}
```

**Microsoft → BUY**
```json
{
  "recommendation": "BUY",
  "confidence_score": 58,
  "bull_case": ["Azure growing 39%", "PE 26 below market average of 44"],
  "bear_case": ["Gaming revenue down 9.4%", "Revenue growth slowing"],
  "risk_summary": "Risk score 0, LOW.",
  "uncertainty": "OpenAI investment returns uncertain."
}
```

---

## Memory

Sessions are saved to SQLite. Next run picks up where you left off:

```
✓ Rebuilt memory from 3 past session(s).

memory_agent: "Prior recommendation for TSLA was AVOID, confidence 55, risk 85 HIGH."
```

---

## Bugs I hit and fixed

- `output_schema` disables tools on the same agent — split into worker + formatter
- `google_search` can't be mixed with custom function tools on the same agent
- `datetime` objects crash ADK's JSON serialization — use float timestamps
- `{question}` placeholder breaks `adk web` on fresh sessions — use `include_contents="default"`
- State placeholders unreliable inside AgentTool sub-context — same fix
