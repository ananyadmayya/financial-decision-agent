from pydantic import BaseModel, Field
from typing  import List


# Ticker Schema
# Used by ticker_agent.
# Extracts ticker once at pipeline start — all downstream agents
# read {ticker_output} from state instead of parsing ticker from context text.
class TickerOutput(BaseModel):
    ticker:  str = Field(description="Stock ticker symbol e.g. TSLA, NVDA, AAPL, AMD, GOOGL.")
    company: str = Field(description="Full company name e.g. Tesla, Nvidia, Apple.")


# Facts Schema
# Used by retrieval_formatter (second step inside retrieval_agent).
# retrieval_fetcher searches the web → writes raw text to state["raw_facts"].
# retrieval_formatter reads raw_facts → structures into this schema.
# Downstream agents read {context} from state.
class FactsOutput(BaseModel):
    context: str = Field(
        description=(
            "Neutral, factual financial summary from real web search. "
            "No bull or bear interpretation — raw facts with numbers only. "
            "Must include: revenue figures, YoY growth rate, gross margins, "
            "PE ratio vs market average, analyst consensus target vs current price, "
            "competition data, and key recent events with dates."
        )
    )


# Risk Schema
# Used by risk_structurer (second step inside risk_agent).
# risk_scorer fetches live data and computes score → writes raw text to state["raw_risk"].
# risk_structurer reads raw_risk → structures into this schema.
# decision_reasoner reads structured risk output via AgentTool result.
class RiskOutput(BaseModel):
    risk_score:  int       = Field(description="Numeric risk score 0 (safest) to 100 (riskiest).")
    risk_level:  str       = Field(description="Categorical risk level: LOW, MEDIUM, or HIGH.")
    flags:       List[str] = Field(description="List of triggered risk flag names.")
    explanation: str       = Field(description="2-3 sentences covering score, level, and top flags.")


# Decision Schema
# Used by decision_formatter (second step inside decision_agent).
# decision_reasoner synthesises all debate output and calls risk_agent → writes raw text.
# decision_formatter reads raw_decision → structures into this schema.
# This is the final structured answer returned to the user.
class DecisionOutput(BaseModel):
    recommendation:   str       = Field(description="Final investment call: BUY, HOLD, or AVOID.")
    confidence_score: int       = Field(description="Analyst confidence in recommendation, 0 to 100.")
    bull_case:        List[str] = Field(description="3-4 bullet points supporting the investment, with specific numbers.")
    bear_case:        List[str] = Field(description="3-4 bullet points against the investment, with specific numbers.")
    risk_summary:     str       = Field(description="1-2 sentences with risk_score, risk_level, and top flags.")
    uncertainty:      str       = Field(description="Specific unknowns that could change the recommendation.")