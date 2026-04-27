"""
Two tools for the risk agent — market data fetch and risk scoring.

get_market_data uses yfinance. It's here and not on retrieval_agent because
ADK doesn't allow mixing built-in tools (google_search) with custom function
tools on the same agent.

calculate_risk_score is a pure function — same inputs always give the same
score. Tried letting the LLM score risk first but it gave different numbers
for the same metrics on different runs which made the recommendations inconsistent.
"""

import time
from typing import Any, Dict

from financial_agent.settings import HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD


# Tool 1: get_market_data
def get_market_data(ticker: str) -> Dict[str, Any]:
    """
    Fetch live market metrics for a stock using yfinance.
    Works for any publicly traded stock ticker.
    Falls back gracefully if data is unavailable.

    Args:
        ticker: Stock ticker symbol e.g. TSLA, NVDA, AAPL, AMD, GOOGL, MSFT.

    Returns:
        Dict with result (core metrics), stats (computed summaries),
        and additional_info (metadata and alerts).
    """
    print(f"\n--- Tool: get_market_data called for '{ticker}' ---")

    ticker = ticker.upper().strip()

    try:
        import yfinance as yf

        info  = yf.Ticker(ticker).info or {}
        price = (
            info.get("currentPrice")
            or info.get("regularMarketPrice")
            or info.get("previousClose")
            or 0.0
        )

        pe_ratio   = float(info.get("trailingPE")          or 0)
        # Try to get the most recent gross margin available.
        # yfinance "grossMargins" is TTM (trailing twelve months) — may lag latest quarter.
        # "quarterlyGrossMargins" is more recent if available.
        margin_ttm       = float(info.get("grossMargins")          or 0)
        margin_quarterly = float(info.get("quarterlyGrossMargins") or 0)
        margin           = margin_quarterly if margin_quarterly > 0 else margin_ttm
        margin_source    = "quarterly" if margin_quarterly > 0 else "TTM"
        growth     = float(info.get("revenueGrowth")        or 0)
        short_pct  = round(float(info.get("shortPercentOfFloat") or 0) * 100, 2)
        target     = float(info.get("targetMeanPrice")      or 0)
        high_52    = float(info.get("fiftyTwoWeekHigh")     or 0)
        low_52     = float(info.get("fiftyTwoWeekLow")      or 0)
        market_cap = round(float(info.get("marketCap")      or 0) / 1e9, 2)
        debt_eq    = float(info.get("debtToEquity")         or 0)

        # Computed alerts for stats section
        high_pe_alert     = pe_ratio > 50
        low_margin_alert  = 0 < margin < 0.20
        revenue_alert     = growth < 0.05
        high_short_alert  = short_pct > 3.0
        upside_pct        = round((target - price) / price * 100, 2) if target and price else 0

        return {
            "result": {
                "ticker":              ticker,
                "price":               float(price),
                "pe_ratio":            pe_ratio,
                "gross_margin":        margin,
                "margin_source":      margin_source,
                "revenue_growth_yoy":  growth,
                "analyst_target":      target,
                "fifty_two_week_high": high_52,
                "fifty_two_week_low":  low_52,
                "short_interest_pct":  short_pct,
                "market_cap_b":        market_cap,
                "debt_to_equity":      debt_eq,
            },
            "stats": {
                "high_pe_alert":    high_pe_alert,
                "low_margin_alert": low_margin_alert,
                "revenue_alert":    revenue_alert,
                "high_short_alert": high_short_alert,
                "analyst_upside_pct": upside_pct,
            },
            "additional_info": {
                "data_source":        "yfinance",
                "collection_timestamp": time.time(),
                "data_freshness": f"Margins from {margin_source} data. Revenue growth from TTM.",
                "performance_concern": (
                    "Elevated PE ratio detected"       if high_pe_alert  else
                    "Margin below 20% threshold"       if low_margin_alert else
                    "Revenue growth below 5%"          if revenue_alert  else
                    None
                ),
            },
        }

    except Exception as e:
        return {
            "result":          {"error": f"Failed to fetch market data: {str(e)}"},
            "stats":           {"success": False},
            "additional_info": {
                "ticker":     ticker,
                "error_type": str(type(e).__name__),
                "message":    "Risk will be scored from context flags only.",
            },
        }


# Tool 2: calculate_risk_score
def calculate_risk_score(metrics: Dict[str, Any], context: str) -> Dict[str, Any]:
    """
    Score investment risk from market metrics and financial context.
    Deterministic — identical inputs always produce the same output.

    Score components and weights:
        pe:      0-25 pts  (valuation premium over market)
        revenue: 0-20 pts  (growth deceleration or decline)
        margin:  0-12 pts  (gross margin compression)
        flags:   0-20 pts  (5 pts per flag, capped at 20)
        upside:  0-5  pts  (limited analyst upside vs current price)

    Risk levels (from settings.py):
        score >= HIGH_RISK_THRESHOLD (70)   → HIGH
        score >= MEDIUM_RISK_THRESHOLD (40) → MEDIUM
        else                               → LOW

    Args:
        metrics: The "result" dict from get_market_data containing pe_ratio,
                 gross_margin, revenue_growth_yoy, short_interest_pct,
                 price, fifty_two_week_high, and analyst_target.
        context: Neutral financial facts string from retrieval_agent.

    Returns:
        Dict with result (risk_score, risk_level), stats (flags, breakdown),
        and additional_info (scoring method).
    """
    print("\n--- Tool: calculate_risk_score called ---")

    # Safely extract metrics with defaults
    pe      = metrics.get("pe_ratio")            or 0
    margin  = metrics.get("gross_margin")         or 0
    growth  = metrics.get("revenue_growth_yoy")   or 0
    short   = metrics.get("short_interest_pct")   or 0
    price   = metrics.get("price")                or 1
    high_52 = metrics.get("fifty_two_week_high")  or price
    target  = metrics.get("analyst_target")       or price
    ctx     = context.lower()

    #Rule-based flag detection
    flags = []

    if pe > 80:
        flags.append("pe_extremely_elevated")
    elif pe > 50:
        flags.append("pe_elevated")

    if 0 < margin < 0.20:
        flags.append("margin_below_20pct")

    if growth < 0:
        flags.append("revenue_declining")
    elif growth < 0.05:
        flags.append("revenue_stalled")

    if short > 3.0:
        flags.append("high_short_interest")

    if high_52 > 0 and price < high_52 * 0.70:
        flags.append("price_far_below_52w_high")

    if target > 0 and (target - price) / price * 100 < 10:
        flags.append("limited_analyst_upside")

    competition_keywords = ["surpassed", "competition", "market share", "rival", "displaced"]
    if sum(1 for kw in competition_keywords if kw in ctx) >= 2:
        flags.append("competition_risk")

    #Weighted scoring
    breakdown = {
        "pe":      25 if pe > 80 else (18 if pe > 60 else (10 if pe > 40 else 0)),
        "revenue": 20 if growth < 0 else (15 if growth < 0.05 else (8 if growth < 0.10 else 0)),
        "margin":  12 if 0 < margin < 0.20 else (5 if margin < 0.30 else 0),
        "flags":   min(len(flags) * 5, 20),
        "upside":  5  if target > 0 and (target - price) / price < 0.10 else
                   3  if target > 0 and (target - price) / price < 0.20 else 0,
    }

    score = max(0, min(100, sum(breakdown.values())))
    level = (
        "HIGH"   if score >= HIGH_RISK_THRESHOLD   else
        "MEDIUM" if score >= MEDIUM_RISK_THRESHOLD else
        "LOW"
    )

    print(f"Risk score: {score} | Level: {level} | Flags: {flags}")

    return {
        "result": {
            "risk_score": int(score),
            "risk_level": level,
        },
        "stats": {
            "flags":     flags,
            "breakdown": breakdown,
        },
        "additional_info": {
            "scoring_method": "deterministic_weighted",
            "margin_note":    "margin_below_20pct flag uses yfinance TTM or quarterly data — may differ from latest quarter in web search context.",
            "flags_count":    len(flags),
        },
    }