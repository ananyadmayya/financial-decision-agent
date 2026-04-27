import os

from dotenv import load_dotenv

load_dotenv()

# Model
GEMINI_MODEL = "gemini-2.5-flash"

# API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# Risk Scoring Thresholds 
# Used by calculate_risk_score in risk_agent/tools.py
# score >= HIGH_RISK_THRESHOLD   → HIGH
# score >= MEDIUM_RISK_THRESHOLD → MEDIUM
# score <  MEDIUM_RISK_THRESHOLD → LOW
HIGH_RISK_THRESHOLD   = 70
MEDIUM_RISK_THRESHOLD = 40
