"""Match Yahoo company profiles to the four retail groups used in the project."""
from retail_cash_flow_yahoo import normalize_ticker

# Yahoo industry names are mapped to project groups, not treated as SIC codes.
INDUSTRY_CATEGORIES = {
    "Department Stores": 53,
    "Discount Stores": 53,
    "Grocery Stores": 54,
    "Apparel Retail": 56,
}

# "Specialty Retail" alone is too broad. These business descriptions were
# reviewed on December 4, 2026 at https://finance.yahoo.com/quote/TICKER/profile/.
REVIEWED_HOME_STORES = {
    "BBY": "Best Buy",        # Consumer electronics and household appliances.
    "RH": "RH",               # Home furniture and furnishings.
    "WSM": "Williams-Sonoma", # Home furniture, housewares and furnishings.
    "ARHS": "Arhaus",         # Home furniture and furnishings.
}


def verified_category(ticker, profile):
    ticker = normalize_ticker(ticker)
    if str(profile.get("symbol", "")).upper() != ticker:
        raise ValueError("Yahoo returned a different ticker. Enter the company's current ticker.")
    if profile.get("quoteType") != "EQUITY":
        raise ValueError("This project supports individual companies, not funds or other securities.")
    if profile.get("country") != "United States" or profile.get("financialCurrency") != "USD":
        raise ValueError("A US company with financial statements in US dollars is required for this project.")
    industry = profile.get("industry")
    description = str(profile.get("longBusinessSummary") or "").lower()
    if industry == "Grocery Stores" and "convenience store" in description:
        raise ValueError("Convenience-store businesses are excluded from the food-store model.")
    if industry in INDUSTRY_CATEGORIES:
        return INDUSTRY_CATEGORIES[industry], f"Yahoo industry: {industry}"
    name = profile.get("longName") or profile.get("shortName") or ""
    expected = REVIEWED_HOME_STORES.get(ticker)
    if expected and industry == "Specialty Retail" and expected.lower() in name.lower():
        return 57, "Home/electronics retailer: Yahoo business description reviewed December 4, 2026"
    raise ValueError(
        f"Yahoo lists this business as {industry or 'an unknown industry'}. "
        "A match to one of the four retail categories has not been verified, so no forecast is shown."
    )
