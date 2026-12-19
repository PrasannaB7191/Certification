"""Market and news data sources used by the assistant."""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

import pandas as pd
import requests


NEWS_TERMS = {
    "positive": ("beat", "growth", "record", "upgrade", "profit", "surge", "strong", "partnership"),
    "negative": ("miss", "lawsuit", "downgrade", "loss", "decline", "fall", "weak", "investigation"),
}


def _demo_history(ticker: str, period: str) -> pd.DataFrame:
    """Create reproducible demonstration data; it is never presented as live market data."""
    days = {"1mo": 30, "3mo": 90, "6mo": 180, "1y": 365}[period]
    seed = sum(ord(char) for char in ticker.upper())
    base = 55.0 + seed % 250
    dates = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=days)
    closes = []
    for index in range(len(dates)):
        drift = index * (0.04 + (seed % 7) / 1000)
        cycle = 2.8 * math.sin(index / 8 + seed)
        noise = 1.1 * math.sin(index * 2.1 + seed / 3)
        closes.append(max(5.0, base + drift + cycle + noise))
    close = pd.Series(closes, index=dates, dtype="float64")
    return pd.DataFrame(
        {
            "Open": close.shift(1).fillna(close) * 0.997,
            "High": close * 1.012,
            "Low": close * 0.988,
            "Close": close,
            "Volume": [800_000 + ((index * 7919 + seed) % 1_800_000) for index in range(len(dates))],
        },
        index=dates,
    )


def fetch_market_data(ticker: str, period: str, demo_mode: bool) -> dict[str, Any]:
    """Return historical OHLCV rows and explicit source/error metadata."""
    symbol = ticker.strip().upper()
    if not re.fullmatch(r"[A-Z0-9.^=-]{1,15}", symbol):
        return {"error": "Enter a valid ticker symbol (letters, numbers, . ^ = or -)."}
    if period not in {"1mo", "3mo", "6mo", "1y"}:
        return {"error": "Unsupported history period."}

    try:
        if demo_mode:
            frame = _demo_history(symbol, period)
            source = "Synthetic demonstration data"
        else:
            import yfinance as yf

            frame = yf.Ticker(symbol).history(period=period, auto_adjust=True)
            source = "Yahoo Finance"
        if frame.empty or "Close" not in frame:
            return {"error": f"No price history was returned for {symbol}. Check the ticker or select demo mode."}
        frame = frame.dropna(subset=["Close"]).copy()
        frame.index = pd.to_datetime(frame.index).tz_localize(None)
        frame = frame.reset_index()
        frame = frame.rename(columns={frame.columns[0]: "Date"})
        rows = frame[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
        rows["Date"] = rows["Date"].dt.strftime("%Y-%m-%d")
        rows = rows.where(pd.notna(rows), None)
        return {
            "ticker": symbol,
            "source": source,
            "history": rows.to_dict(orient="records"),
        }
    except Exception as exc:
        return {"error": f"Market data request failed: {type(exc).__name__}: {exc}"}


def _demo_news(ticker: str) -> list[dict[str, str]]:
    now = datetime.now(timezone.utc)
    return [
        {
            "title": f"{ticker} demonstrates steady revenue growth in latest quarterly update",
            "summary": "The company reported stronger revenue, while management highlighted continued investment and execution risks.",
            "published": (now - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M UTC"),
            "link": "https://example.com/demo-news-growth",
            "source": "Demo feed",
        },
        {
            "title": f"Analysts weigh valuation and competitive pressure for {ticker}",
            "summary": "Commentary points to a mixed outlook as competition and valuation remain important considerations.",
            "published": (now - timedelta(days=1)).strftime("%Y-%m-%d %H:%M UTC"),
            "link": "https://example.com/demo-news-outlook",
            "source": "Demo feed",
        },
        {
            "title": f"{ticker} shares move as investors review market trends",
            "summary": "Investors are monitoring broader market conditions and upcoming company catalysts.",
            "published": (now - timedelta(days=2)).strftime("%Y-%m-%d %H:%M UTC"),
            "link": "https://example.com/demo-news-market",
            "source": "Demo feed",
        },
    ]


def fetch_financial_news(ticker: str, demo_mode: bool) -> dict[str, Any]:
    """Fetch recent headlines from Google News RSS or return clearly labeled demo items."""
    symbol = ticker.strip().upper()
    if demo_mode:
        return {"source": "Synthetic demonstration headlines", "articles": _demo_news(symbol)}
    try:
        url = (
            "https://news.google.com/rss/search?q="
            + quote_plus(f"{symbol} stock when:7d")
            + "&hl=en-US&gl=US&ceid=US:en"
        )
        response = requests.get(url, timeout=12, headers={"User-Agent": "StockResearchAssistant/1.0"})
        response.raise_for_status()
        root = ET.fromstring(response.content)
        articles: list[dict[str, str]] = []
        for item in root.findall(".//item")[:12]:
            title = item.findtext("title", default="").strip()
            if not title:
                continue
            articles.append(
                {
                    "title": title,
                    "summary": re.sub(r"<[^>]+>", " ", item.findtext("description", default="")).strip(),
                    "published": item.findtext("pubDate", default=""),
                    "link": item.findtext("link", default=""),
                    "source": "Google News RSS",
                }
            )
        return {"source": "Google News RSS", "articles": articles}
    except (requests.RequestException, ET.ParseError) as exc:
        return {"error": f"Financial news request failed: {type(exc).__name__}: {exc}"}


def summarize_market(history: list[dict[str, Any]]) -> dict[str, float]:
    """Calculate descriptive, non-predictive price and risk metrics."""
    closes = pd.Series([float(row["Close"]) for row in history], dtype="float64")
    if closes.empty:
        return {}
    daily_returns = closes.pct_change().dropna()
    latest = float(closes.iloc[-1])
    prior = float(closes.iloc[-2]) if len(closes) > 1 else latest
    first = float(closes.iloc[0])
    moving_average = float(closes.tail(min(20, len(closes))).mean())
    volatility = float(daily_returns.std() * math.sqrt(252) * 100) if len(daily_returns) > 1 else 0.0
    return {
        "latest_close": latest,
        "daily_change_pct": ((latest / prior) - 1) * 100 if prior else 0.0,
        "period_change_pct": ((latest / first) - 1) * 100 if first else 0.0,
        "sma_20": moving_average,
        "annualized_volatility_pct": volatility,
        "observations": float(len(closes)),
    }


def classify_news(articles: list[dict[str, str]]) -> tuple[str, int, int]:
    """Return simple keyword counts as a transparent news-tone proxy."""
    text = " ".join(f"{item.get('title', '')} {item.get('summary', '')}" for item in articles).lower()
    positive = sum(len(re.findall(rf"\b{re.escape(term)}\b", text)) for term in NEWS_TERMS["positive"])
    negative = sum(len(re.findall(rf"\b{re.escape(term)}\b", text)) for term in NEWS_TERMS["negative"])
    tone = "mixed/neutral"
    if positive > negative:
        tone = "cautiously positive"
    elif negative > positive:
        tone = "cautiously negative"
    return tone, positive, negative


def json_for_tool(value: dict[str, Any]) -> str:
    """Serialize tool results in a form that is safe to pass through LangChain tools."""
    return json.dumps(value, ensure_ascii=False, default=str)
