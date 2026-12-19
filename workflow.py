"""LangChain tools and LangGraph multi-agent analysis workflow."""

from __future__ import annotations

import json
import os
import re
from typing import Any, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import tool
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, START, StateGraph

from .data import classify_news, fetch_financial_news, fetch_market_data, json_for_tool, summarize_market


class AssistantState(TypedDict, total=False):
    ticker: str
    period: str
    demo_mode: bool
    history: list[dict[str, Any]]
    market_source: str
    metrics: dict[str, float]
    articles: list[dict[str, str]]
    news_source: str
    retrieved_news: list[dict[str, str]]
    market_insight: str
    news_insight: str
    risk_assessment: str
    recommendation: str
    recommendation_score: int
    justification: list[str]
    data_error: str
    news_error: str
    llm_error: str
    llm_enabled: bool


@tool
def market_data_tool(ticker: str, period: str, demo_mode: bool = False) -> str:
    """Fetch historical stock price and volume data for a ticker and period."""
    return json_for_tool(fetch_market_data(ticker, period, demo_mode))


@tool
def financial_news_tool(ticker: str, demo_mode: bool = False) -> str:
    """Retrieve recent financial-news articles for a ticker."""
    return json_for_tool(fetch_financial_news(ticker, demo_mode))


class KeywordNewsRetriever(BaseRetriever):
    """Small deterministic LangChain retriever for transparent news-grounded RAG."""

    documents: list[Document]
    k: int = 4

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        terms = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
        ranked: list[tuple[int, int, Document]] = []
        for index, document in enumerate(self.documents):
            words = set(re.findall(r"[a-z0-9]{3,}", document.page_content.lower()))
            ranked.append((len(terms & words), -index, document))
        ranked.sort(key=lambda result: (result[0], result[1]), reverse=True)
        return [document for score, _, document in ranked[: self.k] if score > 0] or self.documents[: self.k]


def _make_llm() -> Any | None:
    if not os.getenv("OPENAI_API_KEY"):
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2)


def _run_chain(prompt: ChatPromptTemplate, values: dict[str, Any], llm: Any | None, state: AssistantState) -> str | None:
    if llm is None:
        return None
    try:
        chain = prompt | llm | StrOutputParser()
        return str(chain.invoke(values)).strip()
    except Exception as exc:
        state["llm_error"] = f"LLM request failed: {type(exc).__name__}: {exc}"
        return None


MARKET_PROMPT = ChatPromptTemplate.from_template(
    """You are the market-data analyst in a research assistant. Explain only the supplied metrics.
Do not predict prices or give personalized financial advice. Be concise and state limitations.
Ticker: {ticker}
Metrics: {metrics}
Write two or three sentences."""
)

NEWS_PROMPT = ChatPromptTemplate.from_template(
    """You are a financial-news research analyst. Use only the retrieved context below.
Separate reported facts from interpretation. Do not invent dates, facts, or causal claims.
Ticker: {ticker}
Question: Summarize recent news signals and mention uncertainty.
Retrieved context:
{context}
Answer in three concise sentences."""
)

RISK_PROMPT = ChatPromptTemplate.from_template(
    """You are a risk analyst. Based only on the metrics and news summary below, identify
two material uncertainties and one limitation. Do not make a forecast.
Metrics: {metrics}
News: {news}
Answer in two concise sentences."""
)


def _market_analyst(state: AssistantState) -> AssistantState:
    raw = json.loads(
        market_data_tool.invoke(
            {
                "ticker": state["ticker"],
                "period": state.get("period", "6mo"),
                "demo_mode": state.get("demo_mode", False),
            }
        )
    )
    if raw.get("error"):
        return {"data_error": raw["error"]}
    metrics = summarize_market(raw["history"])
    return {
        "history": raw["history"],
        "market_source": raw["source"],
        "metrics": metrics,
    }


def _route_after_market(state: AssistantState) -> str:
    return "insufficient_data" if state.get("data_error") or len(state.get("history", [])) < 5 else "news_researcher"


def _insufficient_data(state: AssistantState) -> AssistantState:
    return {
        "market_insight": "Market analysis was not run because usable price history is unavailable.",
        "news_insight": "News retrieval was not run because usable price history is unavailable.",
        "risk_assessment": "No recommendation is generated without sufficient market data.",
        "recommendation": "HOLD",
        "recommendation_score": 0,
        "justification": ["Insufficient market data; this is a safe simulated HOLD, not investment advice."],
    }


def _news_researcher(state: AssistantState) -> AssistantState:
    raw = json.loads(
        financial_news_tool.invoke(
            {"ticker": state["ticker"], "demo_mode": state.get("demo_mode", False)}
        )
    )
    if raw.get("error"):
        return {
            "news_error": raw["error"],
            "articles": [],
            "news_source": "Unavailable",
            "news_insight": "News could not be retrieved. No news-derived claims are included.",
        }
    articles = raw["articles"]
    documents = [
        Document(
            page_content=f"{item.get('title', '')}. {item.get('summary', '')}",
            metadata={"title": item.get("title", ""), "published": item.get("published", ""), "link": item.get("link", "")},
        )
        for item in articles
    ]
    retriever = KeywordNewsRetriever(documents=documents, k=4)
    tone, positive, negative = classify_news(articles)
    state["articles"] = articles
    state["news_source"] = raw["source"]
    state["retrieved_news"] = [
        {"title": doc.metadata["title"], "published": doc.metadata["published"], "link": doc.metadata["link"]}
        for doc in retriever.invoke(state["ticker"] + " company stock earnings outlook risk")
    ]
    llm = _make_llm()
    if documents and llm is not None:
        rag_prompt = NEWS_PROMPT
        rag_chain = (
            {
                "context": retriever | RunnableLambda(
                    lambda docs: "\n\n".join(f"- {doc.page_content}" for doc in docs)
                ),
                "ticker": RunnableLambda(lambda _: state["ticker"]),
                "question": RunnablePassthrough(),
            }
            | rag_prompt
            | llm
            | StrOutputParser()
        )
        try:
            insight = str(rag_chain.invoke(f"Summarize recent {state['ticker']} news.")).strip()
        except Exception as exc:
            state["llm_error"] = f"LLM request failed: {type(exc).__name__}: {exc}"
            insight = ""
    else:
        insight = ""
    if not insight:
        headlines = "; ".join(item["title"] for item in articles[:3]) or "No relevant articles were found."
        insight = (
            f"Keyword tone proxy: {tone} ({positive} positive and {negative} negative term matches). "
            f"Retrieved headlines: {headlines} This is not a validated sentiment model."
        )
    state["news_insight"] = insight
    return state


def _market_summary(state: AssistantState) -> str:
    metrics = state["metrics"]
    return (
        f"Latest close ${metrics['latest_close']:.2f}; day change {metrics['daily_change_pct']:+.2f}%; "
        f"period change {metrics['period_change_pct']:+.2f}%; 20-session average "
        f"${metrics['sma_20']:.2f}; annualized historical volatility "
        f"{metrics['annualized_volatility_pct']:.1f}%."
    )


def _market_agent(state: AssistantState) -> AssistantState:
    llm = _make_llm()
    generated = _run_chain(
        MARKET_PROMPT,
        {"ticker": state["ticker"], "metrics": _market_summary(state)},
        llm,
        state,
    )
    state["market_insight"] = generated or _market_summary(state) + " Descriptive history is not a price forecast."
    return state


def _risk_analyst(state: AssistantState) -> AssistantState:
    llm = _make_llm()
    generated = _run_chain(
        RISK_PROMPT,
        {"metrics": _market_summary(state), "news": state.get("news_insight", "News unavailable.")},
        llm,
        state,
    )
    vol = state["metrics"]["annualized_volatility_pct"]
    risk_items = [
        f"Historical annualized volatility is {vol:.1f}%; past volatility does not predict future risk.",
        "News coverage may be incomplete, delayed, or unrelated to the issuer.",
    ]
    if vol >= 40:
        risk_items[0] = f"Elevated historical annualized volatility ({vol:.1f}%) may imply larger price swings."
    state["risk_assessment"] = generated or " ".join(risk_items)
    return state


def _recommendation_agent(state: AssistantState) -> AssistantState:
    metrics = state["metrics"]
    tone, positive, negative = classify_news(state.get("articles", []))
    score = 0
    reasons: list[str] = []
    period_change = metrics["period_change_pct"]
    if period_change >= 3:
        score += 1
        reasons.append(f"Price history is up {period_change:.1f}% over the selected period.")
    elif period_change <= -3:
        score -= 1
        reasons.append(f"Price history is down {abs(period_change):.1f}% over the selected period.")
    if metrics["latest_close"] >= metrics["sma_20"]:
        score += 1
        reasons.append("Latest close is at or above the 20-session average.")
    else:
        score -= 1
        reasons.append("Latest close is below the 20-session average.")
    if positive > negative:
        score += 1
        reasons.append(f"Retrieved news keyword proxy is {tone}.")
    elif negative > positive:
        score -= 1
        reasons.append(f"Retrieved news keyword proxy is {tone}.")
    else:
        reasons.append(f"Retrieved news keyword proxy is {tone}.")
    recommendation = "BUY" if score >= 2 else "SELL" if score <= -2 else "HOLD"
    if not state.get("articles"):
        reasons.append("News unavailable or empty; the score uses price signals only.")
    state["recommendation"] = recommendation
    state["recommendation_score"] = score
    state["justification"] = reasons
    return state


def build_workflow() -> Any:
    """Build the explicit LangGraph agent workflow and its conditional route."""
    graph = StateGraph(AssistantState)
    graph.add_node("market_analyst", _market_analyst)
    graph.add_node("insufficient_data", _insufficient_data)
    graph.add_node("news_researcher", _news_researcher)
    graph.add_node("market_insight_agent", _market_agent)
    graph.add_node("risk_analyst", _risk_analyst)
    graph.add_node("recommendation_agent", _recommendation_agent)
    graph.add_edge(START, "market_analyst")
    graph.add_conditional_edges(
        "market_analyst",
        _route_after_market,
        {"insufficient_data": "insufficient_data", "news_researcher": "news_researcher"},
    )
    graph.add_edge("insufficient_data", END)
    graph.add_edge("news_researcher", "market_insight_agent")
    graph.add_edge("market_insight_agent", "risk_analyst")
    graph.add_edge("risk_analyst", "recommendation_agent")
    graph.add_edge("recommendation_agent", END)
    return graph.compile()


STOCK_ASSISTANT = build_workflow()


def run_stock_assistant(ticker: str, period: str = "6mo", demo_mode: bool = False) -> AssistantState:
    """Run all research agents and return the final shared state."""
    return STOCK_ASSISTANT.invoke(
        {"ticker": ticker.strip().upper(), "period": period, "demo_mode": demo_mode}
    )
