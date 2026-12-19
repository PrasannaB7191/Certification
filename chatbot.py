"""LangChain-backed chatbot logic shared by the app and notebook."""

import os
from collections.abc import Sequence

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


SYSTEM_PROMPT = (
    "You are a helpful, clear, and friendly AI assistant. "
    "Answer accurately, acknowledge uncertainty, and ask a clarifying question "
    "when the user's request is ambiguous."
)
MAX_HISTORY_TURNS = 8


class Chatbot:
    """A small conversational assistant with injectable model for offline tests."""

    def __init__(self, model=None, api_key: str | None = None) -> None:
        if model is None:
            resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not resolved_api_key:
                raise ValueError(
                    "OPENAI_API_KEY is missing. Add it to your environment or .env file."
                )
            model = ChatOpenAI(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0.2,
                api_key=resolved_api_key,
            )
        self.model = model

    def ask(
        self,
        question: str,
        history: Sequence[tuple[str, str]] = (),
    ) -> str:
        """Return the assistant response, optionally using earlier chat turns."""
        if not question or not question.strip():
            raise ValueError("Please enter a message before sending.")

        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for user_text, assistant_text in history[-MAX_HISTORY_TURNS:]:
            messages.extend(
                [
                    HumanMessage(content=user_text),
                    AIMessage(content=assistant_text),
                ]
            )
        messages.append(HumanMessage(content=question.strip()))

        response = self.model.invoke(messages)
        if not isinstance(response.content, str) or not response.content.strip():
            raise RuntimeError("The language model returned an empty or non-text response.")
        return response.content.strip()
