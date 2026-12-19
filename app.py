"""Streamlit interface for the LangChain chatbot."""

import streamlit as st
from dotenv import load_dotenv
from openai import APIError

from chatbot import Chatbot


load_dotenv()

st.set_page_config(page_title="AI Chatbot", page_icon="💬", layout="centered")
st.title("AI-Powered Chatbot")
st.caption("A conversational assistant built with LangChain and an OpenAI LLM.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.subheader("About this project")
    st.write(
        "Messages are sent to the configured language-model provider. "
        "Do not enter passwords, API keys, or other sensitive information."
    )
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

prompt = st.chat_input("What would you like help with?")
if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            chatbot = Chatbot()
            turns = []
            previous = st.session_state.chat_history[:-1]
            index = 0
            while index < len(previous) - 1:
                if (
                    previous[index]["role"] == "user"
                    and previous[index + 1]["role"] == "assistant"
                ):
                    turns.append(
                        (previous[index]["content"], previous[index + 1]["content"])
                    )
                    index += 2
                else:
                    index += 1
            with st.spinner("Thinking..."):
                answer = chatbot.ask(prompt, turns)
            st.markdown(answer)
            st.session_state.chat_history.append(
                {"role": "assistant", "content": answer}
            )
        except (ValueError, RuntimeError, APIError) as error:
            st.error(f"The model request failed: {error}")
