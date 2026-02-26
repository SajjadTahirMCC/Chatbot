# Import

import os
import json
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

#Loading env

load_dotenv()

ENV_GROQ_API_KEY = os.getenv("GROQ_API_KEY","").strip()

#Streamlit Page Configration

st.set_page_config(page_title="Groq Chatbot (With Memory)",
                   page_icon="🤖",
                   layout="centered"
                   )

st.title("🤖 Conversational AI Chatbot")
st.caption("Built with Streamlit + Langchain + Groq Cloud API")

# Building Header

with st.sidebar:
    st.header(
        "⚙️ Controls"
    )

    api_key_input = st.text_input("Groq API Key (optional)",type="password")

    GROQ_API_KEY = api_key_input.strip() if api_key_input.strip() else ENV_GROQ_API_KEY

    modal_name = st.selectbox(
        "Choose Model",
        [
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b"
        ]
        ,index=1
    )

    temprature = st.slider(
        "Temprature (Creativity)",
        min_value=0.1,
        max_value=1.0,
        value=0.4,
        step=0.1
    )

    max_tokens = st.slider(
        "Max Tokens (Reply Length)",
        min_value=64,
        max_value=1024,
        value=256,
        step=64
    )

    system_prompt = st.text_area(
        "System Prompt {Rules for the bot}",
        value="You are helpful AI Asistent. Be Clear, correct and concise",
        height=140
    )

    typing_effect = st.checkbox("Enable typing effect", value=True)

    st.divider()

    if st.button("🧹 Clear Chat"):
        st.session_state.pop("chat_history", None)
        st.session_state.pop("messages", None)
        st.success("Chat cleared!")
        st.rerun()


# Validate API Key
if not GROQ_API_KEY:
    st.warning("Please provide a Groq API Key to continue.")
    st.stop()


# Initialize LLM
llm = ChatGroq(
    model=modal_name,
    groq_api_key=GROQ_API_KEY,
    temperature=temprature,
    max_tokens=max_tokens
)


# Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

output_parser = StrOutputParser()
chain = prompt | llm | output_parser


# -------- MEMORY MANAGEMENT -------- #

if "chat_history" not in st.session_state:
    st.session_state.chat_history = InMemoryChatMessageHistory()

if "messages" not in st.session_state:
    st.session_state.messages = []


def get_session_history():
    return st.session_state.chat_history


chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)


# -------- CHAT UI -------- #

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# User Input
user_input = st.chat_input("Type your message here...")

if user_input:

    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):

        response_container = st.empty()

        try:
            response = chain_with_memory.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": "default"}}
            )

            if typing_effect:
                full_response = ""
                for chunk in response:
                    full_response += chunk
                    response_container.markdown(full_response)
                    time.sleep(0.01)
            else:
                response_container.markdown(response)

            st.session_state.messages.append(
                {"role": "assistant", "content": response}
            )

        except Exception as e:
            st.error(f"Error: {str(e)}")
