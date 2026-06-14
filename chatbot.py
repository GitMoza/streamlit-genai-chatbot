from dotenv import load_dotenv
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# load the env variables
# since the .env is on the same directory, we don't need to specify its path.
load_dotenv()
# This is a safe way to load your environment variables rather than typing them in the code and every one can see them.

# streamlit page setup
st.set_page_config(
    page_title="Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("💬 Generative AI Chatbot")

#initialize chat history
# session_state is Streamlit's way of storing data that persists across reruns
# st.session_state.chat_history is a empty list
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# show chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# llm initiate
# This part of code reads the groq api key automatically from the GROQ_API_KEY, and set up the http session but don't initiate it yet, just set up the session configurations.
llm =  ChatGroq(
    model = "llama-3.3-70b-versatile",
    temperature = 0.1
)

# Parser for parsing the llm specific output
parser = StrOutputParser()


user_input = st.chat_input("Ask Chatbot...")

if user_input:
    st.chat_message("user").markdown(user_input)
    st.session_state.chat_history.append({"role":"user", "content":user_input})

    messages = [(message["role"], message["content"]) for message in st.session_state.chat_history]
    # The reason why we converted the chat_history into a list of tuples is because the ChatPromptTemplate.from_messages() accepts a list where each item must be a tuple format,
    # or Langchain message objet format which are explicit data classes that are imported from the langchain_core.messages.
    #   SystemMessage(content=)
    #   HumanMessage(content=)
    #   AIMessage(content=)

    prompt = ChatPromptTemplate.from_messages([("system", "You are a helpful assistant"), *messages])

    chain = prompt | llm | parser

    assistant_response = chain.invoke({})
    
    st.session_state.chat_history.append({"role":"assistant", "content": assistant_response})

    with st.chat_message("assistant"):
        st.markdown(assistant_response)
