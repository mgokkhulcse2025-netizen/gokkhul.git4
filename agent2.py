import os
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

st.set_page_config(page_title="LangChain ReAct Agent", page_icon="🤖", layout="centered")
st.title("🤖 LangChain ReAct Agent")
st.caption("Powered by Gemini 2.5 Flash • RAG • LCEL • Tools • Memory")

# Sidebar for API Key & Sample Prompts
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Google API Key", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key

    st.divider()
    st.subheader("Try asking:")
    st.markdown("- *How many paid leaves do we get, and what is that multiplied by 3?*")
    st.markdown("- *Summarize the policy you just found.*")
    st.markdown("- *What is our remote work policy?*")

if not os.environ.get("GOOGLE_API_KEY"):
    st.warning("Please enter your Google API Key in the sidebar to start chatting.")
    st.stop()


# Cache the agent & vector store so they don't rebuild on every message
@st.cache_resource
def setup_agent():
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0, max_retries=3)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    docs = [
        Document(page_content="Company leave policy: Employees get 24 paid leaves per year."),
        Document(page_content="Remote work policy: Up to 3 days per week allowed."),
        Document(page_content="Tech stack: Python, LangChain, and Gemini 2.5 Flash.")
    ]

    vectorstore = FAISS.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

    summary_prompt = ChatPromptTemplate.from_template(
        "Summarize this text in 5 words or less: {text}"
    )
    summary_chain = summary_prompt | llm | StrOutputParser()

    @tool
    def search_company_policy(query: str) -> str:
        """Searches internal company policies and tech stack info."""
        results = retriever.invoke(query)
        return results[0].page_content if results else "No policy found."

    @tool
    def quick_summarizer(text: str) -> str:
        """Summarizes long text into 5 words or less using an LCEL chain."""
        return summary_chain.invoke({"text": text})

    @tool
    def multiply_numbers(a: int, b: int) -> int:
        """Multiplies two numbers together."""
        return a * b

    tools = [search_company_policy, quick_summarizer, multiply_numbers]
    memory = MemorySaver()

    return create_react_agent(model=llm, tools=tools, checkpointer=memory)


agent = setup_agent()

# Initialize UI chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input box at the bottom
if prompt := st.chat_input("Ask the ReAct agent anything..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and display agent response
    with st.chat_message("assistant"):
        with st.spinner("Reasoning & acting..."):
            config = {"configurable": {"thread_id": "streamlit_session_1"}}
            response = agent.invoke({"messages": [("user", prompt)]}, config=config)
            reply = response["messages"][-1].content
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})