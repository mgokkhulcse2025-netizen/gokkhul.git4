import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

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

agent = create_react_agent(
    model=llm,
    tools=tools,
    checkpointer=memory
)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "session_1"}}

    response1 = agent.invoke(
        {"messages": [("user", "How many paid leaves do we get, and what is that number multiplied by 3?")]},
        config=config
    )
    print("Agent:", response1["messages"][-1].content)

    response2 = agent.invoke(
        {"messages": [("user", "Can you summarize the policy you just found for me?")]},
        config=config
    )
    print("Agent:", response2["messages"][-1].content)