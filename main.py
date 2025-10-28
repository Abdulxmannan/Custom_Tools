import IPython
from IPython.display import display, Image
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START
from langchain_groq import ChatGroq
import requests
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import MessagesState

from langgraph.prebuilt import ToolNode, tools_condition
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
import os
load_dotenv()  # loads .env into environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize model
model = ChatGroq(model="llama-3.1-8b-instant")
print(model.invoke("hello").content)

# --- STATE ---
class State(TypedDict):
    messages: Annotated[list, add_messages]


# --- TOOLS ---
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return the result."""
    return a * b

def add(a: int, b: int) -> int:
    """Add two integers and return the result."""
    return a + b

def search_duckduckgo(query: str):
    """Search DuckDuckGo and return the titles of the top 3 results."""
    # ⚠️ You have a recursion error here (you call search_duckduckgo inside itself)
    # Let's fix that:
    import duckduckgo_search
    search = duckduckgo_search.DDGS()
    results = list(search.text(query, max_results=3))
    return [r["title"] for r in results]


# List of tools
tools = [multiply, add, search_duckduckgo]
llm_with_tools = model.bind_tools(tools)


# --- CHATBOT NODE ---
def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


# --- GRAPH ---
graph_builder = StateGraph(State)

graph_builder.add_node("assistant", chatbot)
graph_builder.add_node("tools", ToolNode(tools))

graph_builder.add_edge(START, "assistant")
graph_builder.add_conditional_edges("assistant", tools_condition)
graph_builder.add_edge("tools", "assistant")

react_graph = graph_builder.compile()

graph_image = react_graph.get_graph().draw_mermaid_png()

with open("graph.png", "wb") as f:
    f.write(graph_image)


response = react_graph.invoke({"messages": [HumanMessage(content="what is the weather in delhi. Multiply it by 2 and add 5.")]})
print(response["messages"])