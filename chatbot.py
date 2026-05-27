from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from dotenv import load_dotenv
import os

load_dotenv()

# =========================
# CHECK API KEY
# =========================
if not os.getenv("ANTHROPIC_API_KEY"):
    raise RuntimeError(
        "Missing ANTHROPIC_API_KEY environment variable."
    )

# =========================
# DEFINE STATE
# =========================
class ChatState(TypedDict):
    user_input: str
    response: str

# =========================
# LOAD MODEL
# =========================
llm = ChatAnthropic(
    model="claude-haiku-4-5-20251001",  # ✅ FIXED: updated model name
    temperature=0.7
)

# =========================
# CHATBOT NODE
# =========================
def chatbot_node(state: ChatState):

    user_message = state["user_input"]

    result = llm.invoke(user_message)

    return {
        "response": result.content
    }

# =========================
# BUILD GRAPH
# =========================
builder = StateGraph(ChatState)

builder.add_node("chatbot", chatbot_node)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile()

# =========================
# TERMINAL CHAT LOOP
# =========================
print("\n===== AI CHATBOT STARTED =====")
print("Type 'exit' to quit\n")

while True:

    try:
        user_input = input("You: ")
    except EOFError:
        print("\nChatbot: Goodbye!\n")
        break

    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    result = graph.invoke({
        "user_input": user_input
    })

    print(f"Chatbot: {result['response']}\n")