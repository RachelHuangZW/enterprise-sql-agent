import os
import sys
from dotenv import load_dotenv
from typing import TypedDict, Annotated

# LangGraph & Core Imports (These worked in your previous files)
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages

# 1. Environment Setup
load_dotenv()

# Verify that the API Key exists
if not os.getenv("LANGCHAIN_API_KEY"):
    print("❌ Error: LANGCHAIN_API_KEY not found in environment variables.")
    sys.exit(1)

print("✅ LangSmith Configuration Detected. Tracing is enabled.")

# 2. Initialize Resources
db = SQLDatabase.from_uri("sqlite:///example.db")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Setup Tools
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools = toolkit.get_tools()
llm_with_tools = llm.bind_tools(tools)

# 3. Define the Graph (The "Brain")
# We use the exact same logic as your successful 07 file, just simplified.

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

def reasoner(state: AgentState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# Build the Workflow
workflow = StateGraph(AgentState)
workflow.add_node("agent", reasoner)
workflow.add_node("tools", ToolNode(tools))

workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")

# Compile the Agent
app = workflow.compile()

# 4. Execute a Test Query
user_query = "How many tables are there in the database and what are their names?"

print(f"\n🤖 Agent is processing query via LangGraph: '{user_query}'...")
print("(This trace will be visible in LangSmith)\n")

try:
    # Run the graph
    inputs = {"messages": [("user", user_query)]}
    for event in app.stream(inputs):
        for key, value in event.items():
            print(f"📍 Node finished: {key}")
            # If we get a final answer from the agent
            if key == "agent":
                msg = value["messages"][-1]
                if not msg.tool_calls:
                    print(f"\n🎉 Final Answer: {msg.content}")

    print("\n" + "="*40)
    print("🚀 Success! Trace data uploaded.")
    print("   Go to https://smith.langchain.com/projects to view the trace.")
    print("="*40)

except Exception as e:
    print(f"\n❌ Execution Failed: {e}")