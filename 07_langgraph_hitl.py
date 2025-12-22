import os
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit

# LangGraph Core Components
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages

# Persistence Layer
from langgraph.checkpoint.memory import MemorySaver

# 1. Environment and Resource Initialization
load_dotenv()
db = SQLDatabase.from_uri("sqlite:///example.db")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Initialize Toolkit
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
tools = toolkit.get_tools()
llm_with_tools = llm.bind_tools(tools)

# 2. Define State Schema
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# 3. Define Nodes
def reasoner(state: AgentState):
    print("\n--- 🧠 Node: Agent is Thinking... ---")
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

# 4. Build the Graph
workflow = StateGraph(AgentState)

workflow.add_node("agent", reasoner)
workflow.add_node("tools", ToolNode(tools))

workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")

# 5. Configure HITL (Memory + Interrupt)
memory = MemorySaver()

app = workflow.compile(
    checkpointer=memory,
    interrupt_before=["tools"] # 🛑 STOP before entering the 'tools' node
)

# 6. Main Execution Logic with Loop
def run_interactive_session():
    config = {"configurable": {"thread_id": "rachel_session_loop_01"}}
    
    print("🚀 HITL Agent Initialized (Continuous Mode)")
    user_input = "Who is our top customer and how much did they spend?"
    
    # --- Step A: Initial Kick-off ---
    print(f"\n💬 User Question: {user_input}")
    print("--- 🏃 Starting Execution... ---")
    
    # We use a placeholder 'None' for subsequent runs, but the first run needs input
    current_input = {"messages": [("user", user_input)]}
    
    # Run the graph until it either finishes OR hits an interrupt
    for event in app.stream(current_input, config):
        for node_name, output in event.items():
            print(f"📍 Finished Node: {node_name}")
    
    # --- Step B: The Approval Loop ---
    # We enter a loop that continues as long as the graph is not finished
    while True:
        # 1. Check the current status (snapshot)
        snapshot = app.get_state(config)
        
        # If there is no next node, the graph has finished!
        if not snapshot.next:
            print("\n✅ Execution Complete.")
            break
            
        # 2. Check if we are paused at the 'tools' node
        if snapshot.next[0] == "tools":
            # Inspect the tool call
            last_msg = snapshot.values["messages"][-1]
            if last_msg.tool_calls:
                tool_name = last_msg.tool_calls[0]["name"]
                tool_args = last_msg.tool_calls[0]["args"]
                print(f"\n⚠️  PENDING ACTION: Agent wants to call '{tool_name}'")
                print(f"    Arguments: {tool_args}")
            
            # 3. Ask for Human Approval
            approval = input("\n🛑 Do you approve this execution? (yes/no): ")
            
            if approval.lower() == "yes":
                print("\n--- 🏃 Resuming Execution... ---")
                # Resume: Passing 'None' tells LangGraph to continue from checkpoint
                current_input = None 
                
                # Stream again until next interrupt or finish
                for event in app.stream(current_input, config):
                    for node_name, output in event.items():
                        print(f"📍 Finished Node: {node_name}")
                        
                        # Check for Final Answer
                        if node_name == "agent":
                            last_output = output["messages"][-1]
                            if not last_output.tool_calls and last_output.content:
                                print(f"\n🎉 FINAL ANSWER: {last_output.content}")
            else:
                print("❌ Action Rejected. Stopping.")
                break
        else:
            # If paused somewhere else (unexpected), just break
            print(f"Paused at unexpected node: {snapshot.next}")
            break

if __name__ == "__main__":
    run_interactive_session()