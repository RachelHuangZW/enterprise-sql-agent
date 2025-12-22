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
from typing import TypedDict, Annotated

# Persistence Layer
from langgraph.checkpoint.memory import MemorySaver

# 1. Page Configuration
st.set_page_config(page_title="Advanced LangGraph SQL Agent", layout="wide")
st.title("🚀 Enterprise SQL Agent (LangGraph Edition)")

load_dotenv()

# 2. Setup Graph (Cached)
# use @st.cache_resource so the MemorySaver persists across button clicks.
@st.cache_resource
def setup_graph():
    db = SQLDatabase.from_uri("sqlite:///example.db")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    tools = toolkit.get_tools()
    
    llm_with_tools = llm.bind_tools(tools)

    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]

    def reasoner(state: AgentState):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}
    
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", reasoner)
    workflow.add_node("tools", ToolNode(tools))

    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    memory = MemorySaver()
    app = workflow.compile(
        checkpointer=memory,
        interrupt_before=["tools"]
    )

    return app

app = setup_graph()

# 3. Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = []

# We need a fixed thread_id for this user session
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit_user_001"

# Config for LangGraph
config = {"configurable": {"thread_id": st.session_state.thread_id}}

# 4. Display Chat History
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# 5. CORE LOGIC: The "Double Check" Flow
# Check current state of the graph (Is it paused?)
snapshot = app.get_state(config)
next_step = snapshot.next

# Condition A: We are PAUSED at the 'tools' node (Waiting for Approval)
if next_step and next_step[0] == "tools":
    # Get the last message to see what the agent wants to do
    last_message = snapshot.values["messages"][-1]

    # Create a warning box
    with st.chat_message("assistant"):
        st.warning("⚠️ **Approval Needed**")
        st.write("The Agent wants to execute the following tool:")

        # Display Tool Call Details
        if last_message.tool_calls:
            tool_call = last_message.tool_calls[0]
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            st.code(f"Tool: {tool_name}\nArgs: {tool_args}", language="json")

            # Create Columns for Buttons
            col1, col2 = st.columns(2)

            # --- Button: Approve ---
            if col1.button("✅ Approve", type="primary"):
                # Resume execution with None (continue)
                with st.status("🚀 Resuming execution...", expanded=True):
                    final_response = None
                    for event in app.stream(None, config):
                        for node_name, output in event.items():
                            st.write(f"📍 Finished Node: {node_name}")
                            if node_name == "agent":
                                last_msg = output["messages"][-1]
                                if last_msg.content:
                                    final_response = last_msg.content
            
                    if final_response:
                        st.session_state.messages.append(AIMessage(content=final_response))
                        st.rerun() # Refresh to show the new message
            
            # --- Button: Reject ---
            if col2.button("❌ Reject"):
                st.error("Action rejected by user.")
                # We could add logic here to inform the agent, but for now we just stop.
                # In a real app, you might inject a "ToolMessage" saying "User rejected".
                st.session_state.messages.append(AIMessage(content="❌ User rejected the SQL execution."))
                st.rerun()

# Condition B: Standard Chat Input (Only show if NOT waiting for approval)
else:
    if prompt := st.chat_input("Ask about sales data..."):
        # 1. Add User Message
        st.session_state.messages.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.write(prompt)
            
        # 2. Run Initial Phase (Will stop at Interrupt)
        with st.chat_message("assistant"):
            with st.status("🧠 Agent is thinking...", expanded=True):
                # Run the graph
                # Note: It will automatically STOP when it hits 'tools'
                initial_response_found = False
                
                for event in app.stream({"messages": [("user", prompt)]}, config):
                    for node_name, output in event.items():
                        st.write(f"📍 Finished Node: {node_name}")
                
                # After the loop finishes (due to interrupt), checking the state happens 
                # automatically on the next script run (at the top of this logic block)
                st.rerun()


