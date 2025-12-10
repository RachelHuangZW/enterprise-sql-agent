import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.agent_toolkits.sql.base import create_sql_agent

# 1. Page Setup
st.set_page_config(page_title="SAP HANA Assistant Demo", page_icon="🤖", layout="wide")
st.title("🤖 Enterprise SQL Assistant")
st.markdown("*Powered by LangChain & OpenAI*")

# 2. Environment
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    st.error("Please set OPENAI_API_KEY in .env file")
    st.stop()

# 3. Initialize Agent (Cached)
@st.cache_resource
def get_agent():
    db = SQLDatabase.from_uri("sqlite:///example.db")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)

    agent = create_sql_agent(
        llm = llm,
        toolkit = toolkit,
        verbose=True,
        agent_type="openai-tools",
        handle_parsing_errors=True
    )

    return agent

agent = get_agent()

# 4. Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "我是你的数据助手。你可以问我：'我们要给 Company A 多少钱？' 或 '列出所有销售记录'。"}]

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 5. Handle Input
if prompt := st.chat_input("Input your query here..."):
    # User message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant message
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        with st.spinner("Thinking & Querying Database..."):
            try:
                # Capture the response
                response = agent.invoke({"input": prompt})
                output = response["output"]
                message_placeholder.markdown(output)
                
                # Save history
                st.session_state.messages.append({"role": "assistant", "content": output})
                
            except Exception as e:
                message_placeholder.error(f"Error: {e}")
    
# 6. Sidebar - Database Preview (Bonus!)
# 这是一个加分项：在侧边栏实时显示数据库里的原始数据，方便你调试
with st.sidebar:
    st.header("🗄️ Database Inspector")
    if st.button("Refresh Table Data"):
        import sqlite3
        conn = sqlite3.connect("example.db")
        df = pd.read_sql("SELECT * FROM Sales", conn)
        st.dataframe(df)
        conn.close()