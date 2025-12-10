print("Script is running...")

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.agent_toolkits.sql.base import create_sql_agent

print("Loading Environment Variables...")

load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    print("Error: OPENAI_API_KEY not found.")
    exit()

print("Connecting to DB...")
db = SQLDatabase.from_uri("sqlite:///example.db")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Initialize the toolkit
# This is the key difference between a Chain and an Agent.
# A Chain expects the schema to be passed in manually (hardcoded or retrieved once).
# An Agent uses this Toolkit to autonomously "explore" the database (list tables, get schema, run checks).
toolkit = SQLDatabaseToolkit(db=db, llm=llm)

# Create the agent
agent_executor = create_sql_agent(
    llm = llm,
    toolkit = toolkit,
    verbose = True,
    agent_type = "openai-tools",
    handle_parsing_errors = True # Enables auto-correction if the LLM outputs malformed actions
)

# Execution Test
question = "Which product is our best seller? What is the total revenue for it?"

print(f"User Question: {question}")
print("=== Agent is thinking... (Please observe the green logs below) ===\n")

try:
    response = agent_executor.invoke({"input": question})
    print(f"\nFinal Answer: {response['output']}")
except Exception as e:
    print(f"Error: {e}")