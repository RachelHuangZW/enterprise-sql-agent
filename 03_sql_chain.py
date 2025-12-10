import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
#from langchain.chains.sql_database.query import create_sql_query_chain
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Environment Setup
# This automatically locates the .env file and loads variables into system environment variables
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    # Print only the first 8 characters for security reasons
    print(f"Successfully loaded API Key: {api_key[:8]}...")

# 2. Connect to the local database
# 'sqlite:///example.db' refers to the file created by 02_setup_db.py in the current directory
db = SQLDatabase.from_uri("sqlite:///example.db")

# 3. Initialize the Large Language Model (LLM)
# Note: setting temperature=0 is crucial for tasks like code generation or SQL 
# to ensure the output is deterministic and precise, not creative.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 4. Create the Text-to-SQL chain
# This chain is designed to convert natural language questions into executable SQL queries
# chain = create_sql_query_chain(llm, db)

template = """你是一个 SQLite 数据库专家。请根据下面的表结构，直接写出 SQL 查询语句来回答用户的问题。
注意：只返回 SQL 语句本身，不要返回 ```sql 这样的标记，也不要解释。

表结构信息:
{schema}

用户问题: {question}
SQL 查询语句:"""

prompt = ChatPromptTemplate.from_template(template)

# define a function to obtain database information
def get_schema(_):
    return db.get_table_info()

chain = (
    RunnablePassthrough.assign(schema=get_schema)
    | prompt
    | llm
    | StrOutputParser()
)

# 5. Test: Ask the database a question in natural language
question = "How much revenue did we make from Company A?"
response = chain.invoke({"question": question})

print(f"User Question: {question}")
print(f"AI Generated SQL: {response}")