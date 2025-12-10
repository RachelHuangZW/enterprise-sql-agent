import os
from dotenv import load_dotenv

# 1. Load configuration from the .env file
# This automatically locates the .env file and loads variables into system environment variables
load_dotenv()

# Verify if the API Key was loaded successfully
api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    # Print only the first 8 characters for security reasons
    print(f"Successfully loaded API Key: {api_key[:8]}...")

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 2. Define the Model (LLM)
model = ChatOpenAI(model="gpt-4o-mini")

# 3. Create the Prompt Template
# The {topic} here is a placeholder, similar to '?' or ':variable' in SQL
# Note: Keeping the prompt text in Chinese for now as per your original logic
prompt = ChatPromptTemplate.from_template("请用SAP顾问的专业语气，用一句话解释什么是 {topic}。")

# 4. Define the Output Parser
# Converts the complex AI Message object directly into a clean string
parser = StrOutputParser()

# 5. Construct the Chain using LCEL (LangChain Expression Language)
# Works like a Linux pipe: Input flows into Prompt -> Model -> Parser
chain = prompt | model | parser

# 6. Execute the Chain
result = chain.invoke({"topic": "Vector Database"})
print(result)