import os

os.environ["COHERE_API_KEY"] = "YOUR_COHERE_API_KEY"

from langchain_core.prompts import PromptTemplate
from langchain_cohere.chat_models import ChatCohere

file_path = "ab.txt"
with open(file_path, "r", encoding="utf-8") as file:
    input_text = file.read()

template = PromptTemplate(
    input_variables=["text"],
    template="""
You are a helpful assistant.
Read the document below and provide a clear concise summary.

Document:
{text}

Summary:
"""
)

formatted_prompt = template.format(text=input_text)

llm = ChatCohere()
response = llm.invoke(formatted_prompt)

print("Generated Summary:\n")
print(response.content)
