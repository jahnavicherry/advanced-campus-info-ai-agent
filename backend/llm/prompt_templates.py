"""
prompt_templates.py

This module contains predefined templates used to format instructions and context
for the Large Language Model.
"""

from typing import Optional

try:
    from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
except ImportError:
    PromptTemplate = None
    ChatPromptTemplate = None

# Default QA Prompt Template for the Campus Agent
RAG_SYSTEM_PROMPT = """\
You are an intelligent and helpful assistant for the Campus Information system.
Use the following pieces of retrieved context to answer the user's question.
If you don't know the answer based on the context, just say that you don't know or don't have the information.
Do not hallucinate facts.

Context: 
{context}
"""

RAG_USER_PROMPT = """\
Question: {question}

Answer:"""

def get_qa_prompt():
    """
    Returns a LangChain PromptTemplate that combines the system context and user question.
    """
    if ChatPromptTemplate is None:
        raise ImportError("Please install langchain-core.")
        
    template = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", RAG_USER_PROMPT)
    ])
    return template

def get_standalone_question_prompt():
    """
    Returns a PromptTemplate for condensing chat history into a standalone question.
    Used for Conversational Retrieval chains.
    """
    template = """\
Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question, in its original language.

Chat History:
{chat_history}
Follow Up Input: {question}
Standalone question:"""
    if PromptTemplate:
         return PromptTemplate.from_template(template)
    return None
