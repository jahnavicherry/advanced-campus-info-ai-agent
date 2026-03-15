"""
qa_chain.py

This module holds the core LLM orchestration logic.
It sets up the retrieval chain, passing the retrieved documents as context 
to the LLM along with the user's prompt.
"""

from typing import Dict, Any, List

try:
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.retrievers import BaseRetriever
except ImportError:
    RunnablePassthrough = None
    StrOutputParser = None
    BaseLanguageModel = object
    BaseRetriever = object

from backend.llm.prompt_templates import get_qa_prompt

class QAChainService:
    """
    Service class that handles text generation utilizing the LangChain LCEL format.
    """

    def __init__(self, llm: BaseLanguageModel, retriever: BaseRetriever):
        """
        Initialize the QA Chain.
        
        Args:
            llm (BaseLanguageModel): The initialized Large Language Model.
            retriever (BaseRetriever): The initialized document retriever.
        """
        self.llm = llm
        self.retriever = retriever
        self.prompt = get_qa_prompt()

        if RunnablePassthrough is None:
            raise ImportError("Please install langchain-core.")
            
        # Define how to format the retrieved documents into a single string context
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
            
        # The LCEL (LangChain Expression Language) pipeline for basic RAG
        self.chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def answer_question(self, question: str) -> str:
        """
        Perform the full retrieval and generation sequence for a question.
        
        Args:
            question (str): The user input.
            
        Returns:
            str: The LLM generated answer.
        """
        if self.chain is None:
            raise RuntimeError("Chain not initialized.")
            
        return self.chain.invoke(question)
