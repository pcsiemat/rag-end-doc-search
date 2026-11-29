"""Vector store module for document embedding and retrieval"""

from typing import List
from langchain_community.vectorstores import FAISS
#from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

from langchain.embeddings import init_embeddings

class VectorStore:
    """Manages vector store operations"""

    def __init__(self, embedding_model: str = "openai:text-embedding-3-small"):
        """Initialize vector store with any embedding provider"""
        self.embedding = init_embeddings(embedding_model)
        self.vectorstore = None
        self.retriever = None    
    
   
    def create_vectorstore(self, documents: List[Document], k: int = 4):
        """
        Create vector store from documents
        
        Args:
            documents: List of documents to embed
        """
        self.vectorstore = FAISS.from_documents(documents, self.embedding)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": k})

    
    def get_retriever(self):
        """
        Get the retriever instance
        
        Returns:
            Retriever instance
        """
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        return self.retriever
