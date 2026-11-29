"""Configuration module for Agentic RAG system"""

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for RAG system"""
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    #GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    
    # Embedding Configuration
    EMBEDDING_MODEL = "openai:text-embedding-3-small"
    RETRIEVER_K = 6

    # Model Configuration
    #LLM_MODEL = "groq:llama-3.1-8b-instant"
    LLM_MODEL = "openai:gpt-4o"


    # Document Processing
    CHUNK_SIZE = 1500
    CHUNK_OVERLAP = 200    
    
    # Default URLs
    DEFAULT_URLS = [
       "https://lilianweng.github.io/posts/2023-06-23-agent/",
       "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/",
       "data",
       "data/manual_transacpay.txt",
    ]

    # External tools (each user must set their own in .env)
    WIKI_TOP_K = 3              # Wikipedia articles returned per search
    WIKI_MAX_CHARS = 4000       # max characters of Wikipedia text sent to the LLM    
    WIKI_USER_AGENT = os.getenv("WIKI_USER_AGENT", "")
    
    @classmethod
    def get_llm(cls):
        """Initialize and return the LLM model"""
        #os.environ["GROQ_API_KEY"] = cls.GROQ_API_KEY
        os.environ["OPENAI_API_KEY"] = cls.OPENAI_API_KEY
        #return init_chat_model(cls.LLM_MODEL)
        return init_chat_model(cls.LLM_MODEL, temperature=0)