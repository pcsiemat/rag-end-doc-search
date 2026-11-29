# Ask a question to the RAG from the terminal (no Streamlit).
#   uv run python main.py "How many layers does the encoder have?"
#   uv run python main.py "Who is Lionel Messi?" --mode agent

import argparse

from rag_doc_search.config.config import Config
from rag_doc_search.document_ingestion.document_processor import DocumentProcessor
from rag_doc_search.vectorstore.vectorstore import VectorStore
from rag_doc_search.graph_builder.graph_builder import GraphBuilder


parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--mode", default="simple", choices=["simple", "agent"])
args = parser.parse_args()

# same setup as the app
llm = Config.get_llm()
processor = DocumentProcessor(chunk_size=Config.CHUNK_SIZE, chunk_overlap=Config.CHUNK_OVERLAP)
docs = processor.process_urls(Config.DEFAULT_URLS)

store = VectorStore(embedding_model=Config.EMBEDDING_MODEL)
store.create_vectorstore(docs, k=Config.RETRIEVER_K)

rag = GraphBuilder(retriever=store.get_retriever(), llm=llm, mode=args.mode)
result = rag.run(args.question)

print("\n" + result["answer"] + "\n")

# where the answer came from
if result.get("tool_sources"):
    tools = {s["tool"] for s in result["tool_sources"]}
    print("tools:", ", ".join(sorted(tools)))
else:
    for doc in result["retrieved_docs"]:
        print("source:", doc.metadata.get("source"))