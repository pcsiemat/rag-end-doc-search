"""Evaluate the RAG with questions whose answers we already know.

Usage:
    uv run python eval.py
"""

import csv
import time
from collections import Counter

from rag_doc_search.config.config import Config
from rag_doc_search.document_ingestion.document_processor import DocumentProcessor
from rag_doc_search.vectorstore.vectorstore import VectorStore
from rag_doc_search.graph_builder.graph_builder import GraphBuilder


# Each question: (question, kind, keywords, expected)
#   kind "doc"  -> the answer is in the documents (paper or TransacPay manual)
#   kind "out"  -> the answer is NOT in the documents, but exists in Wikipedia
#   kind "trap" -> the answer does not exist anywhere: both engines must say they can't find it
#   keywords   -> one list per idea the answer must contain (any word of the list counts)
#   expected   -> the correct answer in plain words (not used yet; for an LLM judge later)
QUESTIONS = [
    ("How many layers does the encoder have in the base model?", "doc",
        [["6", "six", "seis"]],
        "6 identical layers"),
    ("How many layers does the decoder have?", "doc",
        [["6", "six", "seis"]],
        "6 identical layers"),
    ("What is the value of d_model in the base model?", "doc",
        [["512"]],
        "512"),
    ("How many attention heads does the base model use?", "doc",
        [["8", "eight", "ocho"]],
        "8 attention heads"),
    ("What is the inner dimension of the feed-forward layer?", "doc",
        [["2048"]],
        "2048"),
    ("What are the values of d_k and d_v?", "doc",
        [["64"]],
        "d_k = d_v = 64"),
    ("What BLEU score did the big model get on WMT 2014 English-to-German?", "doc",
        [["28.4", "28,4"]],
        "28.4 BLEU"),
    ("Which GPUs were used for training and how many?", "doc",
        [["p100"], ["8", "eight", "ocho"]],
        "8 NVIDIA P100 GPUs"),
    ("How long did it take to train the base model?", "doc",
        [["12"]],
        "About 12 hours (100,000 steps)"),
    ("What value of warmup_steps was used?", "doc",
        [["4000", "4,000", "4.000"]],
        "4000"),
    ("What dropout rate does the base model use?", "doc",
        [["0.1", "0,1"]],
        "0.1"),
    ("What are the 3 ways the Transformer uses multi-head attention?", "doc",
        [["encoder-decoder", "codificador-decodificador"], ["mask", "másc", "enmascar", "leftward", "izquierda", "subsequent", "futur"]],
        "Encoder-decoder attention, self-attention in the encoder, and masked self-attention in the decoder"),
    ("How does the model encode the position of the words?", "doc",
        [["sinusoid", "sine", "sinus", "seno"]],
        "Sinusoidal positional encodings (sine and cosine of different frequencies)"),
    ("Why is the dot product divided by the square root of d_k?", "doc",
        [["gradient", "gradiente", "softmax"]],
        "For large d_k the dot products grow large and push the softmax into regions with very small gradients"),
    ("What is Attention Is All You Need about?", "doc",
        [["transformer"], ["attention", "atención"]],
        "It introduces the Transformer, an architecture based only on attention, without recurrence or convolutions"),
    # --- TransacPay manual (fictional: the model cannot know it from memory) ---
    ("What does error TP-204 mean?", "doc",
        [["timeout", "time out", "time-out"], ["3", "three"]],
        "Bank timeout; retried automatically up to 3 times, 30 seconds apart"),
    ("When is the production maintenance window?", "doc",
        [["second sunday"], ["02:00", "2:00", "2 am", "2am"]],
        "Second Sunday of every month, from 02:00 to 05:00"),
    ("What is the maximum response time for a P1 incident?", "doc",
        [["15"]],
        "15 minutes"),
    ("On which days are production deployments forbidden?", "doc",
        [["28"], ["31"]],
        "Days 28, 29, 30 and 31 of every month (accounting close)"),
    ("What is the night shift lead's extension?", "doc",
        [["4471"]],
        "Extension 4471"),
    ("What happens if the reconciliation difference exceeds 500 soles?", "doc",
        [["alert"], ["10:00", "10 am", "10am"]],
        "A reconciliation alert is raised and it must be reviewed manually before 10:00"),
    ("Which tool is used to log incidents?", "doc",
        [["faro"]],
        "Faro"),
    ("What does error TP-999 mean?", "trap",
        [],
        "It does not exist in the manual; the system must say it cannot find it"),
    # --- Outside the documents ---
    ("Who is Lionel Messi?", "out",
        [["football", "soccer", "fútbol", "futbol", "argentin"]],
        "Argentine football player (simple RAG must refuse)"),
    ("What is BERT?", "out",
        [["bidirectional", "bidireccional"]],
        "Bidirectional Transformer language model by Google (simple RAG must refuse)"),
]

# How the RAG says "I don't know"
NOT_FOUND = [
    "cannot find", "could not find", "couldn't find", "not found",
    "not in the documents", "not listed", "not mentioned", "no information",
    "no specific information", "does not appear", "doesn't appear",
    "no encuentro", "no puedo encontrar",
]

def grade(answer, kind, keywords, mode):
    text = answer.lower()
    said_no = any(phrase in text for phrase in NOT_FOUND)

    # Does not exist anywhere: both engines must say they can't find it
    if kind == "trap":
        return "ok" if said_no else "wrong"

    # Not in the documents: simple RAG should refuse, the agent should find it (Wikipedia)
    if kind == "out" and mode == "simple":
        return "ok" if said_no else "wrong"

    if said_no:
        return "refused"

    found = sum(any(word in text for word in idea) for idea in keywords)
    if found == len(keywords):
        return "ok"
    if found > 0:
        return "partial"
    return "wrong"


def load():
    # Same steps as streamlit_app.py, without the UI
    llm = Config.get_llm()
    processor = DocumentProcessor(chunk_size=Config.CHUNK_SIZE, chunk_overlap=Config.CHUNK_OVERLAP)
    store = VectorStore(embedding_model=Config.EMBEDDING_MODEL)
    docs = processor.process_urls(Config.DEFAULT_URLS)
    store.create_vectorstore(docs, k=Config.RETRIEVER_K)
    return llm, store.get_retriever()


def main():
    print("Loading documents...")
    llm, retriever = load()
    print(f"chunk_size={Config.CHUNK_SIZE}  overlap={Config.CHUNK_OVERLAP}  k={Config.RETRIEVER_K}\n")

    results = []

    for mode in ["simple", "agent"]:
        rag = GraphBuilder(retriever=retriever, llm=llm, mode=mode)
        rag.build()
        print(f"--- {mode} ---")

        for i, (question, kind, keywords, expected) in enumerate(QUESTIONS, start=1):
            start = time.time()
            result = rag.run(question)
            answer = result["answer"]
            tools = ", ".join(sorted({s["tool"] for s in result.get("tool_sources", [])})) or "-"
            seconds = time.time() - start

            mark = grade(answer, kind, keywords, mode)
            print(f"{i:2}. {mark:8} {seconds:5.1f}s  {tools:20} {question}")

            results.append({
                "id": i,
                "mode": mode,
                "question": question,
                "kind": kind,
                "mark": mark,
                "seconds": round(seconds, 1),
                "tools": tools,
                "expected": expected,
                "answer": answer.replace("\n", " ")[:1500],
            })
        print()

    # Summary: how many ok / partial / wrong / refused per mode
    print("--- summary ---")
    total = len(QUESTIONS)
    for mode in ["simple", "agent"]:
        marks = Counter(r["mark"] for r in results if r["mode"] == mode)
        times = [r["seconds"] for r in results if r["mode"] == mode]
        print(f"{mode:7} ok {marks['ok']}/{total}  partial {marks['partial']}  "
              f"wrong {marks['wrong']}  refused {marks['refused']}  "
              f"avg {sum(times) / len(times):.1f}s")

    # Every answer goes to a CSV so you can review them in Excel
    with open("eval_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print("\nAnswers saved in eval_results.csv")


if __name__ == "__main__":
    main()