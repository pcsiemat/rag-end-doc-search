# 🔍 RAG Document Search — Simple RAG vs. ReAct Agent, measured

Ask questions about your own documents (PDFs, web pages, TXT files) and get answers **grounded in real, visible sources**.

The project compares **two answer engines** behind the same Streamlit UI and, more importantly, **measures them** with an evaluation set — so every design decision is backed by data, not by testing one question by eye.

Built with **LangChain · LangGraph · FAISS · OpenAI · Streamlit** · by **Edilberto Matos**

![ReAct Agent answering from Wikipedia after checking the documents first, with the real sources it used](assets/app-agent.png)

---

## 🎯 The problem

A RAG system can *look* right while being wrong:

- It may answer **from the model's memory** and present it as if it came from your documents.
- It may retrieve the **wrong chunks** (noise, split sections) and still produce a fluent answer.
- An agent may **pick the wrong tool**, or show sources it never used.

The goal of this project was not just to build a RAG, but to make it **reliable and verifiable**: answers only from the documents, honest refusals, real sources on screen, and numbers that prove it.

---

## ✨ What it does

| Engine | How it answers | Best for |
|---|---|---|
| **Simple RAG** | Always searches your documents once and answers **only** from them | Private/company data · fast (~1 s) · predictable |
| **ReAct Agent** | Decides which tool to use: **your documents first**, Wikipedia only if they have nothing | Mixed or general questions · ~1.5–6 s |

- Live **switch between engines** in the sidebar (same index, no re-embedding).
- **Real sources panel**: for the agent, it shows what each tool actually returned.
- **Knowledge base panel**: chunks loaded per source.
- Honest refusal: *"I cannot find that information in the documents."*

| Simple RAG — answer from a document | Simple RAG — honest refusal |
|---|---|
| ![Simple RAG answering from the synthetic manual](assets/app-simple-answer.png) | ![Simple RAG refusing a question that is not in the documents](assets/app-simple-refusal.png) |

---

## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph ING["① Ingestion — once, at startup"]
        direction LR
        SRC["📂 Sources<br/>PDF folder · TXT · URLs"] --> DP["DocumentProcessor<br/>load → split (1500/200)"]
        DP --> VS["VectorStore<br/>embeddings → FAISS (k=6)"]
    end

    subgraph QRY["② Query — every question"]
        direction TB
        Q(["❓ Question"]) --> ST["RAGState<br/>(state that travels the graph)"]
        ST --> RD["Node: retrieve_docs"]
        RD --> MODE{"Engine<br/>(sidebar)"}
        MODE -->|Simple RAG| SIMPLE["generate_answer<br/>balanced prompt + LLM"]
        MODE -->|ReAct Agent| AGENT["ReAct agent<br/>decides the tool"]
        AGENT <-->|"1st"| T1["🔧 retriever tool<br/>your documents"]
        AGENT <-->|"only if needed"| T2["🌐 wikipedia tool"]
    end

    VS -. retriever .-> RD
    VS -. retriever .-> T1
    SIMPLE --> OUT(["💡 Answer + real sources"])
    AGENT --> OUT

    classDef ing fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef step fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef tool fill:#FAEEDA,stroke:#854F0B,color:#633806
    classDef io fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    class SRC,DP,VS ing
    class ST,RD,SIMPLE,AGENT,MODE step
    class T1,T2 tool
    class Q,OUT io
```

**Inside the agent** — one `invoke()` runs the whole ReAct loop:

```mermaid
sequenceDiagram
    participant N as generate_answer
    participant M as LLM (model node)
    participant T as Tools node
    N->>M: [System, Human("question")]
    M-->>T: tool_call: retriever(query)
    T-->>M: ToolMessage("[1] source ... [6] source ...")
    M-->>N: final answer (no tool_calls → END)
    Note over N: answer = messages[-1]<br/>tool_sources = every ToolMessage
```

> **Objects know *how* to do each thing. The graph knows *in which order*.**

---

## 📊 How it was evaluated

An **evaluation set** (`eval.py`) with questions whose answers are known in advance — like an exam with an answer key.

| Type | Count | Correct behaviour |
|---|---|---|
| `doc` — answer is in the documents | 22 (15 from the paper *Attention Is All You Need*, 7 from a **synthetic** operations manual) | Both engines answer correctly |
| `out` — not in the documents, exists in Wikipedia | 2 (Messi, BERT) | Simple RAG **refuses** · Agent answers via Wikipedia |
| `trap` — exists nowhere | 1 (a non-existent error code) | **Both refuse** instead of inventing |

**Technique**

- **Keyword grading** per idea → `ok` / `partial` / `wrong` / `refused`.
- **Synthetic document**: the model *cannot* know it from memory, so a correct answer proves it came from retrieval.
- **Tool tracking**: which tool the agent used on each question.
- `temperature=0` and **repeated runs** to separate real changes from LLM randomness.
- **Human review** of every answer in a CSV — it caught several evaluator mistakes (e.g. correct answers phrased with words the grader didn't expect).

### Results

**Final version (published code) · 3 runs · 25 questions**

| | Simple RAG | ReAct Agent |
|---|---|---|
| Score | **24/25** in 3 of 3 runs | **25/25** in 3 of 3 runs |
| Synthetic manual (7 Q) | 7/7 every run | 7/7 every run |
| Trap question | refused every run | refused every run |
| Failure | Q6 *"values of d_k and d_v"*: the literal query retrieves the wrong chunk and it refuses | — |
| Tools used | — | only the retriever for all 22 document questions · retriever + Wikipedia for Messi and BERT |

Correct answers on the synthetic manual prove they come from retrieval, not from the model's memory.

**How it got there** (development history, measured on earlier versions of the code):

| Run | Change | Questions | Simple RAG | Agent |
|---|---|---|---|---|
| 1 | Baseline | 17 | 16/17 | 15/17 |
| 2 | "Retriever first" rule in the agent prompt | 17 | 16/17 | 17/17 |
| 3 | Fixed answer language · evaluator keywords · `temperature=0` | 17 | 16/17 | 17/17 |
| 4 | + synthetic manual (7 Q) + trap · 6 runs | 25 | 24–25/25 | 24–25/25 |

Runs 1–3 used the first 17 questions (paper + outside); run 4 added the synthetic manual and the trap. Runs 1–4 cannot be re-run because those code versions were not published; only the final version is reproducible from this repo.

![Evaluation run in the terminal: mark, time and tools used for every question](assets/eval-terminal.png)

---

## 🧠 Key design decisions

1. **Balanced prompt for Simple RAG.** Too loose → answers from memory. Too strict → refuses obvious questions ("what is this paper about?"). Final rule: use only the context, but summarize and reason over it; say what is missing; refuse if nothing is relevant.
2. **Show the agent's real sources.** The original panel showed chunks the agent never used (a Wikipedia answer next to PDF bibliography). Now every `ToolMessage` is shown.
3. **Retriever first.** The agent must try the user's documents before Wikipedia. This alone fixed tool choice in the evaluation.
4. **Keep both engines.** Don't use an agent if there are no decisions to make: for document-only questions, Simple RAG is faster, cheaper and more predictable.
5. **Chunk size chosen by testing** (500 → 1500 chars, overlap 200, k=6). Sections larger than the chunk were split, and the model *filled the gap* with true-but-irrelevant sentences.
6. **External tools must not crash the app.** Tools are wrapped in plain functions with error handling; a Wikipedia failure becomes a message the agent can reason about.
7. **Each user identifies themselves to external APIs.** Wikipedia rate-limits generic User-Agents; the project has no identity defaults — each user sets their own in `.env`.
8. **Stable evaluation.** `temperature=0` and repeated runs; a result counts only if it repeats.
9. **Provider-agnostic models.** LLM and embeddings configured as `"provider:model"` strings.

---

## ⚠️ Known limitations & roadmap

- [ ] **Clean noise** — PDF figure text and bibliography; web page navigation (titles, tags, prev/next links).
- [ ] **Query rewriting for Simple RAG** — fixes the *d_k / d_v* case (the agent already does this implicitly).
- [ ] **Better grounding on Q6 for the agent** — it gets the right value but phrases it generically (*"typically 64"*). Keyword grading marks it `ok`; human review shows it is correct but not well grounded.
- [ ] **Tighter tool choice on the trap** — in 1 of 3 runs the agent also searched Wikipedia for the non-existent error code before correctly saying it does not exist.
- [ ] **Citations per chunk** — `[Doc n]` next to every claim.
- [ ] **LLM-as-judge** — grade by meaning instead of keywords (expected answers are already in the eval set).
- [ ] **Show agent chunks individually** — return documents as a tool artifact.
- [ ] **Replace the unmaintained `wikipedia` package** with `wikipedia-api`; add retries and caching.
- [ ] **Prompt-injection awareness** — retrieved text can contain instructions.

---

## 🚀 Quick start

**Requirements:** [Git](https://git-scm.com/downloads), [uv](https://docs.astral.sh/uv/getting-started/installation/) and an [OpenAI API key](https://platform.openai.com/api-keys). uv installs Python 3.13 and all the libraries.

```bash
git clone https://github.com/pcsiemat/rag-end-doc-search.git
cd rag-end-doc-search
uv sync
cp .env.example .env      # then fill in your own values
```

**Documents.** The synthetic manual (`data/manual_transacpay.txt`) is included. Download the paper *Attention Is All You Need* from [arXiv (1706.03762)](https://arxiv.org/abs/1706.03762) and save it as `data/attention.pdf` — the evaluation expects both. To use your own documents, put PDFs in `data/` and add TXT files or URLs to `DEFAULT_URLS` in `config.py`.

Then:

```bash
uv run streamlit run streamlit_app.py                    # the app
uv run python main.py "What is error TP-204?"            # one question from the terminal
uv run python main.py "What is BERT?" --mode agent       # agent: documents first, then Wikipedia
uv run python eval.py                                    # the evaluation
```

| `main.py` — Simple RAG | `main.py` — ReAct Agent |
|---|---|
| ![Simple mode refusing a question that is not in the documents](assets/cli-simple.png) | ![Agent mode answering from Wikipedia](assets/cli-agent.png) |

> Wikipedia requires a descriptive User-Agent with contact info — use **your own** in `.env`.

---

## 📁 Project structure

```
assets/                            # screenshots for this README
data/                              # documents (paper + synthetic manual)
rag_doc_search/
├── config/config.py               # models, chunking, sources, tools
├── document_ingestion/            # load + split documents
├── vectorstore/                   # embeddings + FAISS + retriever
├── state/rag_state.py             # state that travels the graph
├── nodes/node.py                  # Simple RAG
├── nodes/reactnode.py             # ReAct agent + tools
└── graph_builder/                 # LangGraph wiring
streamlit_app.py                   # UI
main.py                            # ask from the terminal (no UI)
eval.py                            # evaluation set
```

---

## 🙏 Acknowledgements

This project started from the **DocRAGSearch** project by **Krish Naik** (Ai Pro Projects): the base folder structure, the first Streamlit UI and the graph setup come from that project.

**My work focused on reliability:** a mode switch between both engines (in the original, one import had to be commented out to use the other), fixing the agent tools for recent LangGraph versions, the balanced prompt, real agent sources, chunk size tuning, two-level caching, configurable models and retrieval, error handling and API identity for external tools, and the evaluation set — including the synthetic document and the trap question — with every decision above backed by its results.

---

## 💡 Takeaways for RAG systems

- **Verify the source, not the answer.** A correct answer can come from the model's memory; only the retrieved source proves it is grounded.
- **Grounded ≠ correct.** Every sentence can come from the documents and the answer can still be wrong (the model fills gaps with true but irrelevant text).
- **Measure every change.** Prompt rules, chunk size and tool settings all changed the results — and some "obvious" fixes did nothing.
- **Review the grader too.** Several failures were evaluator mistakes, not RAG mistakes.

---

## 👤 Author

**Edilberto Matos**

- GitHub: [@pcsiemat](https://github.com/pcsiemat)
- LinkedIn:  [Edilberto Matos](https://www.linkedin.com/in/christian-matos-sanchez/)