# Agentic Research Assistant

Give it a problem statement and it finds the research papers, GitHub repositories and web resources you need to start working on it.

Built for the Agentic AI project at Coding Club, IIT Guwahati (May to Aug 2026).

## How it works

A **LangGraph** state machine with five nodes:

```
problem statement
      │
      ▼
 orchestrator ──► web_surfer ──► GitHubber ──► researcher ──► critic
 (break into       (Tavily        (GitHub MCP    (arXiv          │
  search queries)   web search)    server)        papers)        │
      ▲                                                          │
      └──────────── results weak: refine queries and retry ◄─────┘
```

- **Orchestrator** (`src/orchestrator.py`): breaks the problem statement into hypotheses and search queries, and refines a query when the critic rejects its results.
- **Web surfer**: searches the web with Tavily.
- **GitHubber**: finds relevant repositories through a GitHub MCP server.
- **Researcher / librarian** (`src/librarian.py`): searches arXiv.
- **Critic** (`src/critic.py`): scores each paper against the hypothesis. If the results are weak, the graph loops back to the orchestrator.

### RAG layer (`src/rag.py`)

PDFs are parsed with **LlamaParse**, split into chunks, embedded with Sentence Transformers and stored in a local **Qdrant** vector store. Questions are answered from the retrieved chunks, optionally filtered by paper section.

## Repository layout

| Path | What it is |
|---|---|
| `src/` | The final pipeline: the LangGraph agent, orchestrator, critic, librarian and RAG |
| `experiments/mcp_rag/` | An earlier version that uses MCP tools with the RAG layer |
| `prototype/` | The first local RAG prototype (Ollama, Chroma) |
| `examples/research_output.json` | Sample output from a run |

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env      # then fill in your own keys
cd src
python agent.py
```

## Stack

Python · LangGraph · LangChain · Tavily · arXiv API · GitHub MCP · LlamaParse · Qdrant · Sentence Transformers · Groq
