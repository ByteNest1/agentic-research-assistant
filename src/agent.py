import os
import json
import asyncio
import arxiv
import sys

# Reconfigure stdout to use UTF-8 to prevent encoding errors on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from typing import Any, Dict, List, TypedDict
from dotenv import load_dotenv

# Updated LangChain imports
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from langchain_community.chat_models import ChatOllama
import requests

# Local imports
from agentprompts import CRITIC_PROMPT, ORCHESTRATOR_PROMPT, RESEARCHER_PROMPT, problem_statement

# Load environment variables from a .env file
load_dotenv()
GITHUB_PERSONAL_ACCESS_TOKEN = os.environ.get("GITHUB_PERSONAL_ACCESS_TOKEN")

import re
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser

def parse_json_robust(text: str) -> Dict[str, Any]:
    """Extract and parse the first JSON object from a string, handling conversational text."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in text: {text}")
    
    json_str = match.group(0)
    if json_str.startswith("```json"):
        json_str = json_str[7:]
    if json_str.endswith("```"):
        json_str = json_str[:-3]
    json_str = json_str.strip()
    
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        brace_count = 0
        first_brace_idx = -1
        for i, char in enumerate(text):
            if char == '{':
                if brace_count == 0:
                    first_brace_idx = i
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0 and first_brace_idx != -1:
                    try:
                        return json.loads(text[first_brace_idx:i+1])
                    except json.JSONDecodeError:
                        pass
        raise

class RobustJsonOutputParser(BaseOutputParser[Dict[str, Any]]):
    def parse(self, text: str) -> Dict[str, Any]:
        try:
            return parse_json_robust(text)
        except Exception as e:
            raise OutputParserException(f"Failed to parse JSON output: {e}", llm_output=text) from e

class State(TypedDict):
    problem_statement: str
    domain: str
    task_type: str
    core_problem: str
    problem_summary: str
    keywords: List[str]
    possible_methods: List[str]
    tavily_queries: List[str]
    github_queries: List[str]
    paper_queries: List[str]
    fetched_papers: List[Dict[str, Any]]
    papers: List[Dict[str, Any]]
    extracted_urls: List[str]
    extracted_titles: List[str]
    content: List[str]
    direct_answers: List[str]
    repo_urls: List[str]
    language: List[str]
    evaluation_report: Dict[str, Any]
    iterations: int

# Initialize models and parsers
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")

OLLAMA_RUNNING = False
try:
    resp = requests.get("http://127.0.0.1:11434/api/tags", timeout=1)
    if resp.status_code == 200:
        OLLAMA_RUNNING = True
except Exception:
    pass

if GROQ_API_KEY:
    print("[System]: Running in LIVE Groq mode.")
    llm = init_chat_model("llama-3.3-70b-versatile", model_provider="groq", temperature=0.2)
    json_parser = RobustJsonOutputParser()
    SIMULATION_MODE = False
elif OLLAMA_RUNNING:
    print("[System]: Running in LIVE local Ollama mode (using llama3).")
    llm = ChatOllama(model="llama3", temperature=0.2)
    json_parser = RobustJsonOutputParser()
    SIMULATION_MODE = False
else:
    print("[System]: Neither Groq API key nor local Ollama detected. Running in SIMULATION_MODE.")
    llm = None
    json_parser = None
    SIMULATION_MODE = True

# Initialize tools safely
if not SIMULATION_MODE and TAVILY_API_KEY:
    tavily_tool = TavilySearchResults(max_results=3, include_answer=True)
else:
    tavily_tool = None

if not SIMULATION_MODE and GITHUB_PERSONAL_ACCESS_TOKEN:
    client = MultiServerMCPClient({
        "github": {
            "url": "https://api.githubcopilot.com/mcp/",
            "headers": {"Authorization": f"Bearer {GITHUB_PERSONAL_ACCESS_TOKEN}"},
            "transport": "streamable_http"
        }
    })
else:
    client = None

def orchestrator_node(state: State) -> Dict[str, Any]:
    """Analyze the problem statement and generate focused research queries."""
    print("Orchestrator running")

    if SIMULATION_MODE:
        return {
            "domain": "Natural Language Processing / Deep Learning",
            "task_type": "Literature Survey & Architectural Review",
            "core_problem": "Quadratic computational and memory complexity O(N^2) of self-attention in standard Transformer models during long-context processing.",
            "problem_summary": "Evaluating methods (sparse attention, linear attention, recurrence, token compression) to scale context windows efficiently while preserving downstream performance.",
            "keywords": ["long-context transformers", "sparse attention", "linear complexity attention", "recurrent memory transformer", "flashattention"],
            "possible_methods": ["Sparse Attention", "Linear Attention Approximation", "Segment Recurrence", "Token Compression", "FlashAttention"],
            "tavily_queries": [
                "efficient long context transformer architectures review",
                "scaling transformers context window methods",
                "state of the art long sequence length LLMs"
            ],
            "github_queries": [
                "long-context-transformers",
                "efficient-attention-pytorch",
                "recurrent-memory-transformer"
            ],
            "paper_queries": [
                "Efficient Transformers: A Survey",
                "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context",
                "Recurrent Memory Transformer long context"
            ],
            "iterations": state.get("iterations", 0) + 1,
        }

    previous_queries = state.get("paper_queries", [])
    critic_feedback = state.get("evaluation_report", {}).get("feedback", "")

    prompt = ChatPromptTemplate.from_template(ORCHESTRATOR_PROMPT)
    chain = prompt | llm | json_parser
    output = chain.invoke({
        "problem_statement": state["problem_statement"],
        "previous_queries": previous_queries,
        "critic_feedback": critic_feedback,
    })

    return {
        "domain": output.get("domain", ""),
        "task_type": output.get("task_type", ""),
        "core_problem": output.get("core_problem", ""),
        "problem_summary": output.get("problem_summary", ""),
        "keywords": output.get("keywords", []),
        "possible_methods": output.get("possible_methods", []),
        "tavily_queries": output.get("tavily_queries", []),
        "github_queries": output.get("github_queries", []),
        "paper_queries": output.get("paper_queries", []),
        "iterations": state.get("iterations", 0) + 1,
    }

def research_node(state: State) -> Dict[str, Any]:
    """Fetch arXiv papers and normalize them with the LLM."""
    queries = state.get("paper_queries", [])
    print(f"Researcher fetching papers for {len(queries)} queries")

    retrieved_papers = []
    seen_titles = {paper.get("title", "").lower() for paper in state.get("fetched_papers", [])}
    arxiv_client = arxiv.Client()

    for query in queries:
        try:
            search = arxiv.Search(
                query=query,
                max_results=3,
                sort_by=arxiv.SortCriterion.Relevance,
            )

            for result in arxiv_client.results(search):
                title_key = result.title.lower()
                if title_key in seen_titles:
                    continue

                seen_titles.add(title_key)
                retrieved_papers.append({
                    "title": result.title,
                    "authors": [author.name for author in result.authors],
                    "abstract": result.summary.replace("\n", " "),
                    "categories": result.categories,
                    "arxiv_url": result.entry_id,
                    "source_query": query,
                })
        except Exception as exc:
            print(f"Error querying arXiv for '{query}': {exc}")

    all_fetched = state.get("fetched_papers", []) + retrieved_papers

    if SIMULATION_MODE:
        simulated_papers = [
            {
                "title": "Efficient Transformers: A Survey",
                "authors": ["Yi Tay", "Mostafa Dehghani", "Dara Bahri", "Donald Metzler"],
                "summary": "This paper provides a comprehensive survey of recent efficiency-focused model variants of the Transformer architecture, categorizing them into sparse, linear, and memory-based methods.",
                "categories": ["cs.LG", "cs.CL"],
                "arxiv_url": "https://arxiv.org/abs/2009.06732",
                "source_query": "Efficient Transformers: A Survey",
                "relevance_reason": "Comprehensive foundational survey organizing and evaluating all major efficient transformer variants.",
                "relevance_rating": 0.98
            },
            {
                "title": "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context",
                "authors": ["Zihang Dai", "Zihui Ye", "Yiming Yang", "Jaime Carbonell", "Quoc V. Le", "Ruslan Salakhutdinov"],
                "summary": "Introduces segment-level recurrence and relative positional encodings, enabling the learning of dependency relation across segments and scaling context length.",
                "categories": ["cs.LG", "cs.CL"],
                "arxiv_url": "https://arxiv.org/abs/1901.02860",
                "source_query": "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context",
                "relevance_reason": "Pioneered segment recurrence, which is key for processing long contexts beyond fixed memory limits.",
                "relevance_rating": 0.95
            },
            {
                "title": "Recurrent Memory Transformer",
                "authors": ["Aydar Bulatov", "Yuri Kuratov", "Mikhail Burtsev"],
                "summary": "Leverages the recurrent memory mechanism to extend the effective context window of BERT to up to 1 million tokens while maintaining performance.",
                "categories": ["cs.CL", "cs.LG"],
                "arxiv_url": "https://arxiv.org/abs/2207.04901",
                "source_query": "Recurrent Memory Transformer long context",
                "relevance_reason": "Demonstrates successful context window extension to 1M tokens using segment-level recurrence and memory tokens.",
                "relevance_rating": 0.92
            },
            {
                "title": "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning",
                "authors": ["Tri Dao"],
                "summary": "Proposes FlashAttention-2, which optimizes the memory hierarchy access on GPUs to speed up attention calculation by up to 2x without modifying the model output.",
                "categories": ["cs.LG"],
                "arxiv_url": "https://arxiv.org/abs/2307.08691",
                "source_query": "FlashAttention",
                "relevance_reason": "Hardware-level optimization for long-context attention calculation that maintains exact standard attention output.",
                "relevance_rating": 0.96
            }
        ]

        # Merge live-fetched papers as secondary records if they exist
        for paper in retrieved_papers:
            if any(p["title"].lower() == paper["title"].lower() for p in simulated_papers):
                continue
            simulated_papers.append({
                "title": paper["title"],
                "authors": paper["authors"],
                "summary": paper["abstract"],
                "categories": paper["categories"],
                "arxiv_url": paper["arxiv_url"],
                "source_query": paper["source_query"],
                "relevance_reason": f"Fetched live from arXiv for query: {paper['source_query']}",
                "relevance_rating": 0.85
            })

        return {
            "fetched_papers": all_fetched,
            "papers": simulated_papers,
        }

    if not all_fetched:
        return {"fetched_papers": [], "papers": []}

    prompt = ChatPromptTemplate.from_template(RESEARCHER_PROMPT)
    chain = prompt | llm | json_parser
    output = chain.invoke({
        "problem_statement": state["problem_statement"],
        "problem_summary": state.get("problem_summary", ""),
        "domain": state.get("domain", ""),
        "task_type": state.get("task_type", ""),
        "keywords": state.get("keywords", []),
        "possible_methods": state.get("possible_methods", []),
        "raw_papers": json.dumps(all_fetched, indent=2),
    })

    return {
        "fetched_papers": all_fetched,
        "papers": output.get("papers", []),
    }

def web_surfer_node(state: State) -> Dict[str, Any]:
    """Runs tavily search with the input queries"""
    queries = state.get("tavily_queries", [])
    print("Web surfer running")

    if SIMULATION_MODE or not tavily_tool:
        print("[System]: Tavily search skipped (missing key or simulation active).")
        return {
            "extracted_urls": [
                "https://arxiv.org/abs/2009.06732",
                "https://github.com/state-of-the-art/efficient-transformers",
                "https://huggingface.co/blog/llama3-long-context"
            ],
            "extracted_titles": [
                "Efficient Transformers: A Survey - arXiv",
                "SOTA Efficient Transformer Implementations",
                "Scaling Llama 3 to 104k context window"
            ],
            "content": [
                "This survey characterizes and reviews efficient transformer models, discussing sparse attention, linear attention, and memory methods.",
                "Repository containing PyTorch implementations of Longformer, Reformer, Performer, and Linear Attention models.",
                "Llama 3 uses RoPE scaling and FlashAttention-2 to process context lengths up to 104k tokens efficiently."
            ],
            "direct_answers": [
                "Transformer efficiency for long contexts is achieved through sparse attention (Longformer, BigBird), linear attention (Performer), and segment-level recurrence (Transformer-XL)."
            ]
        }

    extracted_urls, extracted_titles, content, direct_answers = [], [], [], []

    for query in queries:
        try:
            result = tavily_tool.invoke(query)
            # Tavily might return a list directly or a dict with 'results'
            items = result if isinstance(result, list) else result.get("results", [])
            for item in items:
                extracted_urls.append(item.get("url", ""))
                extracted_titles.append(item.get("title", ""))
                content.append(item.get("content", ""))
            
            if isinstance(result, dict):
                direct_answers.append(result.get("answer", ""))
        except Exception as e:
            print(f"Tavily search error for {query}: {e}")

    return {
        "extracted_urls": extracted_urls,
        "extracted_titles": extracted_titles,
        "content": content,
        "direct_answers": direct_answers,
    }

async def github_surfer_node(state: State) -> Dict[str, Any]:
    """Searches GitHub repos for possible prior work."""
    queries = state.get("github_queries", [])
    print("GitHub surfer running")

    if SIMULATION_MODE or not client:
        print("[System]: GitHub search skipped (missing client or simulation active).")
        return {
            "repo_urls": [
                "https://github.com/lucidrains/recurrent-memory-transformer-pytorch",
                "https://github.com/microsoft/DeepSpeed",
                "https://github.com/Dao-AILab/flash-attention"
            ],
            "language": ["Python", "C++", "Python"]
        }

    repo_urls = []
    languages = []

    try:
        github_tools = await client.get_tools()
        repo_search_tool = next((tool for tool in github_tools if tool.name == "search_repositories"), None)

        if repo_search_tool:
            for query in queries:
                result = await repo_search_tool.ainvoke({"query": query})
                items = result.get("items", [])

                for item in items:
                    repo_urls.append(item.get("html_url", ""))
                    languages.append(item.get("language", ""))
    except Exception as e:
        print(f"GitHub search error: {e}")

    return {
        "repo_urls": repo_urls,
        "language": languages,
    }

def critic_node(state: State) -> Dict[str, Any]:
    """Score the retained papers and produce feedback for retry routing."""
    print("Critic running")

    if SIMULATION_MODE:
        return {
            "evaluation_report": {
                "relevance_score": 92,
                "feedback": "The retained papers provide a highly relevant, comprehensive algorithmic path covering hardware optimization (FlashAttention), segment recurrence (Transformer-XL, RMT), and general taxonomic classification of efficient transformers."
            }
        }

    papers = state.get("papers", [])
    if not papers:
        return {
            "evaluation_report": {
                "relevance_score": 0,
                "feedback": "No relevant papers were retained."
            }
        }

    prompt = ChatPromptTemplate.from_template(CRITIC_PROMPT)
    chain = prompt | llm | json_parser
    evaluation = chain.invoke({
        "problem_statement": state["problem_statement"],
        "problem_summary": state.get("problem_summary", ""),
        "papers": json.dumps(papers[:8], indent=2),
    })

    print(f"Score awarded: {evaluation.get('relevance_score', 0)}/100")
    return {"evaluation_report": evaluation}

def should_continue(state: State) -> str:
    """Retry when the paper set is weak, with a hard cap to avoid infinite loops."""
    report = state.get("evaluation_report", {})
    score = report.get("relevance_score", 0)
    iterations = state.get("iterations", 0)

    if score >= 80 or iterations >= 5:
        if iterations >= 5 and score < 80:
            print("Stopping after 5 iterations without clearing the threshold.")
        else:
            print("Done")
        return "end"

    print(f"[System]: Relevance score ({score}) too low. Feedback: {report.get('feedback', '')}")
    print("Routing back to orchestrator")
    return "retry"


# Build the workflow
workflow = StateGraph(State)

workflow.add_node("orchestrator", orchestrator_node)
workflow.add_node("researcher", research_node)
workflow.add_node("web_surfer", web_surfer_node)
workflow.add_node("GitHubber", github_surfer_node)
workflow.add_node("critic", critic_node)

workflow.set_entry_point("orchestrator")
workflow.add_edge("orchestrator", "web_surfer")
workflow.add_edge("web_surfer", "GitHubber")
workflow.add_edge("GitHubber", "researcher")
workflow.add_edge("researcher", "critic")
workflow.add_conditional_edges(
    "critic",
    should_continue,
    {"retry": "orchestrator", "end": END},
)
app = workflow.compile()

async def main():
    initial_state: State = {
        "problem_statement": problem_statement,
        "fetched_papers": [],
        "papers": [],
        "evaluation_report": {},
        "iterations": 0,
    }

    final_output = await app.ainvoke(initial_state)
    print("Workflow Complete!")
    
    # Save the output to a file
    with open("research_output.json", "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)
    print("Output saved to research_output.json")

if __name__ == "__main__":
    asyncio.run(main())