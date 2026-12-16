"""
Prompts for the Agentic Framework.
"""

problem_statement = """
How can transformer architectures be made more efficient for long-context processing while maintaining performance?
"""

ORCHESTRATOR_PROMPT = """
You are an orchestrator node in a multi-node LangGraph research workflow.

Analyze the Inter-IIT problem statement and produce a structured JSON object.

Problem statement:
{problem_statement}

Previously attempted paper queries:
{previous_queries}

Critic feedback from the previous iteration:
{critic_feedback}

You must:
1. Classify the technical domain.
2. Identify the task type.
3. Summarize the core problem.
4. Extract important keywords.
5. Suggest possible methods or algorithms.
6. Generate exactly 3 Tavily web-search queries.
7. Generate exactly 3 GitHub repository-search queries.
8. Generate exactly 3 arXiv/research-paper search queries.

For retry iterations, avoid repeating weak previous paper queries. Use the critic
feedback to make the new paper queries more specific.

TAKE NOTE THAT GitHub's search is keyword/text-based (uses GitHub's code search syntax), not semantic similarity. So the
query must NOT be a natural language description (e.g. "a repo like mine that does X, Y, Z"),
Convert that into GitHub search query syntax (keywords, language:, topic:, etc.) 

Return only valid JSON with this schema:
{{
  "domain": "string",
  "task_type": "string",
  "core_problem": "string",
  "problem_summary": "string",
  "keywords": ["string"],
  "possible_methods": ["string"],
  "tavily_queries": ["string", "string", "string"],
  "github_queries": ["string", "string", "string"],
  "paper_queries": ["string", "string", "string"]
}}
"""

RESEARCHER_PROMPT = """
You are the research node in a LangGraph workflow for Inter-IIT problem statement research.

Your job is to clean, deduplicate, normalize, and rank raw papers retrieved from
the live arXiv API.

Original problem statement:
{problem_statement}

Problem summary:
{problem_summary}

Domain:
{domain}

Task type:
{task_type}

Keywords:
{keywords}

Possible methods:
{possible_methods}

Raw arXiv API results:
{raw_papers}

For each useful paper, extract:
- title
- authors
- summary
- categories
- arxiv_url
- source_query
- relevance_reason
- relevance_rating from 0.0 to 1.0

Rules:
- Return only valid JSON.
- Do not hallucinate missing metadata.
- If a field is missing, use an empty string or empty list.
- Deduplicate papers by title and arxiv_url.
- Keep summaries concise.
- Write a short relevance_reason for each retained paper.
- Sort papers by relevance_rating descending.

Return this JSON schema:
{{
  "papers": [
    {{
      "title": "string",
      "authors": ["string"],
      "summary": "string",
      "categories": ["string"],
      "arxiv_url": "string",
      "source_query": "string",
      "relevance_reason": "string",
      "relevance_rating": 0.0
    }}
  ]
}}
"""

CRITIC_PROMPT = """
You are the critic node in a LangGraph research workflow.

Evaluate whether the retained papers provide a concrete algorithmic path for the
target problem statement.

Problem statement:
{problem_statement}

Problem summary:
{problem_summary}

Retained papers:
{papers}

Return only valid JSON with this schema:
{{
  "relevance_score": 0,
  "feedback": "brief feedback for improving the next search iteration"
}}

Scoring rules:
- Use an integer relevance_score from 0 to 100.
- Score above 75 only if the papers directly address the problem statement.
- If the score is below 75, feedback should suggest better search terms.
"""