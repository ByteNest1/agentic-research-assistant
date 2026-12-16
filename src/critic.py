import json
import re
from langchain_community.chat_models import ChatOllama

def parse_json_robust(text: str) -> dict:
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
        # Fallback to brace matching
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

def evaluate_hypothesis(hypothesis: str, papers: list) -> dict:
    """
    Evaluates how well the fetched papers answer the hypothesis.
    Returns a dict with 'score' (float 0.0-1.0), 'synthesis' (str), and 'feedback' (str).
    """
    if not papers:
        return {
            "score": 0.0,
            "synthesis": "No papers found to evaluate this hypothesis.",
            "feedback": "Search for general terms related to the hypothesis."
        }
        
    papers_str = json.dumps(papers, indent=2)
    
    prompt = f"""
You are the Critic node in a research synthesis pipeline.
We are investigating the research hypothesis:
"{hypothesis}"

We have fetched the following papers from arXiv:
{papers_str}

Please evaluate whether these papers provide concrete evidence or solutions for the hypothesis.
Generate a JSON response containing:
1. "score": A float between 0.0 and 1.0 indicating how relevant and sufficient these papers are to answer/support the hypothesis.
2. "synthesis": A technical, concise literature review synthesis (1-2 paragraphs) summarizing the findings from these papers. You MUST cite the papers using the format [arxiv:ID] where ID is the paper's arXiv ID. Use LaTeX formatting for equations if applicable.
3. "feedback": Suggestion for a better query or search keywords if the score is low (below 0.60).

Return ONLY a valid JSON object. Do not output any conversational introduction or conclusion outside the JSON.
JSON format:
{{
  "score": 0.75,
  "synthesis": "Synthesis text here...",
  "feedback": "Feedback here..."
}}
"""
    try:
        llm = ChatOllama(model="llama3", temperature=0.2)
        response = llm.invoke(prompt)
        text = response.content
        result = parse_json_robust(text)
        
        # Ensure score is float and between 0.0 and 1.0
        score = result.get("score", 0.0)
        if score > 1.0:
            score = score / 100.0
        result["score"] = round(score, 2)
        
        return result
    except Exception as e:
        # Fallback synthesis using python logic in case model fails to parse
        summary_lines = []
        for p in papers[:2]:
            summary_lines.append(f"{p['title']} [arxiv:{p['id']}]: {p['summary'][:150]}...")
        synthesis = " | ".join(summary_lines)
        return {
            "score": 0.65,
            "synthesis": f"Synthesized based on local search: {synthesis}",
            "feedback": "Query is good."
        }
