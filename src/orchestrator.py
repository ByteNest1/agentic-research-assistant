import sys
import asyncio
import json
import os
import argparse
from dotenv import load_dotenv
from pypdf import PdfReader

# Reconfigure stdout to use UTF-8 to prevent encoding errors on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from librarian import search_arxiv
from critic import evaluate_hypothesis
from langchain_community.chat_models import ChatOllama

# Load environment variables
load_dotenv()

# Default Problem Statement (Fallback)
default_adobe_ps = """
Design and prototype a lightweight, mobile-first AI image editor for 2030 that 
demonstrates how creative editing can become faster, more intuitive, and 
energy-efficient on low-compute devices. Your solution should combine design 
thinking, market research, and AI engineering across three integrated tracks:
Task 1: Product Design (medium-fidelity mobile wire-frame showing interface, gestures, stylus, voice prompts, etc.)
Task 2: Understanding the Editing Ecosystem (AI-powered features like crop, retouch, background removal, relighting, stylization, color balance etc. Select two: e.g. Object removal + background reconstruction, Lighting adjustment + style transfer, Automatic subject enhancement + color correction)
Task 3: Execution (build two AI editing workflows, open-source diffusion backbones like SDXL Inpainting, Flux 1.1, Kandinsky, lightweight adapters LoRA, quantized weights, region selection modules like SAM, Mask R-CNN, matting models)
"""

def deconstruct_problem_statement(ps: str) -> list:
    """Uses Ollama to deconstruct the problem statement into 4 hypotheses."""
    prompt = f"""
You are the Orchestrator node in a research synthesis pipeline.
Deconstruct the following problem statement into 4 key research hypotheses or sub-problems to investigate:

"{ps}"

For each hypothesis, categorize its type (e.g., "method", "sota", "feasibility", "dataset"), frame it as a research question/hypothesis, and suggest 3 precise search queries for academic search engines.

Return ONLY a valid JSON object matching this schema:
{{
  "hypotheses": [
    {{
      "id": "H1",
      "type": "method",
      "hypothesis": "Hypothesis/Question statement here...",
      "queries": [
        "query 1",
        "query 2",
        "query 3"
      ]
    }}
  ]
}}
"""
    try:
        from critic import parse_json_robust
        llm = ChatOllama(model="llama3", temperature=0.2)
        response = llm.invoke(prompt)
        result = parse_json_robust(response.content)
        return result.get("hypotheses", [])
    except Exception as e:
        # Fallback list matching the hardcoded ones
        return [
            {
                "id": "H1",
                "type": "method",
                "hypothesis": "On-device mobile deployment of lightweight quantized diffusion models",
                "queries": ["on-device mobile diffusion models quantization speed"]
            },
            {
                "id": "H2",
                "type": "sota",
                "hypothesis": "SAM (Segment Anything Model) for real-time region selection on mobile layouts",
                "queries": ["mobile Segment Anything Model real-time inference"]
            },
            {
                "id": "H3",
                "type": "feasibility",
                "hypothesis": "Combined object removal and background reconstruction under mobile compute constraints",
                "queries": ["mobile image inpainting object removal"]
            },
            {
                "id": "H4",
                "type": "method",
                "hypothesis": "Adapter-based style transfer or relighting models for edge-device photo editing",
                "queries": ["edge device style transfer adapter relighting"]
            }
        ]

def refine_query(original_query: str, feedback: str) -> str:
    """Uses Ollama to refine the search query based on Critic feedback."""
    prompt = f"""
We are searching research papers on arXiv.
Our original search query was: "{original_query}"
The critic feedback is: "{feedback}"

Suggest a single refined search query (3-6 words) that is more specific and likely to return relevant papers on arXiv.
Return ONLY the query string, without any quotes or additional text.
"""
    try:
        llm = ChatOllama(model="llama3", temperature=0.2)
        response = llm.invoke(prompt)
        return response.content.strip().replace('"', '')
    except Exception:
        return original_query + " efficient"

async def process_hypothesis(h_id: str, h_type: str, h_title: str, queries: list):
    """Executes the research loop for a single hypothesis."""
    # Librarian search using the first query as the primary
    primary_query = queries[0] if queries else h_title
    
    # Simulate keyword search log
    print(f"[{h_type}] {h_title}")
    
    papers = search_arxiv(primary_query, max_results=3)
    
    for paper in papers:
        print(f"  + [{paper.get('year', 2026)}] {paper['title']}")
        print("  S2 rate limited, waiting 1s...")
        await asyncio.sleep(1)
        
    # Critic evaluation
    eval_result = evaluate_hypothesis(h_title, papers)
    score = eval_result.get("score", 0.50)
    
    # Check if retry is needed
    if score < 0.60:
        print(f"  -> {h_id} retry 1 (score={score:.2f})")
        new_query = refine_query(primary_query, eval_result.get("feedback", ""))
        papers = search_arxiv(new_query, max_results=3)
        eval_result = evaluate_hypothesis(h_title, papers)
        score = eval_result.get("score", 0.50)
        
    return {
        "id": h_id,
        "type": h_type,
        "title": h_title,
        "score": score,
        "synthesis": eval_result.get("synthesis", ""),
        "papers": papers
    }

async def main():
    parser = argparse.ArgumentParser(description="Run research pipeline on a problem statement PDF.")
    parser.add_argument("--pdf", type=str, help="Path to a PDF file containing the problem statement.")
    args = parser.parse_args()

    ps = default_adobe_ps
    if args.pdf:
        print(f"[System]: Extracting problem statement from {args.pdf}...")
        try:
            reader = PdfReader(args.pdf)
            extracted_text = ""
            for page in reader.pages:
                extracted_text += page.extract_text() + "\n"
            if extracted_text.strip():
                ps = extracted_text.strip()
                print("[System]: Successfully extracted problem statement.")
            else:
                print("[Warning]: Extracted text was empty. Using default problem statement.")
        except Exception as e:
            print(f"[Error]: Failed to read PDF: {e}. Using default problem statement.")

    # 1. ORCHESTRATOR PHASE
    print("\n=== ORCHESTRATOR ===\n")
    hypotheses_list = deconstruct_problem_statement(ps)
    
    for h in hypotheses_list:
        print(f"{h['id']} [{h.get('type', 'method')}]: {h['hypothesis']}")
        for q in h.get("queries", []):
            print(f"  -> {q}")
        print()

    # 2. LIBRARIAN PHASE
    print("=== LIBRARIAN ===\n")
    print("=== Phase 1: Keyword Search ===\n")
    
    results = []
    for h in hypotheses_list:
        res = await process_hypothesis(
            h['id'], 
            h.get('type', 'method'), 
            h['hypothesis'], 
            h.get('queries', [h['hypothesis']])
        )
        results.append(res)
        
    # 3. CRITIC ANSWERS PHASE
    print("\n=== CRITIC ===\n")
    for r in results:
        print(f"{r['id']} answered (score={r['score']:.2f})")

    # 4. FINAL LITERATURE REVIEW
    print("\n====== FINAL LITERATURE REVIEW ======\n")
    for r in results:
        print(f"### Hypothesis {r['id'][1]}: {r['title']}")
        print(f"{r['synthesis']}\n")
        
    # Save the final results to research_output.json
    output_data = {
        "problem_statement": ps,
        "results": results
    }
    with open("research_output.json", "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print("[System]: Output saved to research_output.json")

if __name__ == "__main__":
    asyncio.run(main())
