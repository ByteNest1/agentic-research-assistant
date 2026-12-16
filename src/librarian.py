import arxiv

def search_arxiv(query: str, max_results: int = 3) -> list:
    """
    Search arXiv and return a list of papers with id, title, authors, summary, and url.
    """
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )
    
    results = []
    try:
        for r in client.results(search):
            # Extract clean arXiv ID (e.g. 2307.08691)
            arxiv_id = r.entry_id.split("/abs/")[-1]
            # Strip version suffix if present (e.g. 2307.08691v1 -> 2307.08691)
            if "v" in arxiv_id:
                parts = arxiv_id.split("v")
                if len(parts) > 0 and parts[0].replace(".", "").replace("/", "").isalnum():
                    arxiv_id = parts[0]
            
            results.append({
                "id": arxiv_id,
                "title": r.title,
                "authors": [author.name for author in r.authors],
                "summary": r.summary.replace("\n", " "),
                "url": r.entry_id,
                "year": r.published.year
            })
    except Exception as e:
        print(f"Error querying arXiv for query '{query}': {e}")
        
    return results
