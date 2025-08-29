import os
import requests

APIFY_TOKEN = os.getenv("APIFY_API_TOKEN")
TIMEOUT = 10

def arxiv_search(query, max_results=3):
    url = f"http://export.arxiv.org/api/query?search_query=all:{query}&start=0&max_results={max_results}"
    try:
        res = requests.get(url, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    results = []
    for entry in res.text.split("<entry>")[1:]:
        title = entry.split("<title>")[1].split("</title>")[0].strip()
        link = entry.split("<id>")[1].split("</id>")[0].strip()
        results.append({"title": title, "url": link, "source": "arXiv"})
    return results

def semantic_scholar_search(query, max_results=3):
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    try:
        res = requests.get(url, params={"query": query, "limit": max_results}, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    data = res.json()
    out = []
    for p in data.get("data", []):
        pid = p.get("paperId")
        title = p.get("title")
        link = f"https://www.semanticscholar.org/paper/{pid}" if pid else None
        out.append({"title": title, "url": link, "source": "Semantic Scholar"})
    return out

def pubmed_search(query, max_results=3):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    try:
        res = requests.get(url, params={"db": "pubmed", "retmax": max_results, "term": query, "retmode": "json"}, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    ids = res.json().get("esearchresult", {}).get("idlist", [])
    return [{"title": f"PubMed Article {pmid}", "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "source": "PubMed"} for pmid in ids]

def crossref_search(query, max_results=3):
    url = "https://api.crossref.org/works"
    try:
        res = requests.get(url, params={"query": query, "rows": max_results}, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    items = res.json().get("message", {}).get("items", [])
    out = []
    for item in items:
        title = (item.get("title") or ["No title"])[0]
        doi = item.get("DOI")
        url = f"https://doi.org/{doi}" if doi else None
        out.append({"title": title, "url": url, "source": "CrossRef"})
    return out

def apify_search(query, max_results=3):
    if not APIFY_TOKEN:
        return []
    actor = "apify/duckduckgo-search"
    url = f"https://api.apify.com/v2/acts/{actor}/run-sync-get-dataset-items"
    try:
        res = requests.post(url, params={"token": APIFY_TOKEN}, json={"queries": [query], "maxResults": max_results}, timeout=TIMEOUT)
        res.raise_for_status()
    except requests.RequestException:
        return []
    data = res.json()
    return [{"title": item.get("title"), "url": item.get("url"), "source": "Web Search"} for item in data]

def external_search(query, max_results=5):
    sources = [
        arxiv_search(query, max_results),
        semantic_scholar_search(query, max_results),
        pubmed_search(query, max_results),
        crossref_search(query, max_results),
    ]
    combined = [x for s in sources for x in s]
    if not combined:
        combined = apify_search(query, max_results)
    # unique by URL
    seen, dedup = set(), []
    for r in combined:
        if r["url"] and r["url"] not in seen:
            seen.add(r["url"])
            dedup.append(r)
    return dedup[:max_results]
