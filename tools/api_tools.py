"""
API Tools for fetching scholarly papers from multiple free academic APIs.

Supported APIs:
- Semantic Scholar Academic Graph API
- OpenAlex API
- arXiv API
"""

import os
import httpx
import xml.etree.ElementTree as ET
from typing import Optional
from langchain.tools import tool
from pydantic import BaseModel, Field


# Configuration
SEMANTIC_SCHOLAR_BASE_URL = "https://api.semanticscholar.org/graph/v1"
OPENALEX_BASE_URL = "https://api.openalex.org"
ARXIV_BASE_URL = "http://export.arxiv.org/api/query"


class Paper(BaseModel):
    """Standardized paper representation across APIs."""
    id: str
    title: str
    abstract: Optional[str] = None
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    venue: Optional[str] = None
    citation_count: Optional[int] = None
    url: Optional[str] = None
    source: str  # Which API this came from


def _get_headers(api: str = "semantic_scholar") -> dict:
    """Get headers for API requests."""
    headers = {"Accept": "application/json"}
    
    if api == "semantic_scholar":
        api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
        if api_key:
            headers["x-api-key"] = api_key
    elif api == "openalex":
        email = os.getenv("OPENALEX_EMAIL")
        if email:
            headers["mailto"] = email
            
    return headers


@tool
def search_semantic_scholar(
    query: str,
    limit: int = 20,
    year_range: Optional[str] = None,
    fields_of_study: Optional[str] = None,
) -> str:
    """
    Search for academic papers using Semantic Scholar API.
    
    Args:
        query: The search query string (e.g., "machine learning healthcare")
        limit: Maximum number of papers to return (default: 20, max: 100)
        year_range: Optional year range filter (e.g., "2020-2024" or "2020-")
        fields_of_study: Optional comma-separated fields (e.g., "Computer Science,Medicine")
    
    Returns:
        A formatted string containing paper information including titles, abstracts,
        authors, years, and citation counts.
    """
    try:
        params = {
            "query": query,
            "limit": min(limit, 100),
            "fields": "title,abstract,authors,year,venue,citationCount,url,fieldsOfStudy",
        }
        
        if year_range:
            params["year"] = year_range
        if fields_of_study:
            params["fieldsOfStudy"] = fields_of_study
            
        with httpx.Client(timeout=30.0) as client:
            response = client.get(
                f"{SEMANTIC_SCHOLAR_BASE_URL}/paper/search",
                params=params,
                headers=_get_headers("semantic_scholar"),
            )
            response.raise_for_status()
            data = response.json()
        
        papers = []
        for item in data.get("data", []):
            paper = Paper(
                id=item.get("paperId", ""),
                title=item.get("title", "Untitled"),
                abstract=item.get("abstract"),
                authors=[a.get("name", "") for a in item.get("authors", [])],
                year=item.get("year"),
                venue=item.get("venue"),
                citation_count=item.get("citationCount"),
                url=item.get("url"),
                source="Semantic Scholar",
            )
            papers.append(paper)
        
        return _format_papers(papers, f"Semantic Scholar search results for '{query}'")
        
    except Exception as e:
        return f"Error searching Semantic Scholar: {str(e)}"


@tool
def search_openalex(
    query: str,
    limit: int = 20,
    from_year: Optional[int] = None,
    to_year: Optional[int] = None,
) -> str:
    """
    Search for academic papers using OpenAlex API.
    
    Args:
        query: The search query string (searches titles and abstracts)
        limit: Maximum number of papers to return (default: 20, max: 100)
        from_year: Optional start year filter
        to_year: Optional end year filter
    
    Returns:
        A formatted string containing paper information including titles, abstracts,
        authors, years, and citation counts.
    """
    try:
        # Build filter string
        filters = [f"default.search:{query}"]
        if from_year:
            filters.append(f"from_publication_date:{from_year}-01-01")
        if to_year:
            filters.append(f"to_publication_date:{to_year}-12-31")
            
        params = {
            "filter": ",".join(filters),
            "per-page": min(limit, 100),
            "select": "id,title,abstract_inverted_index,authorships,publication_year,primary_location,cited_by_count",
        }
        
        email = os.getenv("OPENALEX_EMAIL")
        if email:
            params["mailto"] = email
            
        with httpx.Client(timeout=30.0) as client:
            response = client.get(
                f"{OPENALEX_BASE_URL}/works",
                params=params,
                headers=_get_headers("openalex"),
            )
            response.raise_for_status()
            data = response.json()
        
        papers = []
        for item in data.get("results", []):
            # Reconstruct abstract from inverted index
            abstract = _reconstruct_abstract(item.get("abstract_inverted_index"))
            
            # Extract author names
            authors = []
            for authorship in item.get("authorships", []):
                if author := authorship.get("author", {}):
                    if name := author.get("display_name"):
                        authors.append(name)
            
            # Get venue name
            venue = None
            if primary_loc := item.get("primary_location"):
                if source := primary_loc.get("source"):
                    venue = source.get("display_name")
            
            paper = Paper(
                id=item.get("id", ""),
                title=item.get("title", "Untitled"),
                abstract=abstract,
                authors=authors,
                year=item.get("publication_year"),
                venue=venue,
                citation_count=item.get("cited_by_count"),
                url=item.get("id"),  # OpenAlex ID is also a URL
                source="OpenAlex",
            )
            papers.append(paper)
        
        return _format_papers(papers, f"OpenAlex search results for '{query}'")
        
    except Exception as e:
        return f"Error searching OpenAlex: {str(e)}"


@tool
def search_arxiv(
    query: str,
    limit: int = 20,
    category: Optional[str] = None,
) -> str:
    """
    Search for academic papers using arXiv API.
    
    Args:
        query: The search query string
        limit: Maximum number of papers to return (default: 20, max: 100)
        category: Optional arXiv category filter (e.g., "cs.AI", "cs.LG", "physics.comp-ph")
    
    Returns:
        A formatted string containing paper information including titles, abstracts,
        authors, years, and arXiv IDs.
    """
    try:
        import xml.etree.ElementTree as ET
        
        # Build search query
        search_query = f"all:{query}"
        if category:
            search_query = f"cat:{category} AND {search_query}"
            
        params = {
            "search_query": search_query,
            "start": 0,
            "max_results": min(limit, 100),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        
        with httpx.Client(timeout=30.0) as client:
            response = client.get(ARXIV_BASE_URL, params=params)
            response.raise_for_status()
        
        # Parse XML response
        root = ET.fromstring(response.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        
        papers = []
        for entry in root.findall("atom:entry", ns):
            # Extract arXiv ID from the id URL
            arxiv_id = entry.find("atom:id", ns).text.split("/abs/")[-1] if entry.find("atom:id", ns) is not None else ""
            
            title = entry.find("atom:title", ns)
            title_text = title.text.strip().replace("\n", " ") if title is not None else "Untitled"
            
            summary = entry.find("atom:summary", ns)
            abstract = summary.text.strip().replace("\n", " ") if summary is not None else None
            
            authors = []
            for author in entry.findall("atom:author", ns):
                name = author.find("atom:name", ns)
                if name is not None:
                    authors.append(name.text)
            
            published = entry.find("atom:published", ns)
            year = int(published.text[:4]) if published is not None else None
            
            paper = Paper(
                id=arxiv_id,
                title=title_text,
                abstract=abstract,
                authors=authors,
                year=year,
                venue="arXiv",
                citation_count=None,  # arXiv doesn't provide citation counts
                url=f"https://arxiv.org/abs/{arxiv_id}",
                source="arXiv",
            )
            papers.append(paper)
        
        return _format_papers(papers, f"arXiv search results for '{query}'")
        
    except Exception as e:
        return f"Error searching arXiv: {str(e)}"


@tool
def get_paper_details(paper_id: str) -> str:
    """
    Get detailed information about a specific paper from Semantic Scholar.
    
    Args:
        paper_id: The Semantic Scholar paper ID or DOI
    
    Returns:
        Detailed paper information including full abstract, all authors, 
        fields of study, and reference/citation counts.
    """
    try:
        params = {
            "fields": "title,abstract,authors,year,venue,citationCount,referenceCount,fieldsOfStudy,tldr,url,openAccessPdf",
        }
        
        with httpx.Client(timeout=30.0) as client:
            response = client.get(
                f"{SEMANTIC_SCHOLAR_BASE_URL}/paper/{paper_id}",
                params=params,
                headers=_get_headers("semantic_scholar"),
            )
            response.raise_for_status()
            data = response.json()
        
        # Format detailed response
        output = []
        output.append(f"📄 **{data.get('title', 'Untitled')}**\n")
        
        authors = [a.get("name", "") for a in data.get("authors", [])]
        if authors:
            output.append(f"**Authors:** {', '.join(authors)}\n")
        
        if year := data.get("year"):
            output.append(f"**Year:** {year}")
        if venue := data.get("venue"):
            output.append(f"**Venue:** {venue}")
        
        output.append(f"**Citations:** {data.get('citationCount', 'N/A')}")
        output.append(f"**References:** {data.get('referenceCount', 'N/A')}\n")
        
        if fields := data.get("fieldsOfStudy"):
            output.append(f"**Fields of Study:** {', '.join(fields)}\n")
        
        if tldr := data.get("tldr"):
            output.append(f"**TL;DR:** {tldr.get('text', '')}\n")
        
        if abstract := data.get("abstract"):
            output.append(f"**Abstract:**\n{abstract}\n")
        
        if pdf := data.get("openAccessPdf"):
            output.append(f"**Open Access PDF:** {pdf.get('url', 'N/A')}")
        
        if url := data.get("url"):
            output.append(f"**URL:** {url}")
        
        return "\n".join(output)
        
    except Exception as e:
        return f"Error fetching paper details: {str(e)}"


@tool
def get_paper_references(paper_id: str, limit: int = 20) -> str:
    """
    Get the references (papers cited by) a specific paper from Semantic Scholar.
    
    Args:
        paper_id: The Semantic Scholar paper ID
        limit: Maximum number of references to return (default: 20)
    
    Returns:
        List of papers that this paper cites, which helps understand 
        the foundational work in this research area.
    """
    try:
        params = {
            "fields": "title,abstract,authors,year,citationCount",
            "limit": min(limit, 100),
        }
        
        with httpx.Client(timeout=30.0) as client:
            response = client.get(
                f"{SEMANTIC_SCHOLAR_BASE_URL}/paper/{paper_id}/references",
                params=params,
                headers=_get_headers("semantic_scholar"),
            )
            response.raise_for_status()
            data = response.json()
        
        papers = []
        for item in data.get("data", []):
            if cited_paper := item.get("citedPaper"):
                paper = Paper(
                    id=cited_paper.get("paperId", ""),
                    title=cited_paper.get("title", "Untitled"),
                    abstract=cited_paper.get("abstract"),
                    authors=[a.get("name", "") for a in cited_paper.get("authors", [])],
                    year=cited_paper.get("year"),
                    venue=None,
                    citation_count=cited_paper.get("citationCount"),
                    url=None,
                    source="Semantic Scholar (Reference)",
                )
                papers.append(paper)
        
        return _format_papers(papers, f"References from paper {paper_id}")
        
    except Exception as e:
        return f"Error fetching paper references: {str(e)}"


@tool
def get_paper_citations(paper_id: str, limit: int = 20) -> str:
    """
    Get the citations (papers that cite) a specific paper from Semantic Scholar.
    
    Args:
        paper_id: The Semantic Scholar paper ID
        limit: Maximum number of citing papers to return (default: 20)
    
    Returns:
        List of papers that cite this paper, which helps identify 
        follow-up work and research directions.
    """
    try:
        params = {
            "fields": "title,abstract,authors,year,citationCount",
            "limit": min(limit, 100),
        }
        
        with httpx.Client(timeout=30.0) as client:
            response = client.get(
                f"{SEMANTIC_SCHOLAR_BASE_URL}/paper/{paper_id}/citations",
                params=params,
                headers=_get_headers("semantic_scholar"),
            )
            response.raise_for_status()
            data = response.json()
        
        papers = []
        for item in data.get("data", []):
            if citing_paper := item.get("citingPaper"):
                paper = Paper(
                    id=citing_paper.get("paperId", ""),
                    title=citing_paper.get("title", "Untitled"),
                    abstract=citing_paper.get("abstract"),
                    authors=[a.get("name", "") for a in citing_paper.get("authors", [])],
                    year=citing_paper.get("year"),
                    venue=None,
                    citation_count=citing_paper.get("citationCount"),
                    url=None,
                    source="Semantic Scholar (Citation)",
                )
                papers.append(paper)
        
        return _format_papers(papers, f"Papers citing {paper_id}")
        
    except Exception as e:
        return f"Error fetching paper citations: {str(e)}"


def _reconstruct_abstract(inverted_index: Optional[dict]) -> Optional[str]:
    """Reconstruct abstract text from OpenAlex inverted index format."""
    if not inverted_index:
        return None
    
    # Create list of (position, word) tuples
    words = []
    for word, positions in inverted_index.items():
        for pos in positions:
            words.append((pos, word))
    
    # Sort by position and join
    words.sort(key=lambda x: x[0])
    return " ".join(word for _, word in words)


def _format_papers(papers: list[Paper], header: str) -> str:
    """Format a list of papers into a readable string."""
    if not papers:
        return f"{header}\n\nNo papers found."
    
    output = [f"📚 **{header}**", f"Found {len(papers)} papers:\n"]
    
    for i, paper in enumerate(papers, 1):
        output.append(f"---\n**{i}. {paper.title}**")
        
        if paper.authors:
            authors_str = ", ".join(paper.authors[:5])
            if len(paper.authors) > 5:
                authors_str += f" et al. ({len(paper.authors)} authors)"
            output.append(f"   Authors: {authors_str}")
        
        if paper.year:
            output.append(f"   Year: {paper.year}")
        
        if paper.venue:
            output.append(f"   Venue: {paper.venue}")
        
        if paper.citation_count is not None:
            output.append(f"   Citations: {paper.citation_count}")
        
        if paper.abstract:
            # Truncate abstract for readability
            abstract = paper.abstract[:500]
            if len(paper.abstract) > 500:
                abstract += "..."
            output.append(f"   Abstract: {abstract}")
        
        output.append(f"   Source: {paper.source}")
        if paper.id:
            output.append(f"   ID: {paper.id}")
        output.append("")
    
    return "\n".join(output)
