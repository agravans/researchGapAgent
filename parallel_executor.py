"""
Parallel Execution Module for Research Gap Agent.

This module provides utilities for executing API calls in parallel
using asyncio and the LangGraph map-reduce pattern.

Features:
- Concurrent paper collection from multiple APIs
- Rate limiting and error handling
- Result aggregation and deduplication
"""

import asyncio
from typing import Callable, Any
from concurrent.futures import ThreadPoolExecutor
import re

from state import Citation
from tools.api_tools import (
    search_semantic_scholar,
    search_openalex,
    search_arxiv,
)


# =============================================================================
# PARALLEL API EXECUTOR
# =============================================================================

class ParallelAPIExecutor:
    """
    Execute multiple API calls in parallel with rate limiting.
    
    Usage:
        executor = ParallelAPIExecutor(max_workers=4)
        results = await executor.collect_papers_parallel(
            queries=['query1', 'query2'],
            papers_per_source=25
        )
    """
    
    def __init__(self, max_workers: int = 4):
        """Initialize executor with thread pool."""
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
    
    async def execute_search(
        self,
        tool: Callable,
        query: str,
        limit: int = 20,
    ) -> dict:
        """Execute a single search tool asynchronously."""
        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(
                self.executor,
                lambda: tool.invoke({"query": query, "limit": limit})
            )
            return {
                "tool": tool.name,
                "query": query,
                "result": result,
                "success": True,
            }
        except Exception as e:
            return {
                "tool": tool.name,
                "query": query,
                "error": str(e),
                "success": False,
            }
    
    async def collect_papers_parallel(
        self,
        queries: list[str],
        papers_per_source: int = 25,
    ) -> dict:
        """
        Collect papers from all APIs in parallel.
        
        Uses map-reduce pattern:
        1. Map: Execute all API calls concurrently
        2. Reduce: Aggregate and deduplicate results
        
        Args:
            queries: List of search queries
            papers_per_source: Number of papers to fetch per API per query
            
        Returns:
            Dictionary containing collected papers and citations
        """
        # Define search tools (3 APIs: Semantic Scholar, arXiv, OpenAlex)
        tools = [
            search_semantic_scholar,
            search_arxiv,
            search_openalex,
        ]
        
        # Create all search tasks
        tasks = []
        for query in queries[:4]:  # Limit to 4 queries for parallel execution
            for tool in tools:
                tasks.append(
                    self.execute_search(tool, query, papers_per_source)
                )
        
        # Execute all tasks in parallel (map phase)
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Aggregate results (reduce phase)
        collected_papers = []
        all_citations = []
        errors = []
        
        for result in results:
            if isinstance(result, Exception):
                errors.append(str(result))
                continue
            
            if result.get("success"):
                collected_papers.append({
                    "source": result["tool"],
                    "query": result["query"],
                    "data": result["result"],
                })
                
                # Extract citations
                source_name = result["tool"].replace("search_", "").replace("_", " ").title()
                new_citations = self._extract_citations(result["result"], source_name)
                all_citations.extend(new_citations)
            else:
                errors.append(f"{result['tool']}: {result.get('error', 'Unknown error')}")
        
        # Deduplicate citations
        unique_citations = self._deduplicate_citations(all_citations)
        
        return {
            "collected_papers": collected_papers,
            "citations": unique_citations,
            "errors": errors,
            "stats": {
                "total_tasks": len(tasks),
                "successful": len(collected_papers),
                "failed": len(errors),
                "unique_papers": len(unique_citations),
            }
        }
    
    def _extract_citations(self, raw_data: str, source: str) -> list[Citation]:
        """Extract structured citations from raw API results."""
        citations = []
        paper_blocks = re.split(r'---\n\*\*\d+\.', raw_data)
        
        for block in paper_blocks[1:]:
            try:
                title_match = re.search(r'^([^*]+)\*\*', block)
                title = title_match.group(1).strip() if title_match else "Unknown Title"
                
                authors_match = re.search(r'Authors?:\s*([^\n]+)', block)
                authors_str = authors_match.group(1).strip() if authors_match else ""
                authors = [a.strip() for a in authors_str.split(',') if a.strip()]
                
                year_match = re.search(r'Year:\s*(\d{4})', block)
                year = int(year_match.group(1)) if year_match else None
                
                venue_match = re.search(r'Venue:\s*([^\n]+)', block)
                venue = venue_match.group(1).strip() if venue_match else None
                
                cite_match = re.search(r'Citations?:\s*(\d+)', block)
                citation_count = int(cite_match.group(1)) if cite_match else None
                
                id_match = re.search(r'ID:\s*([^\n]+)', block)
                paper_id = id_match.group(1).strip() if id_match else ""
                
                abstract_match = re.search(r'Abstract:\s*([^\n]+(?:\n[^\n]+)*?)(?=\s*Source:|$)', block)
                abstract = abstract_match.group(1).strip() if abstract_match else None
                
                if title and title != "Unknown Title":
                    citations.append(Citation(
                        id=paper_id,
                        title=title,
                        authors=authors[:10],
                        year=year,
                        venue=venue,
                        citation_count=citation_count,
                        url=None,
                        abstract=abstract,
                        source_api=source,
                    ))
            except Exception:
                continue
        
        return citations
    
    def _deduplicate_citations(self, citations: list[Citation]) -> list[Citation]:
        """Remove duplicate citations based on title similarity."""
        seen_titles = set()
        unique = []
        
        for c in citations:
            normalized = c.title.lower().strip()
            normalized = re.sub(r'[^\w\s]', '', normalized)
            
            if normalized not in seen_titles:
                seen_titles.add(normalized)
                unique.append(c)
        
        return unique
    
    def close(self):
        """Shutdown the thread pool executor."""
        self.executor.shutdown(wait=False)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

async def parallel_paper_collection(
    queries: list[str],
    papers_per_source: int = 25,
    max_workers: int = 4,
) -> dict:
    """
    Convenience function for parallel paper collection.
    
    Args:
        queries: Search queries to execute
        papers_per_source: Papers to fetch per API
        max_workers: Number of concurrent workers
        
    Returns:
        Dictionary with papers, citations, and stats
    """
    executor = ParallelAPIExecutor(max_workers=max_workers)
    try:
        return await executor.collect_papers_parallel(queries, papers_per_source)
    finally:
        executor.close()


def sync_parallel_paper_collection(
    queries: list[str],
    papers_per_source: int = 25,
    max_workers: int = 4,
) -> dict:
    """
    Synchronous wrapper for parallel paper collection.
    
    Can be called from synchronous code.
    """
    return asyncio.run(
        parallel_paper_collection(queries, papers_per_source, max_workers)
    )


# =============================================================================
# MAP-REDUCE PATTERN FOR LANGGRAPH
# =============================================================================

def create_search_tasks(queries: list[str], papers_per_source: int) -> list[dict]:
    """
    Create a list of search tasks for the map phase.
    
    Each task represents a single API call with specific parameters.
    """
    tools = ["semantic_scholar", "arxiv", "openalex"]
    tasks = []
    
    for i, query in enumerate(queries):
        # Distribute queries across APIs
        api = tools[i % len(tools)]
        tasks.append({
            "id": f"task_{i}",
            "api": api,
            "query": query,
            "limit": papers_per_source,
        })
    
    return tasks


def aggregate_search_results(results: list[dict]) -> dict:
    """
    Aggregate results from multiple search tasks (reduce phase).
    
    Combines papers, deduplicates citations, and computes statistics.
    """
    all_papers = []
    all_citations = []
    errors = []
    
    for result in results:
        if result.get("success"):
            all_papers.extend(result.get("papers", []))
            all_citations.extend(result.get("citations", []))
        else:
            errors.append(result.get("error", "Unknown error"))
    
    # Deduplicate citations
    seen = set()
    unique_citations = []
    for c in all_citations:
        key = c.title.lower().strip()
        if key not in seen:
            seen.add(key)
            unique_citations.append(c)
    
    return {
        "papers": all_papers,
        "citations": unique_citations,
        "errors": errors,
        "total_raw": len(all_citations),
        "total_unique": len(unique_citations),
    }
