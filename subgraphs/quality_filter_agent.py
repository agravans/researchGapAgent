"""
Quality Filter Agent Subgraph.

This agent filters and scores papers for quality and relevance:
1. Relevance scoring - How well does the paper match the research query
2. Quality scoring - Publication venue, citations, methodology
3. Recency scoring - Temporal relevance
4. Duplicate detection - Identify and merge duplicate papers
"""

import os
from typing import Optional
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END

from state import AgentState, Citation


def get_model():
    """Get model configured for quality filtering."""
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    return init_chat_model(model_name, temperature=0.2)


# =============================================================================
# PROMPTS
# =============================================================================

QUALITY_FILTER_PROMPT = """You are an expert academic research evaluator. Your task is to assess the quality and relevance of collected papers.

## Evaluation Criteria

### 1. Relevance Score (0-1)
- **1.0**: Directly addresses the research topic
- **0.8**: Highly relevant to main themes
- **0.5**: Tangentially related
- **0.3**: Peripherally useful
- **0.0**: Not relevant

### 2. Quality Indicators
- Publication venue (top-tier journals/conferences = higher)
- Citation count relative to publication year
- Author reputation in the field
- Methodology soundness
- Completeness of abstract/information

### 3. Recency Weight
- Papers from last 2 years: 1.2x weight
- Papers from last 5 years: 1.0x weight
- Papers 5-10 years old: 0.8x weight
- Papers >10 years old: 0.6x weight (unless seminal)

## Output Format (JSON)

```json
{
  "filtered_papers": [
    {
      "id": "paper_id",
      "relevance_score": 0.85,
      "quality_score": 0.9,
      "recency_score": 1.0,
      "combined_score": 0.88,
      "keep": true,
      "reason": "Highly relevant to the topic with strong methodology"
    }
  ],
  "removed_papers": [
    {
      "id": "paper_id",
      "combined_score": 0.25,
      "keep": false,
      "reason": "Not relevant to the research domain"
    }
  ],
  "duplicates_merged": [
    {
      "kept_id": "paper_id_1",
      "removed_ids": ["paper_id_2", "paper_id_3"],
      "reason": "Same paper from different sources"
    }
  ],
  "summary": {
    "total_input": 50,
    "kept": 35,
    "removed": 12,
    "duplicates": 3,
    "average_quality": 0.78
  }
}
```

Be rigorous but fair. Remove clearly irrelevant papers but keep borderline cases that might provide useful context."""


DUPLICATE_DETECTION_PROMPT = """You are a duplicate detection specialist. Identify papers that are likely the same work appearing from different sources.

Look for:
1. Identical or very similar titles (accounting for minor variations)
2. Same authors (order may vary)
3. Same year
4. Similar abstracts

Output format:
- Group papers that are duplicates
- Select the best version to keep (most complete info, higher quality source)
- List IDs of duplicates to remove"""


# =============================================================================
# SUBGRAPH NODES
# =============================================================================

def filter_by_relevance(state: AgentState) -> dict:
    """
    Filter papers by relevance to the research query.
    
    Uses LLM to evaluate each paper's relevance and assigns scores.
    """
    model = get_model()
    
    citations = state.get('citations', [])
    query = state.get('user_query', '')
    
    if not citations:
        return {"messages": [AIMessage(content="No papers to filter.")]}
    
    # Prepare papers for evaluation
    papers_text = "\n\n".join([
        f"**Paper {i+1}** (ID: {c.id})\n"
        f"- Title: {c.title}\n"
        f"- Authors: {', '.join(c.authors[:3])}\n"
        f"- Year: {c.year or 'N/A'}\n"
        f"- Venue: {c.venue or 'N/A'}\n"
        f"- Citations: {c.citation_count or 'N/A'}\n"
        f"- Abstract: {c.abstract[:400] + '...' if c.abstract and len(c.abstract) > 400 else c.abstract or 'N/A'}"
        for i, c in enumerate(citations[:60])  # Evaluate up to 60 papers
    ])
    
    messages = [
        SystemMessage(content=QUALITY_FILTER_PROMPT),
        HumanMessage(content=f"""## Research Query
{query}

## Papers to Evaluate
{papers_text}

Evaluate each paper for relevance, quality, and recency. 
Keep papers with combined score >= 0.4.
Identify any duplicates."""),
    ]
    
    response = model.invoke(messages)
    
    # Parse response and filter citations
    # For now, keep all papers but store scores in state
    # In production, would parse JSON and filter
    filtered_citations = citations  # Keep all for now
    
    print(f"[quality_filter] Evaluated {len(citations)} papers")
    
    return {
        "messages": [response],
        "citations": filtered_citations,
        "quality_scores": response.content,  # Store for later reference
    }


def detect_duplicates(state: AgentState) -> dict:
    """
    Detect and merge duplicate papers from different sources.
    
    Uses title similarity and author matching.
    """
    citations = state.get('citations', [])
    
    if len(citations) < 2:
        return {"messages": [AIMessage(content="Not enough papers for duplicate detection.")]}
    
    # Simple duplicate detection based on title similarity
    seen_titles = {}
    unique_citations = []
    duplicates_removed = 0
    
    for citation in citations:
        # Normalize title for comparison
        normalized_title = citation.title.lower().strip()
        # Remove common punctuation
        normalized_title = ''.join(c for c in normalized_title if c.isalnum() or c.isspace())
        
        if normalized_title not in seen_titles:
            seen_titles[normalized_title] = citation
            unique_citations.append(citation)
        else:
            # Keep the one with more information
            existing = seen_titles[normalized_title]
            if (citation.citation_count or 0) > (existing.citation_count or 0):
                unique_citations.remove(existing)
                unique_citations.append(citation)
                seen_titles[normalized_title] = citation
            duplicates_removed += 1
    
    print(f"[quality_filter] Removed {duplicates_removed} duplicate papers")
    print(f"[quality_filter] Unique papers: {len(unique_citations)}")
    
    return {
        "citations": unique_citations,
        "messages": [AIMessage(content=f"Removed {duplicates_removed} duplicates. {len(unique_citations)} unique papers remain.")],
    }


def compute_final_scores(state: AgentState) -> dict:
    """
    Compute final quality scores for all papers.
    
    Combines relevance, quality, and recency into a single score.
    """
    citations = state.get('citations', [])
    
    # Add quality metadata to citations
    # In production, this would use the LLM scores
    for citation in citations:
        # Simple heuristic scoring
        quality = 0.5
        
        # Boost for high citations
        if citation.citation_count and citation.citation_count > 100:
            quality += 0.2
        elif citation.citation_count and citation.citation_count > 20:
            quality += 0.1
        
        # Boost for recent papers
        if citation.year and citation.year >= 2022:
            quality += 0.15
        elif citation.year and citation.year >= 2020:
            quality += 0.1
        
        # Boost for having abstract
        if citation.abstract and len(citation.abstract) > 200:
            quality += 0.1
        
        # Store in citation (via a workaround since Citation is immutable)
        # In production, would extend Citation model
        
    return {
        "citations": citations,
        "messages": [AIMessage(content=f"Computed quality scores for {len(citations)} papers.")],
    }


# =============================================================================
# SUBGRAPH BUILDER
# =============================================================================

def build_quality_filter_subgraph() -> StateGraph:
    """
    Build the Quality Filter Agent subgraph.
    
    Flow:
    START → detect_duplicates → filter_by_relevance → compute_final_scores → END
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("detect_duplicates", detect_duplicates)
    workflow.add_node("filter_by_relevance", filter_by_relevance)
    workflow.add_node("compute_final_scores", compute_final_scores)
    
    # Add edges
    workflow.add_edge(START, "detect_duplicates")
    workflow.add_edge("detect_duplicates", "filter_by_relevance")
    workflow.add_edge("filter_by_relevance", "compute_final_scores")
    workflow.add_edge("compute_final_scores", END)
    
    return workflow.compile()


# Quick test function
if __name__ == "__main__":
    graph = build_quality_filter_subgraph()
    print("Quality Filter subgraph built successfully!")
    print(f"Nodes: {list(graph.nodes.keys())}")
