"""
Citation Network Agent Subgraph.

This agent analyzes citation relationships between papers:
1. Build citation graph - Map which papers cite which
2. Identify clusters - Find research communities
3. Find seminal papers - High-impact foundational works
4. Trace research lineages - How ideas evolved over time
"""

import os
from collections import defaultdict
from typing import Optional
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END

from state import AgentState, Citation


def get_model():
    """Get model configured for citation analysis."""
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    return init_chat_model(model_name, temperature=0.2)


# =============================================================================
# PROMPTS
# =============================================================================

CITATION_ANALYSIS_PROMPT = """You are an expert bibliometrician and citation analyst. Your task is to analyze the citation relationships within a set of research papers.

## Analysis Tasks

### 1. Identify Seminal Papers
Papers that are foundational to the field, typically:
- High citation count relative to age
- Referenced by many papers in the collection
- Established key concepts or methods

### 2. Identify Research Clusters
Groups of papers that:
- Share common themes or methodologies
- Have high citation overlap
- Form distinct sub-communities

### 3. Trace Research Evolution
How the field has developed:
- Early foundations → Modern approaches
- Key methodological shifts
- Emerging new directions

### 4. Find Bridge Papers
Papers that connect different research communities or perspectives.

## Output Format (JSON)

```json
{
  "seminal_papers": [
    {
      "id": "paper_id",
      "title": "Paper Title",
      "influence_score": 0.95,
      "reason": "Established foundational framework for X"
    }
  ],
  "research_clusters": [
    {
      "name": "Cluster Name",
      "theme": "Brief description of cluster focus",
      "papers": ["paper_id_1", "paper_id_2"],
      "key_concepts": ["concept1", "concept2"]
    }
  ],
  "evolution_timeline": [
    {
      "era": "Foundational (2010-2015)",
      "key_developments": "Initial frameworks established",
      "representative_papers": ["id1", "id2"]
    }
  ],
  "bridge_papers": [
    {
      "id": "paper_id",
      "connects": ["Cluster A", "Cluster B"],
      "bridging_concepts": ["shared concept"]
    }
  ],
  "network_stats": {
    "total_papers": 50,
    "clusters_found": 4,
    "avg_citations_in_set": 3.2,
    "network_density": 0.15
  }
}
```

Focus on providing actionable insights that help understand the research landscape."""


CLUSTER_IDENTIFICATION_PROMPT = """Analyze the following papers and group them into coherent research clusters based on:
1. Shared methodologies
2. Common research questions
3. Similar application domains
4. Citation patterns

Each cluster should have:
- A descriptive name
- 3-5 key concepts
- List of paper IDs belonging to the cluster

Papers may belong to multiple clusters if they bridge different areas."""


# =============================================================================
# SUBGRAPH NODES
# =============================================================================

def build_citation_graph(state: AgentState) -> dict:
    """
    Build a citation graph from the collected papers.
    
    Analyzes which papers in the collection cite each other
    and computes graph metrics.
    """
    citations = state.get('citations', [])
    
    if not citations:
        return {"messages": [AIMessage(content="No papers to analyze.")]}
    
    # Build paper ID index
    paper_ids = {c.id for c in citations}
    
    # Initialize graph structures
    citation_graph = defaultdict(list)  # paper -> papers it cites
    cited_by = defaultdict(list)  # paper -> papers that cite it
    
    # In production, would use API to fetch actual citation relationships
    # For now, we'll use citation counts as a proxy
    
    # Calculate in-collection citation stats
    high_impact_papers = []
    for citation in citations:
        if citation.citation_count and citation.citation_count > 50:
            high_impact_papers.append({
                'id': citation.id,
                'title': citation.title,
                'citations': citation.citation_count,
                'year': citation.year,
            })
    
    # Sort by citations
    high_impact_papers.sort(key=lambda x: x['citations'] or 0, reverse=True)
    
    graph_stats = {
        'total_papers': len(citations),
        'high_impact_count': len(high_impact_papers),
        'top_cited': high_impact_papers[:10],
    }
    
    print(f"[citation_network] Built graph with {len(citations)} papers")
    print(f"[citation_network] Found {len(high_impact_papers)} high-impact papers")
    
    return {
        "messages": [AIMessage(content=f"Citation graph built. {len(high_impact_papers)} high-impact papers identified.")],
        "citation_graph_stats": graph_stats,
    }


def identify_clusters(state: AgentState) -> dict:
    """
    Identify research clusters within the paper collection.
    
    Uses LLM to group papers by theme, methodology, and focus area.
    """
    model = get_model()
    
    citations = state.get('citations', [])
    query = state.get('user_query', '')
    
    if len(citations) < 5:
        return {"messages": [AIMessage(content="Not enough papers for cluster analysis.")]}
    
    # Prepare papers for cluster analysis
    papers_text = "\n\n".join([
        f"**[{i+1}]** {c.title}\n"
        f"   Year: {c.year or 'N/A'} | Citations: {c.citation_count or 'N/A'}\n"
        f"   Abstract: {c.abstract[:300] + '...' if c.abstract and len(c.abstract) > 300 else c.abstract or 'N/A'}"
        for i, c in enumerate(citations[:40])  # Analyze up to 40 papers
    ])
    
    messages = [
        SystemMessage(content=CLUSTER_IDENTIFICATION_PROMPT),
        HumanMessage(content=f"""## Research Domain
{query}

## Papers to Cluster
{papers_text}

Identify 3-6 distinct research clusters. Each paper should belong to at least one cluster."""),
    ]
    
    response = model.invoke(messages)
    
    print(f"[citation_network] Identified research clusters")
    
    return {
        "messages": [response],
        "research_clusters": response.content,
    }


def find_seminal_papers(state: AgentState) -> dict:
    """
    Identify seminal and highly influential papers.
    
    Looks for papers that:
    - Have high citation counts
    - Are older but still highly relevant
    - Established key concepts
    """
    citations = state.get('citations', [])
    
    if not citations:
        return {"messages": [AIMessage(content="No papers to analyze.")]}
    
    # Score papers for "seminal" status
    seminal_candidates = []
    
    for citation in citations:
        score = 0
        reason_parts = []
        
        # High absolute citations
        if citation.citation_count:
            if citation.citation_count > 500:
                score += 0.4
                reason_parts.append("very high citations")
            elif citation.citation_count > 100:
                score += 0.25
                reason_parts.append("high citations")
            elif citation.citation_count > 50:
                score += 0.15
                reason_parts.append("good citations")
        
        # Citations per year (impact relative to age)
        if citation.year and citation.citation_count:
            years_since = 2024 - citation.year
            if years_since > 0:
                citations_per_year = citation.citation_count / years_since
                if citations_per_year > 50:
                    score += 0.3
                    reason_parts.append(f"high impact ({citations_per_year:.0f}/year)")
                elif citations_per_year > 20:
                    score += 0.2
                    reason_parts.append(f"good impact ({citations_per_year:.0f}/year)")
        
        # Older papers that are still cited (foundational)
        if citation.year and citation.year < 2018 and citation.citation_count and citation.citation_count > 100:
            score += 0.2
            reason_parts.append("foundational work")
        
        # Review papers (often seminal)
        if citation.title and any(kw in citation.title.lower() for kw in ['survey', 'review', 'overview', 'tutorial']):
            score += 0.1
            reason_parts.append("survey/review paper")
        
        if score >= 0.4:
            seminal_candidates.append({
                'citation': citation,
                'score': score,
                'reason': ', '.join(reason_parts),
            })
    
    # Sort by score
    seminal_candidates.sort(key=lambda x: x['score'], reverse=True)
    seminal_papers = seminal_candidates[:10]
    
    print(f"[citation_network] Found {len(seminal_papers)} seminal papers")
    
    # Store in state
    seminal_info = [
        {
            'id': s['citation'].id,
            'title': s['citation'].title,
            'score': s['score'],
            'reason': s['reason'],
        }
        for s in seminal_papers
    ]
    
    return {
        "messages": [AIMessage(content=f"Identified {len(seminal_papers)} seminal papers.")],
        "seminal_papers": seminal_info,
    }


def generate_network_insights(state: AgentState) -> dict:
    """
    Generate actionable insights from the citation network analysis.
    """
    model = get_model()
    
    citations = state.get('citations', [])
    query = state.get('user_query', '')
    seminal_papers = state.get('seminal_papers', [])
    research_clusters = state.get('research_clusters', '')
    graph_stats = state.get('citation_graph_stats', {})
    
    messages = [
        SystemMessage(content=CITATION_ANALYSIS_PROMPT),
        HumanMessage(content=f"""## Research Domain
{query}

## Collection Statistics
- Total papers: {len(citations)}
- High-impact papers: {graph_stats.get('high_impact_count', 'N/A')}

## Seminal Papers Identified
{seminal_papers[:5] if seminal_papers else 'None identified'}

## Cluster Analysis
{research_clusters[:1500] if research_clusters else 'No clusters identified'}

Provide a comprehensive network analysis with insights for researchers."""),
    ]
    
    response = model.invoke(messages)
    
    return {
        "messages": [response],
        "network_insights": response.content,
    }


# =============================================================================
# SUBGRAPH BUILDER
# =============================================================================

def build_citation_network_subgraph() -> StateGraph:
    """
    Build the Citation Network Agent subgraph.
    
    Flow:
    START → build_citation_graph → identify_clusters → find_seminal_papers 
         → generate_network_insights → END
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("build_citation_graph", build_citation_graph)
    workflow.add_node("identify_clusters", identify_clusters)
    workflow.add_node("find_seminal_papers", find_seminal_papers)
    workflow.add_node("generate_network_insights", generate_network_insights)
    
    # Add edges
    workflow.add_edge(START, "build_citation_graph")
    workflow.add_edge("build_citation_graph", "identify_clusters")
    workflow.add_edge("identify_clusters", "find_seminal_papers")
    workflow.add_edge("find_seminal_papers", "generate_network_insights")
    workflow.add_edge("generate_network_insights", END)
    
    return workflow.compile()


# Quick test function
if __name__ == "__main__":
    graph = build_citation_network_subgraph()
    print("Citation Network subgraph built successfully!")
    print(f"Nodes: {list(graph.nodes.keys())}")
