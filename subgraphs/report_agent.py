"""
Report Agent Subgraph.

This subgraph handles final report generation:
1. Paper recommendations - Suggest papers for each gap
2. Report generation - Create comprehensive final report

The subgraph takes identified gaps and outputs the final report.
"""

import os
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END

from state import AgentState, GapRecommendation


def get_report_model():
    """Get model configured for report generation."""
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    return init_chat_model(model_name, temperature=0.3)


# =============================================================================
# PROMPTS
# =============================================================================

PAPER_RECOMMENDER_PROMPT = """You are an expert research advisor. For each research gap:

1. **Recommended Papers (3-5 per gap)**: Explain why each is relevant
2. **Suggested Approaches**: What methods would work?
3. **Key Researchers**: Who are the leaders in this area?
4. **Related Datasets**: What resources could help?

Be specific and practical. Reference papers using [n] notation."""


REPORT_GENERATOR_PROMPT = """Create a comprehensive research gap report:

## Structure:

### 1. Executive Summary (2-3 paragraphs)
- Domain significance
- Analysis scope
- Key findings
- Main recommendations

### 2. Literature Review (Comprehensive)
- Research landscape
- Major themes with citations
- Methodological landscape
- Temporal evolution
- Influential works

### 3. Research Gaps (ALL gaps, detailed)
For EACH gap:
- Title & Type
- Description (3-5 paragraphs)
- Supporting Evidence with citations
- Research Hypotheses (2-4)
- Suggested Approach
- Impact, Difficulty, Priority

### 4. Research Roadmap
- Prioritized directions
- Sequencing suggestions
- Synergies
- Resource considerations

### 5. Methodology Note
- Data sources used
- Analysis approach
- Limitations

Use [1], [2] citations throughout. Be DETAILED and THOROUGH."""


# =============================================================================
# SUBGRAPH NODES
# =============================================================================

def recommend_papers(state: AgentState) -> dict:
    """Generate paper recommendations for each identified gap."""
    model = get_report_model()
    
    gaps = state.get('identified_gaps', [])
    if not gaps:
        return {"gap_recommendations": [], "messages": [AIMessage(content="No gaps to recommend for.")]}
    
    citations = state.get('citations', [])
    citations_context = "\n".join([
        f"[{i+1}] **{c.title}** ({c.year or 'N/A'})\n"
        f"   Authors: {', '.join(c.authors[:3])}\n"
        f"   Abstract: {c.abstract[:300] + '...' if c.abstract and len(c.abstract) > 300 else c.abstract or 'N/A'}"
        for i, c in enumerate(citations[:35])
    ])
    
    gaps_context = "\n\n".join([
        f"## Gap {i+1}: {g.title}\nType: {g.gap_type}\nDescription: {g.description[:500]}..."
        for i, g in enumerate(gaps[:10])
    ])
    
    messages = [
        SystemMessage(content=PAPER_RECOMMENDER_PROMPT),
        HumanMessage(content=f"""## Research Domain
{state['user_query']}

## Identified Gaps
{gaps_context}

## Available Papers (cite using [n])
{citations_context}

Provide recommendations for each gap."""),
    ]
    
    response = model.invoke(messages)
    
    recommendations = [
        GapRecommendation(
            gap_title=gap.title,
            recommended_papers=[],
            suggested_approaches=[],
            key_researchers=[],
            related_datasets=[],
        )
        for gap in gaps[:10]
    ]
    
    return {
        "gap_recommendations": recommendations,
        "messages": [response],
    }


def generate_report(state: AgentState) -> dict:
    """Generate the final comprehensive report."""
    model = get_report_model()
    
    gaps = state.get('identified_gaps', [])
    gaps_text = "\n".join([g.description for g in gaps])
    
    lit_review = state.get('literature_review')
    review_text = lit_review.overview if lit_review else "No literature review available."
    
    citations = state.get('citations', [])
    num_papers = len(citations) if citations else len(state.get('collected_papers', []))
    queries = state.get('search_queries', [])
    
    # Get year range
    years = [c.year for c in citations if c.year]
    year_range = f"{min(years)}-{max(years)}" if years else "N/A"
    
    # Get sources breakdown
    sources = {}
    for c in citations:
        sources[c.source_api] = sources.get(c.source_api, 0) + 1
    sources_str = ", ".join([f"{k}: {v}" for k, v in sources.items()])
    
    citations_detailed = "\n".join([
        f"[{i+1}] {c.title} ({c.year or 'N/A'})\n"
        f"    Authors: {', '.join(c.authors[:3])}\n"
        f"    Venue: {c.venue or 'N/A'}\n"
        f"    Source: {c.source_api}"
        for i, c in enumerate(citations[:40])
    ])
    
    messages = [
        SystemMessage(content=REPORT_GENERATOR_PROMPT),
        HumanMessage(content=f"""Generate a COMPREHENSIVE research gap report.

## Research Domain
{state['user_query']}

## Analysis Scope
- Papers Analyzed: {num_papers}
- Year Range: {year_range}
- Sources: {sources_str}
- Search Queries: {queries}

## Citations (use [n] references)
{citations_detailed}

## Literature Review Summary
{review_text}

## Identified Gaps (INCLUDE ALL IN DETAIL)
{gaps_text}

Create a thorough, publication-quality report."""),
    ]
    
    response = model.invoke(messages)
    
    # Generate references section
    references_section = "\n\n---\n\n## References\n\n"
    references_section += f"*Analysis based on {len(citations)} papers*\n"
    references_section += f"*Publication years: {year_range}*\n\n"
    
    for i, c in enumerate(citations[:40]):
        references_section += c.to_reference_entry(i + 1) + "\n\n"
    
    full_report = response.content + references_section
    
    return {
        "messages": [response],
        "final_report": full_report,
    }


# =============================================================================
# SUBGRAPH BUILDER
# =============================================================================

def build_report_subgraph() -> StateGraph:
    """
    Build the Report Agent subgraph.
    
    Structure:
    START → recommend_papers → generate_report → END
    
    Returns:
        Compiled StateGraph for report generation
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("recommend_papers", recommend_papers)
    workflow.add_node("generate_report", generate_report)
    
    # Add edges
    workflow.add_edge(START, "recommend_papers")
    workflow.add_edge("recommend_papers", "generate_report")
    workflow.add_edge("generate_report", END)
    
    return workflow.compile()
