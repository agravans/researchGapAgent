"""
Analysis Agent Subgraph.

This subgraph handles all literature analysis:
1. Literature review - Synthesize collected papers
2. Paper analysis - Extract key findings and limitations
3. Gap identification - Identify research gaps

The subgraph takes collected papers and outputs identified gaps.
"""

import os
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END

from state import AgentState, ResearchGap, PaperSummary, LiteratureReview
from agent import parse_gaps_from_response


def get_analysis_model():
    """Get model configured for analysis operations."""
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    return init_chat_model(model_name, temperature=0.3)


# =============================================================================
# PROMPTS
# =============================================================================

LITERATURE_REVIEW_PROMPT = """You are an expert academic researcher conducting a systematic literature review.

Analyze the papers and provide:
1. **Overview**: Current state of research (2-3 sentences)
2. **Major Themes**: 3-5 major research directions
3. **Key Methodologies**: Main techniques and approaches used
4. **Temporal Trends**: How research has evolved
5. **Influential Works**: Most impactful papers
6. **Research Clusters**: 2-4 groups of related papers

Be specific and cite paper titles when making claims."""


PAPER_ANALYZER_PROMPT = """You are an expert research analyst. For each paper, identify:
1. **Key Findings**: Main contributions and results
2. **Methodology**: Research methods and approaches
3. **Limitations**: Stated weaknesses
4. **Future Work**: Suggestions for future research

Be concise but thorough. Focus on information useful for gap identification."""


GAP_IDENTIFIER_PROMPT = """You are an expert research gap analyst. Identify ALL significant research gaps.

## Gap Types:
- unanswered_question: Questions that remain unanswered in the literature
- methodological: Limitations in current research methods
- understudied_area: Topics or populations that lack research
- contradiction: Conflicting findings between studies
- emerging_opportunity: New directions enabled by recent developments
- scale_gap: Issues with generalization across contexts
- reproducibility: Concerns about replicating results
- theoretical: Gaps in theoretical frameworks

## OUTPUT FORMAT (Return as JSON):

```json
{
  "gaps": [
    {
      "title": "Clear, specific gap title",
      "type": "one of the types above",
      "description": "3-5 paragraphs explaining the gap",
      "supporting_evidence": ["Evidence 1 citing [paper numbers]", "Evidence 2"],
      "hypotheses": ["H1: Testable hypothesis", "H2: Another hypothesis"],
      "suggested_approach": "Methodology description",
      "impact": "Expected contribution",
      "difficulty": "low|medium|high",
      "priority": 0.85
    }
  ]
}
```

DO NOT limit to 5 gaps - identify ALL significant gaps (typically 7-15).
Return ONLY the JSON object, no additional text."""


# =============================================================================
# SUBGRAPH NODES
# =============================================================================

def conduct_literature_review(state: AgentState) -> dict:
    """Conduct structured literature review of collected papers."""
    model = get_analysis_model()
    
    citations = state.get('citations', [])
    
    if not citations:
        papers_text = "\n\n".join([
            f"Source: {p['source']}\n{p['data'][:2000]}"
            for p in state.get('collected_papers', [])[:10]
        ])
    else:
        papers_text = "\n\n".join([
            f"**{i+1}. {c.title}**\n"
            f"   Authors: {', '.join(c.authors[:3])}\n"
            f"   Year: {c.year or 'N/A'}\n"
            f"   Abstract: {c.abstract[:500] + '...' if c.abstract and len(c.abstract) > 500 else c.abstract or 'N/A'}"
            for i, c in enumerate(citations[:25])
        ])
    
    messages = [
        SystemMessage(content=LITERATURE_REVIEW_PROMPT),
        HumanMessage(content=f"""Research Domain: {state['user_query']}

Analyze these {len(citations)} papers:

{papers_text}

Provide a comprehensive literature review."""),
    ]
    
    response = model.invoke(messages)
    
    lit_review = LiteratureReview(
        overview=response.content[:1000],
        major_themes=[],
        key_methodologies=[],
        temporal_trends=None,
        influential_works=[],
        research_clusters=[],
    )
    
    return {
        "messages": [response],
        "literature_review": lit_review,
    }


def analyze_papers(state: AgentState) -> dict:
    """Analyze collected papers for key information."""
    model = get_analysis_model()
    
    citations = state.get('citations', [])
    
    if citations:
        papers_text = "\n\n".join([
            f"[{i+1}] **{c.title}** ({c.year or 'N/A'})\n"
            f"   Abstract: {c.abstract[:400] + '...' if c.abstract and len(c.abstract) > 400 else c.abstract or 'N/A'}"
            for i, c in enumerate(citations[:20])
        ])
    else:
        papers_text = "\n\n".join([
            f"Source: {p['source']}\n{p['data'][:2000]}"
            for p in state.get('collected_papers', [])[:10]
        ])
    
    if not papers_text:
        return {
            "messages": [AIMessage(content="No papers collected yet.")],
            "paper_analyses": [],
        }
    
    messages = [
        SystemMessage(content=PAPER_ANALYZER_PROMPT),
        HumanMessage(content=f"""Analyze these papers:

{papers_text}

Extract key findings, methodologies, limitations, and future work suggestions."""),
    ]
    
    response = model.invoke(messages)
    
    analyses = [
        PaperSummary(
            id="analysis_summary",
            title="Combined Paper Analysis",
            key_findings=response.content[:3000],
        )
    ]
    
    return {
        "messages": [response],
        "paper_analyses": analyses,
    }


def identify_gaps(state: AgentState) -> dict:
    """Identify research gaps from analyzed literature."""
    model = get_analysis_model()
    
    analyses = state.get('paper_analyses', [])
    analysis_text = "\n".join([a.key_findings or "" for a in analyses])
    
    lit_review = state.get('literature_review')
    review_text = lit_review.overview if lit_review else ""
    
    citations = state.get('citations', [])
    citations_list = "\n".join([
        f"[{i+1}] {c.title} ({c.year or 'N/A'})\n    Abstract: {c.abstract[:200] + '...' if c.abstract and len(c.abstract) > 200 else c.abstract or 'N/A'}"
        for i, c in enumerate(citations[:35])
    ])
    
    messages = [
        SystemMessage(content=GAP_IDENTIFIER_PROMPT),
        HumanMessage(content=f"""Research Domain: {state['user_query']}

## Literature Review Summary
{review_text}

## Paper Analysis
{analysis_text}

## Papers (cite using [n])
{citations_list}

Identify ALL significant research gaps (typically 7-15).

IMPORTANT: Return your analysis as valid JSON with a "gaps" array containing individual gap objects."""),
    ]
    
    response = model.invoke(messages)
    
    # Parse individual gaps from response
    gaps = parse_gaps_from_response(response.content, state['user_query'])
    
    print(f"[subgraph/identify_gaps] Parsed {len(gaps)} individual research gaps")
    
    return {
        "messages": [response],
        "identified_gaps": gaps,
    }


# =============================================================================
# SUBGRAPH BUILDER
# =============================================================================

def build_analysis_subgraph() -> StateGraph:
    """
    Build the Analysis Agent subgraph.
    
    Structure:
    START → literature_review → analyze_papers → identify_gaps → END
    
    Returns:
        Compiled StateGraph for literature analysis
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("conduct_literature_review", conduct_literature_review)
    workflow.add_node("analyze_papers", analyze_papers)
    workflow.add_node("identify_gaps", identify_gaps)
    
    # Add edges
    workflow.add_edge(START, "conduct_literature_review")
    workflow.add_edge("conduct_literature_review", "analyze_papers")
    workflow.add_edge("analyze_papers", "identify_gaps")
    workflow.add_edge("identify_gaps", END)
    
    return workflow.compile()
