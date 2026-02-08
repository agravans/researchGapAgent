"""
Context Evaluator Agent Subgraph.

This agent evaluates the contextual significance of identified research gaps:
1. Gap validation - Verify gaps against actual literature
2. Impact assessment - Estimate potential research impact
3. Feasibility analysis - Assess practical constraints
4. Priority ranking - Order gaps by research value
"""

import os
from typing import Optional
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END

from state import AgentState, ResearchGap


def get_model():
    """Get model configured for context evaluation."""
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    return init_chat_model(model_name, temperature=0.3)


# =============================================================================
# PROMPTS
# =============================================================================

GAP_VALIDATION_PROMPT = """You are a rigorous research gap validator. Your task is to critically evaluate identified research gaps to ensure they are genuine, significant, and actionable.

## Validation Criteria

### 1. Authenticity Check
- Is this a REAL gap or has recent work already addressed it?
- Could the gap be due to missed literature (search limitation)?
- Is there ongoing work (preprints, grants) addressing this gap?

### 2. Significance Assessment
- Would filling this gap advance the field meaningfully?
- Is there sufficient foundational work to build upon?
- Does the research community recognize this as important?

### 3. Novelty Verification
- Is this gap truly novel or a known limitation?
- Has this been attempted before? What happened?
- Is this a gap worth pursuing vs. known hard problem?

### 4. Clarity Evaluation
- Is the gap well-defined enough to guide research?
- Can specific research questions be formulated?
- Are success criteria identifiable?

## Output Format (JSON)

```json
{
  "validated_gaps": [
    {
      "gap_id": "1",
      "validation_status": "confirmed|needs_refinement|questionable|rejected",
      "authenticity_score": 0.85,
      "significance_score": 0.9,
      "novelty_score": 0.75,
      "clarity_score": 0.8,
      "overall_validation_score": 0.82,
      "validation_notes": "Strong evidence of gap from multiple papers",
      "refinement_suggestions": "Could focus more specifically on X",
      "potential_issues": ["May require specialized equipment"]
    }
  ],
  "validation_summary": {
    "total_gaps_evaluated": 8,
    "confirmed": 5,
    "needs_refinement": 2,
    "rejected": 1,
    "average_validation_score": 0.78
  }
}
```

Be rigorous but constructive. Flag concerns while suggesting improvements."""


IMPACT_ASSESSMENT_PROMPT = """You are a research impact analyst. Evaluate the potential scientific and practical impact of pursuing identified research gaps.

## Impact Dimensions

### 1. Scientific Impact
- Theoretical contribution to the field
- Potential for paradigm shifts or new frameworks
- Enabling future research directions

### 2. Practical Impact
- Real-world applications
- Industry relevance
- Societal benefit

### 3. Methodological Impact
- New techniques or approaches
- Improved research practices
- Cross-disciplinary applications

### 4. Educational Impact
- Training opportunities
- Knowledge transfer
- Community building

Rate each gap on these dimensions (0-1 scale) and provide justification."""


FEASIBILITY_ASSESSMENT_PROMPT = """You are a research feasibility analyst. Assess the practical constraints and requirements for addressing identified research gaps.

## Feasibility Factors

### 1. Technical Feasibility
- Required expertise and skills
- Computational/equipment requirements
- Data availability

### 2. Resource Requirements
- Estimated time investment
- Funding requirements
- Team size needed

### 3. Risk Assessment
- Technical risks
- Execution risks
- Competition risks

### 4. Prerequisites
- Required prior work
- Necessary collaborations
- Regulatory considerations

Provide realistic assessments that help researchers plan effectively."""


# =============================================================================
# SUBGRAPH NODES
# =============================================================================

def validate_gaps(state: AgentState) -> dict:
    """
    Validate identified research gaps against the literature.
    
    Checks if gaps are genuine, not already addressed,
    and well-supported by evidence.
    """
    model = get_model()
    
    gaps = state.get('identified_gaps', [])
    citations = state.get('citations', [])
    query = state.get('user_query', '')
    
    if not gaps:
        return {"messages": [AIMessage(content="No gaps to validate.")]}
    
    # Prepare gaps for validation
    gaps_text = "\n\n".join([
        f"**Gap {i+1}: {g.title}**\n"
        f"Type: {g.gap_type}\n"
        f"Description: {g.description[:500]}...\n"
        f"Supporting Evidence: {g.supporting_evidence[:3] if g.supporting_evidence else 'None provided'}"
        for i, g in enumerate(gaps[:10])
    ])
    
    # Sample of papers for context
    papers_sample = "\n".join([
        f"- {c.title} ({c.year})"
        for c in citations[:20]
    ])
    
    messages = [
        SystemMessage(content=GAP_VALIDATION_PROMPT),
        HumanMessage(content=f"""## Research Domain
{query}

## Identified Gaps to Validate
{gaps_text}

## Available Literature (sample)
{papers_sample}

Validate each gap rigorously. Confirm genuine gaps, flag questionable ones, and suggest refinements."""),
    ]
    
    response = model.invoke(messages)
    
    print(f"[context_evaluator] Validated {len(gaps)} research gaps")
    
    return {
        "messages": [response],
        "gap_validation": response.content,
    }


def assess_impact(state: AgentState) -> dict:
    """
    Assess the potential research impact of each gap.
    
    Evaluates scientific, practical, methodological, and educational impact.
    """
    model = get_model()
    
    gaps = state.get('identified_gaps', [])
    query = state.get('user_query', '')
    
    if not gaps:
        return {"messages": [AIMessage(content="No gaps to assess.")]}
    
    gaps_text = "\n\n".join([
        f"**Gap {i+1}: {g.title}**\n"
        f"Type: {g.gap_type}\n"
        f"Description: {g.description[:400]}..."
        for i, g in enumerate(gaps[:10])
    ])
    
    messages = [
        SystemMessage(content=IMPACT_ASSESSMENT_PROMPT),
        HumanMessage(content=f"""## Research Domain
{query}

## Research Gaps to Assess
{gaps_text}

Evaluate the potential impact of pursuing each gap. Consider both immediate and long-term benefits."""),
    ]
    
    response = model.invoke(messages)
    
    print(f"[context_evaluator] Assessed impact for {len(gaps)} gaps")
    
    return {
        "messages": [response],
        "impact_assessment": response.content,
    }


def assess_feasibility(state: AgentState) -> dict:
    """
    Assess the practical feasibility of addressing each gap.
    
    Evaluates technical requirements, resources, risks, and prerequisites.
    """
    model = get_model()
    
    gaps = state.get('identified_gaps', [])
    query = state.get('user_query', '')
    
    if not gaps:
        return {"messages": [AIMessage(content="No gaps to assess.")]}
    
    gaps_text = "\n\n".join([
        f"**Gap {i+1}: {g.title}**\n"
        f"Type: {g.gap_type}\n"
        f"Difficulty: {g.difficulty_level}\n"
        f"Description: {g.description[:300]}..."
        for i, g in enumerate(gaps[:10])
    ])
    
    messages = [
        SystemMessage(content=FEASIBILITY_ASSESSMENT_PROMPT),
        HumanMessage(content=f"""## Research Domain
{query}

## Research Gaps to Assess
{gaps_text}

Provide realistic feasibility assessments. Consider typical academic constraints."""),
    ]
    
    response = model.invoke(messages)
    
    print(f"[context_evaluator] Assessed feasibility for {len(gaps)} gaps")
    
    return {
        "messages": [response],
        "feasibility_assessment": response.content,
    }


def compute_priority_rankings(state: AgentState) -> dict:
    """
    Compute final priority rankings for all gaps.
    
    Combines validation, impact, and feasibility scores
    to create actionable priority rankings.
    """
    model = get_model()
    
    gaps = state.get('identified_gaps', [])
    gap_validation = state.get('gap_validation', '')
    impact_assessment = state.get('impact_assessment', '')
    feasibility_assessment = state.get('feasibility_assessment', '')
    query = state.get('user_query', '')
    
    if not gaps:
        return {"messages": [AIMessage(content="No gaps to rank.")]}
    
    messages = [
        SystemMessage(content="""You are a research prioritization expert. Create final priority rankings that balance:
1. Validation confidence
2. Potential impact
3. Practical feasibility
4. Strategic value

Output format (JSON):
```json
{
  "priority_rankings": [
    {
      "rank": 1,
      "gap_title": "Gap Title",
      "composite_score": 0.85,
      "recommendation": "strongly_recommended|recommended|consider|low_priority",
      "key_strengths": ["High impact", "Feasible"],
      "key_concerns": ["Competitive area"],
      "suggested_approach": "Start with X, then Y",
      "estimated_timeline": "1-2 years"
    }
  ],
  "quick_wins": ["Gap X - can be addressed quickly"],
  "high_risk_high_reward": ["Gap Y - ambitious but impactful"],
  "foundation_building": ["Gap Z - enables future work"]
}
```"""),
        HumanMessage(content=f"""## Research Domain
{query}

## Gap Validation Results
{gap_validation[:1500] if gap_validation else 'Not available'}

## Impact Assessment
{impact_assessment[:1500] if impact_assessment else 'Not available'}

## Feasibility Assessment  
{feasibility_assessment[:1500] if feasibility_assessment else 'Not available'}

Create final priority rankings with actionable recommendations."""),
    ]
    
    response = model.invoke(messages)
    
    print(f"[context_evaluator] Generated priority rankings")
    
    return {
        "messages": [response],
        "priority_rankings": response.content,
    }


# =============================================================================
# SUBGRAPH BUILDER
# =============================================================================

def build_context_evaluator_subgraph() -> StateGraph:
    """
    Build the Context Evaluator Agent subgraph.
    
    Flow:
    START → validate_gaps → assess_impact → assess_feasibility 
         → compute_priority_rankings → END
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("validate_gaps", validate_gaps)
    workflow.add_node("assess_impact", assess_impact)
    workflow.add_node("assess_feasibility", assess_feasibility)
    workflow.add_node("compute_priority_rankings", compute_priority_rankings)
    
    # Add edges
    workflow.add_edge(START, "validate_gaps")
    workflow.add_edge("validate_gaps", "assess_impact")
    workflow.add_edge("assess_impact", "assess_feasibility")
    workflow.add_edge("assess_feasibility", "compute_priority_rankings")
    workflow.add_edge("compute_priority_rankings", END)
    
    return workflow.compile()


# Quick test function
if __name__ == "__main__":
    graph = build_context_evaluator_subgraph()
    print("Context Evaluator subgraph built successfully!")
    print(f"Nodes: {list(graph.nodes.keys())}")
