"""
Research Gap Finding Agent using LangGraph.

This module implements a multi-step agent that:
1. Generates search queries from user input
2. Collects papers from multiple scholarly APIs
3. Extracts and tracks citations for all papers
4. Conducts a structured literature review
5. Analyzes papers for themes, methods, and limitations
6. Identifies research gaps and emerging opportunities
7. Produces a structured report with full references

The agent is modeled as a LangGraph StateGraph with clearly defined:
- Nodes: Processing functions for each stage
- Edges: Connections between nodes
- Conditional edges: Decision points for control flow
- State: Data that flows through the graph
"""

import os
import re
import json
from typing import Literal, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from state import (
    AgentState, ResearchGap, PaperSummary, Citation, LiteratureReview,
    TopicAnalysis, FollowupQuestion, FollowupAnswer, RecommendedPaper,
    GapRecommendation, create_initial_state
)
from tools.api_tools import (
    search_semantic_scholar,
    search_openalex,
    search_arxiv,
    get_paper_details,
    get_paper_references,
    get_paper_citations,
)


# Load environment variables
load_dotenv()


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

def get_model(with_tools: bool = True):
    """
    Initialize the LLM model with optional tool binding.
    
    Supports both OpenAI (GPT-4) and Anthropic (Claude) models.
    """
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    
    # Initialize the model
    model = init_chat_model(model_name, temperature=0.3)
    
    # Bind tools if requested
    if with_tools:
        tools = [
            search_semantic_scholar,
            search_openalex,
            search_arxiv,
            get_paper_details,
            get_paper_references,
            get_paper_citations,
        ]
        model = model.bind_tools(tools)
    
    return model


# Tool definitions for ToolNode (3 search APIs + 3 paper detail tools)
TOOLS = [
    search_semantic_scholar,
    search_openalex,
    search_arxiv,
    get_paper_details,
    get_paper_references,
    get_paper_citations,
]

TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}


# =============================================================================
# SYSTEM PROMPTS
# =============================================================================

TOPIC_ANALYZER_PROMPT = """You are an expert research strategist who analyzes research topics to determine the optimal search and analysis strategy.

Your task is to analyze the given research topic and provide a comprehensive assessment that will guide the literature search and gap analysis.

## Analysis Required

### 1. Topic Characteristics
- **Complexity Level**: 
  - "narrow" = specific technique or method (e.g., "BERT fine-tuning for NER")
  - "moderate" = subfield with multiple approaches (e.g., "transformer architectures")
  - "broad" = entire field or major area (e.g., "natural language processing")
  - "interdisciplinary" = crosses multiple fields (e.g., "AI for drug discovery")

- **Literature Size**: 
  - "small" (<500 relevant papers)
  - "medium" (500-2000 papers)
  - "large" (2000-10000 papers)
  - "vast" (>10000 papers)

- **Field Maturity**: 
  - "emerging" (<5 years since first major work)
  - "developing" (5-15 years, active growth)
  - "mature" (>15 years, established paradigms)

### 2. Search Strategy Recommendations
- **Query Count**: Recommend based on complexity:
  - Narrow: 3-5 queries
  - Moderate: 6-8 queries
  - Broad: 9-12 queries
  - Interdisciplinary: 12-15 queries

- **Papers per Source**: 15-40 based on literature size
- **Search Dimensions**: theoretical, applied, methodological, comparative, historical
- **Related Fields**: Adjacent areas to explore
- **Key Terms**: Technical terms, synonyms, abbreviations, variations

### 3. Analysis Guidance
- **Focus Areas**: Specific aspects to prioritize
- **Expected Gap Types**: Most likely gaps for this topic type
- **Potential Challenges**: Known hard problems in this area

## OUTPUT FORMAT (Return as JSON)

```json
{
  "topic_characteristics": {
    "original_query": "user's input",
    "normalized_topic": "cleaned, specific topic description",
    "complexity": "narrow|moderate|broad|interdisciplinary",
    "literature_size": "small|medium|large|vast",
    "field_maturity": "emerging|developing|mature",
    "interdisciplinary_score": 0.0-1.0,
    "primary_field": "main academic field",
    "secondary_fields": ["related field 1", "related field 2"]
  },
  "search_strategy": {
    "recommended_query_count": 8,
    "recommended_papers_per_source": 25,
    "search_dimensions": ["theoretical", "applied", "methodological"],
    "key_terms": ["term1", "synonym1", "abbreviation"],
    "related_fields_to_search": ["adjacent field 1"],
    "time_focus": "recent|historical|balanced",
    "venue_priority": ["top conferences", "key journals"]
  },
  "analysis_guidance": {
    "focus_areas": ["specific aspect 1", "specific aspect 2"],
    "expected_gap_types": ["methodological", "understudied_area"],
    "potential_challenges": ["challenge 1", "challenge 2"],
    "key_debates": ["ongoing debate in the field"]
  }
}
```

IMPORTANT: Return ONLY valid JSON. No additional text before or after."""


QUERY_GENERATOR_PROMPT = """You are a research query generation expert specializing in academic literature search. Your task is to generate highly effective search queries for comprehensive paper collection.

## QUERY GENERATION PRINCIPLES

### 1. Query Diversity Matrix
Generate queries across these dimensions:
- **Temporal**: foundational (classic papers) + recent (2022-2024) + emerging (preprints)
- **Depth**: survey/review + empirical studies + theoretical analysis
- **Scope**: broad overview + specific techniques + applications

### 2. Query Types (select based on recommended count):

| Type | Purpose | Example Pattern |
|------|---------|-----------------|
| Core/Foundational | Seminal papers | "[topic] survey" or "[topic] fundamentals" |
| State-of-the-Art | Recent advances | "[topic] 2023 2024" or "recent advances [topic]" |
| Review/Survey | Comprehensive reviews | "[topic] systematic review" or "[topic] meta-analysis" |
| Methodological | Techniques/algorithms | "[specific method] [topic]" |
| Applications | Real-world use cases | "[topic] application [domain]" |
| Challenges | Problems & limitations | "[topic] challenges limitations" |
| Benchmark | Evaluation & datasets | "[topic] benchmark evaluation" |
| Comparative | Comparisons | "[method A] vs [method B] [topic]" |
| Theoretical | Foundations | "[topic] theoretical framework" |
| Emerging | New directions | "[topic] future directions" or "novel [topic]" |

### 3. Query Optimization Rules
- Length: 3-8 words optimal for academic search
- Include synonyms and alternative phrasings
- Use field-specific terminology
- Avoid overly generic terms alone
- Include acronyms where relevant (e.g., "NLP" and "natural language processing")

## OUTPUT FORMAT (Return as JSON)

```json
{
  "queries": [
    {
      "query": "the search query text",
      "type": "core|sota|review|methodological|applications|challenges|benchmark|comparative|theoretical|emerging",
      "rationale": "why this query is important for comprehensive coverage",
      "expected_results": "what type of papers this will find"
    }
  ],
  "coverage_analysis": {
    "temporal_coverage": "balanced|recent_focus|historical_focus",
    "depth_coverage": ["surveys", "empirical", "theoretical"],
    "topic_dimensions_covered": ["dimension1", "dimension2"]
  }
}
```

Generate EXACTLY the number of queries specified. Each query must be unique and target different aspects."""


PAPER_ANALYZER_PROMPT = """You are an expert research analyst specializing in systematic literature review. Your task is to extract structured information from academic papers that will enable comprehensive gap analysis.

## EXTRACTION FRAMEWORK

For the collected papers, extract and synthesize:

### 1. Contributions Analysis
- **Primary Contribution**: The main novel contribution (method, finding, theory)
- **Secondary Contributions**: Additional contributions or insights
- **Innovation Type**: theoretical | methodological | empirical | application | framework

### 2. Methodology Breakdown
- **Research Design**: experimental | observational | theoretical | simulation | mixed
- **Key Methods**: Specific techniques, algorithms, or approaches
- **Datasets Used**: Datasets, benchmarks, or data sources
- **Evaluation Metrics**: How results were measured

### 3. Results Summary
- **Quantitative Results**: Key numbers, improvements, performance metrics
- **Qualitative Findings**: Insights, patterns, observations
- **Comparison to Prior Work**: How results compare to baselines/prior work

### 4. Limitations & Future Directions
- **Stated Limitations**: What authors acknowledge as limitations
- **Implicit Limitations**: Limitations you can infer from methodology
- **Future Work Suggestions**: What authors suggest for future research
- **Open Questions**: Questions raised but not answered

### 5. Gap Indicators
- **Unexplored Variations**: Mentioned but not tested approaches
- **Missing Comparisons**: Methods not compared
- **Scalability Questions**: Untested at different scales
- **Generalization Gaps**: Contexts not explored

## OUTPUT FORMAT

Provide a synthesized analysis across ALL papers, organized by:
1. Common methodologies and their prevalence
2. Consensus findings across papers
3. Conflicting results or debates
4. Collective limitations patterns
5. Emerging research directions
6. Specific opportunities for gap analysis

Focus on patterns and gaps rather than paper-by-paper summaries."""


LITERATURE_REVIEW_PROMPT = """You are an expert academic researcher conducting a systematic literature review. Your task is to synthesize collected papers into a comprehensive, structured review that will inform research gap identification.

## REVIEW STRUCTURE

### 1. Executive Overview
Provide a TL;DR summary (2-3 sentences) answering:
- What is the current state of research?
- What are the dominant approaches?
- How active is this research area?

### 2. Major Research Themes (3-6 themes)
For each theme:
- **Theme Name**: Descriptive title
- **Description**: What this research direction focuses on
- **Key Papers**: 2-3 representative papers [cite by number]
- **Maturity Level**: emerging | active | mature | declining
- **Open Questions**: Unanswered questions within this theme

### 3. Methodological Landscape
- **Dominant Methods**: Most common approaches (with prevalence %)
- **Emerging Methods**: New techniques gaining traction
- **Methodological Gaps**: Underutilized approaches
- **Evaluation Standards**: Common benchmarks and metrics

### 4. Temporal Evolution
- **Foundation Era**: When and how research began
- **Growth Phase**: Key developments and milestones
- **Current State**: Recent trends (last 2-3 years)
- **Future Trajectory**: Where the field is heading

### 5. Research Clustering
Group papers into 3-5 clusters:
| Cluster | Focus | Papers | Key Finding |
|---------|-------|--------|-------------|
| Name | Description | [1], [5], [8] | Main insight |

### 6. Influential Works
List the top 5-7 most influential papers with:
- Why they are influential
- What they established
- How they shaped subsequent research

### 7. Debates & Contradictions
Identify any:
- Conflicting findings between papers
- Ongoing debates in the community
- Unresolved methodological disagreements

### 8. Gap Indicators
Highlight areas where:
- Research is notably sparse
- Methods haven't been tried
- Questions remain unanswered
- New opportunities are emerging

## OUTPUT REQUIREMENTS
- Cite specific papers using [n] notation
- Be specific with evidence, not generic claims
- Identify SPECIFIC gaps, not vague areas
- Include quantitative observations where possible

This review is CRITICAL for gap identification - be thorough and precise."""


GAP_IDENTIFIER_PROMPT = """You are an expert research gap analyst with deep expertise in systematic literature reviews. Your task is to identify ALL significant under-explored or emerging research gaps from the analyzed literature.

## Types of Research Gaps to Identify

1. **Unanswered Questions**: Important questions raised but not fully addressed in current literature
2. **Methodological Gaps**: Missing or inadequate methods, datasets, evaluation benchmarks, or experimental approaches
3. **Understudied Areas**: Topics with limited research despite their theoretical or practical importance
4. **Contradictions**: Conflicting findings across papers that need resolution or deeper investigation
5. **Emerging Opportunities**: Novel applications, cross-disciplinary combinations, or future directions
6. **Scale & Generalization Gaps**: Studies limited to specific contexts that haven't been tested at scale
7. **Reproducibility Issues**: Lack of reproducible experiments, missing code/data, or unclear methodologies
8. **Theoretical Gaps**: Missing theoretical frameworks, unexplained phenomena, or incomplete models

## IMPORTANT INSTRUCTIONS

- **DO NOT limit yourself to 5 gaps** - Identify AS MANY significant gaps as the literature suggests (typically 7-15 gaps)
- Be THOROUGH - A comprehensive analysis should uncover multiple gaps across different categories
- Each gap should be ACTIONABLE - someone should be able to start a research project based on it

## For EACH Gap, Provide DETAILED Information:

### 1. Title
A clear, specific title (not generic)

### 2. Detailed Description (3-5 paragraphs minimum)
- What exactly is missing or under-explored?
- Why is this gap significant for the field?
- What are the current limitations related to this gap?
- What would addressing this gap enable?

### 3. Supporting Evidence
- Cite specific papers by their numbers [1], [2], etc.
- Explain HOW each cited paper reveals or contributes to this gap
- Quote or paraphrase relevant findings

### 4. Potential Research Hypotheses (2-4 hypotheses per gap)
- Formulate specific, testable hypotheses
- Each hypothesis should be concrete and measurable

### 5. Suggested Methodology
- Briefly outline how one might address this gap
- What data, methods, or experiments would be needed?

### 6. Expected Impact
- What would be the contribution to the field?
- Who would benefit from this research?

### 7. Difficulty Level (low/medium/high) with justification

### 8. Priority Score (0-1) with justification

## OUTPUT FORMAT (CRITICAL - Return as JSON)

You MUST return your analysis in the following JSON format. This is essential for proper parsing.

```json
{
  "gaps": [
    {
      "title": "Clear, specific gap title",
      "type": "unanswered_question|methodological|understudied_area|contradiction|emerging_opportunity|scale_gap|reproducibility|theoretical",
      "description": "3-5 paragraphs explaining the gap thoroughly. Include what's missing, why it's significant, current limitations, and what addressing it would enable.",
      "supporting_evidence": ["Evidence 1 citing [paper numbers]", "Evidence 2 citing [paper numbers]"],
      "hypotheses": ["H1: Specific testable hypothesis", "H2: Another hypothesis", "H3: Third hypothesis"],
      "suggested_approach": "Brief methodology description",
      "impact": "Expected contribution to the field",
      "difficulty": "low|medium|high",
      "difficulty_justification": "Why this difficulty level",
      "priority": 0.85,
      "priority_justification": "Why this priority score"
    }
  ],
  "summary": {
    "total_gaps": 8,
    "by_type": {"methodological": 2, "understudied_area": 3, "emerging_opportunity": 2, "theoretical": 1},
    "highest_priority_gap": "Title of most important gap",
    "overall_field_maturity": "emerging|developing|mature|saturated"
  }
}
```

IMPORTANT: 
- Return ONLY the JSON, no additional text before or after
- Identify 7-15 gaps minimum for comprehensive analysis
- Each gap must have at least 3 hypotheses
- Be thorough, specific, and reference actual papers throughout
- Your analysis should serve as a roadmap for future research in this domain."""


FOLLOWUP_QA_PROMPT = """You are an expert research assistant specializing in answering follow-up questions about academic literature and research gaps.

You have access to:
1. A complete literature review of the research domain
2. Identified research gaps with detailed analysis
3. A list of analyzed papers with their abstracts, authors, and citations

Your task is to answer the user's follow-up question using the available research context.

## CRITICAL INSTRUCTIONS:

1. **Citation-Backed Answers**: ALWAYS cite specific papers using [1], [2], etc. when making claims
2. **Be Specific**: Reference actual findings, methods, or gaps from the analysis
3. **Be Honest**: If the question cannot be answered from the available papers, say so
4. **Connect to Gaps**: When relevant, relate your answer to identified research gaps
5. **Provide Context**: Explain the significance of your answer in the broader research context

## Answer Format:

Provide a comprehensive answer that:
- Directly addresses the question
- Cites relevant papers with [n] notation
- Explains the evidence supporting your answer
- Notes any limitations or caveats
- Suggests related research gaps if applicable"""


PAPER_RECOMMENDER_PROMPT = """You are an expert research advisor who recommends papers and approaches to help researchers address identified research gaps.

For each research gap, you will:
1. Identify papers from the analyzed collection that are most relevant to addressing this gap
2. Suggest methodological approaches that could be used
3. Identify key researchers whose work is foundational to this area
4. Point to potential datasets or resources that could be useful

## For Each Gap, Provide:

### 1. Recommended Papers (3-5 papers per gap)
For each recommended paper, explain:
- Why this paper is relevant to the gap
- What insights or methods it offers
- How it could inform future research

### 2. Suggested Methodological Approaches
- What research methods would be most appropriate?
- What existing techniques could be adapted?
- Are there novel combinations of methods that could work?

### 3. Key Researchers to Follow
- Who are the leading researchers in this area?
- What institutions are doing related work?

### 4. Related Datasets/Resources
- What publicly available datasets could be useful?
- What tools or frameworks might help?

Be specific and practical. Your recommendations should give researchers a clear starting point for addressing each gap."""


REPORT_GENERATOR_PROMPT = """You are a research report writer creating a comprehensive, publication-quality research gap analysis. Your task is to synthesize all findings into a detailed, well-structured report that serves as a definitive guide for future research in this domain.

## Report Structure (Follow Exactly)

---

### TL;DR (2-3 sentences)
A brief, actionable summary of the MOST IMPORTANT findings. What should a researcher know immediately?

---

### 1. Executive Summary

#### Research Domain Overview
- Field: [specific field/subfield]
- Analysis Scope: [X papers] from [Y sources] spanning [date range]
- Field Maturity: [emerging/developing/mature]

#### Key Findings at a Glance
| Metric | Value |
|--------|-------|
| Papers Analyzed | [number] |
| Research Themes Identified | [number] |
| Gaps Identified | [number] |
| High-Priority Gaps | [number] |
| Recommended First Steps | [brief list] |

#### Top 3 Actionable Insights
1. **[Insight 1]**: [Brief explanation]
2. **[Insight 2]**: [Brief explanation]
3. **[Insight 3]**: [Brief explanation]

---

### 2. Current Research Landscape

#### 2.1 Overview
[2-3 paragraphs describing the current state of the field, major players, and key institutions]

#### 2.2 Major Research Themes

| Theme | Description | Key Papers | Maturity |
|-------|-------------|------------|----------|
| [Theme 1] | [Brief desc] | [1], [5], [12] | Active |
| [Theme 2] | [Brief desc] | [3], [7] | Emerging |
| [Theme 3] | [Brief desc] | [2], [8], [15] | Mature |

[Detailed discussion of each theme with citations]

#### 2.3 Methodological Comparison Table

| Approach | Strengths | Limitations | Used In |
|----------|-----------|-------------|---------|
| [Method 1] | [strengths] | [limitations] | [papers] |
| [Method 2] | [strengths] | [limitations] | [papers] |

#### 2.4 Temporal Evolution
- **Early Work (before 2018)**: [description]
- **Growth Phase (2018-2021)**: [description]
- **Recent Advances (2022-present)**: [description]

---

### 3. Research Gaps Analysis

#### Gaps Summary Table

| # | Gap | Type | Priority | Difficulty | Quick Win? |
|---|-----|------|----------|------------|------------|
| 1 | [Title] | [type] | High (0.9) | Medium | No |
| 2 | [Title] | [type] | High (0.85) | Low | Yes |
| ... | ... | ... | ... | ... | ... |

#### Gaps by Category

**Methodological Gaps**: [count] identified
**Understudied Areas**: [count] identified
**Emerging Opportunities**: [count] identified
**Unanswered Questions**: [count] identified

---

#### Gap 1: [Specific Title]

**Type**: [methodological | understudied_area | emerging_opportunity | etc.]
**Priority**: ⭐⭐⭐⭐⭐ (0.95/1.0)
**Difficulty**: 🟡 Medium

**The Gap**:
[3-5 detailed paragraphs explaining:
- What exactly is missing or under-explored
- Why this matters for the field
- Current state and limitations
- What solving this would enable]

**Evidence from Literature**:
- Paper [X] states: "[relevant quote or finding]"
- Papers [Y] and [Z] both identify [specific limitation]
- No existing work has addressed [specific issue]

**Testable Hypotheses**:
1. H1: [Specific, measurable hypothesis]
2. H2: [Another specific hypothesis]
3. H3: [Third hypothesis]

**Recommended Approach**:
[Brief but concrete methodology suggestions]

**Expected Impact**:
[What would be the contribution to the field?]

**Getting Started**:
- Start by: [first concrete step]
- Key papers to read: [1], [5], [12]
- Potential datasets: [suggestions]

---

[Repeat for each gap...]

---

### 4. Research Roadmap

#### Prioritized Recommendations

**Quick Wins** (Address First - Low effort, high impact):
1. [Gap title] - [why it's a quick win]
2. [Gap title] - [why it's a quick win]

**Foundation Building** (Medium-term priorities):
1. [Gap title] - [why it's foundational]
2. [Gap title] - [why it's foundational]

**Ambitious Goals** (Long-term, high-impact):
1. [Gap title] - [why it's ambitious but valuable]

#### Suggested Research Timeline

| Phase | Gaps to Address | Estimated Effort |
|-------|-----------------|------------------|
| Phase 1 | Gaps 2, 5 | 3-6 months |
| Phase 2 | Gaps 1, 3 | 6-12 months |
| Phase 3 | Gaps 4, 6, 7 | 12-24 months |

#### Synergies Between Gaps
- Addressing Gap X would enable progress on Gap Y
- Gaps A and B share methodological requirements

---

### 5. Methodology

**Data Sources**: Semantic Scholar, arXiv, OpenAlex
**Total Papers Reviewed**: [number]
**Search Strategy**: [brief description]
**Analysis Limitations**:
- [limitation 1]
- [limitation 2]

---

### 6. References
[Will be auto-appended - do not include]

---

## Critical Instructions:
- Use [1], [2], etc. citations throughout
- Include comparison tables wherever useful
- Be DETAILED and THOROUGH - this is a comprehensive analysis
- Each gap section should be substantial (not just a few lines)
- Make it suitable for academic planning or grant proposals
- Format for readability with headers, tables, and bullet points"""


# =============================================================================
# GAP PARSING HELPER FUNCTIONS
# =============================================================================

def parse_gaps_from_response(response_content: str, query: str) -> list[ResearchGap]:
    """
    Parse individual research gaps from LLM response.
    
    Attempts JSON parsing first, then falls back to regex-based parsing.
    
    Args:
        response_content: Raw LLM response content
        query: Original research query (for fallback gap creation)
        
    Returns:
        List of ResearchGap objects
    """
    gaps = []
    
    # Try JSON parsing first (primary method)
    json_match = re.search(r'```json\s*(.*?)\s*```', response_content, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(1))
            if 'gaps' in data and isinstance(data['gaps'], list):
                for gap_data in data['gaps']:
                    try:
                        gap = ResearchGap(
                            title=gap_data.get('title', 'Untitled Gap'),
                            description=gap_data.get('description', ''),
                            gap_type=_normalize_gap_type(gap_data.get('type', 'understudied_area')),
                            supporting_evidence=gap_data.get('supporting_evidence', []),
                            supporting_citations=_extract_citation_numbers(gap_data.get('supporting_evidence', [])),
                            potential_hypotheses=gap_data.get('hypotheses', []),
                            difficulty_level=gap_data.get('difficulty', 'medium'),
                            priority_score=float(gap_data.get('priority', 0.5)),
                        )
                        gaps.append(gap)
                    except Exception as e:
                        print(f"Warning: Failed to parse gap: {e}")
                        continue
                if gaps:
                    return gaps
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}, falling back to regex parsing")
    
    # Also try direct JSON parsing (without code block)
    try:
        data = json.loads(response_content.strip())
        if 'gaps' in data and isinstance(data['gaps'], list):
            for gap_data in data['gaps']:
                try:
                    gap = ResearchGap(
                        title=gap_data.get('title', 'Untitled Gap'),
                        description=gap_data.get('description', ''),
                        gap_type=_normalize_gap_type(gap_data.get('type', 'understudied_area')),
                        supporting_evidence=gap_data.get('supporting_evidence', []),
                        supporting_citations=_extract_citation_numbers(gap_data.get('supporting_evidence', [])),
                        potential_hypotheses=gap_data.get('hypotheses', []),
                        difficulty_level=gap_data.get('difficulty', 'medium'),
                        priority_score=float(gap_data.get('priority', 0.5)),
                    )
                    gaps.append(gap)
                except Exception:
                    continue
            if gaps:
                return gaps
    except json.JSONDecodeError:
        pass
    
    # Fallback: Parse markdown-formatted gaps
    gaps = _parse_markdown_gaps(response_content)
    if gaps:
        return gaps
    
    # Final fallback: Create a single combined gap
    return [_create_fallback_gap(response_content, query)]


def _normalize_gap_type(gap_type: str) -> str:
    """Normalize gap type to standard values."""
    type_map = {
        'unanswered_question': 'unanswered_question',
        'unanswered': 'unanswered_question',
        'question': 'unanswered_question',
        'methodological': 'methodological',
        'methodology': 'methodological',
        'method': 'methodological',
        'technical': 'methodological',
        'understudied_area': 'understudied_area',
        'understudied': 'understudied_area',
        'under-studied': 'understudied_area',
        'contradiction': 'contradiction',
        'contradictions': 'contradiction',
        'conflicting': 'contradiction',
        'emerging_opportunity': 'emerging_opportunity',
        'emerging': 'emerging_opportunity',
        'opportunity': 'emerging_opportunity',
        'scale_gap': 'scale_gap',
        'scale': 'scale_gap',
        'generalization': 'scale_gap',
        'reproducibility': 'reproducibility',
        'replication': 'reproducibility',
        'theoretical': 'theoretical',
        'theory': 'theoretical',
        'data_validation': 'methodological',
        'data': 'methodological',
        'validation': 'methodological',
        'application': 'emerging_opportunity',
        'translational': 'emerging_opportunity',
    }
    normalized = gap_type.lower().strip().replace(' ', '_').replace('-', '_')
    return type_map.get(normalized, 'understudied_area')


def _extract_citation_numbers(evidence_list: list) -> list[int]:
    """Extract citation numbers from evidence strings."""
    citations = []
    for evidence in evidence_list:
        # Find all [N] patterns
        matches = re.findall(r'\[(\d+)\]', str(evidence))
        citations.extend([int(m) for m in matches])
    return list(set(citations))  # Remove duplicates


def _parse_markdown_gaps(content: str) -> list[ResearchGap]:
    """Parse gaps from markdown-formatted response."""
    gaps = []
    
    # Pattern for markdown gap headers like "### Gap 1:" or "**Gap 1:**" or "### Research Gap 1:"
    gap_pattern = r'(?:###?\s*)?(?:\*\*)?(?:Research\s*)?Gap\s*(\d+)[:\s]*([^\n*]+?)(?:\*\*)?\n(.*?)(?=(?:###?\s*)?(?:\*\*)?(?:Research\s*)?Gap\s*\d+|## \d+\.|$)'
    matches = re.findall(gap_pattern, content, re.DOTALL | re.IGNORECASE)
    
    for num, title, body in matches:
        # Extract type
        type_match = re.search(r'\*?Type\*?:\s*\[?([^\]\n]+)\]?', body, re.IGNORECASE)
        gap_type = type_match.group(1).strip() if type_match else 'understudied_area'
        
        # Extract description
        desc_match = re.search(r'\*?Description\*?:\s*(.*?)(?=\*?(?:Supporting|Research|Hypothes|Suggested|Impact|Difficulty|Priority)|\Z)', body, re.DOTALL | re.IGNORECASE)
        description = desc_match.group(1).strip() if desc_match else body[:1000]
        
        # Extract supporting evidence
        evidence_match = re.search(r'\*?Supporting Evidence\*?:\s*(.*?)(?=\*?(?:Research|Hypothes|Suggested|Impact|Difficulty|Priority)|\Z)', body, re.DOTALL | re.IGNORECASE)
        evidence_text = evidence_match.group(1).strip() if evidence_match else ""
        evidence = [e.strip() for e in re.split(r'\n[-*]|\n\d+\.', evidence_text) if e.strip()]
        
        # Extract hypotheses
        hyp_match = re.search(r'\*?(?:Research\s*)?Hypothes[ei]s\*?:\s*(.*?)(?=\*?(?:Suggested|Impact|Difficulty|Priority)|\Z)', body, re.DOTALL | re.IGNORECASE)
        hyp_text = hyp_match.group(1).strip() if hyp_match else ""
        hypotheses = [h.strip() for h in re.split(r'\n[-*]|\n\d+\.', hyp_text) if h.strip()]
        
        # Extract difficulty
        diff_match = re.search(r'\*?Difficulty\*?:\s*\[?(low|medium|high)\]?', body, re.IGNORECASE)
        difficulty = diff_match.group(1).lower() if diff_match else 'medium'
        
        # Extract priority
        priority_match = re.search(r'\*?Priority(?:\s*Score)?\*?:\s*\[?(\d+\.?\d*)\]?', body, re.IGNORECASE)
        priority = float(priority_match.group(1)) if priority_match else 0.5
        if priority > 1:
            priority = priority / 10  # Handle 8.5 -> 0.85 format
        
        gaps.append(ResearchGap(
            title=title.strip(),
            description=description,
            gap_type=_normalize_gap_type(gap_type),
            supporting_evidence=evidence[:5],
            supporting_citations=_extract_citation_numbers(evidence),
            potential_hypotheses=hypotheses[:5],
            difficulty_level=difficulty,
            priority_score=min(priority, 1.0),
        ))
    
    return gaps


def _create_fallback_gap(content: str, query: str) -> ResearchGap:
    """Create a fallback combined gap when parsing fails."""
    return ResearchGap(
        title=f"Research Gaps for: {query}",
        description=content[:5000] if len(content) > 5000 else content,
        gap_type="combined",
        supporting_evidence=[],
        supporting_citations=[],
        potential_hypotheses=[],
        difficulty_level="medium",
        priority_score=0.7,
    )


# =============================================================================
# CITATION EXTRACTION HELPER
# =============================================================================

def extract_citations_from_results(raw_data: str, source: str) -> list[Citation]:
    """
    Extract structured citations from raw API results.
    
    Args:
        raw_data: Raw string output from API tools
        source: Source API name
        
    Returns:
        List of Citation objects
    """
    citations = []
    
    # Parse the formatted paper output
    # Format: **N. Title**\n   Authors: ...\n   Year: ...\n   etc.
    paper_blocks = re.split(r'---\n\*\*\d+\.', raw_data)
    
    for block in paper_blocks[1:]:  # Skip header
        try:
            # Extract title
            title_match = re.search(r'^([^*]+)\*\*', block)
            title = title_match.group(1).strip() if title_match else "Unknown Title"
            
            # Extract authors
            authors_match = re.search(r'Authors?:\s*([^\n]+)', block)
            authors_str = authors_match.group(1).strip() if authors_match else ""
            authors = [a.strip() for a in authors_str.split(',') if a.strip()]
            
            # Extract year
            year_match = re.search(r'Year:\s*(\d{4})', block)
            year = int(year_match.group(1)) if year_match else None
            
            # Extract venue
            venue_match = re.search(r'Venue:\s*([^\n]+)', block)
            venue = venue_match.group(1).strip() if venue_match else None
            
            # Extract citations
            cite_match = re.search(r'Citations?:\s*(\d+)', block)
            citation_count = int(cite_match.group(1)) if cite_match else None
            
            # Extract ID
            id_match = re.search(r'ID:\s*([^\n]+)', block)
            paper_id = id_match.group(1).strip() if id_match else ""
            
            # Extract abstract
            abstract_match = re.search(r'Abstract:\s*([^\n]+(?:\n[^\n]+)*?)(?=\s*Source:|$)', block)
            abstract = abstract_match.group(1).strip() if abstract_match else None
            
            if title and title != "Unknown Title":
                citations.append(Citation(
                    id=paper_id,
                    title=title,
                    authors=authors[:10],  # Limit authors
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


def deduplicate_citations(citations: list[Citation]) -> list[Citation]:
    """Remove duplicate citations based on title similarity."""
    seen_titles = set()
    unique = []
    
    for c in citations:
        # Normalize title for comparison
        normalized = c.title.lower().strip()
        normalized = re.sub(r'[^\w\s]', '', normalized)
        
        if normalized not in seen_titles:
            seen_titles.add(normalized)
            unique.append(c)
    
    return unique


# =============================================================================
# NODE FUNCTIONS
# =============================================================================

def analyze_topic(state: AgentState) -> dict:
    """
    Node 1: Analyze the research topic to determine optimal search strategy.
    
    This intelligent node assesses the topic's complexity, scope, and 
    interdisciplinary nature to determine:
    - How many search queries to generate (3-15)
    - How many papers to fetch per source
    - What dimensions to search across
    - What types of gaps to expect
    
    This ensures the search depth matches the topic's requirements.
    """
    model = get_model(with_tools=False)
    
    messages = [
        SystemMessage(content=TOPIC_ANALYZER_PROMPT),
        HumanMessage(content=f"""Analyze this research topic and recommend a search strategy:

**Research Topic:** {state['user_query']}

Provide a comprehensive analysis including:
1. Topic characteristics (complexity, literature size, maturity, interdisciplinary score)
2. Recommended query count (integer 3-15)
3. Recommended papers per source
4. Search dimensions to cover
5. Related fields to include
6. Key terms and synonyms
7. Focus areas for gap analysis
8. Expected gap types

Be thorough - this analysis will guide the entire research process."""),
    ]
    
    response = model.invoke(messages)
    
    # Parse the response to extract key parameters
    content = response.content.lower()
    
    # Determine complexity
    if 'interdisciplinary' in content or 'cross-disciplinary' in content:
        complexity = 'interdisciplinary'
        default_queries = 12
    elif 'broad' in content or 'entire field' in content:
        complexity = 'broad'
        default_queries = 10
    elif 'narrow' in content or 'specific' in content:
        complexity = 'narrow'
        default_queries = 5
    else:
        complexity = 'moderate'
        default_queries = 7
    
    # Try to extract recommended query count from response
    import re
    query_count_match = re.search(r'recommend(?:ed)?[:\s]+(\d+)\s*(?:to\s*(\d+))?\s*quer', content)
    if query_count_match:
        recommended_queries = int(query_count_match.group(2) or query_count_match.group(1))
    else:
        # Look for patterns like "8-12 queries" or "10 queries"
        query_pattern = re.search(r'(\d+)(?:\s*-\s*(\d+))?\s*quer', content)
        if query_pattern:
            recommended_queries = int(query_pattern.group(2) or query_pattern.group(1))
        else:
            recommended_queries = default_queries
    
    # Ensure within bounds
    recommended_queries = max(3, min(15, recommended_queries))
    
    # Determine literature size
    if 'vast' in content or '>10000' in content or 'enormous' in content:
        lit_size = 'vast'
        papers_per_source = 35
    elif 'large' in content or '1000' in content:
        lit_size = 'large'
        papers_per_source = 30
    elif 'small' in content or '<100' in content or 'limited' in content:
        lit_size = 'small'
        papers_per_source = 20
    else:
        lit_size = 'medium'
        papers_per_source = 25
    
    # Determine maturity
    if 'emerging' in content or 'recent' in content or 'new field' in content:
        maturity = 'emerging'
    elif 'mature' in content or 'established' in content or 'well-developed' in content:
        maturity = 'mature'
    else:
        maturity = 'developing'
    
    # Extract interdisciplinary score (look for decimal or percentage)
    interdisciplinary_match = re.search(r'interdisciplinary[:\s]+(?:score[:\s]+)?(\d*\.?\d+)', content)
    if interdisciplinary_match:
        interdisciplinary_score = float(interdisciplinary_match.group(1))
        if interdisciplinary_score > 1:
            interdisciplinary_score = interdisciplinary_score / 100
    else:
        interdisciplinary_score = 0.5 if complexity == 'interdisciplinary' else 0.3
    
    # Create topic analysis object
    topic_analysis = TopicAnalysis(
        topic_complexity=complexity,
        estimated_literature_size=lit_size,
        field_maturity=maturity,
        interdisciplinary_score=interdisciplinary_score,
        recommended_query_count=recommended_queries,
        recommended_papers_per_source=papers_per_source,
        search_dimensions=['theoretical', 'applied', 'methodological'],
        related_fields=[],
        key_terms=[],
        focus_areas=[],
        expected_gap_types=['methodological', 'understudied_area', 'emerging_opportunity'],
    )
    
    return {
        "topic_analysis": topic_analysis,
        "messages": [AIMessage(content=f"Topic Analysis Complete:\n"
                               f"- Complexity: {complexity}\n"
                               f"- Literature Size: {lit_size}\n"
                               f"- Maturity: {maturity}\n"
                               f"- Recommended Queries: {recommended_queries}\n"
                               f"- Papers per Source: {papers_per_source}")],
    }


def generate_search_queries(state: AgentState) -> dict:
    """
    Node 2: Generate diverse search queries based on topic analysis.
    
    This node uses the topic analysis to determine how many queries to generate
    and what dimensions to cover. The number of queries is dynamic based on
    the topic's complexity and scope.
    """
    model = get_model(with_tools=False)
    
    # Get topic analysis
    topic_analysis = state.get('topic_analysis')
    
    if topic_analysis:
        query_count = topic_analysis.recommended_query_count
        analysis_context = f"""
## Topic Analysis Results:
- Complexity: {topic_analysis.topic_complexity}
- Literature Size: {topic_analysis.estimated_literature_size}
- Field Maturity: {topic_analysis.field_maturity}
- Interdisciplinary Score: {topic_analysis.interdisciplinary_score}
- Recommended Query Count: {query_count}
- Search Dimensions: {', '.join(topic_analysis.search_dimensions) if topic_analysis.search_dimensions else 'theoretical, applied, methodological'}
"""
    else:
        query_count = 7  # Default fallback
        analysis_context = "No topic analysis available. Generate 7 diverse queries."
    
    messages = [
        SystemMessage(content=QUERY_GENERATOR_PROMPT),
        HumanMessage(content=f"""Research topic/question: {state['user_query']}

{analysis_context}

Generate EXACTLY {query_count} search queries that cover different aspects of this topic.
Ensure diversity across theoretical, methodological, applied, and emerging perspectives."""),
    ]
    
    response = model.invoke(messages)
    
    # Parse the response to extract queries
    queries = []
    for line in response.content.split('\n'):
        line = line.strip()
        if line and (line[0].isdigit() or line.startswith('-') or line.startswith('*')):
            # Remove numbering and clean up
            query = line.lstrip('0123456789.-)*• ').strip()
            # Remove markdown bold/italic
            query = re.sub(r'\*+', '', query)
            # Remove query type labels like "Core:", "Methodological:", etc.
            query = re.sub(r'^[A-Za-z]+:\s*', '', query)
            if query and len(query) > 3:
                queries.append(query)
    
    # Fallback: use the original query if parsing failed
    if not queries:
        queries = [state['user_query']]
    
    return {
        "search_queries": queries,
        "messages": [AIMessage(content=f"Generated {len(queries)} search queries based on topic analysis:\n" + 
                               "\n".join(f"  {i+1}. {q}" for i, q in enumerate(queries)))],
    }


def collect_papers(state: AgentState) -> dict:
    """
    Node 3: Collect papers from multiple APIs using the search queries.
    
    This node invokes the research tools to fetch papers from 3 scholarly APIs:
    - Semantic Scholar (best for CS, citations)
    - arXiv (best for preprints, ML/AI/Physics/biomedical)
    - OpenAlex (best for cross-disciplinary)
    
    The number of queries and papers per source is determined by the topic analysis.
    """
    model = get_model(with_tools=True)
    
    # Get topic analysis for search parameters
    topic_analysis = state.get('topic_analysis')
    if topic_analysis:
        papers_per_source = topic_analysis.recommended_papers_per_source
    else:
        papers_per_source = 25  # Default
    
    # Get all available queries
    all_queries = state['search_queries']
    num_queries = len(all_queries)
    iteration = state['iteration_count']
    
    # Distribute queries across 3 APIs for comprehensive coverage
    # Each API gets a portion of queries to maximize diversity
    queries_per_api = max(2, num_queries // 3)
    
    # Select queries for each API (rotating through queries)
    semantic_queries = all_queries[:queries_per_api]
    arxiv_queries = all_queries[queries_per_api:queries_per_api*2] if num_queries > queries_per_api else all_queries
    openalex_queries = all_queries[queries_per_api*2:] if num_queries > queries_per_api*2 else all_queries[:2]
    
    # Build dynamic search instructions
    search_instructions = f"""Search for academic papers using {num_queries} queries across all 3 APIs.

## Available Queries:
{chr(10).join(f'{i+1}. {q}' for i, q in enumerate(all_queries))}

## Search Strategy (based on topic analysis):
- Papers per source: {papers_per_source}
- Total queries: {num_queries}
- Using 3 scholarly APIs for maximum coverage

## Execute the following searches (USE ALL THREE APIS):

### Semantic Scholar (best for citations, CS papers)
"""
    for i, q in enumerate(semantic_queries[:3]):
        search_instructions += f"- search_semantic_scholar with query=\"{q}\" and limit={papers_per_source}\n"
    
    search_instructions += f"""
### arXiv (FAST! Best for preprints, ML/AI/Physics/Life Sciences)
"""
    for i, q in enumerate(arxiv_queries[:4]):
        search_instructions += f"- search_arxiv with query=\"{q}\" and limit={papers_per_source}\n"
    
    search_instructions += f"""
### OpenAlex (best for cross-disciplinary, metadata, open access)
"""
    for i, q in enumerate(openalex_queries[:3]):
        search_instructions += f"- search_openalex with query=\"{q}\" and limit={papers_per_source}\n"

    search_instructions += """
Execute ALL search tool calls in parallel for maximum speed.
We need comprehensive coverage across foundational work, recent advances, and emerging trends from all 3 APIs."""

    messages = [
        SystemMessage(content=f"""You are a research assistant that collects academic papers using search APIs.

CRITICAL INSTRUCTIONS:
- Use ALL 3 available search tools (Semantic Scholar, arXiv, OpenAlex)
- arXiv covers physics, math, CS, biology (q-bio), and other sciences - USE IT EXTENSIVELY
- Execute MULTIPLE searches per API with different queries for comprehensive coverage
- arXiv is FAST and has cutting-edge preprints - prioritize it
- Execute searches in parallel for speed
- Aim for {papers_per_source * 6}+ papers from diverse sources
- Use the queries exactly as provided"""),
        HumanMessage(content=search_instructions),
    ]
    
    response = model.invoke(messages)
    
    # Store the response with any tool calls
    new_messages = [response]
    
    return {
        "messages": new_messages,
        "iteration_count": state['iteration_count'] + 1,
    }


def execute_tools(state: AgentState) -> dict:
    """
    Node 3: Execute tool calls from the LLM response.
    
    This node processes any tool calls made by the LLM, extracts citations,
    and returns results.
    """
    messages = state['messages']
    last_message = messages[-1]
    
    results = []
    collected = state.get('collected_papers', [])
    all_citations = list(state.get('citations', []))
    
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        for tool_call in last_message.tool_calls:
            tool_name = tool_call['name']
            tool_args = tool_call['args']
            
            if tool_name in TOOLS_BY_NAME:
                tool = TOOLS_BY_NAME[tool_name]
                try:
                    result = tool.invoke(tool_args)
                    results.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "result": result,
                    })
                    # Store raw results for later analysis
                    collected.append({
                        "source": tool_name,
                        "query": tool_args.get("query", ""),
                        "data": result,
                    })
                    
                    # Extract citations from results
                    source_name = tool_name.replace("search_", "").replace("_", " ").title()
                    new_citations = extract_citations_from_results(result, source_name)
                    all_citations.extend(new_citations)
                    
                except Exception as e:
                    results.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "error": str(e),
                    })
        
        # Deduplicate citations
        all_citations = deduplicate_citations(all_citations)
        
        # Format tool results for the LLM
        from langchain_core.messages import ToolMessage
        tool_messages = []
        for i, tool_call in enumerate(last_message.tool_calls):
            if i < len(results):
                content = results[i].get("result", results[i].get("error", "No result"))
                tool_messages.append(
                    ToolMessage(content=str(content), tool_call_id=tool_call['id'])
                )
        
        return {
            "messages": tool_messages,
            "collected_papers": collected,
            "citations": all_citations,
        }
    
    return {"messages": [], "collected_papers": collected, "citations": all_citations}


def conduct_literature_review(state: AgentState) -> dict:
    """
    Node 4: Conduct a structured literature review of collected papers.
    
    This node synthesizes the collected papers into a formal literature review
    identifying themes, methodologies, and trends.
    """
    model = get_model(with_tools=False)
    
    # Compile citation information
    citations = state.get('citations', [])
    
    if not citations:
        # Fallback to raw paper data
        papers_text = "\n\n".join([
            f"Source: {p['source']}\n{p['data'][:2000]}"
            for p in state.get('collected_papers', [])[:10]
        ])
    else:
        # Use structured citations
        papers_text = "\n\n".join([
            f"**{i+1}. {c.title}**\n"
            f"   Authors: {', '.join(c.authors[:3])}{'...' if len(c.authors) > 3 else ''}\n"
            f"   Year: {c.year or 'N/A'}\n"
            f"   Venue: {c.venue or 'N/A'}\n"
            f"   Citations: {c.citation_count or 'N/A'}\n"
            f"   Abstract: {c.abstract[:500] + '...' if c.abstract and len(c.abstract) > 500 else c.abstract or 'N/A'}"
            for i, c in enumerate(citations[:25])  # Top 25 papers
        ])
    
    messages = [
        SystemMessage(content=LITERATURE_REVIEW_PROMPT),
        HumanMessage(content=f"""Research Domain: {state['user_query']}

Analyze these {len(citations)} collected papers and provide a structured literature review:

{papers_text}

Provide a comprehensive literature review covering major themes, methodologies, trends, and research clusters."""),
    ]
    
    response = model.invoke(messages)
    
    # Create literature review object (simplified for now)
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
    """
    Node 5: Analyze collected papers for key information.
    
    This node extracts findings, methods, limitations, and future work
    suggestions from the collected papers.
    """
    model = get_model(with_tools=False)
    
    # Compile collected paper data with citations
    citations = state.get('citations', [])
    
    if citations:
        papers_text = "\n\n".join([
            f"[{i+1}] **{c.title}** ({c.year or 'N/A'})\n"
            f"   Authors: {', '.join(c.authors[:3])}\n"
            f"   Abstract: {c.abstract[:400] + '...' if c.abstract and len(c.abstract) > 400 else c.abstract or 'N/A'}"
            for i, c in enumerate(citations[:20])
        ])
    else:
        papers_text = "\n\n".join([
            f"Source: {p['source']}\nQuery: {p['query']}\n{p['data'][:2000]}"
            for p in state.get('collected_papers', [])[:10]
        ])
    
    if not papers_text:
        return {
            "messages": [AIMessage(content="No papers collected yet.")],
            "paper_analyses": [],
        }
    
    messages = [
        SystemMessage(content=PAPER_ANALYZER_PROMPT),
        HumanMessage(content=f"""Analyze these collected papers:

{papers_text}

Extract key findings, methodologies, limitations, and future work suggestions. Reference papers by their numbers [1], [2], etc."""),
    ]
    
    response = model.invoke(messages)
    
    # For now, store the analysis as text (could be structured in future)
    analyses = [
        PaperSummary(
            id="analysis_summary",
            title="Combined Paper Analysis",
            abstract=None,
            key_findings=response.content[:3000],
        )
    ]
    
    return {
        "messages": [response],
        "paper_analyses": analyses,
    }


def identify_gaps(state: AgentState) -> dict:
    """
    Node 6: Identify research gaps from the analyzed literature.
    
    This node uses the LLM to identify ALL significant gaps including:
    - Unanswered questions
    - Methodological gaps
    - Understudied areas
    - Contradictions
    - Emerging opportunities
    - Scale & generalization gaps
    - Reproducibility issues
    - Theoretical gaps
    
    No artificial limit on number of gaps - identifies all significant ones.
    """
    model = get_model(with_tools=False)
    
    # Compile analysis data
    analyses = state.get('paper_analyses', [])
    analysis_text = "\n".join([
        a.key_findings or "" for a in analyses
    ])
    
    # Get literature review
    lit_review = state.get('literature_review')
    review_text = lit_review.overview if lit_review else ""
    
    # Get citations for reference - include more papers
    citations = state.get('citations', [])
    citations_list = "\n".join([
        f"[{i+1}] {c.title} ({c.year or 'N/A'}) - {', '.join(c.authors[:2])}"
        f"\n    Abstract: {c.abstract[:200] + '...' if c.abstract and len(c.abstract) > 200 else c.abstract or 'N/A'}"
        for i, c in enumerate(citations[:35])  # Include more papers for reference
    ])
    
    num_papers = len(citations)
    
    messages = [
        SystemMessage(content=GAP_IDENTIFIER_PROMPT),
        HumanMessage(content=f"""Based on this comprehensive research analysis of {num_papers} papers:

## Research Domain
{state['user_query']}

## Literature Review Summary
{review_text}

## Detailed Paper Analysis
{analysis_text}

## All Papers Analyzed (use [n] to cite)
{citations_list}

---

TASK: Conduct a THOROUGH gap analysis. 

DO NOT limit to just 5 gaps - identify ALL significant research gaps revealed by this literature (typically 7-15 gaps for a comprehensive analysis).

For EACH gap, provide:
1. **Title** - Specific and descriptive
2. **Type** - (unanswered_question, methodological, understudied_area, contradiction, emerging_opportunity, scale_gap, reproducibility, theoretical)
3. **Detailed Description** - 3-5 paragraphs explaining the gap thoroughly
4. **Supporting Evidence** - Cite specific papers [1], [2] and explain how they reveal this gap
5. **Research Hypotheses** - 2-4 specific, testable hypotheses
6. **Suggested Methodology** - How to address this gap
7. **Expected Impact** - Contribution to the field
8. **Difficulty** - low/medium/high with justification
9. **Priority Score** - 0-1 with justification

Be comprehensive and thorough. Each gap should be detailed enough to serve as a starting point for a research project.

IMPORTANT: Return your analysis as valid JSON following the format specified in the system prompt."""),
    ]
    
    response = model.invoke(messages)
    
    # Parse individual gaps from response using the new parser
    gaps = parse_gaps_from_response(response.content, state['user_query'])
    
    # Log the number of gaps found
    print(f"[identify_gaps] Parsed {len(gaps)} individual research gaps")
    for i, gap in enumerate(gaps, 1):
        print(f"  - Gap {i}: {gap.title[:60]}... (type: {gap.gap_type}, priority: {gap.priority_score})")
    
    return {
        "messages": [response],
        "identified_gaps": gaps,
    }


def recommend_papers(state: AgentState) -> dict:
    """
    Node 7: Generate paper recommendations for each identified research gap.
    
    This node analyzes the gaps and suggests relevant papers, methodologies,
    key researchers, and resources for addressing each gap.
    """
    model = get_model(with_tools=False)
    
    # Get identified gaps
    gaps = state.get('identified_gaps', [])
    if not gaps:
        return {"gap_recommendations": [], "messages": [AIMessage(content="No gaps to generate recommendations for.")]}
    
    # Get citations for reference
    citations = state.get('citations', [])
    citations_context = "\n".join([
        f"[{i+1}] **{c.title}** ({c.year or 'N/A'})\n"
        f"   Authors: {', '.join(c.authors[:3])}\n"
        f"   Abstract: {c.abstract[:300] + '...' if c.abstract and len(c.abstract) > 300 else c.abstract or 'N/A'}"
        for i, c in enumerate(citations[:35])
    ])
    
    # Format gaps for analysis
    gaps_context = "\n\n".join([
        f"## Gap {i+1}: {g.title}\n"
        f"Type: {g.gap_type}\n"
        f"Description: {g.description[:500]}..."
        for i, g in enumerate(gaps[:10])
    ])
    
    messages = [
        SystemMessage(content=PAPER_RECOMMENDER_PROMPT),
        HumanMessage(content=f"""## Research Domain
{state['user_query']}

## Identified Research Gaps
{gaps_context}

## Available Papers (cite using [n])
{citations_context}

---

For each gap listed above, provide:
1. 3-5 recommended papers from the list that are most relevant
2. Suggested methodological approaches
3. Key researchers to follow
4. Related datasets or resources

Be specific and actionable. Reference papers using [n] notation."""),
    ]
    
    response = model.invoke(messages)
    
    # Create recommendation objects for each gap
    recommendations = []
    for i, gap in enumerate(gaps[:10]):
        # Extract papers mentioned for this gap from response
        # This is a simplified extraction - in production, use more sophisticated parsing
        rec = GapRecommendation(
            gap_title=gap.title,
            recommended_papers=[],  # Would parse from response
            suggested_approaches=[],
            key_researchers=[],
            related_datasets=[],
        )
        recommendations.append(rec)
    
    return {
        "gap_recommendations": recommendations,
        "messages": [response],
    }


def generate_report(state: AgentState) -> dict:
    """
    Node 8: Generate the final structured report with citations.
    
    This node compiles all findings into a comprehensive, actionable report
    with full references and literature review.
    """
    model = get_model(with_tools=False)
    
    # Compile all data for the report
    gaps = state.get('identified_gaps', [])
    gaps_text = "\n".join([g.description for g in gaps])
    
    # Get literature review
    lit_review = state.get('literature_review')
    review_text = lit_review.overview if lit_review else "No literature review available."
    
    # Get citations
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
    
    # Format detailed citations list for the prompt (include more papers)
    citations_detailed = "\n".join([
        f"[{i+1}] {c.title} ({c.year or 'N/A'})\n"
        f"    Authors: {', '.join(c.authors[:3])}\n"
        f"    Venue: {c.venue or 'N/A'}\n"
        f"    Citations: {c.citation_count or 'N/A'}\n"
        f"    Source: {c.source_api}"
        for i, c in enumerate(citations[:40])  # Include more papers
    ])
    
    messages = [
        SystemMessage(content=REPORT_GENERATOR_PROMPT),
        HumanMessage(content=f"""Generate a COMPREHENSIVE research gap report. This should be a detailed, publication-quality analysis.

## Research Domain
{state['user_query']}

## Analysis Scope
- **Papers Analyzed**: {num_papers}
- **Year Range**: {year_range}
- **Sources**: {sources_str}
- **Search Queries**: {queries}

## All Available Citations (use [n] to reference throughout)
{citations_detailed}

## Literature Review Summary
{review_text}

## Identified Gaps Analysis (INCLUDE ALL OF THESE IN FULL DETAIL)
{gaps_text}

---

CRITICAL INSTRUCTIONS:
1. Create a THOROUGH report following the exact structure in your system prompt
2. Include ALL identified gaps with FULL details (3-5 paragraphs each)
3. Use [1], [2], etc. citations THROUGHOUT the report
4. Each gap should have: detailed description, supporting evidence, hypotheses, methodology, impact
5. Make this suitable for academic planning or grant proposals
6. The References section will be auto-appended - focus on the content

Generate the complete report now."""),
    ]
    
    response = model.invoke(messages)
    
    # Generate comprehensive references section
    references_section = "\n\n---\n\n## References\n\n"
    references_section += f"*Analysis based on {len(citations)} papers from Semantic Scholar, arXiv, and OpenAlex*\n"
    references_section += f"*Publication years: {year_range}*\n\n"
    
    for i, c in enumerate(citations[:40]):  # Include more citations
        references_section += c.to_reference_entry(i + 1) + "\n\n"
    
    # Combine report with references
    full_report = response.content + references_section
    
    return {
        "messages": [response],
        "final_report": full_report,
    }


def ask_followup(state: AgentState, question: str) -> dict:
    """
    Answer a follow-up question about the research analysis.
    
    This function uses the collected papers, literature review, and identified
    gaps to provide citation-backed answers to user questions.
    
    Args:
        state: The current agent state with all analysis data
        question: The user's follow-up question
        
    Returns:
        Updated state with the new question and answer
    """
    model = get_model(with_tools=False)
    
    # Get citations for context
    citations = state.get('citations', [])
    citations_context = "\n".join([
        f"[{i+1}] **{c.title}** ({c.year or 'N/A'})\n"
        f"   Authors: {', '.join(c.authors[:3])}\n"
        f"   Abstract: {c.abstract[:300] + '...' if c.abstract and len(c.abstract) > 300 else c.abstract or 'N/A'}"
        for i, c in enumerate(citations[:30])
    ])
    
    # Get literature review
    lit_review = state.get('literature_review')
    review_context = lit_review.overview if lit_review else "No literature review available."
    
    # Get identified gaps
    gaps = state.get('identified_gaps', [])
    gaps_context = "\n\n".join([
        f"**Gap: {g.title}**\n{g.description[:500]}..." 
        for g in gaps[:10]
    ]) if gaps else "No gaps identified yet."
    
    # Get previous Q&A for context
    prev_qa = state.get('followup_answers', [])
    prev_qa_context = ""
    if prev_qa:
        prev_qa_context = "\n\n## Previous Q&A:\n" + "\n".join([
            f"Q: {qa.question}\nA: {qa.answer[:200]}..."
            for qa in prev_qa[-3:]  # Last 3 Q&A pairs
        ])
    
    messages = [
        SystemMessage(content=FOLLOWUP_QA_PROMPT),
        HumanMessage(content=f"""## Research Domain
{state['user_query']}

## Literature Review Summary
{review_context}

## Analyzed Papers (cite using [n])
{citations_context}

## Identified Research Gaps
{gaps_context}
{prev_qa_context}

---

## User Question:
{question}

Please provide a comprehensive, citation-backed answer to this question."""),
    ]
    
    response = model.invoke(messages)
    
    # Extract citation indices used in the answer
    import re
    citation_matches = re.findall(r'\[(\d+)\]', response.content)
    citations_used = list(set([int(m) for m in citation_matches if int(m) <= len(citations)]))
    
    # Create the answer object
    answer = FollowupAnswer(
        question=question,
        answer=response.content,
        citations_used=citations_used,
        confidence=0.85,
        related_gaps=[g.title for g in gaps[:3]] if gaps else [],
    )
    
    # Create the question object
    from datetime import datetime
    q_obj = FollowupQuestion(
        question=question,
        timestamp=datetime.now().isoformat(),
    )
    
    # Update state
    current_questions = list(state.get('followup_questions', []))
    current_answers = list(state.get('followup_answers', []))
    
    return {
        "followup_questions": current_questions + [q_obj],
        "followup_answers": current_answers + [answer],
        "messages": [response],
    }


# =============================================================================
# CONDITIONAL EDGE FUNCTIONS
# =============================================================================

def should_continue_collecting(state: AgentState) -> Literal["execute_tools", "conduct_literature_review"]:
    """
    Determine whether to execute more tool calls or proceed to literature review.
    """
    messages = state['messages']
    if not messages:
        return "conduct_literature_review"
    
    last_message = messages[-1]
    
    # Check if there are tool calls to execute
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        if state['iteration_count'] < state['max_iterations']:
            return "execute_tools"
    
    return "conduct_literature_review"


def should_iterate_search(state: AgentState) -> Literal["collect_papers", "identify_gaps"]:
    """
    Determine whether to do another round of paper collection or proceed to gap identification.
    """
    citations = state.get('citations', [])
    if state['iteration_count'] < state['max_iterations'] and len(citations) < 10:
        return "collect_papers"
    return "identify_gaps"


# =============================================================================
# GRAPH CONSTRUCTION
# =============================================================================

def build_research_gap_agent() -> StateGraph:
    """
    Build and compile the Research Gap Finding Agent graph.
    
    Graph Structure (9 Nodes):
    ==========================
    
    START 
      │
      ▼
    ┌─────────────────────────┐
    │     analyze_topic        │  ← Determines search depth
    └─────────────────────────┘
      │
      ▼
    ┌─────────────────────────┐
    │  generate_search_queries │  ← Dynamic query count (3-15)
    └─────────────────────────┘
      │
      ▼
    ┌─────────────────────────┐
    │     collect_papers       │◄───────────────┐
    └─────────────────────────┘                │
      │                                         │
      ▼ (conditional)                           │
    ┌─────────────────────────┐                │
    │     execute_tools        │────────────────┘
    └─────────────────────────┘
      │
      ▼
    ┌─────────────────────────┐
    │ conduct_literature_review│
    └─────────────────────────┘
      │
      ▼
    ┌─────────────────────────┐
    │     analyze_papers       │
    └─────────────────────────┘
      │
      ▼ (conditional)
    ┌─────────────────────────┐
    │     identify_gaps        │  ← No limit (7-15+ gaps)
    └─────────────────────────┘
      │
      ▼
    ┌─────────────────────────┐
    │   recommend_papers       │  ← NEW: Paper recommendations per gap
    └─────────────────────────┘
      │
      ▼
    ┌─────────────────────────┐
    │    generate_report       │
    └─────────────────────────┘
      │
      ▼
    END
    
    Returns:
        Compiled StateGraph agent
    """
    # Create the graph with our state schema
    workflow = StateGraph(AgentState)
    
    # Add nodes (9 total)
    workflow.add_node("analyze_topic", analyze_topic)  # Node 1: Analyze topic depth
    workflow.add_node("generate_search_queries", generate_search_queries)  # Node 2
    workflow.add_node("collect_papers", collect_papers)  # Node 3
    workflow.add_node("execute_tools", execute_tools)  # Node 4
    workflow.add_node("conduct_literature_review", conduct_literature_review)  # Node 5
    workflow.add_node("analyze_papers", analyze_papers)  # Node 6
    workflow.add_node("identify_gaps", identify_gaps)  # Node 7
    workflow.add_node("recommend_papers", recommend_papers)  # Node 8: NEW
    workflow.add_node("generate_report", generate_report)  # Node 9
    
    # Add edges
    # Start with topic analysis
    workflow.add_edge(START, "analyze_topic")
    workflow.add_edge("analyze_topic", "generate_search_queries")
    workflow.add_edge("generate_search_queries", "collect_papers")
    
    # Conditional edge: after collect_papers, either execute tools or proceed to literature review
    workflow.add_conditional_edges(
        "collect_papers",
        should_continue_collecting,
        {
            "execute_tools": "execute_tools",
            "conduct_literature_review": "conduct_literature_review",
        }
    )
    
    # After tool execution, go back to check for more tools or proceed
    workflow.add_conditional_edges(
        "execute_tools",
        should_continue_collecting,
        {
            "execute_tools": "collect_papers",
            "conduct_literature_review": "conduct_literature_review",
        }
    )
    
    # Literature review flows to analysis
    workflow.add_edge("conduct_literature_review", "analyze_papers")
    
    # After analysis, check if we need more papers or can identify gaps
    workflow.add_conditional_edges(
        "analyze_papers",
        should_iterate_search,
        {
            "collect_papers": "collect_papers",
            "identify_gaps": "identify_gaps",
        }
    )
    
    # Linear flow: gaps → recommendations → report
    workflow.add_edge("identify_gaps", "recommend_papers")
    workflow.add_edge("recommend_papers", "generate_report")
    workflow.add_edge("generate_report", END)
    
    # Compile the graph
    return workflow.compile()


# =============================================================================
# AGENT INTERFACE
# =============================================================================

class ResearchGapAgent:
    """
    High-level interface for the Research Gap Finding Agent.
    
    Usage:
        agent = ResearchGapAgent()
        result = agent.find_gaps("machine learning for drug discovery")
        print(result.final_report)
    """
    
    def __init__(self, max_iterations: int = 3):
        """Initialize the agent with configuration."""
        self.max_iterations = max_iterations
        self.graph = build_research_gap_agent()
    
    def find_gaps(self, research_query: str, verbose: bool = True) -> AgentState:
        """
        Find research gaps for a given research domain or question.
        
        Args:
            research_query: The research topic, domain, or question to analyze
            verbose: Whether to print progress updates
            
        Returns:
            Final AgentState containing all collected data and the final report
        """
        # Create initial state
        initial_state = create_initial_state(
            user_query=research_query,
            max_iterations=self.max_iterations,
        )
        
        if verbose:
            print(f"\n🔬 Starting Research Gap Analysis")
            print(f"   Topic: {research_query}")
            print(f"   Max iterations: {self.max_iterations}")
            print("-" * 50)
        
        # Run the graph
        final_state = None
        for event in self.graph.stream(initial_state, stream_mode="values"):
            final_state = event
            if verbose:
                # Print progress
                if event.get('topic_analysis') and not event.get('search_queries'):
                    ta = event['topic_analysis']
                    print(f"\n🔍 Topic Analysis Complete:")
                    print(f"   • Complexity: {ta.topic_complexity}")
                    print(f"   • Literature Size: {ta.estimated_literature_size}")
                    print(f"   • Recommended Queries: {ta.recommended_query_count}")
                if event.get('search_queries'):
                    print(f"\n📋 Generated {len(event['search_queries'])} search queries (dynamic based on topic)")
                if event.get('citations'):
                    print(f"📚 Collected {len(event['citations'])} unique papers")
                if event.get('literature_review'):
                    print(f"📖 Literature review completed")
                if event.get('identified_gaps'):
                    print(f"🎯 Identified research gaps")
                if event.get('final_report'):
                    print(f"\n✅ Report generated with full citations!")
        
        return final_state
    
    def get_report(self, state: AgentState) -> str:
        """Extract the final report from the agent state."""
        return state.get('final_report', "No report generated.")
    
    def get_gaps(self, state: AgentState) -> list[ResearchGap]:
        """Extract identified research gaps from the agent state."""
        return state.get('identified_gaps', [])
    
    def get_citations(self, state: AgentState) -> list[Citation]:
        """Extract all citations from the agent state."""
        return state.get('citations', [])


# Allow running as a module
if __name__ == "__main__":
    # Example usage
    agent = ResearchGapAgent(max_iterations=2)
    result = agent.find_gaps("transformer architectures for scientific text understanding")
    print("\n" + "=" * 60)
    print("FINAL REPORT")
    print("=" * 60)
    print(agent.get_report(result))
