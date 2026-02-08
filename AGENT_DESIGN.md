# Research Gap Finding Agent - Design Document

## Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [State Schema](#state-schema)
4. [Graph Structure](#graph-structure)
5. [Node Descriptions](#node-descriptions)
6. [Citation & Literature Review System](#citation--literature-review-system)
7. [Tools & APIs](#tools--apis)
8. [Design Decisions & Rationale](#design-decisions--rationale)
9. [Assumptions](#assumptions)
10. [Future Improvements](#future-improvements)

---

## Overview

The Research Gap Finding Agent is an AI-powered system built using LangGraph that automatically:
1. Takes a user-specified research domain or question
2. Searches multiple free scholarly APIs for relevant papers
3. Analyzes the collected literature for patterns and gaps
4. Identifies under-explored or emerging research opportunities
5. Produces a structured report with actionable research directions

### Key Technologies
- **LangGraph**: For orchestrating the multi-step agent workflow
- **LangChain**: For LLM integration and tool management
- **Semantic Scholar API**: Primary source for paper metadata and citations
- **OpenAlex API**: Additional paper discovery with abstract reconstruction
- **arXiv API**: Preprints and cutting-edge research

---

## Architecture

### High-Level Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INPUT                                │
│              "machine learning for drug discovery"               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    QUERY GENERATION                              │
│  Transform user topic → multiple search queries                  │
│  - Foundational papers                                           │
│  - Recent advances                                               │
│  - Review papers                                                 │
│  - Limitations/challenges                                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PAPER COLLECTION                              │
│  Multi-source search using:                                      │
│  - Semantic Scholar (primary)                                    │
│  - OpenAlex (supplementary)                                      │
│  - arXiv (preprints)                                             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PAPER ANALYSIS                                │
│  Extract from each paper:                                        │
│  - Key findings & contributions                                  │
│  - Methodology                                                   │
│  - Stated limitations                                            │
│  - Future work suggestions                                       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    GAP IDENTIFICATION                            │
│  Identify gap types:                                             │
│  - Unanswered questions                                          │
│  - Methodological gaps                                           │
│  - Understudied areas                                            │
│  - Contradictions                                                │
│  - Emerging opportunities                                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    REPORT GENERATION                             │
│  Structured output with:                                         │
│  - Executive summary                                             │
│  - Research landscape overview                                   │
│  - Detailed gap descriptions                                     │
│  - Potential hypotheses                                          │
│  - Prioritized recommendations                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## State Schema

The agent uses a TypedDict-based state that flows through the graph:

```python
class AgentState(TypedDict):
    # Conversation history
    messages: Annotated[list[AnyMessage], operator.add]
    
    # User input
    user_query: str
    
    # Search phase
    search_queries: list[str]
    
    # Collection phase
    collected_papers: list[dict]
    
    # Analysis phase
    paper_analyses: list[PaperSummary]
    
    # Gap identification
    identified_gaps: list[ResearchGap]
    
    # Output
    final_report: Optional[str]
    
    # Control flow
    iteration_count: int
    max_iterations: int
    error: Optional[str]
```

### Key State Fields

| Field | Type | Purpose |
|-------|------|---------|
| `messages` | `list[AnyMessage]` | Accumulates conversation with LLM (uses `operator.add` reducer) |
| `user_query` | `str` | Original research topic/question |
| `search_queries` | `list[str]` | Generated search queries for APIs |
| `collected_papers` | `list[dict]` | Raw paper data from all sources |
| `paper_analyses` | `list[PaperSummary]` | Structured paper analysis |
| `identified_gaps` | `list[ResearchGap]` | Identified research gaps |
| `final_report` | `str` | Final markdown report |
| `iteration_count` | `int` | Current iteration for loop control |

---

## Graph Structure

```
START 
  │
  ▼
┌───────────────────────────┐
│  generate_search_queries  │ ←── Node 1: Query expansion
└───────────────────────────┘
  │
  ▼
┌───────────────────────────┐
│      collect_papers       │ ←── Node 2: Plan API calls
└───────────────────────────┘
  │
  ▼ (conditional edge)
  ├─────────────────────────────────┐
  ▼                                 │
┌───────────────────────────┐       │
│      execute_tools        │ ←─────┘ Node 3: Execute API calls + extract citations
└───────────────────────────┘       │
  │                                 │
  ▼ (conditional edge)              │
  ├─────────────────────────────────┘ (loop if more tools)
  │
  ▼
┌───────────────────────────┐
│ conduct_literature_review │ ←── Node 4: Structured lit review
└───────────────────────────┘
  │
  ▼
┌───────────────────────────┐
│      analyze_papers       │ ←── Node 5: Extract insights
└───────────────────────────┘
  │
  ▼ (conditional edge)
  ├──────────────────────────────┐
  │                              │ (iterate if needed)
  ▼                              │
┌───────────────────────────┐    │
│      identify_gaps        │ ←──┘ Node 6: Find research gaps with citations
└───────────────────────────┘
  │
  ▼
┌───────────────────────────┐
│     generate_report       │ ←── Node 7: Report with full references
└───────────────────────────┘
  │
  ▼
 END
```

### Edge Types

1. **Direct Edges**: Unconditional transitions
   - `START → generate_search_queries`
   - `generate_search_queries → collect_papers`
   - `identify_gaps → generate_report`
   - `generate_report → END`

2. **Conditional Edges**: Decision-based transitions
   - `collect_papers → execute_tools | analyze_papers`
   - `execute_tools → collect_papers | analyze_papers`
   - `analyze_papers → collect_papers | identify_gaps`

---

## Node Descriptions

### Node 1: generate_search_queries

**Purpose**: Transform the user's broad research topic into multiple specific search queries.

**Input**: `user_query`

**Output**: `search_queries` (list of 3-5 queries)

**Reasoning**: Academic APIs work best with specific queries. By generating diverse queries, we can:
- Find foundational/seminal papers
- Discover recent advances
- Locate review papers that synthesize the field
- Find papers discussing limitations (often mention gaps explicitly)

### Node 2: collect_papers

**Purpose**: Use the LLM with tool binding to intelligently search multiple APIs.

**Input**: `search_queries`

**Output**: LLM response with tool calls

**Reasoning**: Rather than naively calling all APIs, we let the LLM decide which APIs and queries to use based on the research domain. This allows adaptive search strategies.

### Node 3: execute_tools

**Purpose**: Execute the actual API calls from tool invocations.

**Input**: Tool calls from LLM

**Output**: `collected_papers` (raw API responses)

**Reasoning**: Separated from Node 2 to follow LangGraph's tool execution pattern and allow for retry logic if API calls fail.

### Node 4: analyze_papers

**Purpose**: Extract structured insights from collected papers.

**Input**: `collected_papers`

**Output**: `paper_analyses` (structured summaries)

**Extracts**:
- Key findings and contributions
- Methodology and approaches
- Stated limitations
- Future work suggestions

**Reasoning**: Papers explicitly mention limitations and future work, which are direct indicators of research gaps. By extracting these systematically, we build a foundation for gap identification.

### Node 5: identify_gaps

**Purpose**: Synthesize paper analyses into concrete research gaps.

**Input**: `paper_analyses`, `collected_papers`

**Output**: `identified_gaps`

**Gap Types Identified**:
1. **Unanswered Questions**: Important questions raised but not addressed
2. **Methodological Gaps**: Missing methods, datasets, or evaluation approaches
3. **Understudied Areas**: Topics with limited research
4. **Contradictions**: Conflicting findings needing resolution
5. **Emerging Opportunities**: New applications or directions

### Node 6: generate_report

**Purpose**: Compile all findings into a comprehensive, actionable report.

**Input**: All state data

**Output**: `final_report` (structured markdown)

**Report Sections**:
1. Executive Summary
2. Research Landscape
3. Identified Research Gaps (detailed)
4. Potential Hypotheses
5. Prioritized Recommendations
6. Methodology Note

---

## Citation & Literature Review System

### Citation Tracking

The agent maintains structured `Citation` objects throughout the analysis pipeline:

```python
class Citation(BaseModel):
    id: str                    # Paper ID from source API
    title: str                 # Paper title
    authors: list[str]         # List of author names
    year: Optional[int]        # Publication year
    venue: Optional[str]       # Journal/conference name
    citation_count: Optional[int]  # Number of citations
    url: Optional[str]         # URL to paper
    abstract: Optional[str]    # Paper abstract
    source_api: str            # API source (Semantic Scholar, OpenAlex, arXiv)
```

### Citation Features

1. **Automatic Extraction**: Citations are automatically extracted from API responses
2. **Deduplication**: Duplicate papers (same title) are automatically removed
3. **Reference Numbering**: Papers are assigned reference numbers [1], [2], etc.
4. **Formatted Output**: Citations are formatted in academic style:
   ```
   [1] Smith, Jones, et al. (2024). **Paper Title**. *Journal Name*. [Cited by: 45]
   ```

### Literature Review Node

A dedicated node conducts structured literature review:

**Inputs:**
- Collected citations with metadata
- Paper abstracts

**Outputs:**
- Research landscape overview
- Major themes identified (3-5 themes)
- Key methodologies catalogued
- Temporal trends analysis
- Identification of influential works
- Research cluster groupings

### Citation Integration

Citations are integrated throughout the report:

| Section | Citation Usage |
|---------|---------------|
| Literature Review | Themes cite supporting papers [1], [9] |
| Research Gaps | Each gap cites evidence papers |
| Recommendations | Priority based on citation patterns |
| References | Full bibliographic entries |

### Example Reference Entry

```markdown
[9] Wei Zhang, Qinggong Wang, Xiangtai Kong, Jiacheng Xiong, Shengkun Ni 
    et al. (18 authors) (2024). **Fine-tuning large language models for 
    chemical text mining**. *Chemical Science*. [Cited by: 45]
```

---

## Tools & APIs

### Search Tools

| Tool | API | Purpose | Rate Limit |
|------|-----|---------|------------|
| `search_semantic_scholar` | Semantic Scholar | Primary paper search | 100/5min (free) |
| `search_openalex` | OpenAlex | Supplementary search | Unlimited (with email) |
| `search_arxiv` | arXiv | Preprints | Reasonable use |

### Analysis Tools

| Tool | API | Purpose |
|------|-----|---------|
| `get_paper_details` | Semantic Scholar | Full paper metadata |
| `get_paper_references` | Semantic Scholar | Papers cited by target |
| `get_paper_citations` | Semantic Scholar | Papers citing target |

### API Selection Rationale

1. **Semantic Scholar**: Best for citation networks, abstracts, and TL;DR summaries
2. **OpenAlex**: 240M+ works, abstracts via inverted index, fully open
3. **arXiv**: Preprints often contain newest methods and most explicit future work sections

---

## Design Decisions & Rationale

### 1. LangGraph over Linear Pipeline

**Decision**: Use LangGraph StateGraph with conditional edges.

**Rationale**: 
- Research analysis often requires iteration (need more papers, need different queries)
- Conditional edges allow the agent to decide when it has enough data
- State persistence enables debugging and resumption

### 2. Multiple APIs over Single Source

**Decision**: Integrate Semantic Scholar, OpenAlex, and arXiv.

**Rationale**:
- Different APIs excel in different areas (citations vs. coverage vs. recency)
- Reduces single point of failure
- Increases paper diversity and coverage

### 3. Typed State over Free-form

**Decision**: Use TypedDict with Pydantic models for gaps.

**Rationale**:
- Type safety catches errors early
- Self-documenting code
- Enables structured gap output

### 4. Tool-based Collection over Direct Calls

**Decision**: Let LLM decide which tools to call via binding.

**Rationale**:
- LLM can adapt search strategy based on topic
- More intelligent query selection
- Follows LangGraph patterns for tool use

### 5. Iteration Limits

**Decision**: Cap iterations at configurable maximum (default 3).

**Rationale**:
- Prevents infinite loops
- Controls API usage costs
- 2-3 iterations typically sufficient for comprehensive coverage

---

## Assumptions

1. **API Availability**: Free APIs remain available and functional
2. **Abstract Quality**: Abstracts contain enough information for gap identification
3. **LLM Capability**: Model can accurately identify research gaps from text
4. **Query Quality**: Generated queries effectively capture research domain
5. **Language**: Papers are primarily in English
6. **Recency**: Recent papers (last 5-10 years) are most relevant for gaps

---

## Future Improvements

### Short-term
1. **PDF Analysis**: Download and analyze full papers for deeper insights
2. **Citation Network Analysis**: Identify highly-cited papers automatically
3. **Caching**: Cache API responses to reduce redundant calls
4. **Structured Gap Parsing**: Better extraction of individual gaps from LLM output

### Medium-term
1. **Human-in-the-Loop**: Allow user to guide search direction mid-flow
2. **Memory/Persistence**: Save sessions for iterative refinement
3. **Multi-domain Bridging**: Find gaps at intersections of fields
4. **Trend Analysis**: Identify emerging vs. declining research areas

### Long-term
1. **Hypothesis Generation**: AI-generated testable hypotheses
2. **Methodology Suggestion**: Recommend specific methods for gaps
3. **Collaboration Network**: Identify potential collaborators for each gap
4. **Automated Literature Review**: Generate full lit review sections

---

## Conclusion

This agent demonstrates a principled approach to automated research gap finding using LangGraph. The modular design allows for easy extension, while the multi-source API integration ensures comprehensive literature coverage. The typed state and clear node separation make the system maintainable and debuggable.

The key insight is that research gaps are often explicitly mentioned in papers (in limitations and future work sections), making them amenable to automated extraction when combined with synthesis capabilities of modern LLMs.
