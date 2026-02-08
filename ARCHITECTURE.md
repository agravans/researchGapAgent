# Research Gap Finding Agent - Complete Architecture Documentation

## Table of Contents

1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [State Schema](#3-state-schema)
4. [Graph Structure](#4-graph-structure)
5. [Node Specifications](#5-node-specifications)
6. [Edge Definitions](#6-edge-definitions)
7. [Tool Specifications](#7-tool-specifications)
8. [Data Flow](#8-data-flow)
9. [Prompts & Templates](#9-prompts--templates)
10. [Configuration](#10-configuration)
11. [Future Improvements](#11-future-improvements)

---

## 1. Overview

### 1.1 Purpose

The Research Gap Finding Agent is an intelligent system built on LangGraph that automatically:
- Analyzes research topics to determine optimal search depth
- Collects academic papers from multiple scholarly APIs
- Synthesizes literature into structured reviews
- Identifies research gaps and opportunities
- Generates publication-quality reports with citations

### 1.2 Key Features

| Feature | Description |
|---------|-------------|
| **Dynamic Query Generation** | 3-15 queries based on topic complexity |
| **Multi-API Search** | Parallel searches across Semantic Scholar, arXiv, OpenAlex |
| **Intelligent Topic Analysis** | Determines search strategy based on topic characteristics |
| **Comprehensive Gap Types** | 8 categories of research gaps identified |
| **Citation Tracking** | Full bibliographic information with reference numbers |
| **Publication-Ready Reports** | Structured markdown output with literature review |

### 1.3 Technology Stack

```
┌─────────────────────────────────────────────────────────────┐
│                    User Interface Layer                      │
│  ┌─────────────────┐  ┌─────────────────┐                   │
│  │  Streamlit App  │  │   CLI (main.py) │                   │
│  └────────┬────────┘  └────────┬────────┘                   │
└───────────┼─────────────────────┼───────────────────────────┘
            │                     │
            ▼                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    Agent Orchestration                       │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              LangGraph StateGraph                    │    │
│  │  ┌──────────────────────────────────────────────┐   │    │
│  │  │  8 Nodes │ Conditional Edges │ Tool Binding  │   │    │
│  │  └──────────────────────────────────────────────┘   │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────┐
│                      LLM Layer                               │
│  ┌───────────────────┐  ┌───────────────────┐               │
│  │  OpenAI (GPT-4o)  │  │  Anthropic Claude │               │
│  └───────────────────┘  └───────────────────┘               │
└─────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────┐
│                    External APIs                             │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐         │
│  │   Semantic   │ │    arXiv     │ │   OpenAlex   │         │
│  │   Scholar    │ │    (FAST)    │ │              │         │
│  └──────────────┘ └──────────────┘ └──────────────┘         │
└─────────────────────────────────────────────────────────────┘
```

---

## 2. System Architecture

### 2.1 File Structure

```
sciSpace/
├── agent.py                 # Core LangGraph agent (8 nodes)
├── state.py                 # State schema & Pydantic models
├── main.py                  # CLI entry point
├── app.py                   # Streamlit web interface
├── tools/
│   ├── __init__.py
│   └── api_tools.py         # 6 API tool functions
├── outputs/                 # Generated reports
├── requirements.txt         # Python dependencies
├── .env                     # API keys (not in git)
├── .env.example             # Template for API keys
├── .gitignore
├── README.md                # User documentation
├── AGENT_DESIGN.md          # Design decisions
├── ARCHITECTURE.md          # This file
├── graph_visualization.png  # Visual graph diagram
├── graph_diagram.md         # Mermaid diagram
├── graph_ascii.txt          # ASCII representation
└── visualize_graph.py       # Visualization generator
```

### 2.2 Module Dependencies

```mermaid
graph TD
    A[main.py / app.py] --> B[agent.py]
    B --> C[state.py]
    B --> D[tools/api_tools.py]
    B --> E[LangGraph]
    B --> F[LangChain]
    D --> G[httpx]
    D --> H[External APIs]
```

---

## 3. State Schema

### 3.1 AgentState (TypedDict)

The central state object that flows through all nodes:

```python
class AgentState(TypedDict):
    # Conversation
    messages: Annotated[list[AnyMessage], operator.add]  # Accumulates
    
    # Input
    user_query: str
    
    # Topic Analysis (NEW - determines search depth)
    topic_analysis: Optional[TopicAnalysis]
    
    # Search Phase
    search_queries: list[str]  # Dynamic: 3-15 queries
    
    # Collection Phase
    collected_papers: list[dict]  # Raw API responses
    citations: list[Citation]     # Structured citations
    
    # Analysis Phase
    paper_analyses: list[PaperSummary]
    literature_review: Optional[LiteratureReview]
    
    # Gap Identification
    identified_gaps: list[ResearchGap]  # No limit (7-15+)
    
    # Output
    final_report: Optional[str]
    
    # Control Flow
    iteration_count: int
    max_iterations: int
    error: Optional[str]
```

### 3.2 Pydantic Models

#### TopicAnalysis (NEW)

```python
class TopicAnalysis(BaseModel):
    # Topic Characteristics
    topic_complexity: str       # 'narrow', 'moderate', 'broad', 'interdisciplinary'
    estimated_literature_size: str  # 'small', 'medium', 'large', 'vast'
    field_maturity: str         # 'emerging', 'developing', 'mature'
    interdisciplinary_score: float  # 0.0 - 1.0
    
    # Search Strategy
    recommended_query_count: int     # 3-15 based on complexity
    recommended_papers_per_source: int
    search_dimensions: list[str]     # ['theoretical', 'applied', 'methodological']
    related_fields: list[str]
    key_terms: list[str]
    
    # Analysis Guidance
    focus_areas: list[str]
    expected_gap_types: list[str]
```

#### Citation

```python
class Citation(BaseModel):
    id: str
    title: str
    authors: list[str]
    year: Optional[int]
    venue: Optional[str]
    citation_count: Optional[int]
    url: Optional[str]
    abstract: Optional[str]
    source_api: str  # 'Semantic Scholar', 'arXiv', 'OpenAlex'
    
    def to_citation_string() -> str
    def to_reference_entry(index: int) -> str
```

#### ResearchGap

```python
class ResearchGap(BaseModel):
    title: str
    description: str  # 3-5 paragraphs
    gap_type: str     # 8 types supported
    supporting_evidence: list[str]
    supporting_citations: list[int]
    potential_hypotheses: list[str]
    difficulty_level: str  # 'low', 'medium', 'high'
    priority_score: float  # 0.0 - 1.0
```

#### LiteratureReview

```python
class LiteratureReview(BaseModel):
    overview: str
    major_themes: list[str]
    key_methodologies: list[str]
    temporal_trends: Optional[str]
    influential_works: list[str]
    research_clusters: list[str]
```

---

## 4. Graph Structure

### 4.1 Visual Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         RESEARCH GAP FINDING AGENT                       │
│                              LangGraph Flow                              │
└─────────────────────────────────────────────────────────────────────────┘

                                 ┌──────────┐
                                 │  START   │
                                 └────┬─────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────┐
                    │      1. analyze_topic           │
                    │  ───────────────────────────    │
                    │  • Determines topic complexity  │
                    │  • Sets query count (3-15)      │
                    │  • Recommends papers/source     │
                    │  • Identifies search dimensions │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │  2. generate_search_queries     │
                    │  ───────────────────────────    │
                    │  • Creates N queries (dynamic)  │
                    │  • Covers multiple dimensions   │
                    │  • Optimized for APIs           │
                    └────────────────┬────────────────┘
                                     │
                                     ▼
                    ┌─────────────────────────────────┐
                    │      3. collect_papers          │◄────────────────┐
                    │  ───────────────────────────    │                 │
                    │  • Distributes queries to APIs  │                 │
                    │  • Semantic Scholar (30 papers) │                 │
                    │  • arXiv x2 (25+20 papers)      │                 │
                    │  • OpenAlex (25 papers)         │                 │
                    └────────────────┬────────────────┘                 │
                                     │                                  │
                                     ▼                                  │
                           ┌─────────────────┐                          │
                           │ has tool_calls? │                          │
                           └────────┬────────┘                          │
                               yes/ │ \no                               │
                                  / │  \                                │
                                 /  │   \                               │
                                ▼   │    ▼                              │
              ┌─────────────────────┴────────┐                          │
              │       4. execute_tools       │                          │
              │  ───────────────────────     │                          │
              │  • Runs API calls            │                          │
              │  • Extracts citations        │                          │
              │  • Deduplicates by title     │──────────────────────────┘
              └──────────────┬───────────────┘      (loop if more tools)
                             │
                             │ (when done)
                             ▼
              ┌─────────────────────────────────┐
              │  5. conduct_literature_review   │
              │  ───────────────────────────    │
              │  • Synthesizes all papers       │
              │  • Identifies major themes      │
              │  • Maps methodologies           │
              │  • Analyzes temporal trends     │
              └────────────────┬────────────────┘
                               │
                               ▼
              ┌─────────────────────────────────┐
              │      6. analyze_papers          │
              │  ───────────────────────────    │
              │  • Extracts key findings        │
              │  • Documents methods            │
              │  • Notes limitations            │
              │  • Captures future work         │
              └────────────────┬────────────────┘
                               │
                               ▼
                    ┌────────────────────┐
                    │  enough papers?    │
                    └─────────┬──────────┘
                         yes/ │ \no
                            / │  \
                           /  │   \─────────────────────┐
                          ▼   │                         │
              ┌─────────────────────────────────┐       │
              │      7. identify_gaps           │       │
              │  ───────────────────────────    │       │
              │  Gap Types (8 categories):      │       │
              │  • Unanswered questions         │       │
              │  • Methodological gaps          │       │
              │  • Understudied areas           │       │
              │  • Contradictions               │       │
              │  • Emerging opportunities       │       │
              │  • Scale & generalization       │       │
              │  • Reproducibility issues       │       │
              │  • Theoretical gaps             │       │
              │                                 │       │
              │  NO LIMIT (typically 7-15+)     │       │
              │  Each: 3-5 paragraphs detail    │       │
              └────────────────┬────────────────┘       │
                               │                        │
                               ▼                        │
              ┌─────────────────────────────────┐       │
              │      8. generate_report         │       │
              │  ───────────────────────────    │       │
              │  Sections:                      │       │
              │  1. Executive Summary           │       │
              │  2. Literature Review           │       │
              │  3. All Research Gaps           │       │
              │  4. Research Roadmap            │       │
              │  5. Methodology Note            │       │
              │  6. References (40+)            │       │
              └────────────────┬────────────────┘       │
                               │                        │
                               ▼                        │
                          ┌────────┐                    │
                          │  END   │                    │
                          └────────┘                    │
                                                        │
                               ┌─────────────────────────┘
                               │ (iterate for more papers)
                               ▼
                        Back to collect_papers
```

### 4.2 Mermaid Diagram

```mermaid
graph TD
    START([START]) --> analyze_topic
    analyze_topic --> generate_search_queries
    generate_search_queries --> collect_papers
    collect_papers -->|has tool_calls| execute_tools
    collect_papers -->|no tool_calls| conduct_literature_review
    execute_tools -->|more tools| collect_papers
    execute_tools -->|done| conduct_literature_review
    conduct_literature_review --> analyze_papers
    analyze_papers -->|need more| collect_papers
    analyze_papers -->|enough| identify_gaps
    identify_gaps --> generate_report
    generate_report --> END([END])
```

---

## 5. Node Specifications

### Node 1: analyze_topic

**Purpose**: Intelligently analyze the research topic to determine optimal search strategy

**Input State**:
- `user_query`: Raw research topic from user

**Output State**:
- `topic_analysis`: TopicAnalysis object

**Logic**:
1. Send topic to LLM with TOPIC_ANALYZER_PROMPT
2. Parse response to extract:
   - Complexity level (narrow/moderate/broad/interdisciplinary)
   - Literature size estimate
   - Field maturity
   - Interdisciplinary score
3. Calculate recommended query count:
   - Narrow: 3-5 queries
   - Moderate: 5-8 queries
   - Broad: 8-12 queries
   - Interdisciplinary: 10-15 queries
4. Return TopicAnalysis object

**Prompt Key Points**:
- Assess topic characteristics
- Recommend search dimensions
- Identify related fields
- Suggest focus areas for gap analysis

---

### Node 2: generate_search_queries

**Purpose**: Generate dynamic number of search queries based on topic analysis

**Input State**:
- `user_query`: Research topic
- `topic_analysis`: TopicAnalysis with recommended_query_count

**Output State**:
- `search_queries`: list[str] of length N (from topic_analysis)

**Logic**:
1. Get recommended query count from topic_analysis
2. Generate exactly N queries covering:
   - Core/foundational papers
   - State-of-the-art methods
   - Review papers
   - Methodological approaches
   - Applications
   - Challenges/limitations
   - Interdisciplinary work
   - Emerging trends
   - Benchmarks/datasets
   - Theoretical foundations
3. Parse LLM response to extract queries
4. Return query list

---

### Node 3: collect_papers

**Purpose**: Plan and initiate paper collection from multiple APIs

**Input State**:
- `search_queries`: list of search queries
- `topic_analysis`: For papers_per_source recommendation

**Output State**:
- `messages`: With tool calls for execution
- `iteration_count`: Incremented

**Logic**:
1. Distribute queries across APIs:
   - Semantic Scholar: First batch
   - arXiv: Second batch (FAST)
   - OpenAlex: Third batch
2. Build search instructions with limits
3. Invoke LLM with tools to plan searches
4. Return response with tool calls

---

### Node 4: execute_tools

**Purpose**: Execute API tool calls and extract citations

**Input State**:
- `messages`: With pending tool calls
- `citations`: Existing citations

**Output State**:
- `messages`: Tool results
- `collected_papers`: Raw results
- `citations`: Updated and deduplicated

**Logic**:
1. Check last message for tool_calls
2. For each tool call:
   - Extract tool name and args
   - Execute tool function
   - Capture result
3. Extract citations from results using regex
4. Deduplicate citations by normalized title
5. Return updated state

---

### Node 5: conduct_literature_review

**Purpose**: Synthesize collected papers into structured review

**Input State**:
- `citations`: All collected papers
- `user_query`: Research topic

**Output State**:
- `literature_review`: LiteratureReview object

**Logic**:
1. Compile citation information (top 25 papers)
2. Send to LLM with LITERATURE_REVIEW_PROMPT
3. Request analysis of:
   - Research landscape overview
   - Major themes (3-5)
   - Key methodologies
   - Temporal trends
   - Influential works
   - Research clusters
4. Create LiteratureReview object

---

### Node 6: analyze_papers

**Purpose**: Extract detailed information from papers

**Input State**:
- `citations`: Paper data
- `collected_papers`: Raw data fallback

**Output State**:
- `paper_analyses`: list[PaperSummary]

**Logic**:
1. Compile paper information (top 20)
2. Send to LLM with PAPER_ANALYZER_PROMPT
3. Extract for each paper:
   - Key findings
   - Methodology
   - Limitations
   - Future work suggestions
4. Store as PaperSummary objects

---

### Node 7: identify_gaps

**Purpose**: Identify ALL significant research gaps (no artificial limit)

**Input State**:
- `paper_analyses`: Analysis results
- `literature_review`: Synthesis
- `citations`: For reference
- `topic_analysis`: For expected gap types

**Output State**:
- `identified_gaps`: list[ResearchGap] (typically 7-15+)

**Logic**:
1. Compile all analysis data
2. Include citations list for reference
3. Send to LLM with GAP_IDENTIFIER_PROMPT
4. Identify gaps across 8 categories:
   - Unanswered questions
   - Methodological gaps
   - Understudied areas
   - Contradictions
   - Emerging opportunities
   - Scale & generalization gaps
   - Reproducibility issues
   - Theoretical gaps
5. Each gap includes:
   - 3-5 paragraphs description
   - Supporting evidence with citations
   - 2-4 research hypotheses
   - Suggested methodology
   - Expected impact
   - Difficulty and priority

---

### Node 8: generate_report

**Purpose**: Create publication-quality final report

**Input State**:
- `identified_gaps`: All gaps
- `literature_review`: Synthesis
- `citations`: For references
- `topic_analysis`: For context

**Output State**:
- `final_report`: Markdown string

**Logic**:
1. Compile all data
2. Send to LLM with REPORT_GENERATOR_PROMPT
3. Generate report sections:
   - Executive Summary (2-3 paragraphs)
   - Literature Review (comprehensive)
   - Research Gaps (all, detailed)
   - Research Roadmap
   - Methodology Note
4. Append References section automatically
5. Format citations as [1], [2], etc.

---

## 6. Edge Definitions

### 6.1 Direct Edges

| From | To | Description |
|------|-----|-------------|
| START | analyze_topic | Entry point |
| analyze_topic | generate_search_queries | Topic analyzed, generate queries |
| generate_search_queries | collect_papers | Queries ready, start collection |
| conduct_literature_review | analyze_papers | Review done, analyze details |
| identify_gaps | generate_report | Gaps identified, create report |
| generate_report | END | Report complete |

### 6.2 Conditional Edges

#### After collect_papers: `should_continue_collecting`

```python
def should_continue_collecting(state) -> Literal["execute_tools", "conduct_literature_review"]:
    if last_message has tool_calls AND iteration_count < max_iterations:
        return "execute_tools"
    return "conduct_literature_review"
```

#### After execute_tools: `should_continue_collecting`

```python
# Same function - either loop back or proceed
if more tool calls pending:
    return "execute_tools"  # Actually goes to collect_papers
return "conduct_literature_review"
```

#### After analyze_papers: `should_iterate_search`

```python
def should_iterate_search(state) -> Literal["collect_papers", "identify_gaps"]:
    if iteration_count < max_iterations AND len(citations) < 10:
        return "collect_papers"  # Need more papers
    return "identify_gaps"  # Proceed to gap identification
```

---

## 7. Tool Specifications

### 7.1 Search Tools

#### search_semantic_scholar

```python
@tool
def search_semantic_scholar(
    query: str,
    limit: int = 20,
    year_range: Optional[str] = None,
    fields_of_study: Optional[str] = None
) -> str:
    """Search Semantic Scholar API for papers."""
```

**API**: `https://api.semanticscholar.org/graph/v1/paper/search`

**Returns**: Formatted paper list with title, authors, year, venue, citations, abstract

**Best For**: Citation data, computer science papers

---

#### search_arxiv

```python
@tool
def search_arxiv(
    query: str,
    limit: int = 20,
    category: Optional[str] = None
) -> str:
    """Search arXiv API for preprints."""
```

**API**: `http://export.arxiv.org/api/query`

**Returns**: Paper list from XML response

**Best For**: Preprints, ML/AI/Physics, cutting-edge research

**Speed**: FAST - prioritize this API

---

#### search_openalex

```python
@tool
def search_openalex(
    query: str,
    limit: int = 20,
    from_year: Optional[int] = None,
    to_year: Optional[int] = None
) -> str:
    """Search OpenAlex API for papers."""
```

**API**: `https://api.openalex.org/works`

**Returns**: Paper list with reconstructed abstracts

**Best For**: Cross-disciplinary, open access metadata

---

### 7.2 Detail Tools

#### get_paper_details

```python
@tool
def get_paper_details(paper_id: str) -> str:
    """Get detailed info for a specific paper."""
```

#### get_paper_references

```python
@tool
def get_paper_references(paper_id: str, limit: int = 20) -> str:
    """Get papers cited BY a paper (foundational work)."""
```

#### get_paper_citations

```python
@tool
def get_paper_citations(paper_id: str, limit: int = 20) -> str:
    """Get papers that CITE a paper (follow-up work)."""
```

---

## 8. Data Flow

### 8.1 Complete Data Flow Diagram

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                        ANALYZE TOPIC                             │
│  Input:  user_query                                             │
│  Output: TopicAnalysis                                          │
│          ├── topic_complexity: "moderate"                       │
│          ├── recommended_query_count: 8                         │
│          └── recommended_papers_per_source: 25                  │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                    GENERATE SEARCH QUERIES                       │
│  Input:  user_query + topic_analysis                            │
│  Output: search_queries (8 queries)                             │
│          ├── "machine learning drug discovery foundations"      │
│          ├── "deep learning pharmaceutical compound prediction" │
│          └── ... (6 more)                                       │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                      COLLECT PAPERS                              │
│  Input:  search_queries + topic_analysis                        │
│  Output: Tool calls for APIs                                    │
│          ├── search_semantic_scholar(queries[0:3], limit=25)    │
│          ├── search_arxiv(queries[3:6], limit=25)               │
│          └── search_openalex(queries[6:8], limit=25)            │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                       EXECUTE TOOLS                              │
│  Input:  Tool call messages                                     │
│  Output: collected_papers (raw)                                 │
│          citations (structured, deduplicated)                   │
│          ├── Citation(id="abc123", title="...", ...)            │
│          ├── Citation(id="def456", title="...", ...)            │
│          └── ... (50+ unique papers)                            │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                  CONDUCT LITERATURE REVIEW                       │
│  Input:  citations (top 25)                                     │
│  Output: literature_review                                      │
│          ├── overview: "The field of ML in drug discovery..."   │
│          ├── major_themes: ["molecular representation", ...]    │
│          └── key_methodologies: ["GNNs", "transformers", ...]   │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                       ANALYZE PAPERS                             │
│  Input:  citations (top 20)                                     │
│  Output: paper_analyses                                         │
│          ├── PaperSummary(key_findings="...", limitations="...")│
│          └── ...                                                │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                       IDENTIFY GAPS                              │
│  Input:  paper_analyses + literature_review + citations         │
│  Output: identified_gaps (7-15+)                                │
│          ├── ResearchGap(                                       │
│          │     title="Limited Evaluation on Rare Diseases",     │
│          │     description="... (3-5 paragraphs) ...",          │
│          │     gap_type="understudied_area",                    │
│          │     potential_hypotheses=["H1: ...", "H2: ..."],     │
│          │     difficulty_level="high",                         │
│          │     priority_score=0.85                              │
│          │   )                                                  │
│          └── ... (10+ more gaps)                                │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────────┐
│                      GENERATE REPORT                             │
│  Input:  All state data                                         │
│  Output: final_report (markdown)                                │
│          ├── # Executive Summary                                │
│          ├── # Literature Review                                │
│          ├── # Research Gaps (11 gaps)                          │
│          ├── # Research Roadmap                                 │
│          ├── # Methodology Note                                 │
│          └── # References (40+ papers)                          │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
Final Report (Markdown)
```

---

## 9. Prompts & Templates

### 9.1 TOPIC_ANALYZER_PROMPT

Analyzes topic to determine:
- Complexity level
- Literature size
- Field maturity
- Recommended query count (3-15)
- Search dimensions
- Expected gap types

### 9.2 QUERY_GENERATOR_PROMPT

Generates exactly N queries covering:
- Core/foundational
- State-of-the-art
- Review/survey
- Methodological
- Applications
- Challenges
- Interdisciplinary
- Emerging
- Benchmarks
- Theoretical

### 9.3 PAPER_ANALYZER_PROMPT

Extracts from each paper:
- Key findings
- Methodology
- Limitations
- Future work

### 9.4 LITERATURE_REVIEW_PROMPT

Creates structured review with:
- Overview
- Major themes
- Methodologies
- Temporal trends
- Influential works
- Research clusters

### 9.5 GAP_IDENTIFIER_PROMPT

Identifies 7-15+ gaps across 8 types:
- Unanswered questions
- Methodological gaps
- Understudied areas
- Contradictions
- Emerging opportunities
- Scale & generalization
- Reproducibility
- Theoretical

Each gap includes detailed description (3-5 paragraphs), evidence, hypotheses, methodology, impact, difficulty, and priority.

### 9.6 REPORT_GENERATOR_PROMPT

Structures final report:
- Executive Summary
- Literature Review
- All Research Gaps
- Research Roadmap
- Methodology Note
- (References auto-appended)

---

## 10. Configuration

### 10.1 Environment Variables

```env
# Required (at least one)
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

# Optional
MODEL_NAME=gpt-4o              # or claude-sonnet-4-20250514
SEMANTIC_SCHOLAR_API_KEY=...   # Higher rate limits
OPENALEX_EMAIL=your@email.com  # Polite pool access
```

### 10.2 Default Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| max_iterations | 3 | Paper collection cycles |
| query_count | 3-15 | Dynamic based on topic |
| papers_per_source | 20-35 | Dynamic based on topic |
| min_citations_threshold | 10 | Before gap identification |

---

## 11. Future Improvements

### 11.1 Planned Enhancements

1. **PDF Processing**: Extract full text from open access PDFs
2. **Citation Network Analysis**: Graph-based paper relationship mapping
3. **Caching Layer**: Reduce API calls for repeated queries
4. **Parallel Execution**: Speed up multi-API searches
5. **Interactive Mode**: Human-in-the-loop for gap refinement
6. **Export Formats**: PDF, LaTeX, DOCX output options
7. **Visualization**: Research landscape network graphs
8. **Quality Filter Agent**: Filter out low-quality or irrelevant papers

### 11.2 Architecture Considerations

- **Memory Persistence**: Save/resume long analyses
- **Rate Limiting**: Intelligent backoff for API limits
- **Quality Scoring**: Rank papers by relevance
- **Multi-language**: Support non-English papers
- **Versioning**: Track literature changes over time

---

## Appendix A: Gap Types Reference

| Gap Type | Description | Example |
|----------|-------------|---------|
| unanswered_question | Important questions not addressed | "How does X affect Y in context Z?" |
| methodological | Missing methods/datasets/evaluations | "No standardized benchmark for X" |
| understudied_area | Limited research despite importance | "X is rarely studied in domain Y" |
| contradiction | Conflicting findings need resolution | "Paper A claims X, Paper B claims not-X" |
| emerging_opportunity | New applications/combinations | "X could be applied to emerging field Y" |
| scale_gap | Studies not tested at scale | "Only tested on small datasets" |
| reproducibility | Missing code/data/clarity | "Methods described insufficiently" |
| theoretical | Missing frameworks/explanations | "No theoretical foundation for why X works" |

---

## Appendix B: Citation Format

### In-Text Citation
```markdown
Recent work has shown promising results [1], [2], though limitations remain [3].
```

### Reference Entry
```markdown
[1] Smith, J., Johnson, A. et al. (2024). **Title of the Paper**. *Journal Name*. [Cited by: 150] [URL](https://...)
```

---

*Document Version: 2.0*
*Last Updated: 2026-02-05*
*Nodes: 8 | Tools: 6 | Gap Types: 8*
