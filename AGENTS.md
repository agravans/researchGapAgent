# Research Gap Finding Agent - Complete System Documentation

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [State Management](#state-management)
4. [Main Agent (LangGraph)](#main-agent-langgraph)
5. [Agent Nodes](#agent-nodes)
6. [Tools](#tools)
7. [Subgraphs](#subgraphs)
8. [Backend API](#backend-api)
9. [Frontend Application](#frontend-application)
10. [Data Flow](#data-flow)
11. [Configuration](#configuration)
12. [File Structure](#file-structure)

---

## System Overview

The Research Gap Finding Agent is an AI-powered system that analyzes academic literature to identify under-explored research areas, methodological gaps, and emerging opportunities. Built using **LangGraph** for orchestration, it collects papers from multiple scholarly APIs, synthesizes literature reviews, and produces actionable research recommendations.

### Key Capabilities

| Feature | Description |
|---------|-------------|
| **Multi-Source Paper Collection** | Fetches papers from Semantic Scholar, arXiv, and OpenAlex |
| **Intelligent Topic Analysis** | Dynamically determines search depth based on topic complexity |
| **Literature Review Synthesis** | AI-generated comprehensive literature reviews |
| **Gap Identification** | Identifies 7-15+ research gaps across 8 categories |
| **Citation Tracking** | Maintains structured citations with URLs |
| **Follow-up Q&A** | Perplexity-style conversational interface for post-analysis questions |
| **Multi-Format Export** | BibTeX, RIS, Markdown, DOCX, JSON exports |
| **Real-time Progress Streaming** | SSE-based progress updates to frontend |

### Technology Stack

```
┌─────────────────────────────────────────────────────────────┐
│                      FRONTEND                               │
│  React + TypeScript + Vite + Tailwind CSS                   │
│  - ReactMarkdown with remark-gfm                            │
│  - Server-Sent Events (SSE) for streaming                   │
└─────────────────────────────────────────────────────────────┘
                              ↕ HTTP/SSE
┌─────────────────────────────────────────────────────────────┐
│                      BACKEND                                │
│  FastAPI + Uvicorn                                          │
│  - REST API endpoints                                       │
│  - Background task processing                               │
│  - Logging & monitoring                                     │
└─────────────────────────────────────────────────────────────┘
                              ↕
┌─────────────────────────────────────────────────────────────┐
│                   LANGGRAPH AGENT                           │
│  - StateGraph with 9 nodes                                  │
│  - Conditional edges for flow control                       │
│  - Tool binding for API calls                               │
└─────────────────────────────────────────────────────────────┘
                              ↕
┌─────────────────────────────────────────────────────────────┐
│                   LLM PROVIDERS                             │
│  OpenAI (gpt-4o) or Anthropic (claude-sonnet)               │
└─────────────────────────────────────────────────────────────┘
                              ↕
┌─────────────────────────────────────────────────────────────┐
│                SCHOLARLY APIs                               │
│  Semantic Scholar │ arXiv │ OpenAlex                        │
└─────────────────────────────────────────────────────────────┘
```

---

## Architecture

### High-Level System Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                           FRONTEND (React)                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │   History    │  │   Input      │  │   Progress   │  │   Report     │ │
│  │   Sidebar    │  │   Form       │  │   Tab        │  │   View       │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
│                              │                                           │
│                    ┌─────────┴─────────┐                                │
│                    │   ModeToggle      │                                │
│                    │ Research │ Ask    │                                │
│                    └───────────────────┘                                │
└─────────────────────────────────────────────────────────────────────────┘
                              │ REST API + SSE
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         BACKEND (FastAPI)                                │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │  Endpoints:                                                       │   │
│  │  POST /api/analyze          - Start analysis                      │   │
│  │  GET  /api/analyze/{id}     - Get analysis results                │   │
│  │  GET  /api/analyze/{id}/stream - Stream progress (SSE)            │   │
│  │  POST /api/analyze/{id}/followup - Ask follow-up question         │   │
│  │  GET  /api/analyze/{id}/export/{format} - Export results          │   │
│  │  GET  /api/history          - Get search history                  │   │
│  │  GET  /api/logs             - Get backend logs                    │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                              │                                           │
│                    Background Task                                       │
│                              ▼                                           │
└─────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     LANGGRAPH AGENT (agent.py)                           │
│                                                                          │
│  START                                                                   │
│    │                                                                     │
│    ▼                                                                     │
│  ┌─────────────────────────┐                                            │
│  │     analyze_topic       │ ← Determines search depth (3-15 queries)   │
│  └─────────────────────────┘                                            │
│    │                                                                     │
│    ▼                                                                     │
│  ┌─────────────────────────┐                                            │
│  │ generate_search_queries │ ← Creates diverse academic queries          │
│  └─────────────────────────┘                                            │
│    │                                                                     │
│    ▼                                                                     │
│  ┌─────────────────────────┐                                            │
│  │    collect_papers       │◄─────────────────┐                         │
│  └─────────────────────────┘                  │                         │
│    │                                          │                         │
│    ▼ (conditional)                            │                         │
│  ┌─────────────────────────┐                  │                         │
│  │    execute_tools        │──────────────────┘                         │
│  └─────────────────────────┘   (loop if more tool calls)                │
│    │                                                                     │
│    ▼                                                                     │
│  ┌─────────────────────────┐                                            │
│  │conduct_literature_review│ ← Synthesizes collected papers              │
│  └─────────────────────────┘                                            │
│    │                                                                     │
│    ▼                                                                     │
│  ┌─────────────────────────┐                                            │
│  │    analyze_papers       │ ← Extracts findings, methods, limitations   │
│  └─────────────────────────┘                                            │
│    │                                                                     │
│    ▼ (conditional: need more papers?)                                   │
│  ┌─────────────────────────┐                                            │
│  │    identify_gaps        │ ← Finds 7-15+ research gaps                 │
│  └─────────────────────────┘                                            │
│    │                                                                     │
│    ▼                                                                     │
│  ┌─────────────────────────┐                                            │
│  │   recommend_papers      │ ← Suggests papers for each gap              │
│  └─────────────────────────┘                                            │
│    │                                                                     │
│    ▼                                                                     │
│  ┌─────────────────────────┐                                            │
│  │   generate_report       │ ← Creates publication-quality report        │
│  └─────────────────────────┘                                            │
│    │                                                                     │
│    ▼                                                                     │
│  END                                                                     │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## State Management

The agent uses a TypedDict-based state that flows through all nodes. Defined in `state.py`.

### AgentState Schema

```python
class AgentState(TypedDict):
    # Conversation messages (accumulates via operator.add)
    messages: Annotated[list[AnyMessage], operator.add]
    
    # Input from user
    user_query: str
    
    # Topic analysis (determines search strategy)
    topic_analysis: Optional[TopicAnalysis]
    
    # Search phase
    search_queries: list[str]
    
    # Paper collection phase
    collected_papers: list[dict]  # Raw paper data from APIs
    
    # Citations tracking
    citations: list[Citation]  # Structured citations
    
    # Analysis phase
    paper_analyses: list[PaperSummary]
    
    # Literature review
    literature_review: Optional[LiteratureReview]
    
    # Gap identification phase
    identified_gaps: list[ResearchGap]
    
    # Gap recommendations
    gap_recommendations: list[GapRecommendation]
    
    # Output
    final_report: Optional[str]
    
    # Follow-up Q&A
    followup_questions: list[FollowupQuestion]
    followup_answers: list[FollowupAnswer]
    
    # Control flow
    iteration_count: int
    max_iterations: int
    
    # Error handling
    error: Optional[str]
```

### Key Data Models

#### Citation

```python
class Citation(BaseModel):
    id: str                          # Paper ID from source API
    title: str                       # Paper title
    authors: list[str]               # List of author names
    year: Optional[int]              # Publication year
    venue: Optional[str]             # Journal or conference
    citation_count: Optional[int]    # Number of citations
    url: Optional[str]               # URL to paper
    abstract: Optional[str]          # Paper abstract
    source_api: str                  # API source (Semantic Scholar, arXiv, OpenAlex)
```

#### ResearchGap

```python
class ResearchGap(BaseModel):
    title: str                       # Brief title of the gap
    description: str                 # Detailed description (3-5 paragraphs)
    gap_type: str                    # One of 8 gap types
    supporting_evidence: list[str]   # Paper titles/IDs supporting gap
    supporting_citations: list[int]  # Reference indices
    potential_hypotheses: list[str]  # 2-4 testable hypotheses
    difficulty_level: str            # low | medium | high
    priority_score: float            # 0.0 - 1.0
```

#### Gap Types

| Type | Description |
|------|-------------|
| `unanswered_question` | Important questions not fully addressed |
| `methodological` | Missing or inadequate methods/datasets |
| `understudied_area` | Topics with limited research despite importance |
| `contradiction` | Conflicting findings needing resolution |
| `emerging_opportunity` | Novel applications or cross-disciplinary combinations |
| `scale_gap` | Studies not tested at scale or different contexts |
| `reproducibility` | Lack of reproducible experiments |
| `theoretical` | Missing theoretical frameworks |

#### TopicAnalysis

```python
class TopicAnalysis(BaseModel):
    topic_complexity: str               # narrow | moderate | broad | interdisciplinary
    estimated_literature_size: str      # small | medium | large | vast
    field_maturity: str                 # emerging | developing | mature
    interdisciplinary_score: float      # 0.0 - 1.0
    recommended_query_count: int        # 3-15 based on complexity
    recommended_papers_per_source: int  # 15-40 based on literature size
    search_dimensions: list[str]        # theoretical, applied, methodological
    related_fields: list[str]           # Adjacent research areas
    key_terms: list[str]                # Technical terms and synonyms
    focus_areas: list[str]              # Specific areas to prioritize
    expected_gap_types: list[str]       # Likely gap types for this topic
```

---

## Main Agent (LangGraph)

The main agent is defined in `agent.py` and built using LangGraph's `StateGraph`.

### Graph Construction

```python
def build_research_gap_agent() -> StateGraph:
    workflow = StateGraph(AgentState)
    
    # Add 9 nodes
    workflow.add_node("analyze_topic", analyze_topic)
    workflow.add_node("generate_search_queries", generate_search_queries)
    workflow.add_node("collect_papers", collect_papers)
    workflow.add_node("execute_tools", execute_tools)
    workflow.add_node("conduct_literature_review", conduct_literature_review)
    workflow.add_node("analyze_papers", analyze_papers)
    workflow.add_node("identify_gaps", identify_gaps)
    workflow.add_node("recommend_papers", recommend_papers)
    workflow.add_node("generate_report", generate_report)
    
    # Define edges
    workflow.add_edge(START, "analyze_topic")
    workflow.add_edge("analyze_topic", "generate_search_queries")
    workflow.add_edge("generate_search_queries", "collect_papers")
    
    # Conditional: execute tools or proceed to literature review
    workflow.add_conditional_edges(
        "collect_papers",
        should_continue_collecting,
        {
            "execute_tools": "execute_tools",
            "conduct_literature_review": "conduct_literature_review",
        }
    )
    
    # After tool execution, loop back or proceed
    workflow.add_conditional_edges(
        "execute_tools",
        should_continue_collecting,
        {
            "execute_tools": "collect_papers",
            "conduct_literature_review": "conduct_literature_review",
        }
    )
    
    workflow.add_edge("conduct_literature_review", "analyze_papers")
    
    # Conditional: need more papers or identify gaps
    workflow.add_conditional_edges(
        "analyze_papers",
        should_iterate_search,
        {
            "collect_papers": "collect_papers",
            "identify_gaps": "identify_gaps",
        }
    )
    
    workflow.add_edge("identify_gaps", "recommend_papers")
    workflow.add_edge("recommend_papers", "generate_report")
    workflow.add_edge("generate_report", END)
    
    return workflow.compile()
```

### Conditional Edge Functions

```python
def should_continue_collecting(state) -> Literal["execute_tools", "conduct_literature_review"]:
    """Check if there are pending tool calls to execute."""
    messages = state['messages']
    if not messages:
        return "conduct_literature_review"
    
    last_message = messages[-1]
    
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        if state['iteration_count'] < state['max_iterations']:
            return "execute_tools"
    
    return "conduct_literature_review"


def should_iterate_search(state) -> Literal["collect_papers", "identify_gaps"]:
    """Check if we need more papers before gap identification."""
    citations = state.get('citations', [])
    if state['iteration_count'] < state['max_iterations'] and len(citations) < 10:
        return "collect_papers"
    return "identify_gaps"
```

---

## Agent Nodes

### Node 1: analyze_topic

**Purpose**: Intelligently determines search strategy based on topic characteristics.

**Input**: `user_query`

**Output**: `topic_analysis`

**Process**:
1. Sends topic to LLM with `TOPIC_ANALYZER_PROMPT`
2. Parses response for complexity, literature size, maturity
3. Calculates recommended query count (3-15) and papers per source (15-40)
4. Creates `TopicAnalysis` object

**Complexity → Query Count Mapping**:
| Complexity | Default Queries |
|------------|-----------------|
| narrow | 5 |
| moderate | 7 |
| broad | 10 |
| interdisciplinary | 12 |

---

### Node 2: generate_search_queries

**Purpose**: Creates diverse academic search queries.

**Input**: `user_query`, `topic_analysis`

**Output**: `search_queries`

**Query Types Generated**:
- Core/Foundational (survey, fundamentals)
- State-of-the-Art (recent advances 2022-2024)
- Review/Survey (systematic reviews)
- Methodological (specific techniques)
- Applications (real-world use cases)
- Challenges (problems, limitations)
- Benchmark (evaluation, datasets)
- Comparative (method A vs B)
- Theoretical (frameworks)
- Emerging (future directions)

---

### Node 3: collect_papers

**Purpose**: Invokes search tools to fetch papers from scholarly APIs.

**Input**: `search_queries`, `topic_analysis`

**Output**: Tool calls for LLM to execute

**Strategy**:
- Distributes queries across 3 APIs
- Each API gets a portion of queries for diversity
- Requests parallel execution for speed

---

### Node 4: execute_tools

**Purpose**: Executes tool calls from LLM and extracts citations.

**Input**: `messages` (with tool calls)

**Output**: `collected_papers`, `citations`

**Process**:
1. Parses tool calls from last message
2. Invokes appropriate tool function
3. Extracts structured citations from results
4. Deduplicates citations by title

---

### Node 5: conduct_literature_review

**Purpose**: Synthesizes collected papers into a structured literature review.

**Input**: `citations`

**Output**: `literature_review`

**Review Sections**:
- Executive Overview (TL;DR)
- Major Research Themes
- Methodological Landscape
- Temporal Evolution
- Research Clustering
- Influential Works
- Debates & Contradictions
- Gap Indicators

---

### Node 6: analyze_papers

**Purpose**: Extracts detailed information from papers for gap analysis.

**Input**: `citations`

**Output**: `paper_analyses`

**Extracts**:
- Primary/secondary contributions
- Research design and methods
- Datasets used
- Quantitative/qualitative results
- Stated and implicit limitations
- Future work suggestions

---

### Node 7: identify_gaps

**Purpose**: Identifies all significant research gaps (7-15+).

**Input**: `paper_analyses`, `literature_review`, `citations`

**Output**: `identified_gaps`

**Process**:
1. Sends analysis to LLM with `GAP_IDENTIFIER_PROMPT`
2. Requests JSON-formatted output for multiple gaps
3. Uses `parse_gaps_from_response()` helper for robust parsing:
   - Primary: JSON parsing from code blocks
   - Secondary: Direct JSON parsing
   - Fallback: Markdown regex parsing
4. Normalizes gap types to standard values
5. Extracts citation numbers from evidence

---

### Node 8: recommend_papers

**Purpose**: Generates paper recommendations for each identified gap.

**Input**: `identified_gaps`, `citations`

**Output**: `gap_recommendations`

**Provides**:
- 3-5 recommended papers per gap
- Suggested methodological approaches
- Key researchers to follow
- Related datasets and resources

---

### Node 9: generate_report

**Purpose**: Creates a comprehensive, publication-quality report.

**Input**: All state data

**Output**: `final_report`

**Report Structure**:
```
# TL;DR

# 1. Executive Summary
- Research Domain Overview
- Key Findings at a Glance (table)
- Top 3 Actionable Insights

# 2. Current Research Landscape
- Overview
- Major Research Themes (table)
- Methodological Comparison Table
- Temporal Evolution

# 3. Research Gaps Analysis
- Gaps Summary Table
- Gaps by Category
- Detailed Gap Sections (for each gap):
  - Type, Priority, Difficulty
  - Detailed description
  - Evidence from literature
  - Testable hypotheses
  - Recommended approach
  - Expected impact
  - Getting started

# 4. Research Roadmap
- Quick Wins
- Foundation Building
- Ambitious Goals
- Suggested Timeline

# 5. Methodology

# 6. References
```

---

## Tools

Defined in `tools/api_tools.py`. These are LangChain tools bound to the LLM.

### search_semantic_scholar

```python
@tool
def search_semantic_scholar(
    query: str,
    limit: int = 20,
    year_range: Optional[str] = None,
    fields_of_study: Optional[str] = None,
) -> str:
```

**Endpoint**: `https://api.semanticscholar.org/graph/v1/paper/search`

**Best For**: Computer Science papers, citation counts, high-quality abstracts

**Returns**: Title, abstract, authors, year, venue, citation count, URL

---

### search_openalex

```python
@tool
def search_openalex(
    query: str,
    limit: int = 20,
    from_year: Optional[int] = None,
    to_year: Optional[int] = None,
) -> str:
```

**Endpoint**: `https://api.openalex.org/works`

**Best For**: Cross-disciplinary search, open access metadata, global coverage

**Returns**: Title, abstract (reconstructed from inverted index), authors, year, venue, citations

---

### search_arxiv

```python
@tool
def search_arxiv(
    query: str,
    limit: int = 20,
    category: Optional[str] = None,
) -> str:
```

**Endpoint**: `http://export.arxiv.org/api/query`

**Best For**: Preprints, ML/AI, Physics, Mathematics, Life Sciences (q-bio)

**Returns**: Title, abstract, authors, year, arXiv ID, direct URL

---

### get_paper_details

Fetches detailed information about a specific paper from Semantic Scholar.

**Returns**: Full abstract, all authors, fields of study, TL;DR, open access PDF

---

### get_paper_references

Gets papers cited BY a specific paper (outgoing citations).

---

### get_paper_citations

Gets papers that CITE a specific paper (incoming citations).

---

## Subgraphs

Located in `subgraphs/`. These are modular components that can be composed into the main graph.

### SearchSubgraph (`search_agent.py`)

**Purpose**: Handles all paper collection

**Structure**:
```
START → analyze_topic → generate_queries → collect_papers ⟷ execute_tools → END
```

**Nodes**:
- `analyze_topic`: Topic complexity analysis
- `generate_queries`: Query generation
- `collect_papers`: API invocation
- `execute_tools`: Tool execution loop

---

### AnalysisSubgraph (`analysis_agent.py`)

**Purpose**: Handles literature review and gap identification

**Structure**:
```
START → conduct_review → analyze_content → identify_gaps → END
```

---

### ReportSubgraph (`report_agent.py`)

**Purpose**: Handles report generation and recommendations

**Structure**:
```
START → recommend_papers → generate_report → format_output → END
```

---

### QualityFilterSubgraph (`quality_filter_agent.py`)

**Purpose**: Filters and scores papers by quality and relevance

**Nodes**:
- `filter_by_relevance`: Scores paper-topic relevance
- `detect_duplicates`: Identifies duplicate papers
- `compute_final_scores`: Combines quality metrics

---

### CitationNetworkSubgraph (`citation_network_agent.py`)

**Purpose**: Analyzes citation relationships

**Nodes**:
- `build_citation_graph`: Constructs paper network
- `identify_clusters`: Groups related papers
- `find_seminal_papers`: Identifies foundational works
- `generate_network_insights`: Produces bibliometric analysis

---

### ContextEvaluatorSubgraph (`context_evaluator_agent.py`)

**Purpose**: Validates and ranks research gaps

**Nodes**:
- `validate_gaps`: Verifies gap validity
- `assess_impact`: Evaluates potential contribution
- `assess_feasibility`: Rates difficulty
- `compute_priority_rankings`: Final prioritization

---

## Backend API

Defined in `backend/api.py` using FastAPI.

### Core Endpoints

#### POST /api/analyze

Start a new research gap analysis.

**Request**:
```json
{
  "query": "machine learning for drug discovery",
  "max_iterations": 3
}
```

**Response**:
```json
{
  "id": "uuid",
  "query": "machine learning for drug discovery",
  "status": "pending",
  "created_at": "2024-01-01T00:00:00"
}
```

---

#### GET /api/analyze/{id}

Get analysis status and results.

**Response**:
```json
{
  "id": "uuid",
  "query": "...",
  "status": "completed",
  "topic_analysis": {
    "topic_complexity": "interdisciplinary",
    "recommended_query_count": 12,
    ...
  },
  "search_queries": ["query1", "query2", ...],
  "papers_count": 67,
  "gaps_count": 8,
  "report": "# Research Gap Analysis\n...",
  "citations": [...]
}
```

---

#### GET /api/analyze/{id}/stream

Stream progress updates via Server-Sent Events.

**Event Format**:
```json
{
  "timestamp": "2024-01-01T00:00:00",
  "type": "progress",
  "stage": "collecting",
  "message": "Collected 45 papers from scholarly APIs",
  "data": ["[Semantic Scholar] Paper Title...", ...]
}
```

**Stages**: `topic_analysis` → `search_queries` → `collecting` → `literature_review` → `gaps` → `complete`

---

#### POST /api/analyze/{id}/followup

Ask a follow-up question about the analysis.

**Request**:
```json
{
  "question": "What are the main methodological challenges?"
}
```

**Response**:
```json
{
  "question": "...",
  "answer": "Based on the analyzed papers, the main methodological challenges include...",
  "citations_used": [1, 5, 12],
  "confidence": 0.85,
  "related_gaps": ["Gap Title 1", "Gap Title 2"],
  "timestamp": "2024-01-01T00:00:00",
  "turn_index": 0
}
```

---

### Export Endpoints

#### GET /api/analyze/{id}/export

Export analysis in various formats.

**Query Parameters**:
- `format`: `bibtex` | `ris` | `markdown` | `docx` | `json`
- `style`: `apa` | `mla` | `chicago` | `harvard` | `ieee`

---

#### GET /api/analyze/{id}/export/citation-network

Returns graph data for network visualization.

```json
{
  "nodes": [
    {"id": "paper_1", "label": "Paper Title...", "year": 2023, "citations": 150, "source": "Semantic Scholar"}
  ],
  "edges": [
    {"source": "paper_1", "target": "paper_2", "weight": 0.5, "type": "temporal"}
  ],
  "metadata": {...}
}
```

---

#### GET /api/analyze/{id}/export/research-timeline

Returns temporal data for timeline visualization.

---

#### GET /api/analyze/{id}/export/comparison-table

Returns structured table data for paper comparison.

---

#### GET /api/analyze/{id}/export/gaps-visualization

Returns gap data for charts/treemaps.

---

### Time Travel Endpoints

#### POST /api/analyze/{id}/followup/revert/{turn_index}

Revert conversation to a previous turn.

---

#### GET /api/analyze/{id}/conversation/snapshots

Get saved conversation snapshots.

---

#### POST /api/analyze/{id}/conversation/restore/{snapshot_index}

Restore from a saved snapshot.

---

### Logging Endpoints

#### GET /api/logs

Get recent backend logs.

**Query Parameters**:
- `lines`: Number of lines (default: 100, max: 1000)
- `level`: `all` | `info` | `warning` | `error` | `debug`

---

#### GET /api/logs/stream

Stream logs in real-time via SSE.

---

## Frontend Application

Built with React + TypeScript + Vite + Tailwind CSS. Located in `frontend/`.

### Main Components

#### App.tsx

Main application component managing:
- Global state (analyses, history, mode)
- API interactions
- Tab navigation
- Progress streaming

**State Variables**:
```typescript
const [sidebarOpen, setSidebarOpen] = useState(true);
const [history, setHistory] = useState<HistoryItem[]>([]);
const [currentAnalysis, setCurrentAnalysis] = useState<Analysis | null>(null);
const [query, setQuery] = useState('');
const [isLoading, setIsLoading] = useState(false);
const [progress, setProgress] = useState<ProgressUpdate[]>([]);
const [mode, setMode] = useState<'research' | 'ask'>('research');
const [qaHistory, setQaHistory] = useState<FollowupResponse[]>([]);
const [activeTab, setActiveTab] = useState<'report' | 'references' | 'progress' | 'logs'>('report');
```

---

#### ModeToggle.tsx

Perplexity-style toggle between Research Mode and Ask Mode.

```tsx
<ModeToggle
  mode={mode}
  onModeChange={setMode}
  disabled={isLoading}
  analysisComplete={currentAnalysis.status === 'completed'}
/>
```

- Research Mode: Default analysis mode
- Ask Mode: Enabled after analysis completes, shows Q&A interface

---

#### UnifiedReportView.tsx

Combined report + Q&A view for Ask Mode.

```tsx
<UnifiedReportView
  analysis={currentAnalysis}
  qaHistory={qaHistory}
  onAskQuestion={handleAskQuestion}
  isAskLoading={qaLoading}
/>
```

Features:
- Markdown rendering with `ReactMarkdown` + `remark-gfm`
- Q&A history display
- Auto-scroll to new answers

---

### UI Tabs

| Tab | Description |
|-----|-------------|
| **Report** | Main research report (or Unified Q&A view in Ask Mode) |
| **References** | Clickable citation list with paper links |
| **Progress** | Real-time analysis progress with detailed stage info |
| **Backend Logs** | Live log viewer with filtering |

---

### Progress Display

The Progress tab shows detailed information for each stage:

**Topic Analysis**:
- Complexity level
- Literature size estimate
- Recommended queries
- Papers per source

**Search Queries**:
- All generated queries with types
- Query rationale

**Paper Collection**:
- Source breakdown (Semantic Scholar, arXiv, OpenAlex)
- Visual progress bar
- Paper titles

**Gap Identification**:
- Gap types with color coding
- Gap titles and confidence scores

---

### Types (types.ts)

```typescript
interface Analysis {
  id: string;
  query: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  topic_analysis?: TopicAnalysis;
  search_queries: string[];
  papers_count: number;
  gaps_count: number;
  report?: string;
  citations: Citation[];
  created_at: string;
  completed_at?: string;
}

interface ProgressUpdate {
  timestamp: string;
  type: 'progress' | 'error' | 'done';
  stage?: string;
  message: string;
  data?: string[];
}

interface FollowupResponse {
  question: string;
  answer: string;
  citations_used: number[];
  confidence: number;
  related_gaps: string[];
  timestamp: string;
  turn_index: number;
}
```

---

## Data Flow

### Complete Analysis Flow

```
1. User enters query in frontend
                │
                ▼
2. POST /api/analyze
   Backend creates analysis record
   Starts background task
                │
                ▼
3. Frontend connects to SSE: GET /api/analyze/{id}/stream
                │
                ▼
4. Background task runs LangGraph agent:
   
   analyze_topic
        │ Sends TopicAnalysis to frontend via SSE
        ▼
   generate_search_queries  
        │ Sends queries to frontend via SSE
        ▼
   collect_papers → execute_tools (loop)
        │ Sends papers to frontend via SSE
        ▼
   conduct_literature_review
        │ Sends review status via SSE
        ▼
   analyze_papers → (may loop back to collect_papers)
        │
        ▼
   identify_gaps
        │ Sends gaps to frontend via SSE
        ▼
   recommend_papers
        │
        ▼
   generate_report
        │ Sends completion via SSE
        │ Saves report to file
        ▼
   Store final state in analysis_states
                │
                ▼
5. Frontend receives "done" event
   Fetches final analysis: GET /api/analyze/{id}
   Auto-switches to Ask Mode
                │
                ▼
6. User asks follow-up questions: POST /api/analyze/{id}/followup
   Backend uses stored state + ask_followup function
   Returns citation-backed answers
```

### Citation Flow

```
API Response (raw text)
        │
        ▼
extract_citations_from_results()
  - Parses paper blocks
  - Extracts: id, title, authors, year, venue, citations, abstract
        │
        ▼
deduplicate_citations()
  - Normalizes titles
  - Removes duplicates
        │
        ▼
Citations stored in state
        │
        ▼
Used by:
  - Literature review (for context)
  - Gap identification (for evidence)
  - Report generation (for references)
  - Follow-up Q&A (for answers)
```

### Gap Parsing Flow

```
LLM Response (JSON or Markdown)
        │
        ▼
parse_gaps_from_response()
        │
        ├──► Try JSON from ```json block
        │    Parse "gaps" array
        │
        ├──► Try direct JSON parsing
        │
        ├──► Fallback: _parse_markdown_gaps()
        │    Regex extraction of gap sections
        │
        └──► Final fallback: _create_fallback_gap()
             Single combined gap from content
        │
        ▼
List[ResearchGap] with:
  - Normalized gap_type
  - Extracted citation numbers
  - Structured hypotheses
```

---

## Configuration

### Environment Variables (.env)

```bash
# Required: At least one LLM API key
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

# Model selection (default: gpt-4o)
MODEL_NAME=gpt-4o  # or claude-sonnet

# Optional: Increases rate limits
SEMANTIC_SCHOLAR_API_KEY=...
OPENALEX_EMAIL=your@email.com
```

### Backend Configuration

```python
# api.py
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# CORS origins
allow_origins=["http://localhost:3000", "http://localhost:5173", "http://127.0.0.1:3000"]

# Thread pool for background tasks
executor = ThreadPoolExecutor(max_workers=4)
```

### Frontend Configuration

```typescript
// api.ts
const API_BASE = 'http://localhost:8000/api';
```

---

## File Structure

```
sciSpace/
├── agent.py                 # Main LangGraph agent (9 nodes)
├── state.py                 # Pydantic models & AgentState
├── main.py                  # CLI entry point
├── parallel_executor.py     # Parallel API execution
├── persistence.py           # State persistence
├── visualize_graph.py       # Graph visualization
├── human_in_loop.py         # Human-in-the-loop checkpoints
│
├── tools/
│   ├── __init__.py
│   └── api_tools.py         # Scholarly API tools (6 tools)
│
├── subgraphs/
│   ├── __init__.py
│   ├── search_agent.py      # Search subgraph
│   ├── analysis_agent.py    # Analysis subgraph
│   ├── report_agent.py      # Report subgraph
│   ├── quality_filter_agent.py    # Quality filtering
│   ├── citation_network_agent.py  # Citation analysis
│   └── context_evaluator_agent.py # Gap validation
│
├── backend/
│   ├── api.py               # FastAPI server
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── App.tsx          # Main React component
│   │   ├── api.ts           # API client functions
│   │   ├── types.ts         # TypeScript interfaces
│   │   ├── index.css        # Global styles + table styling
│   │   └── components/
│   │       ├── index.ts
│   │       ├── ModeToggle.tsx
│   │       └── UnifiedReportView.tsx
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.ts
│
├── outputs/                 # Generated reports
├── logs/                    # Backend logs
│
├── .env                     # Environment variables
├── .env.example             # Example configuration
├── requirements.txt         # Python dependencies
├── run.sh                   # Startup script
├── README.md
├── ARCHITECTURE.md
├── AGENT_DESIGN.md
├── AGENTS.md                # This file
│
├── graph_visualization.png  # Visual graph diagram
├── graph_ascii.txt          # ASCII graph diagram
└── graph_diagram.md         # Markdown graph documentation
```

---

## Running the System

### Backend

```bash
cd sciSpace
pip install -r requirements.txt
cd backend
uvicorn api:app --reload --port 8000
```

### Frontend

```bash
cd sciSpace/frontend
npm install
npm run dev
```

### Access

- Frontend: http://localhost:5173
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs

---

## Summary

The Research Gap Finding Agent is a sophisticated multi-agent system that:

1. **Intelligently analyzes topics** to determine optimal search strategies
2. **Collects papers** from 3 scholarly APIs in parallel
3. **Synthesizes literature** into comprehensive reviews
4. **Identifies 7-15+ research gaps** across 8 categories
5. **Generates publication-quality reports** with full citations
6. **Supports follow-up Q&A** with citation-backed answers
7. **Exports in multiple formats** for various use cases

The modular architecture with subgraphs allows for easy extension and maintenance, while the FastAPI backend provides a robust API layer with real-time progress streaming.
