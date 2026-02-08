# Research Gap Finder - Flow, Architecture & Process

This document provides a comprehensive overview of how the Research Gap Finding Agent works, from user input to final report generation.

---

## Technology Stack

### Backend

| Technology | Purpose | Version |
|------------|---------|---------|
| **Python** | Core language | 3.10+ |
| **LangGraph** | Agent orchestration framework | Latest |
| **LangChain** | LLM integration & tool binding | Latest |
| **FastAPI** | REST API framework | 0.100+ |
| **Uvicorn** | ASGI server | Latest |
| **Pydantic** | Data validation & models | 2.0+ |
| **httpx** | Async HTTP client | Latest |
| **python-dotenv** | Environment management | Latest |
| **python-docx** | DOCX export | Latest |

### Frontend

| Technology | Purpose | Version |
|------------|---------|---------|
| **React** | UI framework | 18.x |
| **TypeScript** | Type-safe JavaScript | 5.x |
| **Vite** | Build tool & dev server | 5.x |
| **Tailwind CSS** | Utility-first styling | 3.x |
| **ReactMarkdown** | Markdown rendering | Latest |
| **remark-gfm** | GitHub Flavored Markdown | 4.x |
| **Lucide React** | Icon library | Latest |

### External APIs

| API | Purpose | Rate Limits |
|-----|---------|-------------|
| **Semantic Scholar** | CS papers, citations | 100 req/5min (free), 1000/5min (with key) |
| **arXiv** | Preprints (ML, Physics, Bio) | 1 req/3sec |
| **OpenAlex** | Cross-disciplinary, open access | 100,000/day (with email) |

### LLM Providers

| Provider | Models | Use Case |
|----------|--------|----------|
| **OpenAI** | gpt-4o, gpt-4-turbo | Primary (default) |
| **Anthropic** | claude-sonnet | Alternative |

---

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                                 USER                                         │
│                          (Browser Interface)                                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ HTTP Requests
                                    │ Server-Sent Events (SSE)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           FRONTEND (React + Vite)                            │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  Components:                                                         │    │
│  │  ├── App.tsx           - Main application, state management          │    │
│  │  ├── ModeToggle.tsx    - Research/Ask mode switch                    │    │
│  │  └── UnifiedReportView - Combined report + Q&A view                  │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  UI Sections:                                                        │    │
│  │  ├── History Sidebar   - Previous searches                           │    │
│  │  ├── Input Form        - Query submission                            │    │
│  │  ├── Progress Tab      - Real-time analysis stages                   │    │
│  │  ├── Report Tab        - Final markdown report                       │    │
│  │  ├── References Tab    - Clickable citations                         │    │
│  │  └── Logs Tab          - Backend log viewer                          │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                               Port: 5173                                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ REST API + SSE
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           BACKEND (FastAPI)                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  API Endpoints:                                                      │    │
│  │  ├── POST /api/analyze              - Start new analysis             │    │
│  │  ├── GET  /api/analyze/{id}         - Get results                    │    │
│  │  ├── GET  /api/analyze/{id}/stream  - Stream progress (SSE)          │    │
│  │  ├── POST /api/analyze/{id}/followup- Ask questions                  │    │
│  │  ├── GET  /api/analyze/{id}/export  - Export (BibTeX, RIS, etc.)     │    │
│  │  ├── GET  /api/history              - Search history                 │    │
│  │  └── GET  /api/logs                 - Backend logs                   │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  Background Processing:                                              │    │
│  │  └── ThreadPoolExecutor (4 workers)                                  │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                               Port: 8000                                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ Invokes
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        LANGGRAPH AGENT (agent.py)                            │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                        StateGraph (9 Nodes)                          │    │
│  │                                                                      │    │
│  │    START ──► analyze_topic ──► generate_search_queries               │    │
│  │                                         │                            │    │
│  │                                         ▼                            │    │
│  │              ┌──────────────────► collect_papers ◄────────────┐      │    │
│  │              │                          │                     │      │    │
│  │              │                          ▼ (conditional)       │      │    │
│  │              │                    execute_tools ──────────────┘      │    │
│  │              │                          │                            │    │
│  │              │                          ▼                            │    │
│  │              │              conduct_literature_review                │    │
│  │              │                          │                            │    │
│  │              │                          ▼                            │    │
│  │              └──────────────────  analyze_papers                     │    │
│  │                                         │                            │    │
│  │                                         ▼ (conditional)              │    │
│  │                                   identify_gaps                      │    │
│  │                                         │                            │    │
│  │                                         ▼                            │    │
│  │                                  recommend_papers                    │    │
│  │                                         │                            │    │
│  │                                         ▼                            │    │
│  │                                  generate_report ──► END             │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                     ┌──────────────┼──────────────┐
                     │              │              │
                     ▼              ▼              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           EXTERNAL SERVICES                                  │
│                                                                              │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐                 │
│  │    OpenAI /    │  │   Semantic     │  │                │                 │
│  │   Anthropic    │  │   Scholar      │  │     arXiv      │                 │
│  │     (LLM)      │  │     API        │  │      API       │                 │
│  └────────────────┘  └────────────────┘  └────────────────┘                 │
│                                                                              │
│                      ┌────────────────┐                                      │
│                      │    OpenAlex    │                                      │
│                      │      API       │                                      │
│                      └────────────────┘                                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Complete Process Flow

### Phase 1: User Input & Analysis Initialization

```
┌─────────────────────────────────────────────────────────────┐
│  USER ACTION                                                 │
│  ───────────────────────────────────────────────────────────│
│  User enters: "Machine learning for drug discovery"          │
│  Clicks Search or presses Enter                              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  FRONTEND (App.tsx)                                          │
│  ───────────────────────────────────────────────────────────│
│  1. Validates query (min 3 chars)                            │
│  2. Sets loading state                                       │
│  3. Switches to Progress tab                                 │
│  4. Calls: POST /api/analyze { query, max_iterations: 3 }    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  BACKEND (api.py)                                            │
│  ───────────────────────────────────────────────────────────│
│  1. Generates UUID for analysis                              │
│  2. Creates AnalysisResponse record (status: "pending")      │
│  3. Stores in analyses dict                                  │
│  4. Spawns background task: run_analysis()                   │
│  5. Returns analysis record immediately                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  FRONTEND                                                    │
│  ───────────────────────────────────────────────────────────│
│  Connects to SSE endpoint:                                   │
│  GET /api/analyze/{id}/stream                                │
│  Starts listening for progress events                        │
└─────────────────────────────────────────────────────────────┘
```

### Phase 2: LangGraph Agent Execution

```
┌─────────────────────────────────────────────────────────────┐
│  NODE 1: analyze_topic                                       │
│  ───────────────────────────────────────────────────────────│
│  Purpose: Determine optimal search strategy                  │
│                                                              │
│  Process:                                                    │
│  1. Send query to LLM with TOPIC_ANALYZER_PROMPT             │
│  2. LLM analyzes:                                            │
│     - Topic complexity (narrow/moderate/broad/interdiscipl.) │
│     - Literature size (small/medium/large/vast)              │
│     - Field maturity (emerging/developing/mature)            │
│  3. Calculate recommendations:                               │
│     - Query count: 3-15 (based on complexity)                │
│     - Papers per source: 15-40 (based on literature size)    │
│  4. Create TopicAnalysis object                              │
│                                                              │
│  Output → SSE Event:                                         │
│  {                                                           │
│    "stage": "topic_analysis",                                │
│    "message": "Topic analyzed: interdisciplinary...",        │
│    "data": ["Complexity: interdisciplinary", ...]            │
│  }                                                           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  NODE 2: generate_search_queries                             │
│  ───────────────────────────────────────────────────────────│
│  Purpose: Create diverse academic search queries             │
│                                                              │
│  Process:                                                    │
│  1. Use QUERY_GENERATOR_PROMPT                               │
│  2. Generate queries across dimensions:                      │
│     - Core/Foundational: "drug discovery survey"             │
│     - State-of-the-Art: "ML drug discovery 2023 2024"        │
│     - Review/Survey: "systematic review drug AI"             │
│     - Methodological: "graph neural networks molecules"      │
│     - Applications: "virtual screening deep learning"        │
│     - Challenges: "AI drug discovery limitations"            │
│     - Emerging: "generative models drug design"              │
│  3. Parse and clean queries from LLM response                │
│                                                              │
│  Output → SSE Event:                                         │
│  {                                                           │
│    "stage": "search_queries",                                │
│    "message": "Generated 12 diverse search queries",         │
│    "data": ["drug discovery survey", "ML drug 2024", ...]    │
│  }                                                           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  NODE 3: collect_papers                                      │
│  ───────────────────────────────────────────────────────────│
│  Purpose: Invoke scholarly API tools                         │
│                                                              │
│  Process:                                                    │
│  1. Distribute queries across 3 APIs                         │
│  2. Create LLM prompt requesting tool calls:                 │
│     - search_semantic_scholar("ML drug discovery", limit=25) │
│     - search_arxiv("deep learning molecules", limit=25)      │
│     - search_openalex("AI pharmaceutical", limit=25)         │
│  3. LLM returns message with tool_calls array                │
│                                                              │
│  Output: Message with tool calls (not executed yet)          │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  NODE 4: execute_tools                                       │
│  ───────────────────────────────────────────────────────────│
│  Purpose: Execute API calls and extract citations            │
│                                                              │
│  Process:                                                    │
│  1. Parse tool_calls from last message                       │
│  2. For each tool call:                                      │
│     a. Look up tool function by name                         │
│     b. Invoke tool.invoke(args)                              │
│     c. Tool makes HTTP request to scholarly API              │
│     d. Parse response into formatted paper list              │
│  3. Extract structured citations:                            │
│     - Paper ID, title, authors, year, venue                  │
│     - Citation count, abstract, source API                   │
│  4. Deduplicate by normalized title                          │
│                                                              │
│  Output → SSE Event:                                         │
│  {                                                           │
│    "stage": "collecting",                                    │
│    "message": "Collected 67 papers (Semantic: 25, arXiv: 22, │
│                OpenAlex: 20)",                               │
│    "data": ["[Semantic Scholar] Deep Learning for...", ...]  │
│  }                                                           │
│                                                              │
│  Loop: If more tool calls pending → back to collect_papers   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  NODE 5: conduct_literature_review                           │
│  ───────────────────────────────────────────────────────────│
│  Purpose: Synthesize papers into structured review           │
│                                                              │
│  Process:                                                    │
│  1. Compile top 25 papers with abstracts                     │
│  2. Use LITERATURE_REVIEW_PROMPT                             │
│  3. LLM generates:                                           │
│     - TL;DR summary (2-3 sentences)                          │
│     - Major research themes (3-6)                            │
│     - Methodological landscape                               │
│     - Temporal evolution timeline                            │
│     - Research clusters                                      │
│     - Influential works                                      │
│     - Debates and contradictions                             │
│     - Gap indicators                                         │
│                                                              │
│  Output → SSE Event:                                         │
│  {                                                           │
│    "stage": "literature_review",                             │
│    "message": "Synthesized literature review",               │
│    "data": ["Theme: Graph Neural Networks", ...]             │
│  }                                                           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  NODE 6: analyze_papers                                      │
│  ───────────────────────────────────────────────────────────│
│  Purpose: Extract detailed analysis for gap identification   │
│                                                              │
│  Process:                                                    │
│  1. Use PAPER_ANALYZER_PROMPT                                │
│  2. LLM extracts from papers:                                │
│     - Primary and secondary contributions                    │
│     - Innovation type (theoretical/empirical/applied)        │
│     - Research design and key methods                        │
│     - Datasets and benchmarks used                           │
│     - Quantitative results and comparisons                   │
│     - Stated and implicit limitations                        │
│     - Future work suggestions                                │
│  3. Synthesize cross-paper patterns                          │
│                                                              │
│  Conditional: If < 10 papers → loop back to collect_papers   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  NODE 7: identify_gaps                                       │
│  ───────────────────────────────────────────────────────────│
│  Purpose: Find 7-15+ research gaps                           │
│                                                              │
│  Process:                                                    │
│  1. Compile: literature review + paper analysis + citations  │
│  2. Use GAP_IDENTIFIER_PROMPT requesting JSON output         │
│  3. LLM identifies gaps across 8 categories:                 │
│     - Unanswered questions                                   │
│     - Methodological gaps                                    │
│     - Understudied areas                                     │
│     - Contradictions                                         │
│     - Emerging opportunities                                 │
│     - Scale & generalization gaps                            │
│     - Reproducibility issues                                 │
│     - Theoretical gaps                                       │
│  4. For each gap, LLM provides:                              │
│     - Title, description (3-5 paragraphs)                    │
│     - Supporting evidence with [citations]                   │
│     - 2-4 testable hypotheses                                │
│     - Suggested methodology                                  │
│     - Expected impact                                        │
│     - Difficulty (low/medium/high)                           │
│     - Priority score (0.0-1.0)                               │
│  5. parse_gaps_from_response():                              │
│     - Try JSON parsing from ```json blocks                   │
│     - Fallback to direct JSON                                │
│     - Fallback to markdown regex parsing                     │
│     - Final fallback: single combined gap                    │
│                                                              │
│  Output → SSE Event:                                         │
│  {                                                           │
│    "stage": "gaps",                                          │
│    "message": "Identified 8 research gaps",                  │
│    "data": ["[Methodological] Limited datasets...", ...]     │
│  }                                                           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  NODE 8: recommend_papers                                    │
│  ───────────────────────────────────────────────────────────│
│  Purpose: Suggest papers and approaches for each gap         │
│                                                              │
│  Process:                                                    │
│  1. Use PAPER_RECOMMENDER_PROMPT                             │
│  2. For each gap, LLM provides:                              │
│     - 3-5 recommended papers from collected set              │
│     - Why each paper is relevant                             │
│     - Suggested methodological approaches                    │
│     - Key researchers to follow                              │
│     - Related datasets and resources                         │
│  3. Create GapRecommendation objects                         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  NODE 9: generate_report                                     │
│  ───────────────────────────────────────────────────────────│
│  Purpose: Create publication-quality final report            │
│                                                              │
│  Process:                                                    │
│  1. Use REPORT_GENERATOR_PROMPT                              │
│  2. LLM generates structured markdown:                       │
│                                                              │
│     ## TL;DR                                                 │
│     2-3 sentence summary of key findings                     │
│                                                              │
│     ## 1. Executive Summary                                  │
│     - Research Domain Overview                               │
│     - Key Findings Table (papers, themes, gaps)              │
│     - Top 3 Actionable Insights                              │
│                                                              │
│     ## 2. Current Research Landscape                         │
│     - Overview paragraphs                                    │
│     - Major Research Themes (table)                          │
│     - Methodological Comparison Table                        │
│     - Temporal Evolution                                     │
│                                                              │
│     ## 3. Research Gaps Analysis                             │
│     - Summary table of all gaps                              │
│     - Gaps by category counts                                │
│     - Detailed section for EACH gap:                         │
│       - Type, Priority stars, Difficulty indicator           │
│       - 3-5 paragraph description                            │
│       - Evidence from literature with [citations]            │
│       - Testable hypotheses                                  │
│       - Recommended approach                                 │
│       - Expected impact                                      │
│       - Getting started guide                                │
│                                                              │
│     ## 4. Research Roadmap                                   │
│     - Quick Wins                                             │
│     - Foundation Building                                    │
│     - Ambitious Goals                                        │
│     - Suggested Timeline Table                               │
│                                                              │
│     ## 5. Methodology                                        │
│     - Data sources, paper count, limitations                 │
│                                                              │
│     ## 6. References                                         │
│     - Auto-appended formatted citations                      │
│                                                              │
│  3. Append references section with all citations             │
│  4. Save report to outputs/ directory                        │
│                                                              │
│  Output → SSE Event:                                         │
│  {                                                           │
│    "stage": "complete",                                      │
│    "message": "Generated report (~5,000 words)",             │
│    "data": ["Papers: 67", "Gaps: 8", "Sections: 15"]         │
│  }                                                           │
└─────────────────────────────────────────────────────────────┘
```

### Phase 3: Results Delivery

```
┌─────────────────────────────────────────────────────────────┐
│  BACKEND                                                     │
│  ───────────────────────────────────────────────────────────│
│  1. Stores final state in analysis_states dict               │
│  2. Updates analysis record:                                 │
│     - status: "completed"                                    │
│     - completed_at: timestamp                                │
│     - report: full markdown                                  │
│     - citations: structured list                             │
│  3. Sends final SSE event: { "type": "done" }                │
│  4. Saves report file to outputs/                            │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  FRONTEND                                                    │
│  ───────────────────────────────────────────────────────────│
│  1. Receives "done" event                                    │
│  2. Fetches complete analysis: GET /api/analyze/{id}         │
│  3. Updates currentAnalysis state                            │
│  4. Sets loading = false                                     │
│  5. Switches to Report tab                                   │
│  6. Auto-switches mode to "Ask" (enables Q&A)                │
│  7. Refreshes history sidebar                                │
└─────────────────────────────────────────────────────────────┘
```

### Phase 4: Follow-up Q&A (Post-Analysis)

```
┌─────────────────────────────────────────────────────────────┐
│  USER ACTION                                                 │
│  ───────────────────────────────────────────────────────────│
│  Mode is set to "Ask"                                        │
│  User types: "What datasets are commonly used?"              │
│  Clicks Send                                                 │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  FRONTEND → BACKEND                                          │
│  ───────────────────────────────────────────────────────────│
│  POST /api/analyze/{id}/followup                             │
│  Body: { "question": "What datasets are commonly used?" }    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  BACKEND: ask_followup()                                     │
│  ───────────────────────────────────────────────────────────│
│  1. Retrieve stored agent state from analysis_states         │
│  2. Build context:                                           │
│     - Literature review summary                              │
│     - All citations with abstracts                           │
│     - Identified gaps                                        │
│     - Previous Q&A history                                   │
│  3. Use FOLLOWUP_QA_PROMPT                                   │
│  4. LLM generates answer:                                    │
│     - Cites specific papers [1], [5], [12]                   │
│     - References relevant gaps                               │
│     - Notes limitations                                      │
│  5. Extract citation indices from answer                     │
│  6. Create FollowupAnswer object                             │
│  7. Store in followup_history                                │
│  8. Update analysis_states with new Q&A                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│  FRONTEND                                                    │
│  ───────────────────────────────────────────────────────────│
│  1. Receives FollowupResponse                                │
│  2. Appends to qaHistory state                               │
│  3. Renders in UnifiedReportView:                            │
│     - Question displayed                                     │
│     - Answer with markdown formatting                        │
│     - Clickable citation references                          │
│  4. Auto-scrolls to new answer                               │
└─────────────────────────────────────────────────────────────┘
```

---

## Data Flow Diagrams

### Citation Extraction Flow

```
┌──────────────────┐
│  API Response    │
│  (Raw Text)      │
└────────┬─────────┘
         │
         ▼
┌──────────────────────────────────────────────────────┐
│  extract_citations_from_results(raw_data, source)    │
│  ────────────────────────────────────────────────────│
│  1. Split by paper block delimiter (---\n**N.)       │
│  2. For each block, regex extract:                   │
│     - title: ^([^*]+)\*\*                            │
│     - authors: Authors?:\s*([^\n]+)                  │
│     - year: Year:\s*(\d{4})                          │
│     - venue: Venue:\s*([^\n]+)                       │
│     - citations: Citations?:\s*(\d+)                 │
│     - id: ID:\s*([^\n]+)                             │
│     - abstract: Abstract:\s*([^\n]+...)              │
│  3. Create Citation objects                          │
└────────┬─────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────┐
│  deduplicate_citations(citations)                    │
│  ────────────────────────────────────────────────────│
│  1. Normalize title: lowercase, strip, remove punct  │
│  2. Track seen titles in set                         │
│  3. Only keep first occurrence                       │
└────────┬─────────────────────────────────────────────┘
         │
         ▼
┌──────────────────┐
│  List[Citation]  │
│  (Unique papers) │
└──────────────────┘
```

### Gap Parsing Flow

```
┌──────────────────┐
│  LLM Response    │
│  (JSON/Markdown) │
└────────┬─────────┘
         │
         ▼
┌──────────────────────────────────────────────────────┐
│  parse_gaps_from_response(content, query)            │
│  ────────────────────────────────────────────────────│
│                                                      │
│  Step 1: Try JSON from code block                    │
│  ┌────────────────────────────────────────┐          │
│  │ regex: ```json\s*(.*?)\s*```           │          │
│  │ json.loads() → parse "gaps" array      │          │
│  │ Create ResearchGap for each item       │          │
│  └────────────────┬───────────────────────┘          │
│                   │ If success → return              │
│                   ▼ If fail → continue               │
│                                                      │
│  Step 2: Try direct JSON                             │
│  ┌────────────────────────────────────────┐          │
│  │ json.loads(content.strip())            │          │
│  │ Parse "gaps" array                     │          │
│  └────────────────┬───────────────────────┘          │
│                   │ If success → return              │
│                   ▼ If fail → continue               │
│                                                      │
│  Step 3: Markdown regex parsing                      │
│  ┌────────────────────────────────────────┐          │
│  │ _parse_markdown_gaps(content)          │          │
│  │ Pattern: ### Gap N: Title              │          │
│  │ Extract: type, description, evidence,  │          │
│  │          hypotheses, difficulty,       │          │
│  │          priority                      │          │
│  └────────────────┬───────────────────────┘          │
│                   │ If gaps found → return           │
│                   ▼ If none → continue               │
│                                                      │
│  Step 4: Fallback single gap                         │
│  ┌────────────────────────────────────────┐          │
│  │ _create_fallback_gap(content, query)   │          │
│  │ Creates one combined gap from content  │          │
│  └────────────────────────────────────────┘          │
└────────┬─────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────┐
│  Post-processing                                     │
│  ────────────────────────────────────────────────────│
│  - _normalize_gap_type(): Map variants to standard   │
│  - _extract_citation_numbers(): Find [N] patterns    │
│  - Validate priority (0-1), difficulty (low/med/hi)  │
└────────┬─────────────────────────────────────────────┘
         │
         ▼
┌────────────────────┐
│  List[ResearchGap] │
│  (7-15+ gaps)      │
└────────────────────┘
```

---

## State Transitions

```
┌─────────────────────────────────────────────────────────────┐
│                    Analysis Status Flow                      │
└─────────────────────────────────────────────────────────────┘

    ┌──────────┐
    │ pending  │  ← Initial state after POST /api/analyze
    └────┬─────┘
         │ Background task starts
         ▼
    ┌──────────┐
    │ running  │  ← Agent execution in progress
    └────┬─────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌──────────┐  ┌──────────┐
│completed │  │  failed  │
└──────────┘  └──────────┘
    │
    │ Enables:
    │ - Report viewing
    │ - Follow-up Q&A
    │ - Export functions
    │ - Time travel
    ▼
```

---

## File Outputs

```
outputs/
├── research_gaps_{query}_{timestamp}.md
│   ├── # Research Gap Analysis
│   ├── **Query:** {original query}
│   ├── **Generated:** {datetime}
│   ├── ---
│   └── {Full markdown report with references}

logs/
└── api.log
    ├── 2024-01-01 10:00:00 | INFO     | research_gap_api  | 🚀 Starting...
    ├── 2024-01-01 10:00:05 | INFO     | research_gap_api  | 📊 TOPIC ANALYSIS
    ├── 2024-01-01 10:00:10 | INFO     | research_gap_api  | 🔍 QUERIES: 12
    └── ...
```

---

## Performance Characteristics

| Stage | Typical Duration | Factors |
|-------|-----------------|---------|
| Topic Analysis | 3-5 seconds | LLM response time |
| Query Generation | 3-5 seconds | LLM response time |
| Paper Collection | 10-30 seconds | API rate limits, query count |
| Literature Review | 5-10 seconds | Paper count, LLM response |
| Paper Analysis | 5-10 seconds | Paper count, LLM response |
| Gap Identification | 10-20 seconds | Complexity, LLM response |
| Recommendations | 5-10 seconds | Gap count, LLM response |
| Report Generation | 10-20 seconds | Content size, LLM response |
| **Total** | **60-120 seconds** | Varies by topic complexity |

---

## Error Handling

```
┌─────────────────────────────────────────────────────────────┐
│  Error Propagation Flow                                      │
└─────────────────────────────────────────────────────────────┘

  Agent Node Error
        │
        ▼
  Caught in run_analysis_sync()
        │
        ├──► Log error with traceback
        │
        ├──► Set analysis.status = "failed"
        │
        ├──► Set analysis.error = error message
        │
        └──► Send SSE event:
             {
               "type": "error",
               "stage": "error", 
               "message": "Analysis failed: {error}"
             }
                    │
                    ▼
             Frontend displays error banner
             User can retry or start new search
```

---

## Security Considerations

1. **API Keys**: Stored in `.env`, never committed to git
2. **CORS**: Restricted to localhost origins
3. **Input Validation**: Pydantic models validate all inputs
4. **Rate Limiting**: Respects scholarly API rate limits
5. **No User Data Storage**: In-memory only (demo mode)

---

This document provides a complete understanding of how the Research Gap Finder processes queries from start to finish, including all intermediate steps, data transformations, and system interactions.
