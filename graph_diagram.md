# Research Gap Finding Agent - Graph Structure

## Enhanced Multi-API Analysis Pipeline

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	analyze_topic(analyze_topic)
	generate_search_queries(generate_search_queries)
	collect_papers(collect_papers)
	execute_tools(execute_tools)
	conduct_literature_review(conduct_literature_review)
	analyze_papers(analyze_papers)
	identify_gaps(identify_gaps)
	generate_report(generate_report)
	__end__([<p>__end__</p>]):::last
	__start__ --> analyze_topic;
	analyze_papers -.-> collect_papers;
	analyze_papers -.-> identify_gaps;
	analyze_topic --> generate_search_queries;
	collect_papers -.-> conduct_literature_review;
	collect_papers -.-> execute_tools;
	conduct_literature_review --> analyze_papers;
	execute_tools -. &nbsp;execute_tools&nbsp; .-> collect_papers;
	execute_tools -.-> conduct_literature_review;
	generate_search_queries --> collect_papers;
	identify_gaps --> generate_report;
	generate_report --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```

## Node Descriptions

| Node | Description |
|------|-------------|
| `__start__` | Entry point - receives user query |
| `generate_search_queries` | Transforms topic into 4-5 optimized search queries |
| `collect_papers` | Plans PARALLEL API searches across all 3 sources |
| `execute_tools` | Executes Semantic Scholar, arXiv, OpenAlex APIs in parallel |
| `conduct_literature_review` | Synthesizes 50+ papers into structured review |
| `analyze_papers` | Extracts findings, methods, limitations, contradictions |
| `identify_gaps` | Identifies 7-15+ research gaps (no artificial limit) |
| `generate_report` | Creates publication-quality report with 40+ references |
| `__end__` | Exit point - returns final state |

## API Tools Used

| Tool | API | Purpose | Speed |
|------|-----|---------|-------|
| `search_semantic_scholar` | Semantic Scholar | Primary search, citations | Medium |
| `search_arxiv` | arXiv | Preprints, ML/AI/Physics | **FAST** |
| `search_openalex` | OpenAlex | Cross-disciplinary | Medium |
| `get_paper_details` | Semantic Scholar | Full metadata | Fast |
| `get_paper_references` | Semantic Scholar | Cited papers | Fast |
| `get_paper_citations` | Semantic Scholar | Citing papers | Fast |

## Gap Types Identified

- Unanswered questions
- Methodological gaps
- Understudied areas
- Contradictions
- Emerging opportunities
- Scale & generalization gaps
- Reproducibility issues
- Theoretical gaps
