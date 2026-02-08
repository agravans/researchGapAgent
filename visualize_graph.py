"""
Visualize the Research Gap Finding Agent LangGraph structure.

This script generates visual representations of the agent's graph structure,
showing all nodes, edges, and the flow of data through the system.
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from agent import build_research_gap_agent


def save_mermaid_diagram(graph, output_path: str = "graph_diagram.md"):
    """Save the graph as a Mermaid diagram markdown file."""
    mermaid_code = graph.get_graph().draw_mermaid()
    
    with open(output_path, 'w') as f:
        f.write("# Research Gap Finding Agent - Graph Structure\n\n")
        f.write("## Enhanced Multi-API Analysis Pipeline\n\n")
        f.write("```mermaid\n")
        f.write(mermaid_code)
        f.write("\n```\n\n")
        f.write("## Node Descriptions\n\n")
        f.write("| Node | Description |\n")
        f.write("|------|-------------|\n")
        f.write("| `__start__` | Entry point - receives user query |\n")
        f.write("| `generate_search_queries` | Transforms topic into 4-5 optimized search queries |\n")
        f.write("| `collect_papers` | Plans PARALLEL API searches across all 3 sources |\n")
        f.write("| `execute_tools` | Executes Semantic Scholar, arXiv, OpenAlex APIs in parallel |\n")
        f.write("| `conduct_literature_review` | Synthesizes 50+ papers into structured review |\n")
        f.write("| `analyze_papers` | Extracts findings, methods, limitations, contradictions |\n")
        f.write("| `identify_gaps` | Identifies 7-15+ research gaps (no artificial limit) |\n")
        f.write("| `generate_report` | Creates publication-quality report with 40+ references |\n")
        f.write("| `__end__` | Exit point - returns final state |\n")
        f.write("\n## API Tools Used\n\n")
        f.write("| Tool | API | Purpose | Speed |\n")
        f.write("|------|-----|---------|-------|\n")
        f.write("| `search_semantic_scholar` | Semantic Scholar | Primary search, citations | Medium |\n")
        f.write("| `search_arxiv` | arXiv | Preprints, ML/AI/Physics | **FAST** |\n")
        f.write("| `search_openalex` | OpenAlex | Cross-disciplinary | Medium |\n")
        f.write("| `get_paper_details` | Semantic Scholar | Full metadata | Fast |\n")
        f.write("| `get_paper_references` | Semantic Scholar | Cited papers | Fast |\n")
        f.write("| `get_paper_citations` | Semantic Scholar | Citing papers | Fast |\n")
        f.write("\n## Gap Types Identified\n\n")
        f.write("- Unanswered questions\n")
        f.write("- Methodological gaps\n")
        f.write("- Understudied areas\n")
        f.write("- Contradictions\n")
        f.write("- Emerging opportunities\n")
        f.write("- Scale & generalization gaps\n")
        f.write("- Reproducibility issues\n")
        f.write("- Theoretical gaps\n")
    
    print(f"✅ Mermaid diagram saved to: {output_path}")
    return mermaid_code


def save_png_image(graph, output_path: str = "graph_visualization.png"):
    """Save the graph as a PNG image using mermaid rendering."""
    try:
        # Try to use the built-in PNG generation
        png_data = graph.get_graph().draw_mermaid_png()
        
        with open(output_path, 'wb') as f:
            f.write(png_data)
        
        print(f"✅ PNG image saved to: {output_path}")
        return True
    except Exception as e:
        print(f"⚠️ Could not generate PNG directly: {e}")
        print("   Falling back to ASCII visualization...")
        return False


def save_ascii_diagram(output_path: str = "graph_ascii.txt"):
    """Save an ASCII art representation of the graph."""
    ascii_diagram = r"""
================================================================================
           RESEARCH GAP FINDING AGENT - LANGGRAPH VISUALIZATION
                    Enhanced Multi-API Analysis Pipeline
================================================================================

                                    +----------+
                                    |  START   |
                                    +----+-----+
                                         |
                                         v
                        +--------------------------------+
                        |   generate_search_queries      |
                        |   -------------------------    |
                        |   * Input: user_query          |
                        |   * Output: 4-5 search queries |
                        |   * Optimized for APIs         |
                        +---------------+----------------+
                                        |
                                        v
                        +--------------------------------+
                        |       collect_papers           |
                        |   -------------------------    |
                        |   * Plans PARALLEL API calls   |
                        |   * Uses ALL THREE APIs:       |<--------------+
                        |     - Semantic Scholar (30)    |               |
                        |     - arXiv x2 (25+20) FAST!   |               |
                        |     - OpenAlex (25)            |               |
                        |   * Target: 50+ unique papers  |               |
                        +---------------+----------------+               |
                                        |                                |
                                        v                                |
                              +------------------+                        |
                              | has tool_calls?  |                        |
                              +--------+---------+                        |
                                  yes/ | \no                              |
                                     / |  \                               |
                                    /  |   \                              |
                                   v   |    v                             |
              +------------------------+-----+                            |
              |        execute_tools         |                            |
              |   -------------------------  |                            |
              |   Parallel API Execution:    |                            |
              |   +---------------------+    |                            |
              |   | Semantic Scholar    |    |                            |
              |   | (citations, meta)   |    |                            |
              |   +---------------------+    |                            |
              |   +---------------------+    |                            |
              |   | arXiv (FAST!)       |    |                            |
              |   | (preprints, latest) |    |                            |
              |   +---------------------+    |                            |
              |   +---------------------+    |                            |
              |   | OpenAlex            |    |                            |
              |   | (cross-disciplinary)|    |                            |
              |   +---------------------+    |                            |
              |   * Extracts citations       |                            |
              |   * Deduplicates by title    |----------------------------+
              +--------------+---------------+     (loop if more tools)
                             |
                             | (when done collecting)
                             v
              +--------------------------------+
              |   conduct_literature_review    |
              |   -------------------------    |
              |   * Synthesizes 50+ papers     |
              |   * Identifies major themes    |
              |   * Catalogs methodologies     |
              |   * Analyzes temporal trends   |
              |   * Maps research landscape    |
              +---------------+----------------+
                              |
                              v
              +--------------------------------+
              |        analyze_papers          |
              |   -------------------------    |
              |   * Extracts key findings      |
              |   * Documents methods          |
              |   * Notes limitations          |
              |   * Captures future work       |
              |   * Identifies contradictions  |
              +---------------+----------------+
                              |
                              v
                    +------------------+
                    | enough papers?   |
                    +--------+---------+
                        yes/ | \no
                           / |  \
                          /  |   \--------------------+
                         v   |                        |
              +--------------------------------+      |
              |        identify_gaps           |      |
              |   -------------------------    |      |
              |   Gap Types Identified:        |      |
              |   * Unanswered questions       |      |
              |   * Methodological gaps        |      |
              |   * Understudied areas         |      |
              |   * Contradictions             |      |
              |   * Emerging opportunities     |      |
              |   * Scale & generalization     |      |
              |   * Reproducibility issues     |      |
              |   * Theoretical gaps           |      |
              |                                |      |
              |   NO LIMIT on gaps (7-15+)     |      |
              |   Each gap: 3-5 paragraphs     |      |
              |   Cites papers [1], [2]...     |      |
              +---------------+----------------+      |
                              |                      |
                              v                      |
              +--------------------------------+      |
              |       generate_report          |      |
              |   -------------------------    |      |
              |   Publication-Quality Report:  |      |
              |   1. Executive summary         |      |
              |   2. Literature review         |      |
              |   3. ALL gaps (detailed)       |      |
              |   4. Research roadmap          |      |
              |   5. Methodology note          |      |
              |   6. Full references (40+)     |      |
              +---------------+----------------+      |
                              |                      |
                              v                      |
                         +--------+                  |
                         |  END   |                  |
                         +--------+                  |
                                                     |
                              +-----------------------+
                              | (iterate: collect more papers)
                              v
                       Back to collect_papers


================================================================================
                              TOOLS AVAILABLE
================================================================================
  Tool Name                  | API              | Purpose                | Speed
  ---------------------------------------------------------------------------
  search_semantic_scholar    | Semantic Scholar | Primary paper search   | Medium
  search_arxiv               | arXiv            | Preprints, ML/AI/Phys  | FAST
  search_openalex            | OpenAlex         | Cross-disciplinary     | Medium
  get_paper_details          | Semantic Scholar | Full paper metadata    | Fast
  get_paper_references       | Semantic Scholar | Papers cited by target | Fast
  get_paper_citations        | Semantic Scholar | Papers citing target   | Fast
================================================================================

================================================================================
                              STATE SCHEMA
================================================================================
  Field               | Type                | Description
  ---------------------------------------------------------------------------
  messages            | list[AnyMessage]    | Conversation history (accumulates)
  user_query          | str                 | Original research topic
  search_queries      | list[str]           | Generated search queries (4-5)
  collected_papers    | list[dict]          | Raw API responses
  citations           | list[Citation]      | Structured paper citations (50+)
  paper_analyses      | list[PaperSummary]  | Analyzed paper data
  literature_review   | LiteratureReview    | Structured lit review
  identified_gaps     | list[ResearchGap]   | ALL research gaps (7-15+)
  final_report        | str                 | Publication-quality report
  iteration_count     | int                 | Current iteration number
  max_iterations      | int                 | Maximum allowed iterations
================================================================================

================================================================================
                              GAP TYPES IDENTIFIED
================================================================================
  Type                       | Description
  ---------------------------------------------------------------------------
  unanswered_question        | Important questions not fully addressed
  methodological             | Missing methods, datasets, or evaluations
  understudied_area          | Topics with limited research
  contradiction              | Conflicting findings needing resolution
  emerging_opportunity       | New applications or directions
  scale_gap                  | Studies not tested at scale
  reproducibility            | Missing code/data or unclear methods
  theoretical                | Missing frameworks or unexplained phenomena
================================================================================
"""
    
    with open(output_path, 'w') as f:
        f.write(ascii_diagram)
    
    print(f"✅ ASCII diagram saved to: {output_path}")
    return ascii_diagram


def main():
    """Generate all visualizations."""
    print("\n🎨 Generating LangGraph Visualizations...")
    print("=" * 50)
    
    # Build the graph
    print("\n📦 Building agent graph...")
    graph = build_research_gap_agent()
    
    # Create output directory
    output_dir = Path(__file__).parent
    
    # 1. Save Mermaid diagram
    print("\n1️⃣ Generating Mermaid diagram...")
    mermaid_path = output_dir / "graph_diagram.md"
    mermaid_code = save_mermaid_diagram(graph, str(mermaid_path))
    
    # 2. Try to save PNG
    print("\n2️⃣ Generating PNG image...")
    png_path = output_dir / "graph_visualization.png"
    png_success = save_png_image(graph, str(png_path))
    
    # 3. Save ASCII diagram (always works)
    print("\n3️⃣ Generating ASCII diagram...")
    ascii_path = output_dir / "graph_ascii.txt"
    save_ascii_diagram(str(ascii_path))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 VISUALIZATION SUMMARY")
    print("=" * 50)
    print(f"\n✅ Files created in: {output_dir}")
    print(f"   • graph_diagram.md   - Mermaid diagram (view in GitHub/VSCode)")
    print(f"   • graph_ascii.txt    - ASCII art diagram")
    if png_success:
        print(f"   • graph_visualization.png - PNG image")
    
    print("\n💡 To view the Mermaid diagram:")
    print("   - Open graph_diagram.md in VSCode with Mermaid extension")
    print("   - Or paste the mermaid code into https://mermaid.live")
    
    # Print the mermaid code for easy copying
    print("\n📋 Mermaid Code (copy to mermaid.live):")
    print("-" * 50)
    print(mermaid_code)
    print("-" * 50)


if __name__ == "__main__":
    main()
