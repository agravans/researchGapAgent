#!/usr/bin/env python3
"""
Research Gap Finding Agent - Main Entry Point

This script provides a command-line interface for finding research gaps
in any academic domain using LangGraph and free scholarly APIs.

Usage:
    python main.py "your research topic or question"
    python main.py --interactive
    python main.py --help
"""

import argparse
import sys
import os
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv


def check_environment():
    """Check that required environment variables are set."""
    load_dotenv()
    
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    
    if not openai_key and not anthropic_key:
        print("❌ Error: No API key found!")
        print("\nPlease set either OPENAI_API_KEY or ANTHROPIC_API_KEY in your .env file.")
        print("You can copy .env.example to .env and add your keys.")
        return False
    
    model_name = os.getenv("MODEL_NAME", "gpt-4o")
    print(f"✓ Using model: {model_name}")
    
    if "gpt" in model_name.lower() and not openai_key:
        print("❌ Error: GPT model selected but OPENAI_API_KEY not set!")
        return False
    
    if "claude" in model_name.lower() and not anthropic_key:
        print("❌ Error: Claude model selected but ANTHROPIC_API_KEY not set!")
        return False
    
    return True


def save_report(report: str, query: str, output_dir: str = "outputs"):
    """Save the generated report to a file."""
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Generate filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_query = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in query)
    safe_query = safe_query[:50].strip()
    filename = f"research_gaps_{safe_query}_{timestamp}.md"
    
    filepath = output_path / filename
    
    # Write report
    with open(filepath, 'w') as f:
        f.write(f"# Research Gap Analysis Report\n\n")
        f.write(f"**Query:** {query}\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        f.write(report)
    
    return filepath


def run_analysis(query: str, max_iterations: int = 3, save_output: bool = True):
    """Run the research gap analysis."""
    from agent import ResearchGapAgent
    
    print("\n" + "=" * 60)
    print("🔬 RESEARCH GAP FINDING AGENT")
    print("=" * 60)
    print(f"\n📝 Research Topic: {query}")
    print(f"🔄 Max Iterations: {max_iterations}")
    print("\n" + "-" * 60)
    
    # Create and run agent
    agent = ResearchGapAgent(max_iterations=max_iterations)
    result = agent.find_gaps(query, verbose=True)
    
    # Get the report
    report = agent.get_report(result)
    
    # Display report
    print("\n" + "=" * 60)
    print("📊 RESEARCH GAP ANALYSIS REPORT")
    print("=" * 60 + "\n")
    print(report)
    
    # Save report
    if save_output:
        filepath = save_report(report, query)
        print(f"\n💾 Report saved to: {filepath}")
    
    return result


def interactive_mode():
    """Run in interactive mode for multiple queries."""
    print("\n" + "=" * 60)
    print("🔬 RESEARCH GAP FINDING AGENT - Interactive Mode")
    print("=" * 60)
    print("\nEnter a research topic to analyze, or 'quit' to exit.\n")
    
    while True:
        try:
            query = input("\n📝 Research topic: ").strip()
            
            if query.lower() in ('quit', 'exit', 'q'):
                print("\n👋 Goodbye!")
                break
            
            if not query:
                print("Please enter a research topic.")
                continue
            
            # Ask for iterations
            iter_input = input("🔄 Max iterations (default 3): ").strip()
            max_iterations = int(iter_input) if iter_input.isdigit() else 3
            
            run_analysis(query, max_iterations=max_iterations)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again with a different query.")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Find research gaps in any academic domain using AI-powered analysis.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "machine learning for drug discovery"
  python main.py "climate change impact on agriculture" --iterations 5
  python main.py --interactive

The agent will:
  1. Generate search queries for your topic
  2. Collect papers from Semantic Scholar, OpenAlex, and arXiv
  3. Analyze papers for findings, methods, and limitations
  4. Identify research gaps and emerging opportunities
  5. Generate a structured report with recommendations
        """
    )
    
    parser.add_argument(
        "query",
        nargs="?",
        help="Research topic or question to analyze"
    )
    
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Run in interactive mode for multiple queries"
    )
    
    parser.add_argument(
        "-n", "--iterations",
        type=int,
        default=3,
        help="Maximum number of search/analysis iterations (default: 3)"
    )
    
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save the report to a file"
    )
    
    args = parser.parse_args()
    
    # Check environment
    if not check_environment():
        sys.exit(1)
    
    # Run in appropriate mode
    if args.interactive:
        interactive_mode()
    elif args.query:
        run_analysis(
            args.query,
            max_iterations=args.iterations,
            save_output=not args.no_save
        )
    else:
        parser.print_help()
        print("\n💡 Tip: Use --interactive for a continuous session")


if __name__ == "__main__":
    main()
