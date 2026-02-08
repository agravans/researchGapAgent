# Research Gap Finder

An AI-powered research gap analysis tool that identifies under-explored areas, methodological gaps, and emerging opportunities in academic literature using LangGraph and multiple scholarly APIs.

![Research Gap Finder](graph_visualization.png)

## Features

- **Multi-Source Paper Collection** - Fetches papers from Semantic Scholar, arXiv, and OpenAlex
- **Intelligent Topic Analysis** - Dynamically determines search depth (3-15 queries)
- **Literature Review Synthesis** - AI-generated comprehensive reviews
- **Gap Identification** - Identifies 7-15+ research gaps across 8 categories
- **Citation Tracking** - Clickable citations with paper links
- **Follow-up Q&A** - Perplexity-style conversational interface
- **Multi-Format Export** - BibTeX, RIS, Markdown, DOCX, JSON
- **Real-time Progress** - Live streaming of analysis stages

## Requirements

- **Python**: 3.10 or higher
- **Node.js**: 18.x or higher
- **npm**: 9.x or higher
- **API Key**: OpenAI or Anthropic (at least one required)

## Quick Start

### 1. Clone and Navigate

```bash
cd sciSpace
```

### 2. Set Up Environment Variables

Copy the example environment file and add your API keys:

#### macOS / Linux

```bash
cp .env.example .env
```

#### Windows (Command Prompt)

```cmd
copy .env.example .env
```

#### Windows (PowerShell)

```powershell
Copy-Item .env.example .env
```

Edit the `.env` file with your API keys:

```env
# Required: At least one LLM API key
OPENAI_API_KEY=sk-your-openai-key-here
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key-here

# Model Selection (default: gpt-4o)
MODEL_NAME=gpt-4o

# Optional: Increases API rate limits
SEMANTIC_SCHOLAR_API_KEY=
OPENALEX_EMAIL=your@email.com
```

### 3. Install Backend Dependencies

#### macOS / Linux

```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### Windows (Command Prompt)

```cmd
:: Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate

:: Install dependencies
pip install -r requirements.txt
```

#### Windows (PowerShell)

```powershell
# Create virtual environment (recommended)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 4. Install Frontend Dependencies

#### macOS / Linux / Windows

```bash
cd frontend
npm install
cd ..
```

### 5. Start the Application

You need two terminal windows - one for the backend and one for the frontend.

#### Terminal 1: Backend Server

##### macOS / Linux

```bash
cd backend
uvicorn api:app --reload --port 8000
```

##### Windows

```cmd
cd backend
uvicorn api:app --reload --port 8000
```

#### Terminal 2: Frontend Server

##### macOS / Linux / Windows

```bash
cd frontend
npm run dev
```

### 6. Access the Application

Open your browser and navigate to:

- **Frontend**: http://localhost:5173
- **Backend API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs

---

## Detailed Installation Guide

### macOS

```bash
# 1. Ensure Python 3.10+ is installed
python3 --version

# 2. Ensure Node.js 18+ is installed
node --version
npm --version

# 3. Install Homebrew packages if needed
brew install python@3.11 node

# 4. Set up the project
cd sciSpace
cp .env.example .env
# Edit .env with your API keys

# 5. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 6. Install Python dependencies
pip install -r requirements.txt

# 7. Install frontend dependencies
cd frontend
npm install
cd ..

# 8. Start backend (Terminal 1)
cd backend
uvicorn api:app --reload --port 8000

# 9. Start frontend (Terminal 2)
cd frontend
npm run dev
```

### Windows

```cmd
:: 1. Ensure Python 3.10+ is installed
python --version

:: 2. Ensure Node.js 18+ is installed
node --version
npm --version

:: 3. Download installers if needed:
::    Python: https://www.python.org/downloads/
::    Node.js: https://nodejs.org/

:: 4. Set up the project
cd sciSpace
copy .env.example .env
:: Edit .env with your API keys using Notepad or VS Code

:: 5. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

:: 6. Install Python dependencies
pip install -r requirements.txt

:: 7. Install frontend dependencies
cd frontend
npm install
cd ..

:: 8. Start backend (Terminal 1)
cd backend
uvicorn api:app --reload --port 8000

:: 9. Start frontend (Terminal 2)
cd frontend
npm run dev
```

### Linux (Ubuntu/Debian)

```bash
# 1. Install Python 3.10+ if needed
sudo apt update
sudo apt install python3.11 python3.11-venv python3-pip

# 2. Install Node.js 18+ if needed
curl -fsSL https://deb.nodesource.com/setup_18.x | sudo -E bash -
sudo apt install nodejs

# 3. Set up the project
cd sciSpace
cp .env.example .env
# Edit .env with your API keys: nano .env

# 4. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 5. Install Python dependencies
pip install -r requirements.txt

# 6. Install frontend dependencies
cd frontend
npm install
cd ..

# 7. Start backend (Terminal 1)
cd backend
uvicorn api:app --reload --port 8000

# 8. Start frontend (Terminal 2)
cd frontend
npm run dev
```

---

## Environment Variables Reference

Create a `.env` file in the root directory with the following variables:

```env
# =============================================================================
# LLM Configuration (Required: At least one)
# =============================================================================

# OpenAI API Key - Get from https://platform.openai.com/api-keys
OPENAI_API_KEY=sk-proj-your-key-here

# Anthropic API Key - Get from https://console.anthropic.com/
ANTHROPIC_API_KEY=sk-ant-api03-your-key-here

# Model Selection
# Options: gpt-4o, gpt-4-turbo, claude-sonnet-4-20250514
MODEL_NAME=gpt-4o

# =============================================================================
# Scholarly API Configuration (Optional - Increases Rate Limits)
# =============================================================================

# Semantic Scholar API Key
# Get from https://www.semanticscholar.org/product/api
# Without key: 100 requests per 5 minutes
# With key: 1,000 requests per 5 minutes
SEMANTIC_SCHOLAR_API_KEY=

# OpenAlex Polite Pool Email
# Provide your email for higher rate limits (100,000/day vs 10,000/day)
# More info: https://docs.openalex.org/how-to-use-the-api/rate-limits-and-authentication
OPENALEX_EMAIL=your@email.com
```

---

## Usage

### Starting a Research Analysis

1. Open http://localhost:5173 in your browser
2. Enter a research topic or question in the input field
3. Click Search or press Enter
4. Watch the Progress tab for real-time updates
5. View the completed report in the Report tab

### Example Queries

- "Machine learning for drug discovery"
- "Transformer architectures for scientific text understanding"
- "Federated learning privacy preservation techniques"
- "Quantum computing algorithms for optimization"

### Follow-up Questions

After an analysis completes:
1. The mode automatically switches to "Ask"
2. Type questions about the research in the input field
3. Receive citation-backed answers from the AI

### Exporting Results

1. Select citation style (APA, MLA, Chicago, Harvard, IEEE)
2. Click Export and choose format:
   - **Markdown** (.md) - Formatted text
   - **Word** (.docx) - Microsoft Word document
   - **BibTeX** (.bib) - For LaTeX users
   - **RIS** (.ris) - For Zotero, Mendeley, EndNote
   - **JSON** (.json) - Raw data export

---

## Project Structure

```
sciSpace/
├── agent.py                 # Main LangGraph agent (9 nodes)
├── state.py                 # Pydantic data models
├── main.py                  # CLI entry point
├── .env                     # Your environment variables
├── .env.example             # Template for environment variables
├── requirements.txt         # Python dependencies
│
├── backend/
│   ├── api.py               # FastAPI server
│   └── requirements.txt     # Backend-specific dependencies
│
├── frontend/
│   ├── src/
│   │   ├── App.tsx          # Main React component
│   │   ├── api.ts           # API client functions
│   │   ├── types.ts         # TypeScript interfaces
│   │   └── components/      # React components
│   ├── package.json         # Frontend dependencies
│   └── vite.config.ts       # Vite configuration
│
├── tools/
│   └── api_tools.py         # Scholarly API tools
│
├── subgraphs/               # Modular agent subgraphs
│
├── outputs/                 # Generated reports
├── logs/                    # Backend logs
│
├── README.md                # This file
├── FLOW_ARCHITECTURE.md     # Detailed system flow
└── AGENTS.md                # Complete system documentation
```

---

## Troubleshooting

### Common Issues

#### "Module not found" errors

Ensure you've activated the virtual environment:

```bash
# macOS/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

#### "Port already in use" error

Kill existing processes on the port:

```bash
# macOS/Linux
lsof -ti:8000 | xargs kill -9
lsof -ti:5173 | xargs kill -9

# Windows
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

#### API Key errors

1. Verify your `.env` file exists in the root directory
2. Check that at least one LLM API key is set
3. Ensure there are no extra spaces in the key values

#### Frontend not connecting to backend

1. Ensure backend is running on port 8000
2. Check CORS settings if using different ports
3. Verify no firewall blocking localhost connections

#### Slow paper collection

- arXiv has a rate limit of 1 request per 3 seconds
- Consider adding `SEMANTIC_SCHOLAR_API_KEY` for faster searches
- Add `OPENALEX_EMAIL` for higher rate limits

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/analyze` | POST | Start new analysis |
| `/api/analyze/{id}` | GET | Get analysis results |
| `/api/analyze/{id}/stream` | GET | Stream progress (SSE) |
| `/api/analyze/{id}/followup` | POST | Ask follow-up question |
| `/api/analyze/{id}/export` | GET | Export results |
| `/api/history` | GET | Get search history |
| `/api/logs` | GET | Get backend logs |

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

---

## License

MIT License - See LICENSE file for details.

---

## Acknowledgments

- [LangGraph](https://github.com/langchain-ai/langgraph) - Agent orchestration
- [LangChain](https://github.com/langchain-ai/langchain) - LLM integration
- [Semantic Scholar](https://www.semanticscholar.org/) - Academic paper API
- [arXiv](https://arxiv.org/) - Preprint repository
- [OpenAlex](https://openalex.org/) - Open academic metadata

---

## Support

For issues and questions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review the [FLOW_ARCHITECTURE.md](FLOW_ARCHITECTURE.md) for system details
3. Check [AGENTS.md](AGENTS.md) for complete documentation
