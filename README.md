# WebGuard A2A: Multi-Agent Content Safety System

WebGuard A2A is a multi-agent system for identifying and moderating potentially unsafe web content, designed to make the internet safer for children. It uses Google Cloud's Vision and Natural Language AI models, orchestrated through specialized agents that communicate via an Agent-to-Agent (A2A) protocol.

## Architecture

```
OrchestratorAgent
    |
    +-- ScraperAPI (fetch & extract content)
    |
    +-- TextAgent (Cloud NL content moderation)
    |
    +-- ImageAgent (Cloud Vision SafeSearch + label detection)
    |
    +-- ReasonerAgent (Gemini 2.0 Flash - synthesizes final assessment)
```

1. **OrchestratorAgent**: Scrapes web content and routes tasks to specialized sub-agents
2. **TextAgent**: Analyzes text for NSFW categories using Cloud Natural Language API
3. **ImageAgent**: Detects unsafe images using Cloud Vision SafeSearch and weapon/firearm label detection
4. **ReasonerAgent**: Synthesizes results from TextAgent and ImageAgent into a final safety assessment (Gemini 2.0 Flash)
5. **VideoAgent**: Placeholder for future video content analysis

The system supports both local sub-agent composition and remote A2A protocol communication.

<img width="1107" alt="image" src="https://github.com/snrism/webguard/assets/2106559/236a102e-ac17-41f7-b8c2-b3e873b23f27">

## Quick Start

```bash
# 1. Set up virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Set credentials
export GCP_PROJECT_ID="your-gcp-project-id"
export SCRAPER_API_KEY="your-scraper-api-key"
export GOOGLE_SERVICE_ACCOUNT_KEY="/path/to/service-account.json"
# OR: gcloud auth application-default login

# 3. Enable APIs
gcloud services enable language.googleapis.com vision.googleapis.com --project=$GCP_PROJECT_ID

# 4. Run
python main.py https://example.com
```

See `QUICKSTART.md` for detailed setup instructions.

## Usage

```bash
# Analyze a website
python main.py https://example.com

# Skip image analysis (faster)
python main.py https://example.com --no-images

# Skip text analysis
python main.py https://example.com --no-text

# Use A2A protocol (agents as separate services)
./start_agents.sh
python main.py https://example.com --a2a
```

## A2A Protocol

WebGuard supports the A2A protocol for distributed agent communication. Agents can run as separate HTTP services:

```bash
# Start agent servers
./start_agents.sh

# Run with A2A protocol
python main.py https://example.com --a2a

# Custom agent URLs
python main.py https://example.com --a2a \
  --text-agent-url http://localhost:8001 \
  --image-agent-url http://localhost:8002 \
  --reasoner-agent-url http://localhost:8003
```

## License

WebGuard is released under the MIT License. See the [LICENSE](LICENSE) file for more details.
