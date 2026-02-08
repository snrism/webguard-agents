"""ReasonerAgent A2A Server.

Run this script to start the ReasonerAgent as an A2A server.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.reasoner_agent import ReasonerAgent
from a2a.server import A2AServer


def main():
    """Start ReasonerAgent A2A server."""
    agent = ReasonerAgent(enable_a2a=True)
    server = A2AServer(agent, host="0.0.0.0", port=8003)
    print(f"Starting ReasonerAgent A2A server on http://0.0.0.0:8003")
    print(f"Agent card: http://0.0.0.0:8003/.well-known/agent.json")
    server.run()


if __name__ == "__main__":
    main()
