"""TextAgent A2A Server.

Run this script to start the TextAgent as an A2A server.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.text_agent import TextAgent
from a2a.server import A2AServer


def main():
    """Start TextAgent A2A server."""
    agent = TextAgent(enable_a2a=True)
    server = A2AServer(agent, host="0.0.0.0", port=8001)
    print(f"Starting TextAgent A2A server on http://0.0.0.0:8001")
    print(f"Agent card: http://0.0.0.0:8001/.well-known/agent.json")
    server.run()


if __name__ == "__main__":
    main()
