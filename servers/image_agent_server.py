"""ImageAgent A2A Server.

Run this script to start the ImageAgent as an A2A server.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.image_agent import ImageAgent
from a2a.server import A2AServer


def main():
    """Start ImageAgent A2A server."""
    agent = ImageAgent(enable_a2a=True)
    server = A2AServer(agent, host="0.0.0.0", port=8002)
    print(f"Starting ImageAgent A2A server on http://0.0.0.0:8002")
    print(f"Agent card: http://0.0.0.0:8002/.well-known/agent.json")
    server.run()


if __name__ == "__main__":
    main()
