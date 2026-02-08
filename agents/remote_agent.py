"""Remote Agent Wrapper for A2A Protocol.

This module provides a wrapper class that represents a remote agent
accessible via A2A protocol, allowing it to be used as a sub-agent.
"""

from typing import Dict, Any
from .base_agent import BaseAgent, AgentCard, AgentResponse


class RemoteAgent(BaseAgent):
    """Wrapper for a remote agent accessible via A2A protocol."""

    def __init__(self, agent_url: str, agent_card: AgentCard = None):
        if agent_card is None:
            agent_card = AgentCard(
                name="RemoteAgent",
                description="Remote agent accessible via A2A protocol",
                capabilities=["remote_execution"]
            )

        # Don't pass enable_a2a=True to BaseAgent — we manage our own client
        super().__init__(agent_card, enable_a2a=False, agent_url=agent_url)
        self.agent_url = agent_url
        # Lazy import to avoid circular dependency
        from a2a.client import A2AClient
        self._a2a_client = A2AClient(agent_url)
        self._agent_card_fetched = False

    async def _fetch_agent_card(self):
        """Fetch agent card from remote agent."""
        if not self._agent_card_fetched:
            try:
                card_data = await self._a2a_client.get_agent_card()
                self.agent_card = AgentCard(
                    name=card_data.get("name", "RemoteAgent"),
                    description=card_data.get("description", ""),
                    capabilities=card_data.get("capabilities", []),
                    version=card_data.get("version", "1.0.0"),
                    agent_id=card_data.get("agent_id")
                )
                self._agent_card_fetched = True
            except Exception as e:
                self.agent_logger.logger.warning(
                    f"Failed to fetch agent card from {self.agent_url}: {e}"
                )

    async def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """Execute task on remote agent via A2A protocol."""
        await self._fetch_agent_card()
        return await self._a2a_client.execute(task)

    async def close(self):
        """Close the A2A client."""
        if self._a2a_client:
            await self._a2a_client.close()
