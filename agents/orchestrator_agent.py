"""Orchestrator Agent - Scrapes content and routes tasks to sub-agents."""

import asyncio
import logging
from typing import Dict, Any, List, Optional, Type

from .base_agent import BaseAgent, AgentCard, AgentResponse, AgentResponseStatus
from .text_agent import TextAgent
from .image_agent import ImageAgent
from .reasoner_agent import ReasonerAgent
from services import scraper

logger = logging.getLogger(__name__)


class OrchestratorAgent(BaseAgent):
    """Orchestrator agent that scrapes content and coordinates sub-agents."""

    def __init__(
        self,
        scraper_api_key: str,
        sub_agents: Optional[List[BaseAgent]] = None,
        enable_a2a: bool = False,
        agent_urls: Optional[Dict[str, str]] = None
    ):
        agent_card = AgentCard(
            name="Orchestrator Agent",
            description="Scrapes web content and orchestrates analysis tasks across specialized agents",
            capabilities=[
                "web_scraping",
                "content_extraction",
                "task_routing",
                "agent_coordination"
            ]
        )
        super().__init__(agent_card, sub_agents, enable_a2a)
        self.scraper_api_key = scraper_api_key
        self.agent_urls = agent_urls or {}

        # If agent_urls provided, create remote agents
        if agent_urls:
            from .remote_agent import RemoteAgent
            from .base_agent import AgentCard as ACard

            remote_agents = []
            for agent_name, url in agent_urls.items():
                remote_agent = RemoteAgent(
                    agent_url=url,
                    agent_card=ACard(
                        name=agent_name,
                        description=f"Remote {agent_name} via A2A",
                        capabilities=[],
                        agent_id=agent_name.lower()
                    )
                )
                remote_agents.append(remote_agent)

            if self.sub_agents is None:
                self.sub_agents = []
            self.sub_agents.extend(remote_agents)

    async def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """
        Execute orchestration task.

        Expected task format:
        {
            "url": "https://example.com",
            "analyze_text": True,
            "analyze_images": True
        }
        """
        with self.agent_logger.task_context(task) as task_id:
            try:
                url = task.get("url")
                if not url:
                    return self._create_error_response("URL is required in task")

                self.agent_logger.log_agent_action("starting_orchestration", {"url": url})

                # Step 1: Scrape content
                self.agent_logger.log_agent_action("scraping_content")
                loop = asyncio.get_running_loop()
                html_content = await loop.run_in_executor(
                    None, scraper.fetch_content, url, self.scraper_api_key
                )
                if not html_content:
                    return self._create_error_response(f"Failed to fetch content from {url}")

                # Step 2: Extract content
                self.agent_logger.log_agent_action("extracting_content")
                texts, image_urls = await loop.run_in_executor(
                    None, scraper.extract_content, html_content, url
                )
                combined_text = " ".join(texts) if texts else ""

                self.agent_logger.log_agent_action(
                    "content_extracted",
                    {
                        "text_length": len(combined_text),
                        "image_count": len(image_urls)
                    }
                )

                if not combined_text and not image_urls:
                    return self._create_error_response(
                        f"No extractable content (text or images) found at {url}"
                    )

                # Step 3: Route tasks to sub-agents with A2A logging
                self.agent_logger.log_agent_action("routing_tasks_to_sub_agents")
                results = {}
                tasks_to_run = []

                # Find and route to TextAgent
                if task.get("analyze_text", True) and texts:
                    text_agent = self._find_agent_by_type(TextAgent)
                    if text_agent:
                        self.agent_logger.log_agent_action(
                            "found_text_agent",
                            {"agent_type": type(text_agent).__name__, "agent_id": getattr(text_agent.agent_card, 'agent_id', 'unknown')}
                        )
                        text_task = {
                            "text": combined_text,
                            "url": url
                        }
                        tasks_to_run.append((
                            "text",
                            self._call_sub_agent(text_agent, text_task)
                        ))
                    else:
                        logger.warning("TextAgent not found in sub_agents - skipping text analysis")

                # Find and route to ImageAgent
                if task.get("analyze_images", True) and image_urls:
                    image_agent = self._find_agent_by_type(ImageAgent)
                    if image_agent:
                        self.agent_logger.log_agent_action(
                            "found_image_agent",
                            {"agent_type": type(image_agent).__name__, "agent_id": getattr(image_agent.agent_card, 'agent_id', 'unknown')}
                        )
                        image_task = {
                            "image_urls": image_urls,
                            "url": url
                        }
                        tasks_to_run.append((
                            "images",
                            self._call_sub_agent(image_agent, image_task)
                        ))
                    else:
                        logger.warning("ImageAgent not found in sub_agents - skipping image analysis")

                # Execute sub-agents in parallel
                if tasks_to_run:
                    self.agent_logger.log_agent_action(
                        "executing_sub_agents_parallel",
                        {"count": len(tasks_to_run)}
                    )
                    task_results = await asyncio.gather(
                        *[t[1] for t in tasks_to_run],
                        return_exceptions=True
                    )

                    for (task_name, _), result in zip(tasks_to_run, task_results):
                        if isinstance(result, Exception):
                            logger.error("Sub-agent '%s' raised an exception: %s", task_name, result)
                            results[task_name] = AgentResponse(
                                status=AgentResponseStatus.ERROR,
                                result=None,
                                message=str(result),
                                metadata={"error_type": type(result).__name__}
                            )
                        else:
                            results[task_name] = result

                # Skip reasoner if all sub-agent results are errors
                all_errors = all(
                    isinstance(r, AgentResponse) and r.status == AgentResponseStatus.ERROR
                    for r in results.values()
                ) if results else True

                # Step 4: Route to ReasonerAgent for final assessment
                reasoner_agent = self._find_agent_by_type(ReasonerAgent)
                final_assessment = None

                if not reasoner_agent:
                    logger.warning("ReasonerAgent not found in sub_agents - skipping final assessment")
                elif all_errors:
                    logger.warning("All sub-agent results are errors - skipping reasoner")
                elif results:
                    self.agent_logger.log_agent_action("calling_reasoner_agent")
                    content_sample = combined_text[:3000] if combined_text else ""
                    serializable_results = {
                        k: v.to_dict() if isinstance(v, AgentResponse) else v
                        for k, v in results.items()
                    }
                    reasoner_task = {
                        "agent_results": serializable_results,
                        "url": url,
                        "content_sample": content_sample,
                    }
                    reasoner_response = await self._call_sub_agent(reasoner_agent, reasoner_task)
                    final_assessment = reasoner_response

                return self._create_success_response(
                    result={
                        "url": url,
                        "extracted_content": {
                            "text_length": len(combined_text),
                            "image_count": len(image_urls)
                        },
                        "agent_results": {
                            k: {"status": v.status.value, "result": v.result, "message": v.message}
                            if isinstance(v, AgentResponse) else v
                            for k, v in results.items()
                        },
                        "final_assessment": final_assessment.result if final_assessment else None
                    },
                    message="Orchestration completed successfully",
                    metadata={
                        "text_analyzed": task.get("analyze_text", True),
                        "images_analyzed": task.get("analyze_images", True),
                    }
                )

            except Exception as e:
                self.agent_logger.logger.error(f"Orchestration failed: {e}", exc_info=True)
                return self._create_error_response(
                    f"Orchestration failed: {str(e)}",
                    metadata={"error_type": type(e).__name__}
                )

    def _find_agent_by_type(self, agent_type: Type[BaseAgent]) -> Optional[BaseAgent]:
        """Find a sub-agent by its class type using isinstance or by agent name."""
        for agent in self.sub_agents:
            if isinstance(agent, agent_type):
                return agent

        agent_name_map = {
            TextAgent: "TextAgent",
            ImageAgent: "ImageAgent",
            ReasonerAgent: "ReasonerAgent"
        }

        expected_name = agent_name_map.get(agent_type)
        if expected_name:
            from .remote_agent import RemoteAgent
            for agent in self.sub_agents:
                if isinstance(agent, RemoteAgent):
                    if hasattr(agent, 'agent_card') and agent.agent_card:
                        agent_name = agent.agent_card.name or ""
                        agent_id = agent.agent_card.agent_id or ""

                        expected_lower = expected_name.lower()
                        if (agent_name.lower() == expected_lower or
                            agent_id.lower() == expected_lower or
                            agent_name.lower() == expected_lower.replace("agent", "").strip() or
                            agent_id.lower() == expected_lower.replace("agent", "").strip()):
                            logger.debug(
                                f"Found {expected_name} by name matching: "
                                f"name='{agent_name}', id='{agent_id}'"
                            )
                            return agent
                    else:
                        logger.debug(f"RemoteAgent found but no agent_card: {type(agent)}")

        if self.sub_agents:
            logger.debug(
                f"Available sub-agents: {[type(a).__name__ + ':' + getattr(a.agent_card, 'name', 'no-name') for a in self.sub_agents]}"
            )

        return None
