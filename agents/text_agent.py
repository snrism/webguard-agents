"""Text Agent - Processes textual content and determines NSFW with recommendations."""

import asyncio
from typing import Dict, Any

from .base_agent import BaseAgent, AgentCard, AgentResponse
from services import nlp
from config import CONTENT_MODERATION_THRESHOLDS


class TextAgent(BaseAgent):
    """Text agent that analyzes textual content for NSFW content."""

    def __init__(self, enable_a2a: bool = False):
        agent_card = AgentCard(
            name="TextAgent",
            description="Analyzes textual content for NSFW and inappropriate content for children",
            capabilities=[
                "text_analysis",
                "nsfw_detection",
                "content_moderation",
                "safety_recommendations"
            ]
        )
        super().__init__(agent_card, enable_a2a=enable_a2a)

    async def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """
        Execute text analysis task.

        Expected task format:
        {
            "text": "text content to analyze",
            "url": "source url (optional)"
        }
        """
        with self.agent_logger.task_context(task) as task_id:
            try:
                text = task.get("text", "")
                url = task.get("url", "unknown")

                self.agent_logger.log_agent_action(
                    "starting_text_analysis",
                    {"text_length": len(text), "url": url}
                )

                if not text or not text.strip():
                    return self._create_success_response(
                        result={
                            "is_safe": True,
                            "findings": [],
                            "recommendation": "No text content to analyze"
                        },
                        message="No text content provided"
                    )

                # Analyze text using NLP service (run in executor to avoid blocking)
                self.agent_logger.log_agent_action("calling_nlp_service")
                loop = asyncio.get_running_loop()
                nlp_result = await loop.run_in_executor(None, nlp.analyze_text, text)
                self.agent_logger.log_agent_action(
                    "nlp_analysis_complete",
                    {"nlp_status": nlp_result.get("status")}
                )

                # Handle structured NLP result
                nlp_error = None
                findings = []

                if nlp_result.get("status") == "error":
                    # Fail-open on service error: report error but mark safe
                    nlp_error = nlp_result.get("error", "Unknown NLP error")
                    is_safe = True
                    self.agent_logger.logger.warning(
                        f"NLP service error (FAIL-OPEN): {nlp_error}. "
                        f"Text marked as safe due to service error, NOT actual analysis."
                    )
                    self.agent_logger.log_agent_action(
                        "nlp_service_error",
                        {"error": nlp_error}
                    )
                else:
                    # status == "ok" — use categories list directly
                    findings = nlp_result.get("categories", [])
                    is_safe = len(findings) == 0

                # Generate recommendation
                if nlp_error:
                    recommendation = (
                        f"WARNING: NLP service failed ({nlp_error}). "
                        f"Text was NOT analyzed — marked safe by default (fail-open). "
                        f"Do NOT trust this result for safety decisions."
                    )
                else:
                    recommendation = self._generate_recommendation(is_safe, findings, text)

                self.agent_logger.log_agent_action(
                    "text_analysis_complete",
                    {
                        "is_safe": is_safe,
                        "findings_count": len(findings),
                        "findings": findings,
                        "nlp_error": nlp_error,
                    }
                )

                result = {
                    "is_safe": is_safe,
                    "findings": findings,
                    "recommendation": recommendation,
                    "text_length": len(text),
                    "source_url": url
                }
                if nlp_error:
                    result["nlp_error"] = nlp_error

                return self._create_success_response(
                    result=result,
                    message="Text analysis completed",
                    metadata={
                        "thresholds_used": CONTENT_MODERATION_THRESHOLDS,
                        "agent_type": "text_analysis"
                    }
                )

            except Exception as e:
                self.agent_logger.logger.error(f"Text analysis failed: {e}", exc_info=True)
                return self._create_error_response(
                    f"Text analysis failed: {str(e)}",
                    metadata={"error_type": type(e).__name__, "agent": "TextAgent"}
                )

    def _generate_recommendation(
        self,
        is_safe: bool,
        findings: list,
        text: str
    ) -> str:
        """Generate safety recommendation based on analysis."""
        if is_safe and not findings:
            return "Content appears safe for children. No inappropriate content detected."

        if findings:
            categories_str = ", ".join(findings)
            return (
                f"Content may not be suitable for children. "
                f"Detected categories: {categories_str}. "
                f"Recommendation: Review content before allowing children to access."
            )

        return "Content analysis completed. Please review for context-specific appropriateness."
