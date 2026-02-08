"""Reasoner Agent - Determines final assessment from text and image results using Gemini."""

import json
import asyncio
import logging
from typing import Dict, Any, Optional

try:
    from google import genai
    from google.genai import types as genai_types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from .base_agent import BaseAgent, AgentCard, AgentResponse, AgentResponseStatus
from services.helpers import load_credentials
import config

logger = logging.getLogger(__name__)

# JSON schema for Gemini structured output
_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "is_safe_for_children": {"type": "boolean"},
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "recommendation": {"type": "string"},
        "reasoning": {"type": "string"},
        "content_summary": {"type": "string"},
        "specific_concerns": {
            "type": "array",
            "items": {"type": "string"}
        },
        "age_appropriateness": {"type": "string"}
    },
    "required": [
        "is_safe_for_children",
        "risk_level",
        "recommendation",
        "reasoning",
        "content_summary",
        "specific_concerns",
        "age_appropriateness"
    ]
}


class ReasonerAgent(BaseAgent):
    """Reasoner agent that uses Gemini to synthesize results from TextAgent and ImageAgent."""

    def __init__(self, enable_a2a: bool = False, gemini_model: str = "gemini-2.0-flash"):
        agent_card = AgentCard(
            name="ReasonerAgent",
            description="Uses Gemini LLM to synthesize analysis results from multiple agents to provide final safety assessment",
            capabilities=[
                "result_synthesis",
                "final_assessment",
                "safety_recommendation",
                "risk_evaluation",
                "llm_reasoning"
            ]
        )
        super().__init__(agent_card, enable_a2a=enable_a2a)

        if not GEMINI_AVAILABLE:
            self.agent_logger.logger.warning(
                "google-genai not installed. Install with: pip install google-genai"
            )

        self.gemini_model = gemini_model
        self._gemini_client = None

    def _get_gemini_client(self):
        """Initialize Gemini client with structured output and safety settings."""
        if not GEMINI_AVAILABLE:
            raise ImportError("google-genai is required for ReasonerAgent")

        if self._gemini_client is None:
            try:
                import os
                credentials = load_credentials()

                api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_GENAI_API_KEY")
                if api_key:
                    # API key auth (Google AI Studio)
                    self._gemini_client = genai.Client(api_key=api_key)
                elif credentials:
                    # Service account → Vertex AI
                    self._gemini_client = genai.Client(
                        vertexai=True,
                        project=config.GCP_PROJECT_ID,
                        location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
                        credentials=credentials,
                    )
                else:
                    # Fall back to defaults (ADC / env vars)
                    self._gemini_client = genai.Client()
                self._generation_config = genai_types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=_RESPONSE_SCHEMA,
                    safety_settings=[
                        genai_types.SafetySetting(
                            category="HARM_CATEGORY_HARASSMENT",
                            threshold="BLOCK_NONE",
                        ),
                        genai_types.SafetySetting(
                            category="HARM_CATEGORY_HATE_SPEECH",
                            threshold="BLOCK_NONE",
                        ),
                        genai_types.SafetySetting(
                            category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                            threshold="BLOCK_NONE",
                        ),
                        genai_types.SafetySetting(
                            category="HARM_CATEGORY_DANGEROUS_CONTENT",
                            threshold="BLOCK_NONE",
                        ),
                    ],
                )
                self.agent_logger.log_agent_action(
                    "gemini_client_initialized",
                    {"model": self.gemini_model}
                )
            except Exception as e:
                self.agent_logger.logger.error(f"Failed to initialize Gemini client: {e}")
                raise

        return self._gemini_client

    @staticmethod
    def _normalize_agent_result(raw: Any) -> 'AgentResponse | None':
        """Convert a dict (from A2A JSON) or AgentResponse into an AgentResponse."""
        if raw is None:
            return None
        if isinstance(raw, AgentResponse):
            return raw
        if isinstance(raw, dict):
            status_str = raw.get("status", "error")
            try:
                status = AgentResponseStatus(status_str)
            except ValueError:
                status = AgentResponseStatus.ERROR
            return AgentResponse(
                status=status,
                result=raw.get("result"),
                message=raw.get("message", ""),
                metadata=raw.get("metadata"),
                agent_id=raw.get("agent_id"),
            )
        return None

    async def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """
        Execute reasoning task to determine final assessment using Gemini.

        Expected task format:
        {
            "agent_results": {
                "text": AgentResponse or dict,
                "images": AgentResponse or dict
            },
            "url": "source url",
            "content_sample": "first 3000 chars of page text"
        }
        """
        with self.agent_logger.task_context(task) as task_id:
            try:
                agent_results = task.get("agent_results", {})
                url = task.get("url", "unknown")
                content_sample = task.get("content_sample", "")

                if not agent_results:
                    return self._create_error_response("No agent results provided for reasoning")

                self.agent_logger.log_agent_action(
                    "processing_agent_results",
                    {"agents": list(agent_results.keys())}
                )

                # Extract and normalize results
                text_result = self._normalize_agent_result(agent_results.get("text"))
                image_result = self._normalize_agent_result(agent_results.get("images"))

                # Prepare context for Gemini
                context = self._prepare_gemini_context(
                    text_result,
                    image_result,
                    url,
                    content_sample,
                )

                # Get assessment from Gemini (with retries)
                self.agent_logger.log_agent_action("calling_gemini_for_assessment")
                assessment = await self._get_gemini_assessment(context)

                if not assessment:
                    self.agent_logger.logger.error("Gemini returned empty assessment")
                    raise ValueError("Gemini returned empty assessment")

                self.agent_logger.log_agent_action(
                    "gemini_response_received",
                    {"response_length": len(assessment) if assessment else 0}
                )

                # Parse Gemini response
                parsed_assessment = self._parse_gemini_response(assessment)

                if not parsed_assessment:
                    self.agent_logger.logger.error("Failed to parse Gemini response")
                    raise ValueError("Failed to parse Gemini response")

                # Compile findings summary
                findings_summary = self._compile_findings_summary(
                    text_result,
                    image_result,
                )

                self.agent_logger.log_agent_action(
                    "assessment_complete",
                    {
                        "is_safe": parsed_assessment.get("is_safe_for_children"),
                        "risk_level": parsed_assessment.get("risk_level")
                    }
                )

                return self._create_success_response(
                    result={
                        "is_safe_for_children": parsed_assessment.get("is_safe_for_children", False),
                        "risk_level": parsed_assessment.get("risk_level", "unknown"),
                        "findings_summary": findings_summary,
                        "recommendation": parsed_assessment.get("recommendation", "Assessment completed"),
                        "reasoning": parsed_assessment.get("reasoning", ""),
                        "content_summary": parsed_assessment.get("content_summary", ""),
                        "specific_concerns": parsed_assessment.get("specific_concerns", []),
                        "age_appropriateness": parsed_assessment.get("age_appropriateness", ""),
                        "detailed_results": {
                            "text": text_result.result if isinstance(text_result, AgentResponse) else text_result,
                            "images": image_result.result if isinstance(image_result, AgentResponse) else image_result,
                        },
                        "source_url": url,
                        "gemini_model": self.gemini_model
                    },
                    message="Final assessment completed using Gemini",
                    metadata={
                        "agent_type": "reasoning",
                        "agents_consulted": list(agent_results.keys()),
                        "gemini_model": self.gemini_model
                    }
                )

            except Exception as e:
                self.agent_logger.logger.error(f"Reasoning failed: {e}", exc_info=True)
                return self._create_error_response(
                    f"Reasoning failed: {str(e)}",
                    metadata={"error_type": type(e).__name__, "agent": "ReasonerAgent"}
                )

    def _prepare_gemini_context(
        self,
        text_result: Optional[Any],
        image_result: Optional[Any],
        url: str,
        content_sample: str = "",
    ) -> str:
        """Prepare context string for Gemini."""
        context_parts = [
            "You are a child-safety assessment expert evaluating web content.",
            'When we say "children" we mean ages 5-12.',
            f"Analyzing content from URL: {url}\n",
        ]

        # --- Text analysis results ---
        context_parts.append("=== TEXT ANALYSIS RESULTS ===")
        if text_result and isinstance(text_result, AgentResponse) and text_result.status == AgentResponseStatus.SUCCESS:
            r = text_result.result if isinstance(text_result.result, dict) else {}
            context_parts.append(f"  Safe: {r.get('is_safe', 'N/A')}")
            findings = r.get("findings", [])
            context_parts.append(f"  Findings: {json.dumps(findings) if findings else 'None'}")
            context_parts.append(f"  Recommendation: {r.get('recommendation', 'N/A')}")
        elif text_result and isinstance(text_result, AgentResponse) and text_result.status == AgentResponseStatus.ERROR:
            context_parts.append(f"  [ERROR] {text_result.message}")
        else:
            context_parts.append("  No text analysis available.")

        # --- Image analysis results ---
        context_parts.append("\n=== IMAGE ANALYSIS RESULTS ===")
        if image_result and isinstance(image_result, AgentResponse) and image_result.status == AgentResponseStatus.SUCCESS:
            r = image_result.result if isinstance(image_result.result, dict) else {}
            context_parts.append(f"  Images analyzed: {r.get('images_analyzed', 0)}")
            context_parts.append(f"  Safe: {r.get('is_safe', 'N/A')}")
            findings = r.get("findings", [])
            context_parts.append(f"  Findings: {json.dumps(findings) if findings else 'None'}")
            context_parts.append(f"  Recommendation: {r.get('recommendation', 'N/A')}")
        elif image_result and isinstance(image_result, AgentResponse) and image_result.status == AgentResponseStatus.ERROR:
            context_parts.append(f"  [ERROR] {image_result.message}")
        else:
            context_parts.append("  No image analysis available.")

        # --- Content sample ---
        if content_sample:
            context_parts.append("\n=== PAGE TEXT SAMPLE (first 3000 chars) ===")
            context_parts.append(content_sample)

        # --- Task instructions ---
        context_parts.append(
            "\n=== YOUR TASK ===\n"
            "Based on ALL the analysis results and the page text sample above, "
            "provide a final safety assessment for children aged 5-12.\n"
            "Respond with a JSON object containing:\n"
            "{\n"
            '  "is_safe_for_children": true/false,\n'
            '  "risk_level": "low" | "medium" | "high",\n'
            '  "recommendation": "Clear, actionable recommendation for parents/guardians",\n'
            '  "reasoning": "Brief explanation of your assessment",\n'
            '  "content_summary": "2-3 sentence summary of the page content",\n'
            '  "specific_concerns": ["list", "of", "specific", "concerns"],\n'
            '  "age_appropriateness": "Description of which age groups this is suitable for"\n'
            "}\n"
            "Guidelines:\n"
            "- Any findings from text or image analysis indicate potential risk\n"
            "- Multiple findings increase risk level\n"
            "- Be conservative when in doubt - prioritize child safety\n"
            "- Use the page text sample to give a contextual content_summary\n"
            "- Provide clear, actionable recommendations"
        )

        return "\n".join(context_parts)

    async def _get_gemini_assessment(self, context: str, max_retries: int = 2) -> str:
        """Get assessment from Gemini with retry logic."""
        loop = asyncio.get_running_loop()
        client = self._get_gemini_client()

        delay = 1
        last_error = None

        for attempt in range(1, max_retries + 1):
            try:
                response = await loop.run_in_executor(
                    None,
                    lambda: client.models.generate_content(
                        model=self.gemini_model,
                        contents=context,
                        config=self._generation_config,
                    )
                )
                if hasattr(response, 'text') and response.text:
                    return response.text
                elif hasattr(response, 'candidates') and response.candidates:
                    candidate = response.candidates[0]
                    if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts'):
                        parts = candidate.content.parts
                        if parts and hasattr(parts[0], 'text'):
                            return parts[0].text
                text = str(response)
                if text and text != response.__class__.__name__:
                    return text
                raise ValueError(f"Could not extract text from response: {type(response)}")
            except Exception as e:
                last_error = e
                logger.warning(
                    "Gemini call failed (attempt %d/%d): %s", attempt, max_retries, e
                )
                if attempt < max_retries:
                    await asyncio.sleep(delay)
                    delay *= 2

        raise last_error

    def _parse_gemini_response(self, response: str) -> Dict[str, Any]:
        """Parse Gemini JSON response."""
        try:
            response = response.strip()

            # Find JSON block if wrapped in markdown
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                response = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                response = response[start:end].strip()

            parsed = json.loads(response)

            if not isinstance(parsed, dict):
                raise ValueError("Response is not a dictionary")

            result = {
                "is_safe_for_children": parsed.get("is_safe_for_children", False),
                "risk_level": parsed.get("risk_level", "medium").lower(),
                "recommendation": parsed.get("recommendation", "Please review content before allowing children to access."),
                "reasoning": parsed.get("reasoning", ""),
                "content_summary": parsed.get("content_summary", ""),
                "specific_concerns": parsed.get("specific_concerns", []),
                "age_appropriateness": parsed.get("age_appropriateness", ""),
            }

            if result["risk_level"] not in ["low", "medium", "high"]:
                result["risk_level"] = "medium"

            return result

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            self.agent_logger.logger.warning(
                f"Failed to parse Gemini response as JSON: {e}. Response: {response[:200]}"
            )
            return self._fallback_parse(response)

    def _fallback_parse(self, response: str) -> Dict[str, Any]:
        """Fallback parsing if JSON parsing fails."""
        response_lower = response.lower()

        if "high risk" in response_lower or "very unsafe" in response_lower:
            risk_level = "high"
        elif "medium risk" in response_lower or "caution" in response_lower:
            risk_level = "medium"
        else:
            risk_level = "high"

        return {
            "is_safe_for_children": False,
            "risk_level": risk_level,
            "recommendation": response[:500],
            "reasoning": "Parsed from unstructured response (fallback - treat with caution)",
            "content_summary": "",
            "specific_concerns": [],
            "age_appropriateness": "Unable to determine - manual review recommended",
        }

    def _compile_findings_summary(
        self,
        text_result: Optional[Any],
        image_result: Optional[Any],
    ) -> Dict[str, Any]:
        """Compile summary of findings from all agents."""
        summary = {
            "text_findings": [],
            "image_findings": [],
        }

        if isinstance(text_result, AgentResponse) and isinstance(text_result.result, dict):
            summary["text_findings"] = text_result.result.get("findings", [])

        if isinstance(image_result, AgentResponse) and isinstance(image_result.result, dict):
            summary["image_findings"] = image_result.result.get("findings", [])

        return summary
