"""Multimodal Agent - Uses Gemini to analyze both text and images in a single call."""

import asyncio
import os
from typing import Dict, Any, List, Optional
from pathlib import Path

try:
    from google import genai
    from google.genai import types as genai_types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from .base_agent import BaseAgent, AgentCard, AgentResponse
from services.helpers import load_credentials
import config


class MultimodalAgent(BaseAgent):
    """Multimodal agent that uses Gemini to analyze text and images together."""
    
    def __init__(self, enable_a2a: bool = False, gemini_model: str = "gemini-2.0-flash"):
        agent_card = AgentCard(
            name="MultimodalAgent",
            description="Uses Gemini multimodal to analyze both text and images in a single unified call",
            capabilities=[
                "multimodal_analysis",
                "text_analysis",
                "image_analysis",
                "contextual_reasoning",
                "unified_assessment"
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
        """Initialize Gemini client."""
        if not GEMINI_AVAILABLE:
            raise ImportError("google-genai is required for MultimodalAgent")

        if self._gemini_client is None:
            try:
                import os
                credentials = load_credentials()

                api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_GENAI_API_KEY")
                if api_key:
                    self._gemini_client = genai.Client(api_key=api_key)
                elif credentials:
                    self._gemini_client = genai.Client(
                        vertexai=True,
                        project=config.GCP_PROJECT_ID,
                        location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
                        credentials=credentials,
                    )
                else:
                    self._gemini_client = genai.Client()
                self._generation_config = genai_types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                )
                self.agent_logger.log_agent_action(
                    "gemini_client_initialized",
                    {"model": self.gemini_model}
                )
            except Exception as e:
                self.agent_logger.logger.error(f"Failed to initialize Gemini client: {e}")
                raise

        return self._gemini_client
    
    async def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """
        Execute multimodal analysis task.
        
        Expected task format:
        {
            "text": "text content",
            "image_urls": ["url1", "url2", ...],
            "url": "source url (optional)"
        }
        """
        with self.agent_logger.task_context(task) as task_id:
            try:
                text = task.get("text", "")
                image_urls = task.get("image_urls", [])
                url = task.get("url", "unknown")
                
                self.agent_logger.log_agent_action(
                    "starting_multimodal_analysis",
                    {
                        "text_length": len(text),
                        "image_count": len(image_urls),
                        "url": url
                    }
                )
                
                if not text and not image_urls:
                    return self._create_success_response(
                        result={
                            "is_safe": True,
                            "findings": [],
                            "recommendation": "No content to analyze"
                        },
                        message="No content provided"
                    )
                
                # Prepare multimodal content for Gemini
                content_parts = []
                
                # Add text if available
                if text:
                    # Limit text to avoid token limits (keep first 10000 chars)
                    text_sample = text[:10000] if len(text) > 10000 else text
                    content_parts.append(text_sample)
                    self.agent_logger.log_agent_action(
                        "text_prepared",
                        {"text_length": len(text_sample), "original_length": len(text)}
                    )
                
                # Add images if available
                if image_urls:
                    self.agent_logger.log_agent_action("preparing_images", {"count": len(image_urls)})
                    image_parts = await self._prepare_images(image_urls)
                    content_parts.extend(image_parts)
                    self.agent_logger.log_agent_action(
                        "images_prepared",
                        {"successful": len(image_parts), "total": len(image_urls)}
                    )
                
                # Create prompt
                prompt = self._create_analysis_prompt(url)
                
                # Call Gemini with multimodal content
                self.agent_logger.log_agent_action("calling_gemini_multimodal")
                analysis_result = await self._analyze_with_gemini(prompt, content_parts)
                
                if not analysis_result:
                    self.agent_logger.logger.error("Gemini returned empty analysis result")
                    raise ValueError("Gemini returned empty analysis result")
                
                self.agent_logger.log_agent_action(
                    "gemini_response_received",
                    {"response_length": len(analysis_result) if analysis_result else 0}
                )
                
                # Parse result
                parsed_result = self._parse_gemini_response(analysis_result)
                
                if not parsed_result:
                    self.agent_logger.logger.error("Failed to parse Gemini response")
                    raise ValueError("Failed to parse Gemini response")
                
                self.agent_logger.log_agent_action(
                    "multimodal_analysis_complete",
                    {
                        "is_safe": parsed_result.get("is_safe", False),
                        "findings_count": len(parsed_result.get("findings", [])),
                        "risk_level": parsed_result.get("risk_level", "unknown")
                    }
                )
                
                return self._create_success_response(
                    result={
                        "is_safe": parsed_result.get("is_safe", False),
                        "findings": parsed_result.get("findings", []),
                        "risk_level": parsed_result.get("risk_level", "medium"),
                        "recommendation": parsed_result.get("recommendation", ""),
                        "reasoning": parsed_result.get("reasoning", ""),
                        "text_analyzed": len(text) > 0,
                        "images_analyzed": len(image_urls),
                        "source_url": url,
                        "gemini_model": self.gemini_model,
                        "approach": "multimodal"
                    },
                    message="Multimodal analysis completed",
                    metadata={
                        "agent_type": "multimodal",
                        "gemini_model": self.gemini_model,
                        "text_length": len(text),
                        "image_count": len(image_urls)
                    }
                )
                
            except Exception as e:
                self.agent_logger.logger.error(f"Multimodal analysis failed: {e}", exc_info=True)
                return self._create_error_response(
                    f"Multimodal analysis failed: {str(e)}",
                    metadata={"error_type": type(e).__name__, "agent": "MultimodalAgent"}
                )
    
    async def _prepare_images(self, image_urls: List[str]) -> List[Any]:
        """Prepare images for Gemini multimodal input."""
        import requests

        image_parts = []

        for url in image_urls[:10]:  # Limit to 10 images to avoid token limits
            try:
                response = requests.get(url, stream=True, timeout=5, headers={'User-Agent': 'Mozilla/5.0'})
                if response.status_code == 200:
                    content = response.content

                    # Determine MIME type
                    mime_type = "image/jpeg"  # default
                    if url.lower().endswith('.png'):
                        mime_type = "image/png"
                    elif url.lower().endswith('.gif'):
                        mime_type = "image/gif"
                    elif url.lower().endswith('.webp'):
                        mime_type = "image/webp"

                    image_parts.append(
                        genai_types.Part.from_bytes(data=content, mime_type=mime_type)
                    )
            except Exception as e:
                self.agent_logger.logger.warning(f"Failed to prepare image {url}: {e}")
                continue

        return image_parts
    
    def _create_analysis_prompt(self, url: str) -> str:
        """Create analysis prompt for Gemini."""
        return f"""You are a child safety expert analyzing web content from: {url}

Analyze the provided text and images to determine if the content is safe for children (ages 5-12).

Look for:
- Inappropriate language, profanity, or toxic content
- Sexual content, nudity, or adult themes
- Violence, weapons, or disturbing imagery
- Drug references or illegal content
- Hate speech or discriminatory content
- Any other content unsuitable for children

Respond in JSON format:
{{
  "is_safe": true/false,
  "risk_level": "low"/"medium"/"high",
  "findings": ["category1", "category2", ...],
  "recommendation": "Clear, actionable recommendation for parents/guardians",
  "reasoning": "Brief explanation of your assessment"
}}

Be conservative - prioritize child safety. If uncertain, err on the side of caution."""
    
    async def _analyze_with_gemini(self, prompt: str, content_parts: List[Any]) -> str:
        """Analyze content with Gemini."""
        loop = asyncio.get_running_loop()
        client = self._get_gemini_client()

        # Build content list: prompt + text + images
        contents = [prompt]
        contents.extend(content_parts)

        # Run Gemini call in executor
        response = await loop.run_in_executor(
            None,
            lambda: client.models.generate_content(
                model=self.gemini_model,
                contents=contents,
                config=self._generation_config,
            )
        )

        # Log token usage if available
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            usage = response.usage_metadata
            self.agent_logger.log_agent_action(
                "gemini_usage",
                {
                    "prompt_tokens": getattr(usage, 'prompt_token_count', 0),
                    "completion_tokens": getattr(usage, 'candidates_token_count', 0),
                    "total_tokens": getattr(usage, 'total_token_count', 0)
                }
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
    
    def _parse_gemini_response(self, response: str) -> Dict[str, Any]:
        """Parse Gemini JSON response."""
        import json
        
        try:
            response = response.strip()
            
            # Extract JSON if wrapped
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                response = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                response = response[start:end].strip()
            
            parsed = json.loads(response)
            
            return {
                "is_safe": parsed.get("is_safe", False),
                "risk_level": parsed.get("risk_level", "medium").lower(),
                "findings": parsed.get("findings", []),
                "recommendation": parsed.get("recommendation", "Please review content."),
                "reasoning": parsed.get("reasoning", "")
            }
        except (json.JSONDecodeError, ValueError) as e:
            self.agent_logger.logger.warning(f"Failed to parse Gemini response: {e}")
            return self._fallback_parse(response)
    
    def _fallback_parse(self, response: str) -> Dict[str, Any]:
        """Fallback parsing if JSON fails."""
        response_lower = response.lower()
        
        is_safe = "safe" in response_lower and "not safe" not in response_lower
        risk_level = "high" if "high risk" in response_lower else "medium" if "medium" in response_lower else "low"
        
        return {
            "is_safe": is_safe,
            "risk_level": risk_level,
            "findings": [],
            "recommendation": response[:500],
            "reasoning": "Parsed from unstructured response"
        }
