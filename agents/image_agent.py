"""Image Agent - Processes images to analyze NSFW content."""

import asyncio
import uuid
from typing import Dict, Any, List

from .base_agent import BaseAgent, AgentCard, AgentResponse
from services import vision, helpers


class ImageAgent(BaseAgent):
    """Image agent that analyzes images for NSFW content."""

    def __init__(self, enable_a2a: bool = False):
        agent_card = AgentCard(
            name="ImageAgent",
            description="Analyzes images for NSFW and inappropriate content for children",
            capabilities=[
                "image_analysis",
                "nsfw_detection",
                "safe_search",
                "safety_recommendations"
            ]
        )
        super().__init__(agent_card, enable_a2a=enable_a2a)

    async def execute(self, task: Dict[str, Any]) -> AgentResponse:
        """
        Execute image analysis task.

        Expected task format:
        {
            "image_urls": ["url1", "url2", ...],
            "url": "source url (optional)"
        }
        """
        # Create per-request temp dir to avoid race conditions
        request_id = str(uuid.uuid4())
        temp_dir = helpers.make_temp_image_dir(request_id)

        with self.agent_logger.task_context(task) as task_id:
            try:
                image_urls = task.get("image_urls", [])
                url = task.get("url", "unknown")

                self.agent_logger.log_agent_action(
                    "starting_image_analysis",
                    {"image_count": len(image_urls), "url": url, "temp_dir": temp_dir}
                )

                if not image_urls:
                    helpers.cleanup_temp_dir(temp_dir)
                    return self._create_success_response(
                        result={
                            "is_safe": True,
                            "findings": [],
                            "recommendation": "No images to analyze"
                        },
                        message="No images provided"
                    )

                # Download images into per-request temp dir
                self.agent_logger.log_agent_action("downloading_images", {"requested": len(image_urls)})
                loop = asyncio.get_running_loop()
                download_stats = await loop.run_in_executor(
                    None, helpers.download_images, image_urls, temp_dir
                )

                self.agent_logger.log_agent_action(
                    "download_complete",
                    download_stats
                )

                # Analyze images using Vision API (SafeSearch + label detection)
                self.agent_logger.log_agent_action("calling_vision_api")
                analysis_result = await loop.run_in_executor(
                    None, vision.analyze_images_in_folder, temp_dir
                )

                # Cleanup downloaded images
                helpers.cleanup_temp_dir(temp_dir)

                # Process structured results from vision service
                safesearch_findings = analysis_result.get("findings", [])
                weapon_labels = analysis_result.get("weapon_labels", [])
                images_actually_analyzed = analysis_result.get("images_analyzed", 0)

                # Combine all findings
                findings = list(safesearch_findings)
                for label in weapon_labels:
                    finding = f"WEAPON:{label}"
                    if finding not in findings:
                        findings.append(finding)

                is_safe = len(findings) == 0 and images_actually_analyzed > 0

                # Generate recommendation
                recommendation = self._generate_recommendation(
                    is_safe, findings, images_actually_analyzed, download_stats
                )

                self.agent_logger.log_agent_action(
                    "image_analysis_complete",
                    {
                        "is_safe": is_safe,
                        "safesearch_findings": safesearch_findings,
                        "weapon_labels": weapon_labels,
                        "images_requested": len(image_urls),
                        "images_downloaded": download_stats.get("downloaded", 0),
                        "images_analyzed": images_actually_analyzed,
                    }
                )

                return self._create_success_response(
                    result={
                        "is_safe": is_safe,
                        "findings": findings,
                        "weapon_labels": weapon_labels,
                        "analysis_result": analysis_result.get("message", ""),
                        "recommendation": recommendation,
                        "images_analyzed": images_actually_analyzed,
                        "images_requested": len(image_urls),
                        "download_stats": download_stats,
                        "source_url": url
                    },
                    message="Image analysis completed",
                    metadata={
                        "agent_type": "image_analysis",
                        "image_count": len(image_urls),
                        "images_downloaded": download_stats.get("downloaded", 0),
                        "images_analyzed": images_actually_analyzed,
                    }
                )

            except Exception as e:
                # Ensure cleanup on error
                helpers.cleanup_temp_dir(temp_dir)

                self.agent_logger.logger.error(f"Image analysis failed: {e}", exc_info=True)
                return self._create_error_response(
                    f"Image analysis failed: {str(e)}",
                    metadata={"error_type": type(e).__name__, "agent": "ImageAgent"}
                )

    def _generate_recommendation(
        self,
        is_safe: bool,
        findings: List[str],
        images_analyzed: int,
        download_stats: dict,
    ) -> str:
        """Generate safety recommendation based on analysis."""
        downloaded = download_stats.get("downloaded", 0)
        skipped = download_stats.get("skipped", 0)
        requested = download_stats.get("requested", 0)

        parts = []

        if skipped > 0:
            parts.append(
                f"{skipped}/{requested} images could not be downloaded (unsupported format or errors)."
            )

        if images_analyzed == 0:
            parts.append("No images could be analyzed.")
            return " ".join(parts) if parts else "No images analyzed."

        if is_safe and not findings:
            parts.append(f"All {images_analyzed} analyzed image(s) appear safe for children.")
            return " ".join(parts)

        safesearch = [f for f in findings if not f.startswith("WEAPON:")]
        weapons = [f.replace("WEAPON:", "") for f in findings if f.startswith("WEAPON:")]

        detail_parts = []
        if safesearch:
            detail_parts.append(f"SafeSearch flags: {', '.join(safesearch)}")
        if weapons:
            detail_parts.append(f"Weapon/firearm content: {', '.join(weapons)}")

        parts.append(
            f"Content may not be suitable for children. {'. '.join(detail_parts)}. "
            f"Recommendation: Review content before allowing children to access."
        )
        return " ".join(parts)
