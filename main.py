"""Main entry point for WebGuard multi-agent system."""

import argparse
import asyncio
import json
import config
from config import SCRAPER_API_KEY
from utils.tracing import start_trace
from services.helpers import load_credentials
from agents import (
    OrchestratorAgent,
    TextAgent,
    ImageAgent,
    ReasonerAgent,
    MultimodalAgent
)


async def main(
    url: str,
    analyze_text: bool = True,
    analyze_images: bool = True,
    use_multimodal: bool = False,
    compare_approaches: bool = False,
    use_a2a: bool = False,
    agent_urls: dict = None
):
    """
    Main function to orchestrate content analysis using multi-agent system.

    Args:
        url: URL to analyze
        analyze_text: Whether to analyze text content
        analyze_images: Whether to analyze images
        use_multimodal: Use multimodal approach instead of traditional
        compare_approaches: Run both approaches and compare results
        use_a2a: Use A2A protocol for agent communication
        agent_urls: Dictionary mapping agent names to URLs
    """
    # Start a top-level trace for this request
    trace = start_trace()

    # Load credentials early so project ID can be auto-detected
    load_credentials()

    if not config.GCP_PROJECT_ID or not SCRAPER_API_KEY:
        print("Please ensure GCP_PROJECT_ID and SCRAPER_API_KEY are set (via environment or config.py).")
        return

    # Initialize agents
    print("Initializing agents...")

    if use_a2a:
        print("Using A2A protocol for agent communication")
        if not agent_urls:
            agent_urls = {
                "TextAgent": "http://localhost:8001",
                "ImageAgent": "http://localhost:8002",
                "ReasonerAgent": "http://localhost:8003"
            }
            print(f"   Using default agent URLs: {agent_urls}")
        else:
            print(f"   Using provided agent URLs: {agent_urls}")

    if use_multimodal or compare_approaches:
        # Multimodal approach
        multimodal_agent = MultimodalAgent()

        if compare_approaches:
            # Run both approaches for comparison
            print("\n" + "="*60)
            print("COMPARING APPROACHES")
            print("="*60)

            # Traditional approach
            if use_a2a:
                orchestrator = OrchestratorAgent(
                    scraper_api_key=SCRAPER_API_KEY,
                    enable_a2a=True,
                    agent_urls=agent_urls
                )
            else:
                text_agent = TextAgent()
                image_agent = ImageAgent()
                reasoner_agent = ReasonerAgent()
                orchestrator = OrchestratorAgent(
                    scraper_api_key=SCRAPER_API_KEY,
                    sub_agents=[text_agent, image_agent, reasoner_agent]
                )

            # Run traditional
            print("\n[1/2] Running Traditional Approach...")
            task = {
                "url": url,
                "analyze_text": analyze_text,
                "analyze_images": analyze_images,
            }
            traditional_response = await orchestrator.execute(task)

            # Run multimodal
            print("\n[2/2] Running Multimodal Approach...")
            from services import scraper
            loop = asyncio.get_running_loop()
            html_content = await loop.run_in_executor(
                None, scraper.fetch_content, url, SCRAPER_API_KEY
            )
            texts, image_urls = await loop.run_in_executor(
                None, scraper.extract_content, html_content, url
            )
            combined_text = " ".join(texts) if texts else ""

            # Deduplicate images
            unique_image_urls = list(dict.fromkeys(image_urls))

            multimodal_response = await multimodal_agent.execute({
                "text": combined_text,
                "image_urls": unique_image_urls,
                "url": url
            })

            # Compare results
            print("\n" + "="*60)
            print("COMPARISON RESULTS")
            print("="*60)

            if traditional_response.status.value == "success" and multimodal_response.status.value == "success":
                trad_result = traditional_response.result.get("final_assessment", {})
                multi_result = multimodal_response.result

                print(f"\nTraditional Approach:")
                if isinstance(trad_result, dict):
                    print(f"  Safe: {trad_result.get('is_safe_for_children', 'N/A')}")
                    print(f"  Risk: {trad_result.get('risk_level', 'N/A')}")
                    print(f"  Duration: ~20s (estimated)")

                print(f"\nMultimodal Approach:")
                print(f"  Safe: {multi_result.get('is_safe', 'N/A')}")
                print(f"  Risk: {multi_result.get('risk_level', 'N/A')}")
                print(f"  Duration: ~3-5s (estimated)")

                # Check for disagreement
                trad_safe = trad_result.get('is_safe_for_children') if isinstance(trad_result, dict) else None
                multi_safe = multi_result.get('is_safe')
                if trad_safe is not None and multi_safe is not None and trad_safe != multi_safe:
                    print(f"\n  DISAGREEMENT: Approaches differ!")
                    print(f"   Traditional: {trad_safe}, Multimodal: {multi_safe}")

            return

        else:
            # Multimodal only
            from services import scraper
            loop = asyncio.get_running_loop()
            html_content = await loop.run_in_executor(
                None, scraper.fetch_content, url, SCRAPER_API_KEY
            )
            texts, image_urls = await loop.run_in_executor(
                None, scraper.extract_content, html_content, url
            )
            combined_text = " ".join(texts) if texts else ""

            # Deduplicate images
            unique_image_urls = list(dict.fromkeys(image_urls))

            print(f"\n{'='*60}")
            print(f"Analyzing content using MULTIMODAL approach")
            print(f"URL: {url}")
            print(f"{'='*60}\n")

            response = await multimodal_agent.execute({
                "text": combined_text,
                "image_urls": unique_image_urls,
                "url": url
            })

            # Display results
            if response.status.value == "success":
                result = response.result
                print("\n" + "="*60)
                print("MULTIMODAL ANALYSIS RESULTS")
                print("="*60)
                print(f"\n   Safe: {result.get('is_safe', 'N/A')}")
                print(f"   Risk Level: {result.get('risk_level', 'N/A').upper()}")
                print(f"   Recommendation:\n   {result.get('recommendation', 'N/A')}")
                if result.get('reasoning'):
                    print(f"\n   Reasoning: {result.get('reasoning')}")
                print(f"\n   Model: {result.get('gemini_model', 'N/A')}")
                print(f"   Text analyzed: {result.get('text_analyzed', False)}")
                print(f"   Images analyzed: {result.get('images_analyzed', 0)}")
                print(f"\n{'='*60}\n")
            else:
                print(f"\nError: {response.message}")

            return

    # Traditional approach (default)
    if use_a2a:
        orchestrator = OrchestratorAgent(
            scraper_api_key=SCRAPER_API_KEY,
            enable_a2a=True,
            agent_urls=agent_urls
        )
    else:
        text_agent = TextAgent()
        image_agent = ImageAgent()
        reasoner_agent = ReasonerAgent()

        orchestrator = OrchestratorAgent(
            scraper_api_key=SCRAPER_API_KEY,
            sub_agents=[text_agent, image_agent, reasoner_agent]
        )

    print(f"\n{'='*60}")
    print(f"Analyzing content from: {url}")
    print(f"{'='*60}\n")

    # Execute orchestration
    task = {
        "url": url,
        "analyze_text": analyze_text,
        "analyze_images": analyze_images,
    }

    response = await orchestrator.execute(task)

    # Display results
    if response.status.value == "success":
        print("\n" + "="*60)
        print("ANALYSIS RESULTS")
        print("="*60)

        result = response.result

        # Display extracted content summary
        if "extracted_content" in result:
            content = result["extracted_content"]
            print(f"\nContent Extracted:")
            print(f"   - Text length: {content.get('text_length', 0)} characters")
            print(f"   - Images found: {content.get('image_count', 0)}")

        # Display agent results
        if "agent_results" in result:
            agent_results = result["agent_results"]
            print(f"\nAgent Analysis Results:")

            if "text" in agent_results:
                text_res = agent_results["text"]
                inner = text_res.get("result") if isinstance(text_res, dict) else None
                if inner and isinstance(inner, dict):
                    print(f"\n   Text Agent:")
                    if inner.get('nlp_error'):
                        print(f"      ⚠ NLP SERVICE ERROR: {inner['nlp_error']}")
                        print(f"      ⚠ Result is FAIL-OPEN (marked safe due to service error, NOT actual analysis)")
                    print(f"      Safe: {inner.get('is_safe', 'N/A')}")
                    if inner.get('findings'):
                        print(f"      Findings: {', '.join(inner['findings'])}")
                    if inner.get('recommendation'):
                        print(f"      Recommendation: {inner['recommendation']}")

            if "images" in agent_results:
                img_res = agent_results["images"]
                inner = img_res.get("result") if isinstance(img_res, dict) else None
                if inner and isinstance(inner, dict):
                    print(f"\n   Image Agent:")
                    images_analyzed = inner.get('images_analyzed', 0)
                    images_requested = inner.get('images_requested', images_analyzed)
                    dl_stats = inner.get('download_stats', {})
                    downloaded = dl_stats.get('downloaded', images_analyzed)
                    skipped = dl_stats.get('skipped', 0)
                    dl_errors = dl_stats.get('errors', 0)
                    print(f"      Images requested: {images_requested}, downloaded: {downloaded}, analyzed: {images_analyzed}")
                    if skipped > 0:
                        print(f"      Skipped (unsupported format): {skipped}")
                    if dl_errors > 0:
                        print(f"      Download errors: {dl_errors}")
                    if images_analyzed > 0:
                        print(f"      Safe: {inner.get('is_safe', 'N/A')}")
                        safesearch = [f for f in inner.get('findings', []) if not f.startswith("WEAPON:")]
                        weapons = inner.get('weapon_labels', [])
                        if safesearch:
                            print(f"      SafeSearch findings: {', '.join(safesearch)}")
                        if weapons:
                            print(f"      Weapon/firearm content: {', '.join(weapons)}")
                        if not safesearch and not weapons:
                            print(f"      Findings: None")
                        if inner.get('recommendation'):
                            print(f"      Recommendation: {inner['recommendation']}")
                    else:
                        print(f"      Status: No images could be analyzed")

        # Display final assessment from Reasoner (Gemini)
        if "final_assessment" in result and result["final_assessment"]:
            assessment = result["final_assessment"]
            print(f"\n{'='*60}")
            print("FINAL ASSESSMENT (Reasoner Agent - Gemini)")
            print("="*60)

            if isinstance(assessment, dict):
                is_safe = assessment.get("is_safe_for_children", "Unknown")
                risk_level = assessment.get("risk_level", "Unknown")
                safe_label = "SAFE" if is_safe else "NOT SAFE"
                print(f"\n   Child Safety: {safe_label} for children")
                print(f"   Risk Level: {risk_level.upper()}")

                if assessment.get("content_summary"):
                    print(f"\n   Content Summary:")
                    print(f"   {assessment['content_summary']}")

                if assessment.get("reasoning"):
                    print(f"\n   Reasoning:")
                    print(f"   {assessment['reasoning']}")

                if assessment.get("specific_concerns"):
                    print(f"\n   Specific Concerns:")
                    for concern in assessment["specific_concerns"]:
                        print(f"      - {concern}")

                if assessment.get("age_appropriateness"):
                    print(f"\n   Age Appropriateness:")
                    print(f"   {assessment['age_appropriateness']}")

                recommendation = assessment.get("recommendation", "No recommendation available")
                print(f"\n   Recommendation:")
                print(f"   {recommendation}")

                if assessment.get("findings_summary"):
                    findings = assessment["findings_summary"]
                    has_findings = (
                        findings.get("text_findings") or
                        findings.get("image_findings")
                    )
                    if has_findings:
                        print(f"\n   Sub-Agent Findings:")
                        if findings.get("text_findings"):
                            print(f"      Text: {', '.join(findings['text_findings'])}")
                        if findings.get("image_findings"):
                            print(f"      Images: {', '.join(findings['image_findings'])}")

                if assessment.get("gemini_model"):
                    print(f"\n   Model: {assessment['gemini_model']}")
        else:
            print(f"\n{'='*60}")
            print("FINAL ASSESSMENT: Not available")
            print("="*60)
            print("   The Reasoner agent did not return a final assessment.")
            print("   Check agent logs for errors.")

        print(f"\n{'='*60}\n")

        # Print A2A trace and stats
        try:
            from utils.a2a_logger import get_a2a_logger
            a2a_logger = get_a2a_logger()
            stats = a2a_logger.get_communication_stats()
            if stats.get("total", 0) > 0:
                print(f"{'='*70}")
                print("A2A AGENT COMMUNICATION TRACE")
                print("="*70)
                print(a2a_logger.get_trace_flow())

                print(f"\nA2A Stats:")
                protocols = stats.get('protocols', {})
                protocol_str = ", ".join(f"{k}: {v}" for k, v in protocols.items())
                print(f"   Calls: {stats['total']} ({protocol_str})")
                print(f"   Latency: avg {stats.get('avg_duration_ms', 0):.0f}ms, "
                      f"min {stats.get('min_duration_ms', 0):.0f}ms, "
                      f"max {stats.get('max_duration_ms', 0):.0f}ms")
                error_count = stats.get('errors', 0)
                error_rate = stats.get('error_rate', 0)
                print(f"   Errors: {error_count} ({error_rate:.0%})")

                # Export logs
                export_file = a2a_logger.export_communications()
                print(f"   Logs exported: {export_file}")
                print(f"{'='*70}")
        except Exception as e:
            print(f"   Note: Could not export A2A logs: {e}")

    else:
        print(f"\nError: {response.message}")
        if response.metadata:
            print(f"   Details: {json.dumps(response.metadata, indent=2)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="WebGuard: Multi-agent system for analyzing web content safety for children."
    )
    parser.add_argument("url", help="The URL of the website to analyze")
    parser.add_argument(
        "--no-text",
        action="store_true",
        help="Skip text analysis"
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Skip image analysis"
    )
    parser.add_argument(
        "--multimodal",
        action="store_true",
        help="Use multimodal approach (Gemini) instead of traditional (NL+Vision)"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run both approaches and compare results"
    )
    parser.add_argument(
        "--a2a",
        action="store_true",
        help="Use A2A protocol for agent communication (requires agent servers to be running)"
    )
    parser.add_argument(
        "--text-agent-url",
        default="http://localhost:8001",
        help="URL for TextAgent A2A server (default: http://localhost:8001)"
    )
    parser.add_argument(
        "--image-agent-url",
        default="http://localhost:8002",
        help="URL for ImageAgent A2A server (default: http://localhost:8002)"
    )
    parser.add_argument(
        "--reasoner-agent-url",
        default="http://localhost:8003",
        help="URL for ReasonerAgent A2A server (default: http://localhost:8003)"
    )

    args = parser.parse_args()

    # Build agent URLs dictionary if A2A is enabled
    agent_urls = None
    if args.a2a:
        agent_urls = {
            "TextAgent": args.text_agent_url,
            "ImageAgent": args.image_agent_url,
            "ReasonerAgent": args.reasoner_agent_url
        }

    asyncio.run(main(
        url=args.url,
        analyze_text=not args.no_text,
        analyze_images=not args.no_images,
        use_multimodal=args.multimodal,
        compare_approaches=args.compare,
        use_a2a=args.a2a,
        agent_urls=agent_urls
    ))
