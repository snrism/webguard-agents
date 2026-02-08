import json
import logging
from typing import Dict, List, Any
import os

from google.cloud import language_v2
from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import GoogleAPICallError, RetryError

import config
from config import CONTENT_MODERATION_THRESHOLDS
from .helpers import load_credentials


def process_responses(moderation_response) -> List[str]:
    """
    Processes the responses from moderation analysis.

    Args:
      moderation_response: The response from moderate_text.

    Returns:
      A list of category names that exceeded their threshold.
      Empty list when no issues are detected.
    """
    flagged_categories = []
    for moderation in moderation_response.moderation_categories:
        if moderation.name in CONTENT_MODERATION_THRESHOLDS:
            if moderation.confidence > CONTENT_MODERATION_THRESHOLDS[moderation.name]:
                flagged_categories.append(moderation.name)
    return flagged_categories


def analyze_text(text: str) -> Dict[str, Any]:
    """
    Analyzes the text and checks for moderation categories.

    Args:
      text: The text content to analyze.

    Returns:
      Structured dict:
        - Success + safe:   {"status": "ok", "categories": []}
        - Success + unsafe: {"status": "ok", "categories": ["Sexual", "Violent"]}
        - Error:            {"status": "error", "error": "description"}
    """
    client_options = ClientOptions(quota_project_id=config.GCP_PROJECT_ID)
    try:
        credentials = load_credentials()
        if credentials:
            client = language_v2.LanguageServiceClient(client_options=client_options, credentials=credentials)
        else:
            client = language_v2.LanguageServiceClient(client_options=client_options)
    except Exception as e:
        logging.error(f"Failed to load credentials: {e}")
        return {"status": "error", "error": f"Unable to load Google Service account credentials: {e}"}

    document = language_v2.Document(
        content=text,
        type_=language_v2.Document.Type.PLAIN_TEXT,
        language_code="en"
    )

    try:
        moderation_response = client.moderate_text(request={"document": document})
    except (GoogleAPICallError, RetryError) as e:
        logging.error(f"Unable to process LanguageService Client response: {e}")
        return {"status": "error", "error": f"Unable to process moderation API response: {e}"}

    flagged_categories = process_responses(moderation_response)

    return {"status": "ok", "categories": flagged_categories}
