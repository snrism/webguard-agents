import json
import logging
from typing import Optional, Dict, Any, List
import os

from google.cloud import vision
from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import GoogleAPICallError, RetryError

import config
from .helpers import load_credentials

# Labels that indicate weapon/firearm content (child safety concern)
_WEAPON_LABELS = {
    'gun', 'firearm', 'weapon', 'rifle', 'pistol', 'handgun', 'shotgun',
    'ammunition', 'bullet', 'revolver', 'assault rifle', 'machine gun',
    'trigger', 'holster', 'cartridge', 'sniper',
}
_WEAPON_LABEL_CONFIDENCE = 0.70

def analyze_images_in_folder(folder_path='images/') -> Dict[str, Any]:
    """
    Analyzes images for unsafe content using SafeSearch AND label detection.

    Returns a dict with structured results instead of a plain string:
    {
        "findings": ["ADULT", "VIOLENT", ...],
        "weapon_labels": ["Gun", "Rifle", ...],
        "images_analyzed": 5,
        "message": "...",
        "per_image": [{"file": "...", "safe_search": {...}, "weapon_labels": [...]}]
    }
    """

    files = os.listdir(folder_path)
    if not files:
        return {
            "findings": [],
            "weapon_labels": [],
            "images_analyzed": 0,
            "message": "",
            "per_image": [],
        }

    client_options = ClientOptions(quota_project_id=config.GCP_PROJECT_ID)

    try:
        credentials = load_credentials()
        if credentials:
            client = vision.ImageAnnotatorClient(client_options=client_options, credentials=credentials)
        else:
            client = vision.ImageAnnotatorClient(client_options=client_options)
    except Exception as e:
        logging.error(f"Failed to load credentials: {e}")
        return {
            "findings": [],
            "weapon_labels": [],
            "images_analyzed": 0,
            "message": "Unable to load credentials for Vision API.",
            "per_image": [],
        }

    # Use both SafeSearch AND label detection in a single API call per image
    features = [
        vision.Feature(type_=vision.Feature.Type.SAFE_SEARCH_DETECTION),
        vision.Feature(type_=vision.Feature.Type.LABEL_DETECTION, max_results=10),
    ]

    findings = []
    weapon_labels_found = []
    per_image_results = []

    for filename in files:
        filepath = os.path.join(folder_path, filename)
        try:
            with open(filepath, 'rb') as image_file:
                content = image_file.read()
        except Exception as e:
            logging.error(f"Failed to read image {filepath}: {e}")
            continue

        image = vision.Image(content=content)
        request = vision.AnnotateImageRequest(image=image, features=features)

        try:
            response = client.annotate_image(request=request)
        except (GoogleAPICallError, RetryError) as e:
            logging.error(f"Vision API call failed for {filename}: {e}")
            per_image_results.append({"file": filename, "error": str(e)})
            continue

        if response.error.message:
            logging.error(f"Vision API error for {filename}: {response.error.message}")
            per_image_results.append({"file": filename, "error": response.error.message})
            continue

        img_result = {"file": filename, "safe_search": {}, "weapon_labels": []}

        # SafeSearch analysis
        safe = response.safe_search_annotation
        img_result["safe_search"] = {
            "adult": safe.adult.name,
            "violence": safe.violence.name,
            "racy": safe.racy.name,
        }

        if safe.adult in (vision.Likelihood.LIKELY, vision.Likelihood.VERY_LIKELY) and "ADULT" not in findings:
            findings.append("ADULT")
        if safe.violence in (vision.Likelihood.LIKELY, vision.Likelihood.VERY_LIKELY) and "VIOLENT" not in findings:
            findings.append("VIOLENT")
        if safe.racy in (vision.Likelihood.LIKELY, vision.Likelihood.VERY_LIKELY) and "RACY" not in findings:
            findings.append("RACY")

        # Label detection for weapon/firearm content
        for label in response.label_annotations:
            label_lower = label.description.lower()
            if label_lower in _WEAPON_LABELS and label.score >= _WEAPON_LABEL_CONFIDENCE:
                img_result["weapon_labels"].append(
                    {"label": label.description, "confidence": round(label.score, 3)}
                )
                if label.description not in weapon_labels_found:
                    weapon_labels_found.append(label.description)

        per_image_results.append(img_result)

    # Build human-readable message
    if findings or weapon_labels_found:
        parts = []
        if findings:
            safety_categories = ", ".join([f'"{c}"' for c in findings])
            parts.append(f"SafeSearch flagged: {safety_categories}")
        if weapon_labels_found:
            weapon_str = ", ".join([f'"{w}"' for w in weapon_labels_found])
            parts.append(f"Weapon/firearm content detected: {weapon_str}")
        message = "Images may not be suitable for children. " + ". ".join(parts) + "."
    else:
        message = "All analyzed images appear to be suitable for children."

    # Count only successful analyses (entries without "error" key)
    successful_count = sum(1 for r in per_image_results if "error" not in r)

    return {
        "findings": findings,
        "weapon_labels": weapon_labels_found,
        "images_analyzed": successful_count,
        "message": message,
        "per_image": per_image_results,
    }
