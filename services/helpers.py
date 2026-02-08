import json
import os
import requests
import shutil
import tempfile
from urllib.parse import urlparse, urljoin

from google.oauth2 import service_account


def make_temp_image_dir(request_id: str) -> str:
    """Create a per-request temporary directory for image downloads.

    Returns the absolute path of the created directory.
    """
    dir_path = os.path.join(tempfile.gettempdir(), f"webguard_{request_id}")
    os.makedirs(dir_path, exist_ok=True)
    return dir_path


def cleanup_temp_dir(dir_path: str):
    """Remove a temporary directory and all its contents."""
    if dir_path and os.path.exists(dir_path):
        shutil.rmtree(dir_path)


# Legacy alias — kept for backward compatibility but requires explicit path
def clear_images_folder(folder_path: str = "images/"):
    cleanup_temp_dir(folder_path)


def download_image(url, download_path='images/'):
    """Download a single image. Returns 'downloaded', 'skipped', or 'error'."""
    if not url.startswith(('http:', 'https:')):
        return 'skipped', f"non-HTTP URL: {url}"

    # Extract the file extension and check if it's in the allowed list
    filename = urlparse(url).path.split('/')[-1].split('?')[0]
    allowed_extensions = ['jpg', 'jpeg', 'png', 'gif', 'webp', 'avif']
    extension = filename.split('.')[-1].lower()
    if extension not in allowed_extensions:
        return 'skipped', f"unsupported extension '{extension}': {url}"

    try:
        response = requests.get(url, stream=True, headers={'User-Agent': 'Mozilla/5.0'}, timeout=15)
        if response.status_code == 200:
            filepath = os.path.join(download_path, filename)
            with open(filepath, 'wb') as f:
                f.write(response.content)
            return 'downloaded', filename
        else:
            return 'error', f"HTTP {response.status_code}: {url}"
    except Exception as e:
        return 'error', f"{e}: {url}"

def download_images(image_urls, download_path='images/'):
    """Downloads all images from a list of image URLs.

    Returns a stats dict:
    {"requested": N, "downloaded": N, "skipped": N, "errors": N, "skipped_urls": [...], "error_urls": [...]}
    """
    os.makedirs(download_path, exist_ok=True)

    stats = {
        "requested": len(image_urls),
        "downloaded": 0,
        "skipped": 0,
        "errors": 0,
        "skipped_urls": [],
        "error_urls": [],
    }

    for url in image_urls:
        try:
            status, detail = download_image(url, download_path)
            if status == 'downloaded':
                stats["downloaded"] += 1
            elif status == 'skipped':
                stats["skipped"] += 1
                stats["skipped_urls"].append(detail)
            else:
                stats["errors"] += 1
                stats["error_urls"].append(detail)
        except Exception as e:
            stats["errors"] += 1
            stats["error_urls"].append(f"{e}: {url}")

    return stats

def load_credentials():
    """
    Load Google Cloud credentials.

    Tries in order:
    1. GOOGLE_SERVICE_ACCOUNT_KEY env var (explicit project-specific path)
    2. service_account.json / credentials.json in project root (local files)
    3. GOOGLE_APPLICATION_CREDENTIALS env var (system-wide, may be different project)
    4. None (fall back to ADC)

    Returns:
        Credentials object if found, None to use ADC

    Side effect:
        Sets config.GCP_PROJECT_ID from the credential file's project_id
        if it was empty.
    """
    # Build list of candidate paths — local/project-specific first
    candidates = []

    env_path = os.getenv("GOOGLE_SERVICE_ACCOUNT_KEY")
    if env_path:
        candidates.append(env_path)

    # Local service account files (before GOOGLE_APPLICATION_CREDENTIALS
    # which may point to a different project entirely)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("service_account.json", "credentials.json"):
        fallback = os.path.join(project_root, name)
        if fallback not in candidates:
            candidates.append(fallback)

    # System-wide fallback last
    gac_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if gac_path and gac_path not in candidates:
        candidates.append(gac_path)

    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, 'r') as f:
                info = json.loads(f.read())
            credentials = service_account.Credentials.from_service_account_info(
                info,
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )
            # Auto-detect project ID if not already set
            import config
            if not config.GCP_PROJECT_ID and info.get("project_id"):
                config.GCP_PROJECT_ID = info["project_id"]
                print(f"Auto-detected GCP_PROJECT_ID: {config.GCP_PROJECT_ID}")
            print(f"Loaded credentials from: {path}")
            return credentials
        except Exception as e:
            print(f"Failed to load credentials from {path}: {e}")

    print("No service account credentials found. Tried:")
    for p in candidates:
        exists = "exists" if os.path.isfile(p) else "NOT FOUND"
        print(f"  - {p} ({exists})")
    print("Falling back to Application Default Credentials (ADC).")
    return None

def format_findings(moderation_list):
    """Format moderation findings into a human-readable message."""
    if moderation_list:
        moderation_categories = "\n- ".join([f'"{category}"' for category in moderation_list])
        message = (f"The content has been flagged for containing references to the following categories that may not be suitable for children:\n"
                   f"- {moderation_categories}.\n")
        return message
    return ""
