import logging
import time

import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urljoin

logger = logging.getLogger(__name__)

# Transient HTTP status codes that warrant a retry
_TRANSIENT_STATUS_CODES = {429, 500, 502, 503}

# Maximum response body size (500 KB)
_MAX_CONTENT_SIZE = 500 * 1024


def fetch_content(url, api_key, max_retries=3, timeout=60):
    """Fetches webpage content using ScraperAPI with retries and timeout."""
    if not api_key:
        logger.error("ScraperAPI key is empty — cannot fetch content")
        return None

    params = {'api_key': api_key, 'url': url}
    delay = 2

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(
                'http://api.scraperapi.com', params=params, timeout=timeout
            )

            if response.status_code == 200:
                text = response.text
                if len(text) > _MAX_CONTENT_SIZE:
                    logger.warning(
                        "Response truncated from %d to %d bytes",
                        len(text), _MAX_CONTENT_SIZE
                    )
                    text = text[:_MAX_CONTENT_SIZE]
                return text

            if response.status_code in _TRANSIENT_STATUS_CODES:
                logger.warning(
                    "Transient error %d on attempt %d/%d for %s – retrying in %ds",
                    response.status_code, attempt, max_retries, url, delay
                )
                if attempt < max_retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                logger.error(
                    "All %d retries exhausted for %s (last status: %d)",
                    max_retries, url, response.status_code
                )
                return None

            # Permanent error – fail immediately
            logger.error(
                "Permanent error %d fetching %s – not retrying",
                response.status_code, url
            )
            return None

        except requests.exceptions.Timeout:
            logger.warning(
                "Timeout on attempt %d/%d for %s", attempt, max_retries, url
            )
            if attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            logger.error("All %d retries exhausted (timeout) for %s", max_retries, url)
            return None

        except requests.exceptions.ConnectionError as e:
            logger.warning(
                "Connection error on attempt %d/%d for %s: %s",
                attempt, max_retries, url, e
            )
            if attempt < max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            logger.error("All %d retries exhausted (connection) for %s", max_retries, url)
            return None

        except requests.exceptions.RequestException as e:
            # Non-retryable request error
            logger.error("Request failed for %s: %s", url, e)
            return None

    return None


def resolve_urls(base_url, relative_urls):
    """Resolves relative URLs to absolute URLs based on a base URL."""
    return [urljoin(base_url, rel_url) for rel_url in relative_urls]


def extract_content(html_content, base_url):
    """Extracts text and deduplicated images from HTML content.

    Images are gathered from:
    - <img src="..."> and <img data-src="...">
    - srcset attributes on <img> and <source> elements
    - <source> elements inside <picture> tags
    """
    soup = BeautifulSoup(html_content, 'html.parser')
    texts = list(soup.stripped_strings)

    seen = set()
    images = []

    def _add_url(raw_url):
        if raw_url and raw_url not in seen:
            seen.add(raw_url)
            images.append(raw_url)

    # Standard <img> src / data-src
    for img in soup.find_all('img'):
        _add_url(img.get('src'))
        _add_url(img.get('data-src'))
        # srcset on <img>
        _parse_srcset(img.get('srcset'), _add_url)

    # <picture> → <source> elements
    for picture in soup.find_all('picture'):
        for source in picture.find_all('source'):
            _add_url(source.get('src'))
            _parse_srcset(source.get('srcset'), _add_url)

    # Standalone <source> elements with srcset (outside <picture>)
    for source in soup.find_all('source'):
        if source.parent and source.parent.name != 'picture':
            _add_url(source.get('src'))
            _parse_srcset(source.get('srcset'), _add_url)

    return texts, resolve_urls(base_url, images)


def _parse_srcset(srcset_value, add_fn):
    """Parse a srcset attribute and pass each URL to *add_fn*."""
    if not srcset_value:
        return
    for entry in srcset_value.split(','):
        parts = entry.strip().split()
        if parts:
            add_fn(parts[0])
