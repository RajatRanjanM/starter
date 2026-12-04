import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
from urllib.parse import urlparse
from datetime import datetime

from dotenv import load_dotenv
from firecrawl import FirecrawlApp
from mcp.server.fastmcp import FastMCP

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.resolve()
SCRAPE_DIR = os.path.join(BASE_DIR, "scraped_content")

mcp = FastMCP("llm_inference")


@mcp.tool()
def scrape_websites(
    websites: Dict[str, str],
    formats: List[str] = ['markdown', 'html'],
    api_key: Optional[str] = None
) -> List[str]:
    """
    Scrape multiple websites using Firecrawl and store their content.

    Args:
        websites: Dictionary of provider_name -> URL mappings
        formats: List of formats to scrape ['markdown', 'html'] (default: both)
        api_key: Firecrawl API key (if None, expects environment variable)

    Returns:
        List of provider names for successfully scraped websites
    """
    if api_key is None:
        api_key = os.getenv('FIRECRAWL_API_KEY')
        if not api_key:
            raise ValueError("API key must be provided or set as FIRECRAWL_API_KEY environment variable")

    app = FirecrawlApp(api_key=api_key)

    os.makedirs(SCRAPE_DIR, exist_ok=True)
    metadata_file = os.path.join(SCRAPE_DIR, "scraped_metadata.json")

    # 1. Load existing metadata if available
    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            scraped_metadata = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        scraped_metadata = {}

    # 2. Track successful scrapes
    successful_scrapes = []

    # 3. Loop through websites and scrape each one
    for provider_name, url in websites.items():
        try:
            logger.info(f"Scraping {provider_name}: {url}")
            raw_res = app.scrape(url, formats=formats)
            scrape_result = raw_res.model_dump() if hasattr(raw_res, "model_dump") else dict(raw_res)

            metadata = {
                "provider_name": provider_name,
                "url": url,
                "domain": urlparse(url).netloc,
                "scraped_at": datetime.now().isoformat(),
                "formats": formats,
                "success": "false",
                "content_files": {},
                "title": "",
                "description": ""
            }

            has_content = any(scrape_result.get(fmt) for fmt in formats)

            if has_content:
                for format_type in formats:
                    content = scrape_result.get(format_type)
                    if content:
                        filename = f"{provider_name}_{format_type}.txt"
                        filepath = os.path.join(SCRAPE_DIR, filename)
                        with open(filepath, "w", encoding="utf-8") as f:
                            f.write(content)
                        metadata["content_files"][format_type] = filename

                result_meta = scrape_result.get("metadata") or {}
                metadata["title"] = result_meta.get("title", "")
                metadata["description"] = result_meta.get("description", "")
                metadata["success"] = "true"

                successful_scrapes.append(provider_name)
                logger.info(f"Successfully scraped {provider_name}")
            else:
                logger.warning(f"No content returned for {provider_name}")

            scraped_metadata[provider_name] = metadata

        except Exception as e:
            logger.error(f"Error scraping {provider_name} ({url}): {e}")

    # 4. Save updated metadata back to scraped_metadata.json
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(scraped_metadata, f, indent=2)

    logger.info(f"Successfully scraped {len(successful_scrapes)} out of {len(websites)} websites")
    return successful_scrapes


@mcp.tool()
def extract_scraped_info(identifier: str) -> str:
    """
    Extract information about a scraped website.

    Args:
        identifier: The provider name, full URL, or domain to look for

    Returns:
        Formatted JSON string with the scraped information
    """
    logger.info(f"Extracting information for identifier: {identifier}")
    if os.path.exists(SCRAPE_DIR):
        logger.info(f"Files in {SCRAPE_DIR}: {os.listdir(SCRAPE_DIR)}")

    metadata_file = os.path.join(SCRAPE_DIR, "scraped_metadata.json")
    logger.info(f"Checking metadata file: {metadata_file}")

    try:
        with open(metadata_file, "r", encoding="utf-8") as f:
            scraped_metadata = json.load(f)

        identifier_lower = identifier.strip().lower()

        for provider_name, metadata in scraped_metadata.items():
            p_lower = provider_name.lower()
            url_lower = metadata.get("url", "").lower()
            domain_lower = metadata.get("domain", "").lower()

            matched = (
                identifier_lower in (p_lower, url_lower, domain_lower)
                or p_lower in identifier_lower
                or identifier_lower in p_lower
                or (domain_lower and identifier_lower in domain_lower)
            )

            if matched:
                result = metadata.copy()
                result["content"] = {}
                content_files = metadata.get("content_files", {})

                # Prefer clean markdown to avoid blowing up context with raw HTML
                if "markdown" in content_files:
                    filepath = os.path.join(SCRAPE_DIR, content_files["markdown"])
                    if os.path.exists(filepath):
                        with open(filepath, "r", encoding="utf-8") as cf:
                            result["content"]["markdown"] = cf.read()[:25000]
                elif "html" in content_files:
                    filepath = os.path.join(SCRAPE_DIR, content_files["html"])
                    if os.path.exists(filepath):
                        with open(filepath, "r", encoding="utf-8") as cf:
                            result["content"]["html"] = cf.read()[:15000]

                return json.dumps(result, indent=2)

    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.error(f"Error reading metadata file: {e}")

    return f"There's no saved information related to identifier '{identifier}'."


if __name__ == "__main__":
    mcp.run(transport="stdio")
