
import time

from tools.search import web_search
from tools.extractor import extract_webpage


def collect_research(query, max_results=5):

    print(f"\nResearching: {query}")
    print("=" * 60)

    # Search the web
    results = web_search(
        query,
        max_results=max_results
    )

    research_data = []
    visited_urls = set()

    for i, result in enumerate(results, 1):

        url = result["url"]

        if not url:
            continue

        # Avoid duplicate URLs
        if url in visited_urls:
            continue

        visited_urls.add(url)

        print(f"\nProcessing source {i}:")
        print(result["title"])

        # Extract webpage
        page = extract_webpage(url)

        if page:

            research_data.append({
                "title": page["title"],
                "url": page["url"],
                "snippet": result["snippet"],
                "content": page["content"]
            })

            print("Extraction successful!")

        else:
            print("Extraction skipped.")

        # Avoid sending requests too quickly
        time.sleep(1)

    print("\n" + "=" * 60)
    print("Total successful sources:", len(research_data))

    return research_data
