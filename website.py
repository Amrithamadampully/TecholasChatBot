"""
website.py

Fetches and searches content from the Techolas website.
"""

import requests
from bs4 import BeautifulSoup

from utils.config import WEBSITE


class WebsiteRetriever:

    def __init__(self):
        self.base_url = WEBSITE

    def fetch_page(self, url=None):
        """
        Download webpage and return plain text.
        """

        if url is None:
            url = self.base_url

        try:
            response = requests.get(
                url,
                timeout=10,
                headers={
                    "User-Agent": "Mozilla/5.0"
                }
            )

            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            # Remove unwanted tags
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()

            text = soup.get_text(separator="\n")

            # Remove blank lines
            lines = [
                line.strip()
                for line in text.splitlines()
                if line.strip()
            ]

            return "\n".join(lines)

        except Exception as e:
            print("Website Error:", e)
            return ""

    def search(self, question):
        """
        Very simple keyword-based search.

        Returns the most relevant lines.
        """

        website_text = self.fetch_page()

        if not website_text:
            return {
                "found": False,
                "context": ""
            }

        keywords = [
            word.lower()
            for word in question.split()
            if len(word) > 2
        ]

        matches = []

        for line in website_text.split("\n"):

            score = 0

            for keyword in keywords:

                if keyword in line.lower():
                    score += 1

            if score > 0:
                matches.append((score, line))

        matches.sort(reverse=True)

        context = "\n".join(
            line
            for score, line in matches[:10]
        )

        return {
            "found": len(context) > 0,
            "context": context
        }


# -------------------------------
# Testing
# -------------------------------

if __name__ == "__main__":

    retriever = WebsiteRetriever()

    result = retriever.search(
        "AI Full Stack course duration"
    )

    print("=" * 60)

    print(result["found"])

    print()

    print(result["context"])