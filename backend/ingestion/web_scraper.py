"""
web_scraper.py

This module allows the agent to ingest documents directly from a website.
It recursively crawls internal links from a base URL, extracting clean text
and basic metadata (source URL, page title) to be chunked and stored in the vector DB.
"""

import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urljoin
from typing import List, Set

try:
    from langchain_core.documents import Document
except ImportError:
    Document = dict

class WebScraperLoader:
    """
    A service class for traversing and loading text from a domain.
    """

    def __init__(self, base_url: str, max_pages: int = 50):
        """
        Initialize the web scraper.
        
        Args:
            base_url (str): The starting URL (e.g., https://www.example.edu).
            max_pages (int): A safeguard limit to prevent infinite crawling.
        """
        self.base_url = base_url
        self.max_pages = max_pages
        
        parsed_base = urlparse(base_url)
        self.domain = parsed_base.netloc
        self.scheme = parsed_base.scheme
        
        self.visited_urls: Set[str] = set()

    def _is_internal_link(self, url: str) -> bool:
        """
        Checks if a URL belongs to the base domain.
        """
        parsed_url = urlparse(url)
        # If no netloc, it's a relative path (internal). Otherwise, check against our domain.
        return not parsed_url.netloc or parsed_url.netloc == self.domain

    def _get_clean_text(self, soup: BeautifulSoup) -> str:
        """
        Extracts human-readable text from the HTML soup,
        stripping out scripts and styling.
        """
        # Remove script and style elements
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.extract()
            
        # Get raw text
        text = soup.get_text(separator=' ')
        
        # Break into lines and remove leading/trailing space on each
        lines = (line.strip() for line in text.splitlines())
        # Break multi-headlines into a line each
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        # Drop blank lines
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return text

    def crawl(self, current_url: str = None) -> List[Document]:
        """
        Recursively crawl the website and generate LangChain documents.
        
        Args:
            current_url (str): The specific page to scrape on this recursive step.
            
        Returns:
            List[Document]: A list of scraped text chunks with metadata.
        """
        if current_url is None:
            current_url = self.base_url
            
        # Stop if we hit our limit or have already seen this page
        if len(self.visited_urls) >= self.max_pages or current_url in self.visited_urls:
            return []
            
        self.visited_urls.add(current_url)
        print(f"Scraping: {current_url}")
        
        documents = []
        try:
            # We use a standard user-agent to avoid simple blocking mechanisms
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(current_url, headers=headers, timeout=10)
            # Raise an exception for HTTP errors
            response.raise_for_status()
            
            # Ensure it's HTML content before parsing
            content_type = response.headers.get('Content-Type', '')
            if 'text/html' not in content_type:
                return documents
                
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Extract content
            text_content = self._get_clean_text(soup)
            title = soup.title.string.strip() if soup.title and soup.title.string else "Untitled Page"
            
            # Create LangChain document
            if text_content:
                metadata = {
                    "source": current_url,
                    "title": title,
                    "document_type": "webpage"
                }
                
                if Document is dict:
                    # Fallback for when langchain_core is not installed
                    doc = {"page_content": text_content, "metadata": metadata}
                else:
                    doc = Document(page_content=text_content, metadata=metadata)
                    
                documents.append(doc)
            
            # Find and process all internal links
            for link in soup.find_all('a', href=True):
                href = link['href']
                
                # Filter out anchors and invalid links
                if href.startswith('#') or href.startswith('mailto:') or href.startswith('tel:'):
                    continue
                    
                # Normalize URL
                full_url = urljoin(current_url, href)
                
                # Check if it's internal and we haven't visited it yet
                # We strip query params and fragments for comparison to avoid duplicating same pages
                normalized_full_url = full_url.split('#')[0].split('?')[0]
                
                if self._is_internal_link(normalized_full_url) and normalized_full_url not in self.visited_urls:
                    documents.extend(self.crawl(normalized_full_url))
                    
        except Exception as e:
            print(f"Error scraping {current_url}: {e}")
            
        return documents
