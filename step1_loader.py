"""
STEP 1 — DOCUMENT LOADER

A custom LangChain loader (subclass of BaseLoader) for the tn.gov.in scheme pages.
It downloads the scheme list page, follows every scheme detail page and PDF it links to,
strips menus/headers/footers, and returns LangChain `Document` objects.
The documents are then split into chunks small enough for the LLM to read carefully.

Output: data/chunks.json
"""

import base64
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Iterator
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

BASE_URL = "https://www.tn.gov.in/"
LIST_URL = BASE_URL + "scheme_list.php?dep_id={dep_id}"
HEADERS = {"User-Agent": "Mozilla/5.0 (student knowledge-graph assignment)"}
NOISE_TAGS = ["script", "style", "noscript", "header", "footer", "nav", "form", "iframe"]
NOISE_HINTS = ["menu", "nav", "footer", "header", "breadcrumb", "sidebar", "skip"]


def encode_dep_id(number) -> str:
    """The site hides department numbers in base64: 2 -> 'Mg=='."""
    return base64.b64encode(str(number).encode()).decode()


def clean_text(text: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if len(line) > 2)


def parse_html(html: str) -> tuple[str, BeautifulSoup, str]:
    """Return (readable text without menus/footers, full soup for links, page title)."""
    full_soup = BeautifulSoup(html, "html.parser")
    title = full_soup.title.get_text(strip=True) if full_soup.title else ""

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    noisy = [
        tag for tag in soup.find_all(True)
        if any(hint in (" ".join(tag.get("class") or []) + " " + (tag.get("id") or "")).lower()
               for hint in NOISE_HINTS)
    ]
    for tag in noisy:
        if not tag.decomposed:
            tag.decompose()
    return clean_text(soup.get_text("\n")), full_soup, title


def find_scheme_links(soup: BeautifulSoup, page_url: str) -> list[tuple[str, str]]:
    links, seen = [], set()
    for a in soup.find_all("a", href=True):
        url = urljoin(page_url, a["href"])
        path = urlparse(url).path.lower()
        if (("scheme" in path and "scheme_list" not in path) or path.endswith(".pdf")) and url not in seen:
            seen.add(url)
            links.append((a.get_text(" ", strip=True) or Path(path).name, url))
    return links


class TNSchemeLoader(BaseLoader):
    """LangChain document loader for Tamil Nadu government scheme pages."""

    def __init__(self, dep_ids: list[str] | None = None, html_file: str | None = None):
        self.dep_ids = dep_ids or ["Mg=="]  # Mg== is the department in the assignment URL
        self.html_file = html_file

    def _get(self, url: str) -> requests.Response:
        response = requests.get(url, headers=HEADERS, timeout=30)
        response.raise_for_status()
        time.sleep(1)  # be polite to a government server
        return response

    def _load_pdf(self, url: str, content: bytes) -> str:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content)
        pages = PyPDFLoader(tmp.name).load()  # LangChain's PDF loader
        Path(tmp.name).unlink(missing_ok=True)
        return clean_text("\n".join(page.page_content for page in pages))

    def lazy_load(self) -> Iterator[Document]:
        if self.html_file:
            text, _, title = parse_html(Path(self.html_file).read_text(encoding="utf-8", errors="ignore"))
            yield Document(page_content=text, metadata={"title": title, "url": f"file://{self.html_file}"})
            return

        for dep_id in self.dep_ids:
            list_url = LIST_URL.format(dep_id=dep_id)
            print(f"  Fetching {list_url}")
            text, soup, title = parse_html(self._get(list_url).text)
            yield Document(page_content=text, metadata={"title": f"{title} – scheme list", "url": list_url})

            links = find_scheme_links(soup, list_url)
            print(f"  Found {len(links)} scheme links")
            for link_title, url in links:
                try:
                    response = self._get(url)
                    if url.lower().endswith(".pdf") or "pdf" in response.headers.get("Content-Type", ""):
                        body = self._load_pdf(url, response.content)
                    else:
                        body = parse_html(response.text)[0]
                    if body:
                        print(f"    ✓ {link_title[:70]}")
                        yield Document(page_content=body, metadata={"title": link_title, "url": url})
                except Exception as error:  # one broken link should not stop the run
                    print(f"    ✗ {link_title[:70]} ({error})")


def load_and_split(dep_ids=None, html_file=None, chunk_size=2000, chunk_overlap=200) -> list[Document]:
    documents = TNSchemeLoader(dep_ids, html_file).load()
    print(f"  Loaded {len(documents)} documents")

    # Bigger chunks than normal vector RAG: the LLM needs enough context to see
    # a scheme together with its benefits and eligibility rules.
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk-{i:04d}"
    save_chunks(chunks)
    print(f"  Split into {len(chunks)} chunks -> {config.CHUNKS_FILE}")
    return chunks


def save_chunks(chunks: list[Document]) -> None:
    records = [{"text": c.page_content, **c.metadata} for c in chunks]
    config.CHUNKS_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def read_saved_chunks() -> list[Document]:
    if not config.CHUNKS_FILE.exists():
        raise SystemExit(f"{config.CHUNKS_FILE} not found — run `python build_graph.py` first.")
    records = json.loads(config.CHUNKS_FILE.read_text(encoding="utf-8"))
    return [Document(page_content=r.pop("text"), metadata=r) for r in records]
