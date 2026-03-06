import argparse
import dataclasses
import os
import sys
import time
import logging
from typing import Optional, Tuple
from urllib.parse import urlparse

from langchain_community.vectorstores import OpenSearchVectorSearch
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

warnings_to_ignore = (UserWarning,)
import warnings
for w in warnings_to_ignore:
    warnings.filterwarnings("ignore", category=w)

load_dotenv()


def _is_valid_url(url: str) -> bool:
    try:
        p = urlparse(url)
        return p.scheme in ("http", "https") and bool(p.netloc)
    except Exception:
        return False


@dataclasses.dataclass
class Config:
    opensearch_url: str = os.getenv("OPENSEARCH_URL", "https://localhost:9200")
    opensearch_user: Optional[str] = os.getenv("OPENSEARCH_USER")
    opensearch_password: Optional[str] = os.getenv("OPENSEARCH_PASSWORD")
    index_name: str = "quali_onboarding_index"
    use_ssl: bool = True
    verify_certs: bool = False
    engine: str = "lucene"
    model_name: str = "all-MiniLM-L6-v2"
    device: str = "cpu"

    def validate(self) -> None:
        if not _is_valid_url(self.opensearch_url):
            raise ValueError(f"Invalid OPENSEARCH_URL: {self.opensearch_url}")


def make_embeddings(model_name: str, device: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


def _build_http_auth(user: Optional[str], password: Optional[str]) -> Optional[Tuple[str, str]]:
    if user and password:
        return (user, password)
    return None


def create_docsearch(config: Config, embeddings: HuggingFaceEmbeddings, retries: int = 3, backoff: float = 1.0) -> OpenSearchVectorSearch:
    last_exc = None
    http_auth = _build_http_auth(config.opensearch_user, config.opensearch_password)
    for attempt in range(1, retries + 1):
        try:
            return OpenSearchVectorSearch(
                opensearch_url=config.opensearch_url,
                index_name=config.index_name,
                embedding_function=embeddings,
                http_auth=http_auth,
                use_ssl=config.use_ssl,
                verify_certs=config.verify_certs,
                engine=config.engine,
            )
        except Exception as e:
            last_exc = e
            wait = backoff * (2 ** (attempt - 1))
            logging.warning("OpenSearchVectorSearch init failed (attempt %d/%d): %s; retrying in %.1fs",
                            attempt, retries, e, wait)
            time.sleep(wait)
    raise RuntimeError("Failed to create OpenSearchVectorSearch") from last_exc


def print_results(results, query: str) -> None:
    print(f"\n Query: {query}")
    print("=" * 60)
    for i, (doc, score) in enumerate(results, 1):
        print(f"Result {i}")
        print(f"Score: {score:.4f}")
        print(f"Content: {doc.page_content}")
        print(f"Metadata: {doc.metadata}")
        print("-" * 60)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run OpenSearch similarity search using HuggingFace embeddings")
    parser.add_argument("--query", "-q", type=str, required=True, help="Query string to search for")
    parser.add_argument("--k", type=int, default=3, help="Number of results to return")
    parser.add_argument("--index", type=str, default=None, help="Index name (overrides env)")
    parser.add_argument("--device", type=str, default=None, help="Device for embeddings (cpu/cuda)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = Config()
    if args.index:
        config.index_name = args.index
    if args.device:
        config.device = args.device

    try:
        config.validate()
    except Exception as e:
        logging.error("Configuration validation failed: %s", e)
        return 2

    logging.info("Using OpenSearch URL: %s", config.opensearch_url)

    try:
        embeddings = make_embeddings(config.model_name, config.device)
    except Exception as e:
        logging.exception("Failed to create embeddings: %s", e)
        return 3

    try:
        docsearch = create_docsearch(config, embeddings)
    except Exception as e:
        logging.exception("Failed to initialize OpenSearch vector store: %s", e)
        return 4

    try:
        results = docsearch.similarity_search_with_score(args.query, k=args.k)
        print_results(results, args.query)
    except Exception as e:
        logging.exception("Search failed: %s", e)
        return 5

    return 0


if __name__ == "__main__":
    sys.exit(main())