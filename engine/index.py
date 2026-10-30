"""Create the Elasticsearch index and load the fake assets (with embeddings).

Run from the project root, AFTER `python -m data.generate`:
    python -m engine.index              # embed with OpenAI, recreate index, load
    python -m engine.index --no-embed   # skip OpenAI (vector search won't work)

Settings come from .env:
    OPENAI_API_KEY=...
    ES_URL=https://localhost:9200       # or http://localhost:9200 if security is off
    ES_USER=elastic                     # leave out if security is off
    ES_PASSWORD=...
    ES_INDEX=nlq_assets                 # optional, this is the default
"""
import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from elasticsearch import Elasticsearch, helpers

load_dotenv()

INDEX = os.getenv("ES_INDEX", "nlq_assets")   # distinct name: never touches work indices
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIMS = 1536
DATA = Path(__file__).resolve().parent.parent / "data" / "assets.jsonl"

# keyword/date/float = exact filters (fast, no scoring)
# text = full-text search; dense_vector = semantic (kNN) search
MAPPING = {"properties": {
    "account_id": {"type": "keyword"},
    "state": {"type": "keyword"},
    "location": {"type": "keyword"},
    "group": {"type": "keyword"},
    "manufacturer": {"type": "keyword"},
    "serial": {"type": "keyword"},
    "checked_out_to": {"type": "keyword"},
    "name": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
    "description": {"type": "text"},
    "model": {"type": "text"},
    "checkout_due_date": {"type": "date"},
    "maintenance_due_date": {"type": "date"},
    "purchase_date": {"type": "date"},
    "cost": {"type": "float"},
    "text_vec": {"type": "dense_vector", "dims": EMBED_DIMS, "index": True, "similarity": "cosine"},
}}


def get_es():
    """Connect with or without security, based on .env."""
    url = os.getenv("ES_URL", "http://localhost:9200")
    kwargs = {}
    if os.getenv("ES_USER"):
        kwargs["basic_auth"] = (os.environ["ES_USER"], os.environ["ES_PASSWORD"])
    if url.startswith("https"):
        kwargs["verify_certs"] = False     # local self-signed cert; fine on your laptop only
        kwargs["ssl_show_warn"] = False
    return Elasticsearch(url, **kwargs)


def embedding_text(a):
    """What gets turned into a vector: the words a user might search by."""
    return f"{a['name']}. {a['group']}. {a['description']}"


def embed_all(texts, batch_size=100):
    """Call OpenAI in batches; returns one vector per text, same order."""
    from openai import OpenAI
    client = OpenAI()
    vectors = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        resp = client.embeddings.create(model=EMBED_MODEL, input=chunk)
        vectors.extend(d.embedding for d in resp.data)
        print(f"  embedded {min(start + batch_size, len(texts))}/{len(texts)}")
    return vectors


def check(es):
    """Compare these numbers with what data.generate printed."""
    count = es.count(index=INDEX)["count"]
    res = es.search(index=INDEX, size=0, aggs={"by_state": {"terms": {"field": "state"}}})
    by_state = {b["key"]: b["doc_count"] for b in res["aggregations"]["by_state"]["buckets"]}
    print(f"Index '{INDEX}': {count} docs")
    print("By state:", by_state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-embed", action="store_true", help="skip OpenAI embeddings")
    args = parser.parse_args()

    es = get_es()
    print("Connected to Elasticsearch", es.info()["version"]["number"])

    assets = [json.loads(line) for line in DATA.open()]
    print(f"Loaded {len(assets)} assets from {DATA}")

    # Embed BEFORE touching the index, so a failed API call doesn't leave it empty
    if not args.no_embed:
        print(f"Embedding with {EMBED_MODEL}...")
        vectors = embed_all([embedding_text(a) for a in assets])
        for a, vec in zip(assets, vectors):
            a["text_vec"] = vec

    # Recreate our own index from scratch each run (only INDEX, nothing else)
    if es.indices.exists(index=INDEX):
        es.indices.delete(index=INDEX)
    es.indices.create(index=INDEX, mappings=MAPPING)

    # Bulk = many docs per request instead of 2,000 separate requests
    actions = ({"_index": INDEX, "_id": a["id"], "_source": a} for a in assets)
    ok, errors = helpers.bulk(es, actions, chunk_size=200, raise_on_error=False)
    es.indices.refresh(index=INDEX)     # make docs searchable immediately
    print(f"Indexed {ok} docs, {len(errors)} errors")
    if errors:
        print("First errors:", errors[:3])

    check(es)


if __name__ == "__main__":
    main()
