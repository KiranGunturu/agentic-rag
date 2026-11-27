"""
Inspect the embeddings stored in the S3 Vectors index used by the HR Policy Assistant.

Usage:
    python view_vectors.py                          # summary: one line per chunk
    python view_vectors.py --doc WFH_Policy.pdf     # only one document
    python view_vectors.py --full                   # also print every vector value and full chunk text
    python view_vectors.py --query "can I work from home on Fridays?"   # nearest chunks + distances
"""
import argparse
import json
import math
import os

import boto3

REGION        = os.getenv("AWS_REGION", "us-west-2")
VECTOR_BUCKET = os.getenv("VECTOR_BUCKET", "kg-intelligent-docs-vectors")
VECTOR_INDEX  = os.getenv("VECTOR_INDEX", "kg-intelligent-docs-hr-policy-index")
EMBED_MODEL   = os.getenv("EMBED_MODEL", "amazon.titan-embed-text-v2:0")  # must match the ingest Lambda

s3vectors = boto3.client("s3vectors", region_name=REGION)


def list_all_vectors():
    """Page through the whole index, returning each vector with its data and metadata."""
    vectors, token = [], None
    while True:
        kwargs = dict(vectorBucketName=VECTOR_BUCKET, indexName=VECTOR_INDEX,
                      maxResults=100, returnData=True, returnMetadata=True)
        if token:
            kwargs["nextToken"] = token
        resp = s3vectors.list_vectors(**kwargs)
        vectors.extend(resp.get("vectors", []))
        token = resp.get("nextToken")
        if not token:
            return vectors


def show(vectors, full):
    vectors.sort(key=lambda v: (v["metadata"].get("doc_name", ""), int(v["metadata"].get("chunk_index", 0))))
    for v in vectors:
        md, emb = v["metadata"], v["data"]["float32"]
        norm = math.sqrt(sum(x * x for x in emb))
        print(f"\n{v['key']}")
        print(f"  doc: {md.get('doc_name')}  page: {md.get('page')}  chunk: {md.get('chunk_index')}")
        print(f"  dims: {len(emb)}  norm: {norm:.4f}  first 8: {[round(x, 4) for x in emb[:8]]}")
        text = md.get("text", "")
        print(f"  text: {text if full else text[:160].replace(chr(10), ' ') + ('...' if len(text) > 160 else '')}")
        if full:
            print(f"  vector: {json.dumps([round(x, 6) for x in emb])}")
    docs = {v["metadata"].get("doc_name") for v in vectors}
    print(f"\n{len(vectors)} vectors across {len(docs)} document(s): {', '.join(sorted(d for d in docs if d))}")


def query(question, top_k):
    body = json.dumps({"inputText": question, "dimensions": 512, "normalize": True})
    bedrock = boto3.client("bedrock-runtime", region_name=REGION)
    emb = json.loads(bedrock.invoke_model(modelId=EMBED_MODEL, body=body,
                                          contentType="application/json",
                                          accept="application/json")["body"].read())["embedding"]
    resp = s3vectors.query_vectors(vectorBucketName=VECTOR_BUCKET, indexName=VECTOR_INDEX,
                                   queryVector={"float32": emb}, topK=top_k,
                                   returnMetadata=True, returnDistance=True)
    print(f'Question: "{question}"\nQuestion embedding: {len(emb)} dims, first 8: {[round(x, 4) for x in emb[:8]]}\n')
    for i, v in enumerate(resp["vectors"], 1):
        md = v["metadata"]
        print(f"{i}. distance {v['distance']:.4f}  {md.get('doc_name')} p.{md.get('page')} chunk {md.get('chunk_index')}")
        print(f"   {md.get('text', '')[:200].replace(chr(10), ' ')}...\n")
    print("Smaller distance = more similar.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Inspect S3 Vectors embeddings")
    p.add_argument("--doc", help="only show this document name")
    p.add_argument("--full", action="store_true", help="print full vectors and chunk text")
    p.add_argument("--query", help="embed a question and show the nearest chunks")
    p.add_argument("-k", type=int, default=5, help="number of results for --query")
    a = p.parse_args()

    if a.query:
        query(a.query, a.k)
    else:
        vecs = list_all_vectors()
        if a.doc:
            vecs = [v for v in vecs if v["metadata"].get("doc_name") == a.doc]
        show(vecs, a.full)
