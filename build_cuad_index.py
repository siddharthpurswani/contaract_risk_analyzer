"""
One-time script to build FAISS index from CUAD dataset + our own reference templates.
Run this once before starting the app:
Run this once before starting the app:
    python build_cuad_index.py

CUAD dataset: https://huggingface.co/datasets/cuad
Install deps: pip install datasets sentence-transformers faiss-cpu
"""

import os
import json
import numpy as np
import faiss
from pathlib import Path

# --- CUAD clause type → our ClauseType mapping ---

CUAD_TO_OURS = {
    "Limitation Of Liability":          "liability",
    "Liability Cap":                    "liability",
    "Indemnification":                  "indemnity",
    "Termination For Convenience":      "termination",
    "Termination For Cause":            "termination",
    "Expiration Date":                  "termination",
    "Non-Disparagement":                "confidentiality",
    "Confidentiality":                  "confidentiality",
    "Non-Compete":                      "non_compete",
    "No-Solicit Of Employees":          "non_compete",
    "Ip Ownership Assignment":          "ip_ownership",
    "License Grant":                    "ip_ownership",
    "Joint Ip Ownership":               "ip_ownership",
    "Payment Frequency":                "payment",
    "Price Restrictions":               "payment",
    "Revenue/Profit Sharing":           "profit_sharing",
    "Governing Law":                    "governing_law",
    "Dispute Resolution":               "dispute_resolution",
    "Arbitration":                      "dispute_resolution",
    "Force Majeure":                    "force_majeure",
    "Warranty Duration":                "warranty",
    "Insurance":                        "warranty",
    "Amendment":                        "amendment",
    "Entire Agreements":                "entire_agreement",
}

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FAISS_INDEX_PATH = os.path.join(PROJECT_ROOT, "vector_store", "faiss_index", "clauses.index")
METADATA_PATH = os.path.join(PROJECT_ROOT, "vector_store", "faiss_index", "metadata.json")


def load_cuad():
    """Download CUAD parquet directly — no HuggingFace cache needed."""
    print("Downloading CUAD dataset...")
    import pandas as pd
    url = "https://huggingface.co/datasets/dvgodoy/CUAD_v1_Contract_Understanding_clause_classification/resolve/main/data/train-00000-of-00001.parquet"
    df = pd.read_parquet(url, engine="pyarrow")
    print(f"Loaded {len(df)} entries.")
    return df.to_dict(orient="records")


CAP_PER_TYPE = 300  # max clauses per clause type

def extract_clauses(ds) -> list[dict]:
    """Extract clause text + type from CUAD clause classification dataset, capped per type."""
    clauses = []
    type_counts = {}

    for entry in ds:
        label = entry.get("label", "")       # e.g. "Limitation Of Liability"
        text = entry.get("clause", "").strip()

        if not text or not label:
            continue

        # Map CUAD label to our clause type
        matched_type = None
        for cuad_type, our_type in CUAD_TO_OURS.items():
            if cuad_type.lower() in label.lower():
                matched_type = our_type
                break

        if not matched_type:
            continue

        # Skip if this type is already at the cap
        if type_counts.get(matched_type, 0) >= CAP_PER_TYPE:
            continue

        # Skip very short or very long clauses
        if len(text) < 20 or len(text) > 800:
            continue

        clauses.append({
            "clause_type": matched_type,
            "text": text,
            "source": "CUAD"
        })
        type_counts[matched_type] = type_counts.get(matched_type, 0) + 1

    print(f"Extracted {len(clauses)} relevant clauses from CUAD (capped at {CAP_PER_TYPE} per type).")
    return clauses


def embed(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print(f"Embedding {len(texts)} clauses...")
    return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)


def build_index(clauses: list[dict]):
    """Embed clauses and save FAISS index to disk."""
    texts = [c["text"] for c in clauses]
    embeddings = embed(texts)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity (normalized)
    index.add(embeddings)

    Path(FAISS_INDEX_PATH).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)

    with open(METADATA_PATH, "w") as f:
        json.dump(clauses, f, indent=2)

    print(f"\n✅ Index saved — {index.ntotal} vectors.")
    print(f"   Index : {FAISS_INDEX_PATH}")
    print(f"   Meta  : {METADATA_PATH}")


def main():
    ds = load_cuad()
    clauses = extract_clauses(ds)

    if not clauses:
        print("No clauses extracted — check CUAD mapping.")
        return

    # Print summary
    from collections import Counter
    counts = Counter(c["clause_type"] for c in clauses)
    print("\nClause type distribution:")
    for ctype, count in sorted(counts.items()):
        print(f"  {ctype:<25} : {count}")

    build_index(clauses)


if __name__ == "__main__":
    main()
