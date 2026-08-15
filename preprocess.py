"""
Preprocess a BioRED BioC JSON file into a flat CSV (one row per relation).

This is the canonical preprocessor. It handles **any** BioC JSON — raw or
enhanced (with synthetic negative examples added by negative_examples_generation).
For a batch run over the 3 enhanced-ratio JSONs see preprocess_negative_examples.py
(thin wrapper that imports from this file).

CLI:
    python preprocess.py --input <bioc.json> --output <out.csv>

Output CSV schema:
    doc_id
    passage_text         text of the passage containing the entity pair (title
                         or abstract). Falls back to document_text when both
                         entities are not in the same passage (cross-passage,
                         ~0.05%) or when their location cannot be resolved
                         (~8% with comma-separated IDs).
    document_text        full reconstructed document text. Entity offsets index
                         into this string (NOT into passage_text).
    entity1_id, entity1_text (list of aliases as a stringified list),
        entity1_type, entity1_ann_id, entity1_offset, entity1_length
    entity2_id, entity2_text, entity2_type, entity2_ann_id,
        entity2_offset, entity2_length
    relation_type        e.g. "Association", "Bind", ..., "No_Relation"
                         (No_Relation only appears in ENHANCED JSONs)
    is_novel             "No" for original annotations,
                         "Generated" for synthetic negatives,
                         "Unknown" if the BioC field is missing

Notes on offsets:
    entity{1,2}_offset are document-absolute and match `document_text`. They are
    NOT necessarily valid indices into `passage_text` (use document_text for
    entity-position arithmetic).

Notes on passages:
    BioRED docs always have exactly 2 passages: passage[0] is the title,
    passage[1] is the abstract. The BioC `infons.type` field is missing for
    both, but the index order is consistent across all 400+100 documents.

"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


# =============================================================================
# Core extraction (used by both preprocess.py and preprocess_negative_examples.py)
# =============================================================================

def build_document_text(passages):
    """Reconstruct the full document text from BioC passages.

    Each passage has its own absolute offset in the BioC source; we lay them
    out at those offsets so that any character position in `document_text`
    matches the corresponding entity offset stored in BioC annotations. Any
    gap between passages is filled with spaces.

    Returns:
        str: the document text.
    """
    if not passages:
        return ""
    total_len = max(p["offset"] + len(p["text"]) for p in passages)
    chars = [" "] * total_len
    for p in passages:
        offset = p["offset"]
        for i, c in enumerate(p["text"]):
            chars[offset + i] = c
    return "".join(chars)


def build_entity_passage_index(passages):
    """Map each entity identifier to the set of passage indices it appears in.

    Handles BioRED's comma-separated identifiers (e.g. "1277,1278,12842") by
    registering each individual ID. This is the same expansion logic the
    negative-examples generation pipeline uses (v2.1).

    Returns:
        dict[str, set[int]]: entity_id -> set of passage indices (0-indexed).
    """
    ent_to_passages = {}
    for pi, p in enumerate(passages):
        for ann in p.get("annotations", []):
            id_field = ann["infons"].get("identifier", "")
            for eid in [i.strip() for i in id_field.split(",") if i.strip()]:
                ent_to_passages.setdefault(eid, set()).add(pi)
    return ent_to_passages


def determine_pair_passage(e1_id, e2_id, ent_to_passages, passages, document_text):
    """Decide the `passage_text` for an entity pair.

    Rules:
        - Both entities found in the same passage  → that passage's text
        - Cross-passage (no shared passage)        → document_text  (fallback)
        - Either entity's location unknown         → document_text  (fallback)

    Returns:
        str: the passage_text value for this pair.
    """
    p1 = ent_to_passages.get(e1_id, set())
    p2 = ent_to_passages.get(e2_id, set())
    if not p1 or not p2:
        return document_text                  # location-unknown fallback
    shared = p1 & p2
    if shared:
        pi = sorted(shared)[0]                # first shared passage (usually only one)
        return passages[pi]["text"]
    return document_text                       # cross-passage fallback


def extract_relations(json_path):
    """Extract all relations from a BioC JSON file into a flat DataFrame.

    Works for both raw BioC (only positive relations annotated) and enhanced BioC
    (positive + synthetic negative). The output schema is the same in both cases.

    Args:
        json_path (str | Path): path to a BioC JSON file.

    Returns:
        pd.DataFrame
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []

    for doc in data["documents"]:
        doc_id = doc["id"]
        passages = doc["passages"]

        # 1) Reconstruct full document text (entity offsets index into this).
        document_text = build_document_text(passages)

        # 2) Build identifier_map (eid → list of annotation dicts with offsets)
        #    and entity_text_map (eid → set of distinct surface forms).
        identifier_map = {}
        entity_text_map = {}

        for p in passages:
            for ann in p.get("annotations", []):
                id_field = ann["infons"]["identifier"]
                entity_type = ann["infons"]["type"]
                text = ann["text"]
                ann_id = ann["id"]
                loc = ann["locations"][0]     # use first location
                offset = loc["offset"]
                length = loc["length"]

                # Comma-separated identifier expansion.
                for eid in [i.strip() for i in id_field.split(",") if i.strip()]:
                    identifier_map.setdefault(eid, []).append({
                        "text": text,
                        "type": entity_type,
                        "ann_id": ann_id,
                        "offset": offset,
                        "length": length,
                    })
                    entity_text_map.setdefault(eid, set()).add(text)

        entity_text_lists = {
            eid: sorted(list(texts)) for eid, texts in entity_text_map.items()
        }

        # 3) Map entity_id → passage indices (used for passage_text selection).
        ent_to_passages = build_entity_passage_index(passages)

        # 4) Emit one row per relation.
        for rel in doc.get("relations", []):
            infons = rel["infons"]
            ent1_id = infons["entity1"]
            ent2_id = infons["entity2"]
            rel_type = infons["type"]
            is_novel = infons.get("novel", "Unknown")

            UNKNOWN_INFO = {
                "text": "UNKNOWN", "type": "UNKNOWN",
                "ann_id": "NA", "offset": -1, "length": -1,
            }
            ent1_info = identifier_map.get(ent1_id, [UNKNOWN_INFO])[0]
            ent2_info = identifier_map.get(ent2_id, [UNKNOWN_INFO])[0]

            ent1_text_list = entity_text_lists.get(ent1_id, ["UNKNOWN"])
            ent2_text_list = entity_text_lists.get(ent2_id, ["UNKNOWN"])

            passage_text = determine_pair_passage(
                ent1_id, ent2_id, ent_to_passages, passages, document_text
            )

            rows.append({
                "doc_id": doc_id,
                "passage_text": passage_text,
                "document_text": document_text,

                "entity1_id": ent1_id,
                "entity1_text": str(ent1_text_list),
                "entity1_type": ent1_info["type"],
                "entity1_ann_id": ent1_info["ann_id"],
                "entity1_offset": ent1_info["offset"],
                "entity1_length": ent1_info["length"],

                "entity2_id": ent2_id,
                "entity2_text": str(ent2_text_list),
                "entity2_type": ent2_info["type"],
                "entity2_ann_id": ent2_info["ann_id"],
                "entity2_offset": ent2_info["offset"],
                "entity2_length": ent2_info["length"],

                "relation_type": rel_type,
                "is_novel": is_novel,
            })

    return pd.DataFrame(rows)


# =============================================================================
# Single-file driver (also used by preprocess_negative_examples.py in a loop)
# =============================================================================

def preprocess_single(input_path, output_path, verbose=True):
    """Run extract_relations on one BioC JSON file and save the resulting CSV."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"[preprocess] input  : {input_path}")

    df = extract_relations(input_path)
    df.to_csv(output_path, index=False)

    if verbose:
        print(f"[preprocess] output : {output_path}")
        print(f"  rows      : {len(df):,}")
        print(f"  documents : {df['doc_id'].nunique()}")
        pt_short = (df["passage_text"].str.len() < df["document_text"].str.len()).sum()
        pt_eq    = (df["passage_text"].str.len() == df["document_text"].str.len()).sum()
        print(f"  rows w/ passage_text < document_text (same passage) : {pt_short:,}")
        print(f"  rows w/ passage_text == document_text (fallback)    : {pt_eq:,}")
        if "relation_type" in df.columns:
            print(f"  relations :")
            for rt, c in df["relation_type"].value_counts().items():
                print(f"    {rt:<25s} {c:>6d}")

    return df


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess a BioRED BioC JSON file into a flat CSV.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--input",  required=True, help="Path to a BioC JSON file.")
    parser.add_argument("--output", required=True, help="Path to write the CSV.")
    parser.add_argument("--quiet",  action="store_true", help="Suppress progress output.")
    args = parser.parse_args()

    preprocess_single(args.input, args.output, verbose=not args.quiet)


if __name__ == "__main__":
    main()
