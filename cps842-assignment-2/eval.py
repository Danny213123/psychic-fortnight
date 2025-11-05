#!/usr/bin/env python3
"""
Evaluation Program for Information Retrieval System
Calculates Mean Average Precision (MAP) and Average R-Precision
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple
from search import (
    load_documents,
    load_postings,
    build_document_term_vectors,
    compute_document_lengths,
    load_stopwords,
    load_pagerank,
    search
)


def parse_queries(query_file: Path) -> Dict[int, str]:
    """
    Parse query.text file and extract query ID and query text
    :param query_file: Path to query.text file
    :return: Dictionary mapping query IDs to query text
    """
    queries = {}
    current_query_id = None
    current_query_text = []

    with query_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            # Query ID line starts with .I
            if line.startswith(".I"):
                # Save previous query if exists
                if current_query_id is not None and current_query_text:
                    queries[current_query_id] = " ".join(current_query_text).strip()

                # Start new query
                current_query_id = int(line.split()[1])
                current_query_text = []

            # Query text starts with .W
            elif line.startswith(".W"):
                continue

            # End of query section (.A, .N, or new .I)
            elif line.startswith(".A") or line.startswith(".N"):
                # Save current query
                if current_query_id is not None and current_query_text:
                    queries[current_query_id] = " ".join(current_query_text).strip()
                    current_query_text = []

            # Collect query text (ignore empty lines)
            elif current_query_id is not None and line and not line.startswith("."):
                current_query_text.append(line)

        # Save last query
        if current_query_id is not None and current_query_text:
            queries[current_query_id] = " ".join(current_query_text).strip()

    return queries


def parse_qrels(qrels_file: Path) -> Dict[int, Set[int]]:
    """
    Parse qrels.text file and extract relevant documents for each query
    Format: query_id doc_id relevance_score unused
    :param qrels_file: Path to qrels.text file
    :return: Dictionary mapping query IDs to sets of relevant document IDs
    """
    qrels = {}

    with qrels_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) >= 2:
                query_id = int(parts[0])
                doc_id = int(parts[1])

                if query_id not in qrels:
                    qrels[query_id] = set()
                qrels[query_id].add(doc_id)

    return qrels


def calculate_average_precision(retrieved_docs: List[int], relevant_docs: Set[int]) -> float:
    """
    Calculate Average Precision for a single query
    :param retrieved_docs: List of retrieved document IDs in ranked order
    :param relevant_docs: Set of relevant document IDs
    :return: Average Precision value
    """
    if not relevant_docs:
        return 0.0

    if not retrieved_docs:
        return 0.0

    num_relevant = 0
    precision_sum = 0.0

    for rank, doc_id in enumerate(retrieved_docs, 1):
        if doc_id in relevant_docs:
            num_relevant += 1
            precision_at_k = num_relevant / rank
            precision_sum += precision_at_k

    # Average precision is the sum of precisions at relevant documents
    # divided by total number of relevant documents
    average_precision = precision_sum / len(relevant_docs)
    return average_precision


def calculate_r_precision(retrieved_docs: List[int], relevant_docs: Set[int]) -> float:
    """
    Calculate R-Precision for a single query
    R-Precision is precision at R, where R is the number of relevant documents
    :param retrieved_docs: List of retrieved document IDs in ranked order
    :param relevant_docs: Set of relevant document IDs
    :return: R-Precision value
    """
    if not relevant_docs:
        return 0.0

    if not retrieved_docs:
        return 0.0

    R = len(relevant_docs)
    # Take top R retrieved documents
    top_r_docs = retrieved_docs[:R]

    # Count how many of top R are relevant
    num_relevant_in_top_r = sum(1 for doc_id in top_r_docs if doc_id in relevant_docs)

    r_precision = num_relevant_in_top_r / R
    return r_precision


def read_cli() -> argparse.Namespace:
    """Read command line arguments"""
    parser = argparse.ArgumentParser(
        prog="eval",
        description="Evaluate IR System Performance - Calculate MAP and Average R-Precision",
    )
    parser.add_argument(
        "--index",
        "-i",
        type=Path,
        required=True,
        help="Path to index pickle file (index.pkl.gz)",
    )
    parser.add_argument(
        "--postings",
        "-p",
        type=Path,
        required=True,
        help="Path to postings pickle file (postings.pkl.gz)",
    )
    parser.add_argument(
        "--documents",
        "-d",
        type=Path,
        required=True,
        help="Path to documents pickle file (documents.pkl.gz)",
    )
    parser.add_argument(
        "--queries",
        "-q",
        type=Path,
        required=True,
        help="Path to query.text file",
    )
    parser.add_argument(
        "--qrels",
        "-r",
        type=Path,
        required=True,
        help="Path to qrels.text file",
    )
    parser.add_argument(
        "--stopwords",
        action="store_true",
        default=False,
        help="Remove stopwords from query",
    )
    parser.add_argument(
        "--stopwords-file",
        type=Path,
        default=Path("cacm/common_words"),
        help="Path to stopwords file",
    )
    parser.add_argument(
        "--stemming",
        action="store_true",
        default=False,
        help="Enable Porter stemming for query",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=1000,
        help="Number of top results to retrieve per query (default: 1000)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Show detailed results for each query",
    )
    parser.add_argument(
        "--pagerank",
        type=Path,
        help="Path to PageRank pickle file (optional)",
    )
    parser.add_argument(
        "--w1",
        type=float,
        default=1.0,
        help="Weight for cosine similarity score (default: 1.0)",
    )
    parser.add_argument(
        "--w2",
        type=float,
        default=0.0,
        help="Weight for PageRank score (default: 0.0)",
    )
    return parser.parse_args()


def main():
    """Main evaluation function"""
    args = read_cli()

    # Validate paths
    required_files = [
        (args.index, "Index file"),
        (args.postings, "Postings file"),
        (args.documents, "Documents file"),
        (args.queries, "Queries file"),
        (args.qrels, "Qrels file"),
    ]

    for file_path, file_name in required_files:
        if not file_path.exists():
            print(f"Error: {file_name} {file_path} does not exist.", file=sys.stderr)
            sys.exit(1)

    # Load index, postings, and documents
    print("Loading index, postings, and documents...")
    terms_dict = load_postings(args.postings)
    document_dict = load_documents(args.documents)
    print(f"Loaded {len(terms_dict)} terms and {len(document_dict)} documents.")

    # Pre-compute document vectors and lengths
    print("Pre-computing document TF-IDF vectors...")
    doc_vectors = build_document_term_vectors(terms_dict, len(document_dict))
    doc_lengths = compute_document_lengths(doc_vectors)
    print("Pre-computation complete.")

    # Load stopwords if enabled
    stopwords = None
    if args.stopwords:
        stopwords = load_stopwords(args.stopwords_file)
        print(f"Loaded {len(stopwords)} stopwords.")

    # Load PageRank scores if provided
    pagerank_scores = None
    if args.pagerank:
        if not args.pagerank.exists():
            print(f"Warning: PageRank file {args.pagerank} does not exist. PageRank will not be used.", file=sys.stderr)
        else:
            pagerank_scores = load_pagerank(args.pagerank)
            print(f"Loaded PageRank scores for {len(pagerank_scores)} documents.")

    # Validate weights
    if args.w1 + args.w2 != 1.0:
        print(f"Warning: w1 ({args.w1}) + w2 ({args.w2}) = {args.w1 + args.w2} != 1.0", file=sys.stderr)
        print(f"Normalizing weights...", file=sys.stderr)
        total = args.w1 + args.w2
        if total > 0:
            args.w1 = args.w1 / total
            args.w2 = args.w2 / total
            print(f"Normalized: w1={args.w1:.4f}, w2={args.w2:.4f}", file=sys.stderr)

    # Parse queries and qrels
    print("\nParsing queries and relevance judgments...")
    queries = parse_queries(args.queries)
    qrels = parse_qrels(args.qrels)
    print(f"Loaded {len(queries)} queries and relevance judgments for {len(qrels)} queries.")

    # Configuration
    print("\nConfiguration:")
    print(f"  - Stopwords: {'Enabled' if args.stopwords else 'Disabled'}")
    print(f"  - Stemming: {'Enabled' if args.stemming else 'Disabled'}")
    print(f"  - Top-K: {args.top_k}")
    print(f"  - Verbose: {'Enabled' if args.verbose else 'Disabled'}")
    if pagerank_scores:
        print(f"  - PageRank: Enabled (w1={args.w1:.4f}, w2={args.w2:.4f})")
    else:
        print(f"  - PageRank: Disabled")

    # Evaluate each query
    print("\n" + "=" * 80)
    print("EVALUATING QUERIES")
    print("=" * 80)

    ap_values = []
    r_precision_values = []

    for query_id in sorted(queries.keys()):
        query_text = queries[query_id]

        # Skip if no relevance judgments
        if query_id not in qrels:
            if args.verbose:
                print(f"\nQuery {query_id}: No relevance judgments available. Skipping.")
            continue

        relevant_docs = qrels[query_id]

        # Perform search
        results, term_stats, query_terms = search(
            query_text,
            terms_dict,
            document_dict,
            doc_vectors,
            doc_lengths,
            args.stopwords,
            stopwords,
            args.stemming,
            args.top_k,
            verbose=False,
            pagerank_scores=pagerank_scores,
            w1=args.w1,
            w2=args.w2
        )

        # Extract document IDs from results
        retrieved_docs = [doc_id for doc_id, score in results]

        # Calculate metrics
        ap = calculate_average_precision(retrieved_docs, relevant_docs)
        r_prec = calculate_r_precision(retrieved_docs, relevant_docs)

        ap_values.append(ap)
        r_precision_values.append(r_prec)

        # Verbose output
        if args.verbose:
            print(f"\nQuery {query_id}: {query_text[:80]}{'...' if len(query_text) > 80 else ''}")
            print(f"  Relevant documents: {len(relevant_docs)}")
            print(f"  Retrieved documents: {len(retrieved_docs)}")
            print(f"  Average Precision: {ap:.4f}")
            print(f"  R-Precision: {r_prec:.4f}")

    # Calculate final metrics
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)

    if ap_values:
        map_score = sum(ap_values) / len(ap_values)
        avg_r_precision = sum(r_precision_values) / len(r_precision_values)

        print(f"\nNumber of queries evaluated: {len(ap_values)}")
        print(f"Mean Average Precision (MAP): {map_score:.4f}")
        print(f"Average R-Precision: {avg_r_precision:.4f}")
    else:
        print("\nNo queries were evaluated. Please check your query and qrels files.")

    print("=" * 80)


if __name__ == "__main__":
    main()
