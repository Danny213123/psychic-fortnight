#!/usr/bin/env python3
"""
Interactive Search User Interface
Displays search results with ranking order, document title, and author names
"""
import argparse
import sys
from pathlib import Path
from search import *


def display_results(results, document_dict, query_terms, terms_dict, term_stats, stemming_enabled, query_vector, doc_vectors):
    """
    Display search results with ranking, title, authors, and highlighted text
    :param results: List of (doc_id, score) tuples
    :param document_dict: Dictionary of Document objects
    :param query_terms: List of query terms for highlighting
    :param terms_dict: Dictionary of Term objects (for position lookup)
    :param term_stats: Dictionary of term statistics (df, idf)
    :param stemming_enabled: Whether stemming was used
    :param query_vector: TF-IDF weight vector for the query
    :param doc_vectors: Pre-computed document TF-IDF vectors
    """
    if not results:
        print("No relevant documents found.\n")
        return

    print(f"\nFound {len(results)} relevant document(s):\n")

    # Print query weight vector
    print("Query Weight Vector (TF-IDF):")
    print("-" * 80)
    for term, weight in sorted(query_vector.items()):
        print(f"  '{term}': {weight:.6f}")
    print("-" * 80)
    print()

    print("=" * 80)

    for rank, (doc_id, score) in enumerate(results, 1):
        doc = document_dict[doc_id]
        authors = ", ".join(doc.authors) if doc.authors else "Unknown"

        print(f"{rank}. Document ID: {doc_id}")
        print(f"   Score: {score:.6f}")
        print(f"   Title: {doc.title}")
        print(f"   Authors: {authors}")

        # Print document weight vector (only for query terms)
        print(f"   Document Weight Vector (TF-IDF for query terms):")
        if doc_id in doc_vectors:
            doc_vector = doc_vectors[doc_id]
            for term in sorted(query_vector.keys()):
                weight = doc_vector.get(term, 0.0)
                print(f"     '{term}': {weight:.6f}")
        else:
            print(f"     No vector available")

        # Print TF for each query term in this document
        print(f"   Term Frequencies:")
        for term in term_stats.keys():
            if term in terms_dict and doc_id in terms_dict[term].postings:
                tf = terms_dict[term].postings[doc_id].tf
                print(f"     '{term}': {tf}")

        # Extract and display context snippet with highlighted query terms
        snippet = extract_context_snippet(
            doc.text,
            query_terms,
            terms_dict,
            doc_id,
            context_words=25,
            stemming_enabled=stemming_enabled
        )
        print(f"   Context: {snippet}")
        print()

    print("=" * 80)


def read_cli():
    """Read command line arguments"""
    parser = argparse.ArgumentParser(
        prog="search_ui",
        description="Interactive Search User Interface - Search documents and view results",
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
        default=10,
        help="Number of top results to return (default: 10)",
    )
    return parser.parse_args()


def main():
    """Main interactive search interface"""
    args = read_cli()

    # Validate paths
    if not args.index.exists():
        print(f"Error: Index file {args.index} does not exist.", file=sys.stderr)
        sys.exit(1)
    if not args.postings.exists():
        print(f"Error: Postings file {args.postings} does not exist.", file=sys.stderr)
        sys.exit(1)
    if not args.documents.exists():
        print(f"Error: Documents file {args.documents} does not exist.", file=sys.stderr)
        sys.exit(1)

    # Load data
    print("Loading index, postings, and documents...")
    terms_dict = load_postings(args.postings)
    document_dict = load_documents(args.documents)
    print(f"Loaded {len(terms_dict)} terms and {len(document_dict)} documents.")

    idf_dict = calculate_idf_dict(terms_dict, len(document_dict))
    tf_vectors = calculate_tf_vectors(document_dict, args.stemming)

    print(f"Loaded {len(idf_dict)} IDF values.")
    print(f"{idf_dict}\n")

    load_index(args.index)

    # Pre-compute document vectors and lengths
    print("Pre-computing document TF-IDF vectors...")
    doc_vectors = build_document_term_vectors(terms_dict, len(document_dict))
    doc_lengths = compute_document_lengths(doc_vectors)
    print("Pre-computation complete.\n")

    # Load stopwords if enabled
    stopwords = None
    if args.stopwords:
        stopwords = load_stopwords(args.stopwords_file)
        print(f"Loaded {len(stopwords)} stopwords.")

    # Display configuration
    print("=" * 80)
    print("INTERACTIVE SEARCH INTERFACE")
    print("=" * 80)
    print(f"Configuration:")
    print(f"  - Stopwords: {'Enabled' if args.stopwords else 'Disabled'}")
    print(f"  - Stemming: {'Enabled' if args.stemming else 'Disabled'}")
    print(f"  - Top-K Results: {args.top_k}")
    print(f"\nType 'exit' or 'quit' to exit the program")
    print("=" * 80)

    # Interactive loop
    while True:
        try:
            query = input("\nEnter your query: ").strip()

            # Check for exit commands
            if query.lower() in ['exit', 'quit']:
                print("\nThank you for using the search interface. Goodbye!")
                break

            # Skip empty queries
            if not query:
                print("Please enter a valid query.")
                continue

            # Perform search
            results, term_stats, query_terms = search(
                query,
                terms_dict,
                document_dict,
                doc_vectors,
                doc_lengths,
                args.stopwords,
                stopwords,
                args.stemming,
                args.top_k,
                verbose=True  # Show term statistics
            )

            # Compute query vector for display
            processed_query_terms = process_query(query, args.stopwords, stopwords, args.stemming)
            query_vector = compute_query_vector(processed_query_terms, terms_dict, len(document_dict))

            # Display results
            display_results(results, document_dict, query_terms, terms_dict, term_stats, args.stemming, query_vector, doc_vectors)

        except KeyboardInterrupt:
            print("\n\nInterrupted. Exiting...")
            break
        except Exception as e:
            print(f"\nError: {e}", file=sys.stderr)
            print("Please try again.\n")


if __name__ == "__main__":
    main()
