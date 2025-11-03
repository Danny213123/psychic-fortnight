#!/usr/bin/env python3
"""
Interactive Search User Interface
Displays search results with ranking order, document title, and author names
"""
import argparse
import sys
from pathlib import Path
from search import *


def write_results_to_file(query, query_vector, document_dict, doc_vectors, doc_lengths, output_file="output/query_results.txt"):
    """
    Write query results to a file including cosine similarity scores for ALL documents
    Uses length normalization with ONLY query terms: sim(d,q) = (d•q) / (|d| * |q|)
    where |d| and |q| are calculated using only the query terms
    :param query: The original query string
    :param query_vector: TF-IDF weight vector for the query
    :param document_dict: Dictionary of Document objects
    :param doc_vectors: Pre-computed document TF-IDF vectors
    :param doc_lengths: Pre-computed document vector lengths (not used)
    :param output_file: Path to the output file
    """
    import os
    import math
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # Calculate query vector length (magnitude) using query terms
    query_length = math.sqrt(sum(w ** 2 for w in query_vector.values()))

    all_scores = []

    for doc_id in document_dict.keys():
        if doc_id not in doc_vectors:
            continue

        doc_vector = doc_vectors[doc_id]

        # Calculate document vector length using ONLY query terms
        doc_length_query_terms = math.sqrt(sum(doc_vector.get(term, 0) ** 2 for term in query_vector.keys()))

        # Calculate cosine similarity with length normalization
        # sim(d,q) = Σ(wij * wiq) / (sqrt(Σwij²) * sqrt(Σwiq²))
        # where the sums are only over query terms
        if query_length == 0 or doc_length_query_terms == 0:
            score = 0.0
        else:
            # Calculate dot product (numerator)
            dot_product = 0.0
            for term, q_weight in query_vector.items():
                if term in doc_vector:
                    dot_product += q_weight * doc_vector[term]

            # Normalize by vector lengths (denominator)
            score = dot_product / (query_length * doc_length_query_terms)

        all_scores.append((doc_id, score, doc_length_query_terms))

    # Sort by score in descending order
    all_scores.sort(key=lambda x: x[1], reverse=True)

    with open(output_file, "a", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(f"QUERY: {query}\n")
        f.write("=" * 80 + "\n\n")

        # Write query weight vector and magnitude
        f.write("Query Weight Vector (TF-IDF):\n")
        f.write("-" * 80 + "\n")
        for term, weight in sorted(query_vector.items()):
            f.write(f"  '{term}': {weight:.6f}\n")
        f.write(f"\nQuery Vector Length |q|: {query_length:.6f}\n")
        f.write(f"Calculation: |q| = √({' + '.join([f'{w:.6f}²' for w in [query_vector[term] for term in sorted(query_vector.keys())]])})\n")
        f.write("-" * 80 + "\n\n")

        if not all_scores:
            f.write("No documents found.\n\n")
            return

        f.write(f"Cosine Similarity for ALL {len(all_scores)} documents (ordered by similarity):\n")
        f.write(f"Using formula: sim(d,q) = Σ(wij * wiq) / (|d| * |q|)\n")
        f.write(f"where |d| and |q| are calculated using ONLY query terms\n\n")

        for rank, (doc_id, score, doc_length_query_terms) in enumerate(all_scores, 1):
            doc = document_dict[doc_id]
            authors = ", ".join(doc.authors) if doc.authors else "Unknown"

            f.write(f"{rank}. Document ID: {doc_id}\n")
            f.write(f"   Title: {doc.title}\n")
            f.write(f"   Authors: {authors}\n")

            # Write query and document weight vectors side by side
            f.write(f"   Weight Vectors (TF-IDF for query terms):\n")
            if doc_id in doc_vectors:
                doc_vector = doc_vectors[doc_id]

                # Header
                f.write(f"   {'Term':<15} {'Query (wiq)':<15} {'Doc (wij)':<15} {'Product':<15}\n")
                f.write(f"   {'-'*15} {'-'*15} {'-'*15} {'-'*15}\n")

                # Calculate dot product with detailed breakdown
                dot_product = 0.0
                dot_product_terms = []
                for term in sorted(query_vector.keys()):
                    q_weight = query_vector.get(term, 0.0)
                    d_weight = doc_vector.get(term, 0.0)
                    product = q_weight * d_weight
                    dot_product += product
                    dot_product_terms.append(f"{q_weight:.6f}*{d_weight:.6f}")
                    f.write(f"   {term:<15} {q_weight:<15.6f} {d_weight:<15.6f} {product:<15.6f}\n")

                f.write(f"\n   Document Vector Length |d| (query terms only): {doc_length_query_terms:.6f}\n")
                f.write(f"   Calculation: |d| = √({' + '.join([f'{doc_vector.get(term, 0.0):.6f}²' for term in sorted(query_vector.keys())])})\n")

                f.write(f"\n   Dot Product (d•q): {dot_product:.6f}\n")
                f.write(f"   Calculation: d•q = {' + '.join(dot_product_terms)} = {dot_product:.6f}\n")

                f.write(f"\n   Cosine Similarity: {score:.6f}\n")
                f.write(f"   Calculation: sim(d,q) = {dot_product:.6f} / ({doc_length_query_terms:.6f} * {query_length:.6f}) = {score:.6f}\n")
            else:
                f.write(f"     No vector available\n")
            f.write("\n")

        f.write("=" * 80 + "\n\n")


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

    # Calculate IDF values
    print("Calculating IDF values for all terms...")
    idf_dict = calculate_idf_dict(terms_dict, len(document_dict))
    print(f"IDF values saved to output/idf_values.txt\n")

    # Calculate TF vectors
    print("Calculating TF weight vectors for all documents...")
    tf_vectors = calculate_tf_vectors(document_dict, terms_dict)
    print(f"TF weight vectors saved to output/tf_vectors.txt\n")

    # Calculate TF-IDF weight vectors
    print("Calculating TF-IDF weight vectors for all documents...")
    weight_vectors = calculate_tfidf_weight_vectors(document_dict, terms_dict, idf_dict)
    print(f"TF-IDF weight vectors saved to output/tfidf_weight_vectors.txt\n")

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

            # Write results to file (includes ALL documents ordered by similarity)
            write_results_to_file(query, query_vector, document_dict, doc_vectors, doc_lengths)
            print(f"\nResults for ALL documents saved to output/query_results.txt")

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
