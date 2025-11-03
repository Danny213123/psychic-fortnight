#!/usr/bin/env python3
"""
Test script to demonstrate weight vector calculation and cosine similarity with common terms
"""
import sys
from pathlib import Path
from search import (
    load_postings,
    load_documents,
    calculate_idf_dict,
    calculate_tf_vectors,
    calculate_tfidf_weight_vectors,
    search_with_weight_vectors,
    load_stopwords
)


def main():
    # Load data
    print("Loading index, postings, and documents...")
    postings_path = Path("output/postings.pkl.gz")
    documents_path = Path("output/documents.pkl.gz")

    if not postings_path.exists():
        print(f"Error: {postings_path} does not exist.", file=sys.stderr)
        print("Please run invert.py first to generate the index.")
        sys.exit(1)

    if not documents_path.exists():
        print(f"Error: {documents_path} does not exist.", file=sys.stderr)
        print("Please run invert.py first to generate the documents.")
        sys.exit(1)

    terms_dict = load_postings(postings_path)
    document_dict = load_documents(documents_path)
    print(f"Loaded {len(terms_dict)} terms and {len(document_dict)} documents.\n")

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

    # Load stopwords
    stopwords_file = Path("cacm/common_words")
    stopwords = load_stopwords(stopwords_file) if stopwords_file.exists() else set()

    # Test query
    test_query = "computer programming algorithm"
    print("=" * 80)
    print(f"Test Query: {test_query}")
    print("=" * 80)

    # Search using weight vectors with common terms approach
    results, query_stats, query_terms = search_with_weight_vectors(
        test_query,
        terms_dict,
        document_dict,
        stopwords_enabled=True,
        stopwords=stopwords,
        stemming_enabled=True,
        top_k=10,
        verbose=True
    )

    if not results:
        print("No relevant documents found.")
    else:
        print(f"\nTop {len(results)} relevant documents:\n")
        print("=" * 80)
        for rank, (doc_id, score, common_terms) in enumerate(results, 1):
            doc = document_dict[doc_id]
            print(f"{rank}. Document ID: {doc_id}")
            print(f"   Score: {score:.6f}")
            print(f"   Title: {doc.title}")
            print(f"   Common Terms: {sorted(common_terms)}")

            # Show weights for common terms in both query and document
            print(f"   Query vs Document Weights (TF-IDF):")
            query_tfidf = {term: query_stats[term][2] for term in query_stats}
            doc_weight_vector = doc.get_weight_vector()

            for term in sorted(common_terms):
                q_weight = query_tfidf.get(term, 0)
                d_weight = doc_weight_vector.get(term, 0)
                print(f"     '{term}': Query={q_weight:.6f}, Doc={d_weight:.6f}")
            print()
        print("=" * 80)


if __name__ == "__main__":
    main()
