#!/usr/bin/env python3
"""
Test script to demonstrate Google's static quality score for top-K retrieval
"""
from pathlib import Path
from search import (
    load_postings,
    load_documents,
    calculate_idf_dict,
    calculate_tf_vectors,
    calculate_tfidf_weight_vectors,
    calculate_static_quality_scores,
    search_with_weight_vectors,
    load_stopwords
)

def main():
    print("=" * 80)
    print("Testing Google's Static Quality Score for Top-K Retrieval")
    print("=" * 80)
    print()

    # Load data
    print("Loading index, postings, and documents...")
    terms_dict = load_postings(Path("output/postings.pkl.gz"))
    document_dict = load_documents(Path("output/documents.pkl.gz"))
    print(f"Loaded {len(terms_dict)} terms and {len(document_dict)} documents.\n")

    # Calculate IDF and weight vectors
    print("Calculating IDF values and weight vectors...")
    idf_dict = calculate_idf_dict(terms_dict, len(document_dict))
    tf_vectors = calculate_tf_vectors(document_dict, terms_dict)
    weight_vectors = calculate_tfidf_weight_vectors(document_dict, terms_dict, idf_dict)
    print("Weight vectors calculated.\n")

    # Calculate static quality scores
    print("Calculating static quality scores...")
    quality_scores = calculate_static_quality_scores(document_dict)
    print(f"Static quality scores calculated.\n")

    # Show some example quality scores
    print("Example static quality scores:")
    print("-" * 80)
    sample_docs = sorted(quality_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    for doc_id, score in sample_docs:
        doc = document_dict[doc_id]
        print(f"Doc {doc_id:4d}: Quality={score:.4f} | {doc.title[:60]}")
    print()

    # Load stopwords
    stopwords = load_stopwords(Path("cacm/common_words"))

    # Test query
    query = "time sharing operating systems"
    print("=" * 80)
    print(f"Query: {query}")
    print("=" * 80)
    print()

    # Search WITHOUT static quality score
    print("WITHOUT Static Quality Score:")
    print("-" * 80)
    results, _, _ = search_with_weight_vectors(
        query,
        terms_dict,
        document_dict,
        stopwords_enabled=True,
        stopwords=stopwords,
        stemming_enabled=True,
        top_k=10,
        verbose=False,
        use_static_quality=False
    )

    for rank, (doc_id, score, common_terms) in enumerate(results, 1):
        doc = document_dict[doc_id]
        print(f"{rank:2d}. Doc {doc_id:4d} | Score: {score:.4f} | {doc.title[:60]}")
    print()

    # Search WITH static quality score (weight=0.1)
    print("WITH Static Quality Score (weight=0.1):")
    print("-" * 80)
    results, _, _ = search_with_weight_vectors(
        query,
        terms_dict,
        document_dict,
        stopwords_enabled=True,
        stopwords=stopwords,
        stemming_enabled=True,
        top_k=10,
        verbose=False,
        use_static_quality=True,
        quality_weight=0.1
    )

    for rank, (doc_id, score, common_terms) in enumerate(results, 1):
        doc = document_dict[doc_id]
        quality = document_dict[doc_id].get_static_quality_score()
        print(f"{rank:2d}. Doc {doc_id:4d} | Score: {score:.4f} | Quality: {quality:.4f} | {doc.title[:50]}")
    print()

    print("=" * 80)
    print("The static quality score combines:")
    print("  - 40% publication recency (more recent = better)")
    print("  - 30% unique terms (more diverse = better)")
    print("  - 30% word count (longer = better)")
    print()
    print("Final score = alpha * g(d) + (1 - alpha) * cos(d, q)")
    print("where alpha is the quality_weight parameter")
    print("=" * 80)

if __name__ == "__main__":
    main()
