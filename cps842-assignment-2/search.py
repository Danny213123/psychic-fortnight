import argparse
import gzip
import math
import pickle
import sys
from pathlib import Path
from typing import List, Dict, Tuple

from nltk.tokenize import word_tokenize
from stemming import PorterStemmer
from term import Term


def load_documents(path: Path) -> dict:
    """
    Load documents from the pickle gzip file
    :param path: Path to the gzip file
    :return: Dictionary of document IDs and their metadata
    """
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def load_index(path: Path) -> dict:
    """
    Load index from the pickle gzip file
    :param path: Path to the gzip file
    :return: Dictionary of terms and their document frequencies
    """
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def load_postings(path: Path) -> dict:
    """
    Load postings from the pickle gzip file
    :param path: Path to the gzip file
    :return: Dictionary of Term objects
    """
    with gzip.open(path, "rb") as f:
        snapshot: dict[str, dict] = pickle.load(f)

    terms_dict = {}
    for term, payload in snapshot.items():
        term_obj = Term(term, frequency=0)
        for doc_id, tf, positions in payload["postings"]:
            if positions:
                for pos in positions:
                    term_obj.add_occurrence(doc_id, pos)
            else:
                for _ in range(tf):
                    term_obj.add_occurrence(doc_id, None)
        terms_dict[term_obj.term] = term_obj
    return terms_dict


def load_pagerank(path: Path) -> dict:
    """
    Load PageRank scores from the pickle file
    :param path: Path to the pickle file
    :return: Dictionary of document IDs and their PageRank scores
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def normalize(text: str) -> str:
    """
    Normalize text by removing punctuation and digits
    :param text: Input text
    :return: Normalized text
    """
    text = "".join(char for char in text if char.isalnum() or char.isspace())
    if not text.strip():
        return ""
    return text.strip().lower()


def tokenize(text: str) -> List[str]:
    """
    Tokenize text using nltk's word_tokenize
    :param text: Input text
    :return: List of tokens
    """
    try:
        return word_tokenize(text)
    except Exception:
        punctuation = ".,!?;:'\"()-[]{}/"
        result = []
        current_word = ""
        for char in text:
            if char in punctuation:
                if current_word:
                    result.append(current_word)
                    current_word = ""
                result.append(char)
            elif char.isspace():
                if current_word:
                    result.append(current_word)
                    current_word = ""
            else:
                current_word += char
        if current_word:
            result.append(current_word)
        return result


def process_query(
    query: str,
    stopwords_enabled: bool = False,
    stopwords: set = None,
    stemming_enabled: bool = False
) -> List[str]:
    """
    Process a query by tokenizing, normalizing, removing stopwords, and stemming
    :param query: Input query string
    :param stopwords_enabled: Whether to remove stopwords
    :param stopwords: Set of stopwords to remove
    :param stemming_enabled: Whether to apply Porter stemming
    :return: List of processed terms
    """
    tokens = tokenize(query)
    processed_terms = []

    for token in tokens:
        normalized = normalize(token)
        if not normalized:
            continue

        if stopwords_enabled and stopwords and normalized in stopwords:
            continue

        if stemming_enabled:
            normalized = PorterStemmer().stem(normalized, 0, len(normalized) - 1)

        processed_terms.append(normalized)

    return processed_terms


def extract_context_snippet(
    doc_text: str,
    query_terms: List[str],
    terms_dict: dict,
    doc_id: int,
    context_words: int = 25,
    stemming_enabled: bool = False
) -> str:
    """
    Extract a context snippet around query terms in the document
    :param doc_text: Full document text
    :param query_terms: List of query terms to find
    :param terms_dict: Dictionary of Term objects (for position lookup)
    :param doc_id: Document ID
    :param context_words: Number of words to show around the term (total context = 2 * context_words)
    :param stemming_enabled: Whether stemming was used
    :return: Context snippet with query terms highlighted
    """
    if not doc_text or not query_terms:
        return doc_text[:200] + "..." if len(doc_text) > 200 else doc_text

    words = doc_text.split()

    # Find the first occurrence of any query term
    best_position = None
    best_term = None

    for term in query_terms:
        if term not in terms_dict or doc_id not in terms_dict[term].postings:
            continue

        # Get positions where this term appears
        positions = terms_dict[term].postings[doc_id].positions
        if positions and len(positions) > 0:
            first_pos = positions[0]
            if best_position is None or first_pos < best_position:
                best_position = first_pos
                best_term = term

    # If no positions found, try matching terms directly in text
    if best_position is None:
        for i, word in enumerate(words):
            normalized_word = normalize(word)
            if stemming_enabled:
                normalized_word = PorterStemmer().stem(normalized_word, 0, len(normalized_word) - 1)

            if normalized_word in query_terms:
                best_position = i
                best_term = normalized_word
                break

    # If still no match, return beginning of text
    if best_position is None:
        snippet_words = words[:context_words * 2]
        return " ".join(snippet_words) + ("..." if len(words) > context_words * 2 else "")

    # Extract context around the best position
    start_pos = max(0, best_position - context_words)
    end_pos = min(len(words), best_position + context_words + 1)

    snippet_words = words[start_pos:end_pos]

    # Highlight query terms in the snippet
    highlighted = []
    for word in snippet_words:
        normalized_word = normalize(word)
        if stemming_enabled:
            normalized_word = PorterStemmer().stem(normalized_word, 0, len(normalized_word) - 1)

        if normalized_word in query_terms:
            highlighted.append(f"**{word}**")
        else:
            highlighted.append(word)

    snippet = " ".join(highlighted)

    # Add ellipsis if needed
    if start_pos > 0:
        snippet = "..." + snippet
    if end_pos < len(words):
        snippet = snippet + "..."

    return snippet


def calculate_tf(term_freq: int) -> float:
    """
    tf = 1 + log10(tf) if tf > 0 else 0
    :param term_freq: Raw term frequency
    :return: term frequency value
    """
    if term_freq == 0:
        return 0.0
    else:
        return 1 + math.log10(term_freq)


def calculate_idf(doc_freq: int, total_docs: int) -> float:
    """
    df = log10(N / df), where N is total number of documents
    :param doc_freq: Number of documents containing the term
    :param total_docs: Total number of documents in the corpus
    :return: IDF value
    """
    if doc_freq == 0:
        return 0.0
    return math.log10(total_docs / doc_freq)


def compute_query_vector(
    query_terms: List[str],
    terms_dict: dict,
    total_docs: int
) -> Dict[str, float]:
    """
    Compute TF-IDF weighted query vector
    :param query_terms: List of processed query terms
    :param terms_dict: Dictionary of Term objects from the index
    :param total_docs: Total number of documents
    :return: Dictionary mapping terms to their TF-IDF weights
    """
    query_vector = {}
    term_counts = {}

    # Count term frequencies in query
    for term in query_terms:
        term_counts[term] = term_counts.get(term, 0) + 1

    # Calculate TF-IDF for each unique term
    for term, count in term_counts.items():
        if term not in terms_dict:
            continue

        tf = calculate_tf(count)
        doc_freq = terms_dict[term].postings.size
        idf = calculate_idf(doc_freq, total_docs)
        query_vector[term] = tf * idf

    return query_vector


def build_document_term_vectors(
    terms_dict: dict,
    total_docs: int
) -> Dict[int, Dict[str, float]]:
    """
    Pre-compute full TF-IDF vectors for all documents
    :param terms_dict: Dictionary of Term objects
    :param total_docs: Total number of documents
    :return: Dictionary mapping document IDs to their full term vectors
    """
    doc_vectors = {}

    for term, term_obj in terms_dict.items():
        doc_freq = term_obj.postings.size
        idf = calculate_idf(doc_freq, total_docs)

        # Get all documents containing this term
        for doc_id, tf in term_obj.postings.inorder():
            if doc_id not in doc_vectors:
                doc_vectors[doc_id] = {}

            tf_weight = calculate_tf(tf)
            doc_vectors[doc_id][term] = tf_weight * idf

    return doc_vectors


def compute_document_lengths(doc_vectors: Dict[int, Dict[str, float]]) -> Dict[int, float]:
    """
    Pre-compute document vector lengths (magnitudes) for normalization
    :param doc_vectors: Dictionary of document vectors
    :return: Dictionary mapping document IDs to their vector lengths
    """
    doc_lengths = {}
    for doc_id, vector in doc_vectors.items():
        doc_lengths[doc_id] = math.sqrt(sum(w ** 2 for w in vector.values()))
    return doc_lengths


def cosine_similarity(
    query_vector: Dict[str, float],
    doc_vector: Dict[str, float],
    query_length: float,
    doc_length: float
) -> float:
    """
    Calculate cosine similarity between query and document vectors
    :param query_vector: Query TF-IDF vector
    :param doc_vector: Document TF-IDF vector
    :param query_length: Pre-computed query vector length
    :param doc_length: Pre-computed document vector length
    :return: Cosine similarity score (0 to 1)
    """
    if query_length == 0 or doc_length == 0:
        return 0.0

    # Calculate dot product (only over query terms)
    dot_product = 0.0
    for term, q_weight in query_vector.items():
        if term in doc_vector:
            dot_product += q_weight * doc_vector[term]

    return dot_product / (query_length * doc_length)


def search(
    query: str,
    terms_dict: dict,
    document_dict: dict,
    doc_vectors: Dict[int, Dict[str, float]],
    doc_lengths: Dict[int, float],
    stopwords_enabled: bool = False,
    stopwords: set = None,
    stemming_enabled: bool = False,
    top_k: int = 10,
    verbose: bool = True,
    pagerank_scores: dict = None,
    w1: float = 1.0,
    w2: float = 0.0
) -> Tuple[List[Tuple[int, float]], Dict[str, Tuple[int, float]], List[str]]:
    """
    Search for relevant documents using vector space model with cosine similarity
    and optional PageRank scores.

    Combined score: score(d, q) = w1*cos-score(d, q) + w2*pagerank(d)
    where w1 + w2 = 1

    :param query: Free text query
    :param terms_dict: Dictionary of Term objects
    :param document_dict: Dictionary of Document objects
    :param doc_vectors: Pre-computed document TF-IDF vectors
    :param doc_lengths: Pre-computed document vector lengths
    :param stopwords_enabled: Whether to remove stopwords
    :param stopwords: Set of stopwords
    :param stemming_enabled: Whether to apply stemming
    :param top_k: Number of top results to return
    :param verbose: Whether to print query term statistics
    :param pagerank_scores: Dictionary of PageRank scores (optional)
    :param w1: Weight for cosine similarity score (default: 1.0)
    :param w2: Weight for PageRank score (default: 0.0)
    :return: Tuple of (list of (document_id, score) tuples, dict of term statistics, list of query terms)
    """
    # Process query
    query_terms = process_query(query, stopwords_enabled, stopwords, stemming_enabled)

    if not query_terms:
        return [], {}, []

    total_docs = len(document_dict)

    # Compute query vector
    query_vector = compute_query_vector(query_terms, terms_dict, total_docs)

    if not query_vector:
        return [], {}, query_terms

    # Collect term statistics (df and idf)
    term_stats = {}
    if verbose:
        print("\nQuery Term Statistics:")
        print("-" * 60)
        for term in query_vector.keys():
            if term in terms_dict:
                df = terms_dict[term].postings.size
                idf = calculate_idf(df, total_docs)
                term_stats[term] = (df, idf)
                print(f"Term: '{term}'")
                print(f"  Document Frequency (df): {df}")
                print(f"  Inverse Document Frequency (idf): {idf:.6f}")
        print("-" * 60 + "\n")

    # Compute query vector length
    query_length = math.sqrt(sum(w ** 2 for w in query_vector.values()))

    # Find candidate documents (documents containing at least one query term)
    candidate_docs = set()
    for term in query_vector.keys():
        if term in terms_dict:
            for doc_id, _ in terms_dict[term].postings.inorder():
                candidate_docs.add(doc_id)

    # Calculate cosine similarity for each candidate document
    scores = []
    for doc_id in candidate_docs:
        if doc_id not in doc_vectors:
            continue

        cos_score = cosine_similarity(
            query_vector,
            doc_vectors[doc_id],
            query_length,
            doc_lengths[doc_id]
        )

        # Combine with PageRank if available
        if pagerank_scores is not None and w2 > 0:
            pr_score = pagerank_scores.get(doc_id, 0.0)
            # Combined score: w1*cos_score + w2*pagerank
            final_score = w1 * cos_score + w2 * pr_score
        else:
            final_score = cos_score

        if final_score > 0:
            scores.append((doc_id, final_score))

    # Sort by score in descending order and return top K
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k], term_stats, query_terms


def load_stopwords(stopwords_file: Path) -> set:
    """
    Load stopwords from file
    :param stopwords_file: Path to stopwords file
    :return: Set of stopwords
    """
    stopwords = set()
    if stopwords_file.exists():
        with stopwords_file.open("r", encoding="utf-8") as f:
            for line in f:
                stopwords.add(normalize(line.strip()))
    return stopwords


def read_cli() -> argparse.Namespace:
    """
    Read command line arguments
    """
    parser = argparse.ArgumentParser(
        prog="search",
        description="CPS842: Information Retrieval - Vector Space Model Search with Cosine Similarity",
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
        "--query",
        "-q",
        type=str,
        help="Free text query (if not provided, interactive mode)",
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
    """
    Main function for vector space model search with cosine similarity
    """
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

    # Single query mode or interactive mode
    if args.query:
        # Single query mode
        print(f"\nQuery: {args.query}")
        print(f"Stopwords: {'enabled' if args.stopwords else 'disabled'}")
        print(f"Stemming: {'enabled' if args.stemming else 'disabled'}")
        print(f"Top-K: {args.top_k}")
        if pagerank_scores:
            print(f"PageRank: enabled (w1={args.w1:.4f}, w2={args.w2:.4f})")
        else:
            print(f"PageRank: disabled")
        print()

        results, term_stats, query_terms = search(
            args.query,
            terms_dict,
            document_dict,
            doc_vectors,
            doc_lengths,
            args.stopwords,
            stopwords,
            args.stemming,
            args.top_k,
            pagerank_scores=pagerank_scores,
            w1=args.w1,
            w2=args.w2
        )

        if not results:
            print("No relevant documents found.")
        else:
            print(f"Top {len(results)} relevant documents:\n")
            for rank, (doc_id, score) in enumerate(results, 1):
                doc = document_dict[doc_id]
                print(f"{rank}. Document ID: {doc_id}")
                print(f"   Score: {score:.6f}")
                print(f"   Title: {doc.title}")

                # Print TF for each query term in this document
                print(f"   Term Frequencies:")
                for term in term_stats.keys():
                    if term in terms_dict and doc_id in terms_dict[term].postings:
                        tf = terms_dict[term].postings[doc_id].tf
                        print(f"     '{term}': {tf}")

                # Extract and print context snippet
                snippet = extract_context_snippet(
                    doc.text,
                    query_terms,
                    terms_dict,
                    doc_id,
                    context_words=25,
                    stemming_enabled=args.stemming
                )
                print(f"   Context: {snippet}")
                print()
    else:
        # Interactive mode
        print("\nInteractive search mode (type 'exit' to quit)")
        print(f"Stopwords: {'enabled' if args.stopwords else 'disabled'}")
        print(f"Stemming: {'enabled' if args.stemming else 'disabled'}")
        print(f"Top-K: {args.top_k}")
        if pagerank_scores:
            print(f"PageRank: enabled (w1={args.w1:.4f}, w2={args.w2:.4f})")
        else:
            print(f"PageRank: disabled")
        print()

        while True:
            try:
                query = input("Enter query: ").strip()
                if query.lower() == 'exit':
                    print("Exiting...")
                    break

                if not query:
                    print("Please enter a valid query.\n")
                    continue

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
                    pagerank_scores=pagerank_scores,
                    w1=args.w1,
                    w2=args.w2
                )

                if not results:
                    print("No relevant documents found.\n")
                else:
                    print(f"\nTop {len(results)} relevant documents:\n")
                    for rank, (doc_id, score) in enumerate(results, 1):
                        doc = document_dict[doc_id]
                        print(f"{rank}. Document ID: {doc_id}")
                        print(f"   Score: {score:.6f}")
                        print(f"   Title: {doc.title}")

                        # Print TF for each query term in this document
                        print(f"   Term Frequencies:")
                        for term in term_stats.keys():
                            if term in terms_dict and doc_id in terms_dict[term].postings:
                                tf = terms_dict[term].postings[doc_id].tf
                                print(f"     '{term}': {tf}")

                        # Extract and print context snippet
                        snippet = extract_context_snippet(
                            doc.text,
                            query_terms,
                            terms_dict,
                            doc_id,
                            context_words=25,
                            stemming_enabled=args.stemming
                        )
                        print(f"   Context: {snippet}")
                        print()
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"Error: {e}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
