#!/usr/bin/env python3
"""
PageRank Algorithm Implementation
CPS842: Information Retrieval

This module implements the PageRank algorithm using citation information
from the CACM collection. The algorithm computes the importance of documents
based on their citation relationships.
"""

import argparse
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple


def parse_cacm_citations(cacm_file: Path) -> Tuple[Dict[int, Set[int]], Set[int]]:
    """
    Parse citation information from CACM collection file.

    The .X field contains citation information where each line has:
    cited_doc_id, citation_type, citing_doc_id

    We build a graph where if doc A cites doc B, then B has an incoming link from A.

    :param cacm_file: Path to the CACM collection file (cacm.all)
    :return: Tuple of (incoming_links dict, set of all document IDs)
    """
    incoming_links = {}  # doc_id -> set of docs that cite it
    outgoing_links = {}  # doc_id -> set of docs it cites
    all_docs = set()

    current_doc_id = None
    in_citation_section = False

    with open(cacm_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()

            # Document ID marker
            if line.startswith('.I '):
                current_doc_id = int(line.split()[1])
                all_docs.add(current_doc_id)
                in_citation_section = False

            # Citation section marker
            elif line.startswith('.X'):
                in_citation_section = True

            # End of citation section (new section marker)
            elif line.startswith('.') and in_citation_section:
                in_citation_section = False

            # Parse citation line
            elif in_citation_section and current_doc_id is not None:
                parts = line.split()
                if len(parts) >= 1:
                    try:
                        cited_doc_id = int(parts[0])

                        # Ignore self-citations
                        if cited_doc_id != current_doc_id:
                            # current_doc_id cites cited_doc_id
                            # So cited_doc_id has an incoming link from current_doc_id
                            if cited_doc_id not in incoming_links:
                                incoming_links[cited_doc_id] = set()
                            incoming_links[cited_doc_id].add(current_doc_id)

                            # Track outgoing links
                            if current_doc_id not in outgoing_links:
                                outgoing_links[current_doc_id] = set()
                            outgoing_links[current_doc_id].add(cited_doc_id)

                            # Make sure cited doc is in all_docs
                            all_docs.add(cited_doc_id)
                    except (ValueError, IndexError):
                        # Skip malformed lines
                        continue

    return incoming_links, outgoing_links, all_docs


def compute_pagerank(
    incoming_links: Dict[int, Set[int]],
    outgoing_links: Dict[int, Set[int]],
    all_docs: Set[int],
    damping_factor: float = 0.85,
    max_iterations: int = 100,
    convergence_threshold: float = 1e-6
) -> Dict[int, float]:
    """
    Compute PageRank scores for all documents using the Power Iteration method.

    PageRank formula:
    PR(p) = (1-d)/N + d * Σ(PR(q)/L(q))

    where:
    - d is the damping factor (probability to follow a link)
    - N is the total number of documents
    - q are all pages that link to p
    - L(q) is the number of outgoing links from q

    :param incoming_links: Dictionary mapping doc_id to set of docs that cite it
    :param outgoing_links: Dictionary mapping doc_id to set of docs it cites
    :param all_docs: Set of all document IDs
    :param damping_factor: Probability of following a link (default: 0.85)
    :param max_iterations: Maximum number of iterations (default: 100)
    :param convergence_threshold: Convergence threshold (default: 1e-6)
    :return: Dictionary mapping doc_id to PageRank score
    """
    N = len(all_docs)

    # Initialize PageRank scores (uniform distribution)
    pagerank = {doc_id: 1.0 / N for doc_id in all_docs}

    # Teleportation probability (random jump)
    teleport_prob = (1.0 - damping_factor) / N

    print(f"Computing PageRank for {N} documents...")
    print(f"Damping factor: {damping_factor}")
    print(f"Max iterations: {max_iterations}")
    print(f"Convergence threshold: {convergence_threshold}")

    for iteration in range(max_iterations):
        new_pagerank = {}

        for doc_id in all_docs:
            # Start with teleportation probability
            rank = teleport_prob

            # Add contributions from incoming links
            if doc_id in incoming_links:
                for citing_doc in incoming_links[doc_id]:
                    # Number of outgoing links from citing document
                    num_outgoing = len(outgoing_links.get(citing_doc, []))

                    if num_outgoing > 0:
                        # Add contribution: PR(citing_doc) / L(citing_doc)
                        rank += damping_factor * (pagerank[citing_doc] / num_outgoing)

            new_pagerank[doc_id] = rank

        # Check for convergence
        diff = sum(abs(new_pagerank[doc_id] - pagerank[doc_id]) for doc_id in all_docs)

        if (iteration + 1) % 10 == 0 or diff < convergence_threshold:
            print(f"Iteration {iteration + 1}: Total change = {diff:.8f}")

        if diff < convergence_threshold:
            print(f"Converged after {iteration + 1} iterations!")
            pagerank = new_pagerank
            break

        pagerank = new_pagerank
    else:
        print(f"Reached max iterations ({max_iterations}) without full convergence.")

    # Verify that PageRank scores sum to approximately 1
    total_rank = sum(pagerank.values())
    print(f"Total PageRank sum: {total_rank:.6f} (should be ≈ 1.0)")

    return pagerank


def normalize_pagerank(pagerank: Dict[int, float]) -> Dict[int, float]:
    """
    Normalize PageRank scores to [0, 1] range using min-max normalization.

    :param pagerank: Dictionary of PageRank scores
    :return: Dictionary of normalized PageRank scores
    """
    if not pagerank:
        return {}

    min_rank = min(pagerank.values())
    max_rank = max(pagerank.values())

    if max_rank == min_rank:
        # All values are the same, return uniform distribution
        return {doc_id: 1.0 for doc_id in pagerank.keys()}

    normalized = {
        doc_id: (rank - min_rank) / (max_rank - min_rank)
        for doc_id, rank in pagerank.items()
    }

    return normalized


def save_pagerank(pagerank: Dict[int, float], output_file: Path):
    """
    Save PageRank scores to a pickle file.

    :param pagerank: Dictionary of PageRank scores
    :param output_file: Path to output file
    """
    with open(output_file, 'wb') as f:
        pickle.dump(pagerank, f)
    print(f"PageRank scores saved to {output_file}")


def load_pagerank(input_file: Path) -> Dict[int, float]:
    """
    Load PageRank scores from a pickle file.

    :param input_file: Path to input file
    :return: Dictionary of PageRank scores
    """
    with open(input_file, 'rb') as f:
        pagerank = pickle.load(f)
    print(f"PageRank scores loaded from {input_file}")
    return pagerank


def print_top_documents(pagerank: Dict[int, float], top_k: int = 20):
    """
    Print top K documents by PageRank score.

    :param pagerank: Dictionary of PageRank scores
    :param top_k: Number of top documents to display
    """
    sorted_docs = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)

    print(f"\nTop {top_k} documents by PageRank score:")
    print("-" * 60)
    print(f"{'Rank':<6} {'Doc ID':<10} {'PageRank Score':<20}")
    print("-" * 60)

    for rank, (doc_id, score) in enumerate(sorted_docs[:top_k], 1):
        print(f"{rank:<6} {doc_id:<10} {score:.8f}")

    print("-" * 60)


def read_cli() -> argparse.Namespace:
    """
    Read command line arguments.
    """
    parser = argparse.ArgumentParser(
        prog="pagerank",
        description="CPS842: PageRank Algorithm for CACM Citation Network",
    )
    parser.add_argument(
        "--cacm-file",
        "-c",
        type=Path,
        required=True,
        help="Path to CACM collection file (cacm.all)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("output/pagerank.pkl"),
        help="Path to output pickle file (default: output/pagerank.pkl)",
    )
    parser.add_argument(
        "--damping-factor",
        "-d",
        type=float,
        default=0.85,
        help="Damping factor (probability to follow a link, default: 0.85)",
    )
    parser.add_argument(
        "--max-iterations",
        "-m",
        type=int,
        default=100,
        help="Maximum number of iterations (default: 100)",
    )
    parser.add_argument(
        "--convergence-threshold",
        "-t",
        type=float,
        default=1e-6,
        help="Convergence threshold (default: 1e-6)",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=20,
        help="Number of top documents to display (default: 20)",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        default=False,
        help="Normalize PageRank scores to [0, 1] range",
    )
    return parser.parse_args()


def main():
    """
    Main function for PageRank computation.
    """
    args = read_cli()

    # Validate paths
    if not args.cacm_file.exists():
        print(f"Error: CACM file {args.cacm_file} does not exist.", file=sys.stderr)
        sys.exit(1)

    # Create output directory if it doesn't exist
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Parse citation information
    print("Parsing citation information from CACM collection...")
    incoming_links, outgoing_links, all_docs = parse_cacm_citations(args.cacm_file)

    print(f"Found {len(all_docs)} documents")
    print(f"Documents with incoming citations: {len(incoming_links)}")
    print(f"Documents with outgoing citations: {len(outgoing_links)}")

    # Calculate statistics
    total_citations = sum(len(citing_docs) for citing_docs in incoming_links.values())
    print(f"Total citation relationships: {total_citations}")

    if incoming_links:
        avg_incoming = total_citations / len(incoming_links)
        max_incoming = max(len(citing_docs) for citing_docs in incoming_links.values())
        print(f"Average incoming citations: {avg_incoming:.2f}")
        print(f"Maximum incoming citations: {max_incoming}")

    print()

    # Compute PageRank
    pagerank = compute_pagerank(
        incoming_links,
        outgoing_links,
        all_docs,
        damping_factor=args.damping_factor,
        max_iterations=args.max_iterations,
        convergence_threshold=args.convergence_threshold
    )

    # Normalize if requested
    if args.normalize:
        print("\nNormalizing PageRank scores to [0, 1] range...")
        pagerank = normalize_pagerank(pagerank)
        min_rank = min(pagerank.values())
        max_rank = max(pagerank.values())
        print(f"Normalized range: [{min_rank:.6f}, {max_rank:.6f}]")

    # Print top documents
    print_top_documents(pagerank, top_k=args.top_k)

    # Save results
    save_pagerank(pagerank, args.output)

    # Print statistics
    print(f"\nPageRank Statistics:")
    print(f"  Min score: {min(pagerank.values()):.8f}")
    print(f"  Max score: {max(pagerank.values()):.8f}")
    print(f"  Mean score: {sum(pagerank.values()) / len(pagerank):.8f}")


if __name__ == "__main__":
    main()
