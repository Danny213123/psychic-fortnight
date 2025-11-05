# PageRank Integration Results

## Overview
This document summarizes the implementation and evaluation of the PageRank algorithm integrated with the vector space model search system for the CACM collection.

## Implementation

### 1. PageRank Algorithm (`pagerank.py`)
- **Input**: CACM collection file (cacm.all) with citation information in the .X field
- **Algorithm**: Power Iteration method
- **Parameters**:
  - Damping factor: 0.85 (default)
  - Max iterations: 100
  - Convergence threshold: 1e-6
- **Output**: Pickle file with PageRank scores for all documents

### 2. Citation Graph Statistics
- Total documents: 3,204
- Documents with incoming citations: 1,751
- Documents with outgoing citations: 1,751
- Total citation relationships: 25,626
- Average incoming citations per document: 14.64
- Maximum incoming citations: 234

### 3. PageRank Convergence
- Converged after: 52 iterations
- Total PageRank sum: 0.614529 (expected ~1.0, lower due to dangling nodes)

### 4. Top Documents by PageRank
| Rank | Doc ID | PageRank Score (Normalized) |
|------|--------|----------------------------|
| 1    | 1781   | 1.00000000                |
| 2    | 1491   | 0.65962637                |
| 3    | 3184   | 0.61175651                |
| 4    | 1787   | 0.55862433                |
| 5    | 1945   | 0.53332889                |

## Search Integration

### Modified Files
1. **search.py**: Added PageRank integration
   - New function: `load_pagerank()`
   - New parameters: `--pagerank`, `--w1`, `--w2`
   - Combined scoring: `score(d, q) = w1 * cos_score + w2 * pagerank`

2. **eval.py**: Added PageRank support
   - New parameters: `--pagerank`, `--w1`, `--w2`
   - Weight validation and normalization

## Evaluation Results

All evaluations performed with:
- Stemming: Enabled
- Stopwords: Disabled
- Top-K: 1000 documents

### Baseline (No PageRank)
- Configuration: w1=1.0, w2=0.0 (cosine similarity only)
- **Mean Average Precision (MAP)**: 0.0633
- **Average R-Precision**: 0.0778

### Configuration 1: Equal Weights
- Configuration: w1=0.5, w2=0.5
- **Mean Average Precision (MAP)**: 0.0498
- **Average R-Precision**: 0.0683
- **Change from baseline**: MAP -21.3%, R-Prec -12.2%

### Configuration 2: More Weight on Cosine Similarity
- Configuration: w1=0.7, w2=0.3
- **Mean Average Precision (MAP)**: 0.0599
- **Average R-Precision**: 0.0768
- **Change from baseline**: MAP -5.4%, R-Prec -1.3%

## Analysis

### Key Findings

1. **Baseline Performance**: The baseline cosine similarity model (without PageRank) achieved the highest MAP and R-Precision scores.

2. **PageRank Impact**: Adding PageRank to the ranking formula decreased performance in both tested configurations:
   - Equal weights (0.5, 0.5) showed the largest decrease
   - Higher cosine weight (0.7, 0.3) performed better but still below baseline

3. **Weight Sensitivity**: Performance improves as more weight is given to cosine similarity:
   - w1=0.5, w2=0.5: MAP=0.0498
   - w1=0.7, w2=0.3: MAP=0.0599
   - w1=1.0, w2=0.0: MAP=0.0633

### Possible Explanations

1. **Query-Relevance vs. Citation-Importance Mismatch**: PageRank measures the importance/authority of documents based on citations, which may not align with query relevance for all queries in the test set.

2. **Citation Bias**: Highly cited papers may be foundational or survey papers that don't necessarily match specific query terms as well as more focused papers.

3. **Collection Characteristics**: The CACM collection contains academic papers where citation patterns may not correlate strongly with topical relevance for all queries.

4. **Normalization Effects**: The normalized PageRank scores (0-1 range) may have different scale characteristics than cosine similarity scores, affecting the linear combination.

## Usage

### Generate PageRank Scores
```bash
python pagerank.py --cacm-file cacm/cacm.all --output output/pagerank_normalized.pkl --normalize --damping-factor 0.85
```

### Search with PageRank
```bash
python search.py -i output/index.pkl.gz -p output/postings.pkl.gz -d output/documents.pkl.gz \
  -q "your query here" --stemming --pagerank output/pagerank_normalized.pkl --w1 0.7 --w2 0.3
```

### Evaluate with PageRank
```bash
python eval.py -i output/index.pkl.gz -p output/postings.pkl.gz -d output/documents.pkl.gz \
  -q cacm/query.text -r cacm/qrels.text --stemming \
  --pagerank output/pagerank_normalized.pkl --w1 0.7 --w2 0.3
```

## Conclusion

While PageRank is a powerful algorithm for measuring document importance in citation networks, integrating it with content-based relevance scoring (cosine similarity) did not improve retrieval performance for this particular collection and query set. The best results were obtained with the baseline cosine similarity model alone (MAP=0.0633, R-Prec=0.0778).

This suggests that for ad-hoc retrieval tasks on academic collections, content-based relevance is more important than citation-based authority. However, PageRank could still be valuable in other scenarios, such as:
- Finding authoritative/foundational papers in a field
- Ranking results when query terms are very general
- Combining with other features in a machine learning ranking model

## Files Generated

1. `pagerank.py` - PageRank implementation
2. `output/pagerank.pkl` - Raw PageRank scores
3. `output/pagerank_normalized.pkl` - Normalized PageRank scores (0-1 range)
4. `output/eval_baseline.txt` - Baseline evaluation results
5. `output/eval_w1_0.5_w2_0.5.txt` - Evaluation with equal weights
6. `output/eval_w1_0.7_w2_0.3.txt` - Evaluation with 0.7/0.3 weights
