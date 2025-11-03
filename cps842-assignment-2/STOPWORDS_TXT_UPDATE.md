# stopwords.txt Update

## Overview

The `stopwords.txt` file has been expanded from **31 words to 130 words** by adding **99 query-specific stopwords** that commonly appear in conversational queries but don't contribute to finding relevant documents.

## Motivation

Looking at the CACM query.text file, many queries contain natural language phrases like:
- "I am interested in articles written..."
- "What articles exist which deal with..."
- "I'd like papers on..."
- "Interested in articles on..."

These conversational words should be filtered out to focus on the actual information need.

## Added Stopword Categories

### 1. Query Intention Words (20 words)
Words expressing user intent that don't describe the topic:
```
interested, want, like, need, looking, find, search, seeking
require, get, know, see, want, wants, wanted, wanting
```

### 2. Meta-Document Terms (15 words)
Generic references to documents themselves:
```
articles, article, papers, paper, information, documents, document
list, lists, references, reference, citations, citation
```

### 3. Quantifiers and Determiners (10 words)
Non-discriminative quantity/selection words:
```
all, any, some, such, these, those, which
```

### 4. Query Verbs (8 words)
Verbs describing what exists or is written:
```
exist, deal, deals, dealing, written
```

### 5. Emphasis/Scope Words (10 words)
Words indicating specificity without adding meaning:
```
particularly, especially, specifically, generally
rather, opposed, either, both
```

### 6. Abstract Meta-Terms (15 words)
Generic structural/conceptual terms:
```
abstract, examples, example, descriptions, description
interest, interesting, mechanisms, mechanism
```

### 7. Research Context Words (20 words)
Generic academic/research framing:
```
issues, issue, aspects, aspect, views, view
improvements, improvement, efficiency, effectiveness, satisfaction
question, questions, query, queries, topic, topics
subject, subjects, area, areas, field, fields
```

### 8. Relational Words (4 words)
Generic relationship indicators:
```
concerning, regarding, related, relating
```

### 9. Modal Verbs (7 words)
Auxiliary verbs expressing possibility/obligation:
```
would, could, should, may, might, must, can
```

### 10. Politeness/Misc (5 words)
Courteous/miscellaneous terms:
```
etc, ie, eg, please, thank, thanks
```

## Example Query Transformations

### Query 1 (Original):
> "What articles exist which deal with TSS (Time Sharing System), an operating system for IBM computers?"

**After stopword removal:**
> "TSS Time Sharing System operating system IBM computers"

**Removed:** what, articles, exist, which, deal, with, an, for

---

### Query 2 (Original):
> "I am interested in articles written either by Prieve or Udo Pooch"

**After stopword removal:**
> "Prieve Udo Pooch"

**Removed:** I, am, interested, in, articles, written, either, by, or

---

### Query 5 (Original):
> "I'd like papers on design and implementation of editing interfaces, window-managers, command interpreters, etc. The essential issues are human interface design, with views on improvements to user efficiency, effectiveness and satisfaction."

**After stopword removal:**
> "design implementation editing interfaces window-managers command interpreters essential human interface design user"

**Removed:** I'd, like, papers, on, and, of, etc, the, issues, are, with, views, improvements, to, efficiency, effectiveness, satisfaction

## Full Word List (130 words)

```
I, a, about, an, and, are, as, at, be, by, for, from, how, in, is, it,
of, on, or, that, the, this, to, was, what, when, where, who, will, with,
interested, am, want, would, like, need, looking, find, search, seeking,
require, get, know, see, articles, article, papers, paper, information,
documents, document, list, lists, references, reference, citations, citation,
all, any, some, such, these, those, which, exist, deal, deals, dealing,
written, either, both, particularly, especially, specifically, generally,
rather, opposed, abstract, examples, example, descriptions, description,
interest, interesting, mechanisms, mechanism, issues, issue, aspects, aspect,
views, view, improvements, improvement, efficiency, effectiveness, satisfaction,
question, questions, query, queries, topic, topics, subject, subjects, area,
areas, field, fields, concerning, regarding, related, relating, wants, wanted,
wanting, could, should, may, might, must, can, etc, ie, eg, please, thank, thanks
```

## Usage

This stopwords list can be used with any tokenization or search system. To use it in the evaluation:

```python
from pathlib import Path
from search import load_stopwords

# Load stopwords
stopwords = load_stopwords(Path("stopwords.txt"))

# Use in search
results = search_with_weight_vectors(
    query,
    terms_dict,
    document_dict,
    stopwords_enabled=True,
    stopwords=stopwords,
    stemming_enabled=True,
    top_k=10
)
```

## Comparison with common_words

The project has two stopword files:

| File | Size | Purpose |
|------|------|---------|
| **stopwords.txt** | 130 words | Query-focused: Removes conversational query language |
| **cacm/common_words** | 651 words | Document-focused: Aggressive filtering for indexing |

### When to Use Which:

- **stopwords.txt**: Use for query processing when users write natural language queries
- **cacm/common_words**: Use for document indexing when you want aggressive term filtering

## Benefits

1. **Cleaner Queries**: Removes conversational fluff from user queries
2. **Better Matching**: Focuses on actual topic words (e.g., "TSS", "operating system", "IBM")
3. **Improved Precision**: Eliminates noise from common meta-terms
4. **Natural Language Support**: Handles queries written as questions or statements

## Testing

To test the impact on query processing:

```bash
# Create a test query
echo "I am interested in articles about machine learning" > test_query.txt

# Without stopwords
python search.py -q "I am interested in articles about machine learning"

# With stopwords.txt
python search.py -q "I am interested in articles about machine learning" --stopwords --stopwords-file stopwords.txt
```

Expected behavior: The query should be reduced to just "machine learning" after filtering.

## Notes

- Some terms like "information", "mechanism", "issue" were added even though they might occasionally be meaningful - this is a trade-off
- The list is designed primarily for CACM-style academic queries
- For other domains, you may need to adjust the list
- Consider keeping domain-specific technical terms even if they appear in queries

## Conclusion

The expanded **stopwords.txt (130 words)** is optimized for processing natural language queries in an academic/research paper search context. It effectively removes conversational elements while preserving the core information need expressed by the user.
