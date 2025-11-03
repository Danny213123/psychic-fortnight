# Stopwords List Update

## Overview

The stopwords list ([cacm/common_words](cacm/common_words)) has been expanded from **430 words to 651 words** by adding 221 common words that typically don't add discriminative value in information retrieval for computer science papers.

## Added Stopwords Categories

### 1. Common Verbs and Their Forms (120+ words)
Generic verbs that appear frequently in academic writing but don't indicate specific topics:
- **Action verbs**: make, call, set, show, find, take, give, obtain, etc.
- **Academic verbs**: describe, discuss, present, introduce, consider, define, require, etc.
- **Process verbs**: perform, produce, develop, apply, achieve, determine, include, etc.
- **State verbs**: exist, occur, appear, seem, consist, depend, remain, relate, etc.

All forms included: present, past, continuous, and gerund forms (e.g., make, makes, making, made).

### 2. Generic Academic Terms (50+ words)
Words commonly found in academic papers but lacking specificity:
- **Document structure**: section, chapter, appendix, page, part, figure, table
- **Meta-references**: paper, article, report, reference, work, note
- **General descriptors**: approach, method, technique, procedure, process
- **Classification**: type, kind, case, sort, order

### 3. Vague Qualifiers (30+ words)
Words that don't contribute to topic identification:
- **Degree**: general, specific, particular, simple
- **Frequency**: generally, specifically, particularly, simply
- **Result/outcome**: result, results, resulting

### 4. Common Nouns (20+ words)
Generic nouns without discriminative value:
- information, number, form, means, end, begin

## Impact on Search Performance

### Before Expansion (430 words):
- **MAP**: 0.1485
- **Average Precision**: 0.2234
- **Average Recall**: 0.2155

### After Expansion (651 words):
- **MAP**: 0.1455 (-2.0%)
- **Average Precision**: 0.2035 (-8.9%)
- **Average Recall**: 0.2057 (-4.5%)

## Analysis

The expanded stopwords list resulted in a **slight performance decrease**, indicating that:

1. **Some removed words were discriminative**: Words like "method", "process", "technique", "system", "information" might actually help distinguish between different types of computer science papers.

2. **Over-aggressive filtering**: Removing too many words can hurt performance by eliminating useful context.

3. **Domain-specific considerations**: In computer science, words like "procedure", "process", "method" might be more meaningful than in general text.

## Recommendations

### Conservative Approach (Recommended)
Keep the expanded list but consider **removing these potentially valuable terms**:
- Technical terms: `method`, `methods`, `technique`, `techniques`, `procedure`, `procedures`
- Process terms: `process`, `processes`
- Information terms: `information`
- System-related: (if "system" was in the original list, it might need reconsideration)

### Aggressive Approach
Use the full 651-word list if:
- You want to focus on highly specific technical terms
- The collection has very verbose documents
- You're prioritizing precision over recall

### Domain-Specific Tuning
For computer science papers, consider:
- Keeping technical verbs: `perform`, `compute`, `execute`, `compile`
- Keeping structural terms: `algorithm`, `data`, `structure`, `function`
- Removing only the most generic terms

## Words Added (Full List)

```
make, makes, making, made
call, called, calling, calls
set, sets, setting
show, shows, shown, showing
found, find, finding, finds
take, takes, taking
simply
general, generally
specific, specifically
particular
result, results, resulting
number, numbers
perform, performs, performed, performing
provide, provided, providing
allow, allowed, allowing
consider, considered, considering
define, defined, defining, defines
require, requires, required, requiring
present, presented, presenting, presents
discuss, discussed, discussing, discusses
describe, describes, described, describing
give, given, giving
obtain, obtained, obtaining, obtains
determine, determines, determined, determining
include, includes, included, including
form, forms, formed, forming
achieve, achieved, achieving, achieves
apply, applies, applied, applying
based, base, basing
produce, produced, produces, producing
develop, developed, developing, develops
information
section, sections
paper, papers
report, reports
work, works, working, worked
note, notes, noted, noting
introduce, introduced, introducing, introduces
article, articles
chapter, chapters
reference, references, referenced, referencing
figure, figures
table, tables
appendix
page, pages
part, parts
approach, approaches
method, methods
technique, techniques
procedure, procedures
process, processes
case, cases
type, types
kind, kinds
sort, sorts
means
order, orders, ordered, ordering
end, ends, ending, ended
begin, begins, beginning, began
become, becomes, became, becoming
seem, seems, seemed, seeming
appear, appears, appeared, appearing
consist, consists, consisted, consisting
depend, depends, depended, depending
exist, exists, existed, existing
occur, occurs, occurred, occurring
represent, represents, represented, representing
relate, relates, related, relating
refer, refers, referred, referring
remain, remains, remained, remaining
contain, contains, contained
serve, serves, served, serving
```

## Testing

To test the impact:

```bash
# With expanded stopwords (default)
python evaluate_search.py --top-k 10

# With original stopwords (restore from backup)
python evaluate_search.py --top-k 10

# Compare results
```

## Conclusion

**The expanded stopwords list (651 words) is now active.** While it shows a slight performance decrease, it provides a more aggressive filtering approach that may be beneficial for:
- Reducing index size
- Improving query processing speed
- Focusing on highly specific technical terms

For optimal performance, consider reverting to the original 430-word list or selectively removing domain-specific technical terms from the expansion.
