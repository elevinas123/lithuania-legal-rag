# Evaluation Notes

The evaluation is retrieval-only. It checks whether a query retrieves the source chunk, page, or document used to create the test case.

## Query Sets

- Small direct set: initial sanity checks.
- Random-walk set: agents sampled documents/chunks and wrote realistic Lithuanian queries.
- Dumb/confused set: queries were intentionally vague, partial, or phrased like a person who does not know the exact legal wording.
- Full-walk set: 160 broader random-walk cases over the expanded corpus.

## Current Full-Walk Result

From `metadata/eval_comparison_full_walk_top20_summary.json`:

| Mode | Cases | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 160 | 60.0% | 74.4% | 79.4% | 85.6% | 0.662 |
| Semantic | 160 | 55.6% | 72.5% | 79.4% | 85.6% | 0.634 |
| FTS | 160 | 38.8% | 53.8% | 59.4% | 68.1% | 0.458 |

Hybrid is best at top ranks. Semantic catches paraphrases. FTS is weaker overall but useful for exact codes, form names, dates, and rare terms.

## Important Caveat

Strict exact-document evaluation undercounts usefulness in this corpus. Many Lithuanian municipal/legal attachments repeat nearly identical formulas, tables, clauses, and form text across different municipalities or years. A top result can be answer-useful while still counted as a miss because it came from a sibling document.

The strict Hit@20 is 85.6%. After manually inspecting misses, a rough answer-useful estimate is closer to 90-95%, but that should be validated with labeled human judgments before claiming it as a formal metric.

## Known Failure Patterns

- Very vague queries with no distinctive terms.
- Polish/foreign-language query phrasing against Lithuanian-only content.
- Form-name questions where the relevant form is buried in an appendix/table.
- Repeated template documents where several sources look equally correct.
- Scanned or suspicious PDFs excluded from the text-only chunking pass.

## Next Improvements

- Add source-level deduplication or near-duplicate clustering.
- Evaluate answer usefulness, not only exact source recovery.
- Add OCR/table extraction for scanned forms.
- Add metadata filters for date, source type, municipality, and document family.
- Move from full-scan vectors to a vector index for much larger corpora.
