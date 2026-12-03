# Long-form Book Intelligence 1.0 — extractive foundation

## Why a separate path

Existing document cards truncate a long document at 20,000 characters by default and rely on one model call; story chapter manager is a writing tool. Neither establishes full-book analysis quality. Router V3 remains 51/64, balanced 5/16, 20/20 negatives, zero wrong, 133 tests pass. NLI mDeBERTa 27/36, two false entailments, seven locked assets verified. Do not promote. Develop independent source-grounded extraction while model selection awaits genuinely independent evaluation.

## API

Use from trusted Python code only: supply ordered BookChapter(key, title, text) objects already authorized by the caller, then analyze_book(chapters, ["topic phrase"], sections_per_chapter=4). Explicit chapter boundaries; no file loading, parsing, catalog integration, API, network, model calls, writes or instruction execution. This is NOT an authorization mechanism. Exact excerpt references contain chapter key, SHA256 of full chapter text, start/end Python character offsets and original text. verify_excerpt validates against caller-supplied source. Do not log or expose private source excerpts. Report contains source text and should remain within caller access scope.

Scans every chapter; fail closed on duplicate keys, blank input, oversized inputs, excessive sentences or oversized sentence spans rather than silently truncate. Bounds 128 chapters, 2M characters, 50k sentences, 4k characters per span, <=8 topics, <=8 outline excerpts/chapter, <=128 topic excerpts. Sentence splitter is heuristic, not perfect Vietnamese NLP; chapter outline uses lexical centrality/title overlap per equal-count sentence partition, not semantic summarization. Topic membership uses exact normalized word sequences, not paraphrases or entailment; one first matching excerpt per chapter, explicit omission count. No claims of correctness, narrative comprehension or factual consistency. No new dependency. Deterministic ordered output.

## Acceptance

Two authored synthetic books/six chapters (48 sentences), exact topic membership including absent topics, literal provenance, four partitions each; long-source 12 chapters/12,012 sentences with a late topic after 20,000 characters per chapter, verify all citations, all chapters scanned, repeated output identical, no false match on absent topic. Record latency and RSS, no fabricated performance SLA. Tests cover Unicode, substring avoidance, source tamper/stale version, limits, missing topics, explicit truncation of evidence results, data-only instruction text. Synthetic corpus is not a blind or real-book quality evaluation. Next: independent real book fixtures with human chapter/topic annotations, section-aware semantic summary and claim-to-evidence verification, access-controlled catalog bridge. No paid API, no merge or deployment. CI pending.
