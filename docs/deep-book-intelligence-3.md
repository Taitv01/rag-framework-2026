# Deep Book Intelligence 3.0 — staged roadmap

## First P0 increment (2026-12-03)
Previous head 36afb082: 11 success, 5 failure, 1 skipped. Book v1 passed (13 tests); semantic V2 unit tests 21 passed but real benchmark failed before scoring: Unexpected model asset link. NLI remains rejected (two false entailments). Router and security remain blocked. This increment does not claim a successful semantic benchmark.

- Isolated book benchmark provisioning downloads to a fresh temporary local directory, moves only regular locked files into a revision-named directory, verifies the complete pinned SHA256 manifest, and retains it through inference. No shared validator relaxation, no new revision, no remote code, no quality threshold change. Additional unit tests cover same-size tampering and symlink rejection. Upstream downloader must support local_dir regular files; CI still needs to validate that assumption.
- Independent opt-in Markdown structure foundation: explicit ATX heading level, preamble, fenced-code exclusion, stable content-based chapter IDs, exact character spans and source hash. Unstructured text is explicitly marked; no silent truncation. Tests cover lossless Vietnamese CRLF and v1 citation compatibility. This is not general automatic chapter inference, PDF/EPUB parsing, catalog integration, or a new summary model.

## Acceptance order
0. Repair semantic model loading; run original V2 A/B without lowering gate. If semantic quality fails, report it; do not promote.
1. Extend structure to EPUB/PDF/OCR, book/edition/series identities and page anchors. Test real rights-cleared books and adversarial input.
2. Bounded token-aware windowing, hierarchical extractive/abstractive summaries, full-source accounting, per-chapter checkpoint and retry; support short, standard, deep and research output lengths.
3. Claim/evidence links, citation entailment, uncertainty and coverage; independent human-annotated holdout, not synthetic-only.
4. Genre-specific reading and comprehension skills, argument mapping.
5. Critical review with genre rubrics and explicit distinction between author claim, inference, evaluation and external fact.
6. Cross-book and series synthesis, conflicting views and volume chronology.
7. Authorized API/jobs, incremental cache, exports and TaiTTS/Bút Chì Audio integration, rights checks.

Keep all new paths opt-in. No paid API or public deployment in acceptance CI. Evaluate real books with independent annotation and compare to V1/V2/top-k baselines. No merge until required gates and owner acceptance. Current increment is pending CI; not production-ready.

## Second increment — scalable lexical window foundation
4b875f0 verified: 10 success, 6 failure, 1 skipped; standard CI Python 3.12 715 passed/1 skipped. V1 passed. Semantic V2 model loading now succeeds; original locked gate fails with lexical 24/24, semantic 22/24, overview 11/12 (run 47057706694). No threshold change or model promotion. NLI, router, security and container gates fail; retrieval load 10k/100k fail with Bad file descriptor, 50k passes; root cause not established. Transport diagnostic passes, not proof that load is fixed.
New independent opt-in windowed lexical extraction uses ordered sentence spans and bounded recursively split windows, exact original character ranges, trusted input-unit counter (tokenizer can be supplied), explicit per-window and whole-source bounds, citation provenance and complete coverage accounting. Byte counter in synthetic CI is not model token measurement. Original V1/V2 unchanged; no generated prose, semantic model dispatch, EPUB/PDF parsing, durable checkpoints, API integration or real-book human evaluation yet. Source limits remain V1 (2M characters, 128 chapters, 50k sentences). Indivisible over-budget spans fail closed. Separate structural benchmark covers short and 12,012-sentence long source with all citations and coverage; no semantic quality claim. No paid API, no merge. New CI pending.
