# Handwritten evidence checklist — for student review

Use the assignment's exact ten questions from page 12. Write your own 2–4 handwritten lines each, then scan into one PDF. This file is an index to actual evidence, **not a substitute for independent review or handwritten answers**.

1. `src/documents.py:get` / private document_metrics.json (English controlled OCR p1, 0/318 CER; inspect actual source and prediction). Hindi example has 4/307 edit errors; identifier is imperfect.
2. `Documents.duplicate_check` and `Documents.get` / source v1 vs v2 version metadata; open both references yourself.
3. `scripts/eval_search.py` / search/evaluation.json query table; pick one query, read actual first document IDs and compare. 244 records, 1M words, 6,452 passages.
4. `SearchEngine.graph_search` / graph section in search/evaluation.json; examine Q09 section-74 path, exact source evidence, three-query means; state observed result.
5. `src/reranker.py:generate_pairs,validate_pairs` / proposed_pairs.jsonl; inspect actual hard negative, e.g., T01 cross-case passage. Proposed until independently checked.
6. `rank/evaluation.json` and training_log.json: word_only vs word_char; examine fixed top20, per-query rank and both metrics. Public scores never select the configuration.
7. `Documents.check_claim` / C03 and C04 in document_metrics.json; inspect actual input evidence, reason and missing payment date represented by null.
8. `src/meetings.py` and meetings-pretrained/meeting_metrics.json + public_eval_predictions.jsonl; inspect span and context. Check action/decision handling and absent owner/deadline.
9. `Documents.compare,ask_invoice`, `MeetingClassifier.predict_client`, `ReviewQueue.list` / scenario checks and UI smoke, observe version v1/v2 and B isolation yourself.
10. `SearchEngine.benchmark` / search/evaluation.json optimization entry; compare actual times, repeats, RSS and ranking equality, not a claimed real production gain.

Before submitting, read the actual artifacts, verify all relevance labels individually, rerun final training, write and scan your own answers.
