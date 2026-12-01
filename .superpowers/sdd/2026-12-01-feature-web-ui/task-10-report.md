# Task 10 report: CoC views and review form (P2.2, P2.3, P2.4)

Built
- `src/tagdrive/server/coc.py`: `GET /api/runs/{id}/coc` (per keyframe: sentence, structured, 16 frames {idx, t_s} via `select_frames` with the clip-timeline origin, meta_action_text via `meta_action_text`, scores/explanations of the 3 stages, review) and `PUT /api/runs/{id}/review` (via `save_review_entry`, then `refresh_review_note`). Bad verdict / unknown clip / unknown keyframe -> 422, unknown run -> 404; file untouched on error. Registered in `app.py`.
- Web: `views/CocView.tsx` (P22View, P23View), `views/ReviewView.tsx` (P2.4 form; reviewer remembered in localStorage inside try/catch; inline saved/error state; corrected_coc shown beside the VLM sentence), api.ts/hooks.ts additions, styles; registered in `views/index.ts`; rebuilt static bundle.
- `tests/server_fixtures.py`: stage rows of the old CoC run now carry an `evaluation` dict.
- `tests/test_server_coc.py`: 4 tests (16 frames, PUT wrong + correction -> review.yaml entry and note "1/1 câu đã duyệt (wrong 1)", PUT bad verdict/unknown keyframe/clip -> 422 with file unchanged, 404 run).

Tests: `/home/sakana/miniconda3/envs/tagdrive/bin/python -m pytest -q` -> 337 passed.

Manual check: copied run to scratch, served with `serve_web.py --data <copy> --port 8765`; GET returned 6 items x 16 frames; PUT on 28/02 2.2 s changed only that entry (note, reviewer; verdict/correction re-set). Diff also shows yaml re-wrapping of another entry's note text (content identical). run.yaml P2.4 note updated. Real run's review.yaml md5 unchanged (checked).

Deviations: none from the brief. The browser UI itself was not exercised visually (tsc + build pass, API checked with curl).
