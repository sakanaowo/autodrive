# alpamayo-coc-autolabeler (vendored subset)

- Source: https://github.com/NVlabs/alpamayo-coc-autolabeler, commit `4dda809`
- License: Apache-2.0 (see `LICENSE` in this folder). Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
- Imported as the top-level package `meta_action` (same name as upstream, so internal imports are unchanged).

## Files copied verbatim (from `src/meta_action/`)

- `__init__.py`, `processor/__init__.py`, `processor/common.py`
- `processor/longitudinal/{__init__,config,segmentation,classification}.py`
- `processor/lateral/{__init__,config,segmentation,classification}.py`
- `utils/__init__.py`, `utils/constant.py`

## Files modified

- `cleaning.py` (new file): `_safe_float`, `_weighted_avg`, `clean_longitudinal_segments`, `clean_lateral_segments`
  extracted from `data_structures/ego_meta_action.py`; only the imports differ (no lane / trajdata imports).
  Marked with a "Modified by tagdrive" note under the license header.

## Not copied

- Lane channel (`processor/lane`, needs an HD map / lane graph), `data_structures/` (trajdata scenario),
  `utils/trajdata`, `data_labeling.py`, `post_processing.py`.
