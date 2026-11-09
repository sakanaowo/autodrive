---
phase: implementation
title: Implementation Guide
description: Ghi chép triển khai scaffold tagdrive, CutInTagger trong không gian mét, adapter meta-action
---

# Implementation Guide

## Development Setup

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate tagdrive
cd tagdrive
pip install -e . --no-deps        # torch/opencv/ultralytics đã có sẵn trong env
pip install pytest "laspy[lazrs]" # nếu thiếu
python -m pytest -q
```

- Dùng `--no-deps` để pip không cài đè `opencv-python` / numpy mà env đã có (cv2 5.0.0, numpy 2.5.4, pandas 3.1.1).
- `data/` và `outputs/` trong `tagdrive/` bị gitignore (data mentor, kết quả chạy).

## Code Structure

- `src/tagdrive/`: package, cấu trúc theo design doc.
- `tests/`: pytest, không cần GPU và không cần data mentor.
- `experiments/`: spike cũ, không import vào package.

## Implementation Notes

### Core Features

- 1.1 Khung package: `pyproject.toml` (setuptools, src layout, version lấy từ `tagdrive.__version__`), extra `[track]` = ultralytics, `[lidar]` = laspy[lazrs], `[dev]` = pytest.
- 1.2 `schema`: `Tag` dataclass (stdlib), `write_jsonl` / `read_jsonl` (một tag một dòng, `ensure_ascii=False`, bỏ dòng trống).
- 1.3 `data`: `FrameSource` tách tên `<sec>-<nsec>` thành số nguyên rồi sort (không sort chuỗi), bỏ file khác mẫu; video thì `t = i / fps`. `EgoMotion` kiểm độ dài mảng trong `__post_init__`. `Clip.calib` khai báo kiểu qua `TYPE_CHECKING` (calib làm ở 2.1). Chạy thử trên CAM_P_F thật: 600 frame, 19.97 s, dt 29.5–36.9 ms (không đều, nên dùng timestamp thật).

### Patterns & Best Practices

- TDD: test fail trước, rồi code tối thiểu để pass.

## Integration Points

- third_party meta-action: chưa làm (task 4.1).

## Error Handling

- Chưa có.

## Performance Considerations

- Chưa có.

## Security Notes

- Không đọc/ghi data mentor trong test; không commit data/media/weights.
