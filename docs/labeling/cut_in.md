# Guideline gán nhãn: cut_in (bản nháp 2026-11-10)

> Bản nháp, chưa chốt với mentor. Alpamayo-R1 (Tab. 3) chỉ định nghĩa start ("xe kia bắt đầu lệch về phía làn ego hoặc bật xi-nhan"), không định nghĩa end, và không nói về xe từ đường nhánh. Các mốc dưới đây bổ sung cho đủ.

## Mục đích của tag

Tag dùng để **tìm và cắt clip** từ dữ liệu fleet (data mining cho world model / VLA). Vì vậy:

1. Quan trọng nhất là **phát hiện đúng sự kiện** (đúng xe, không báo nhầm, không bỏ sót).
2. Thứ hai là có **một mốc neo ổn định** để căn clip. Khi export, clip luôn được lấy rộng ra hai phía, nên start/end lệch dưới 1 s không làm hỏng clip.

Mọi mốc phải **nhìn thấy được trên video** (bánh xe, vạch sơn). Không gán theo "ý định" vì hai người, hoặc một người ở hai lần gán, sẽ ra hai mốc khác nhau.

## Khi nào là cut_in

Một ô tô, xe buýt hoặc xe tải phía trước (trong khoảng 25 m) đi vào làn ego. Xe đó có thể từ làn bên cạnh hoặc từ đường nhánh. Xe máy chưa tính.

Không phải cut_in:

- xe đã ở sẵn trong làn ego;
- xe chỉ lấn vạch rồi quay về làn cũ (gán `note`, không gán cut_in);
- xe phía sau ego.

## Ba mốc

| Mốc | Định nghĩa (nhìn trên video) | Ghi chú |
|---|---|---|
| `start_s` | Xe **đã ở sát làn ego** (làn bên cạnh, hoặc miệng đường nhánh, cách vạch làn ego chưa quá một bề rộng làn) **và** bắt đầu đi ngang về phía làn ego. Nếu thấy xi-nhan bật sớm hơn trong lúc xe đã ở sát làn thì lấy lúc bật xi-nhan. | Xe xuất hiện khi đã đang đi vào: lấy lúc xuất hiện, thêm `start_observed: false`. |
| `enter_s` | **Mốc neo.** Frame đầu tiên một bánh xe **chạm vạch** làn ego. Ở chỗ không có vạch, ví dụ miệng đường nhánh, dùng phần kéo dài của vạch. | Mốc dễ thấy nhất, gán lặp lại ít lệch. |
| `end_s` | Frame đầu tiên **mọi bánh xe đều nằm trong** làn ego, tức không còn bánh nào đè vạch. | Xe không bao giờ vào hẳn: bỏ `end_s`, thêm `note`. |

## Đánh giá

- Khớp nhãn với tag: cùng clip, cùng sự kiện, tIoU ≥ 0.1. Tính TP / FP / FN, precision, recall.
- Mốc neo `enter_s`: lệch tối đa ±0.5 s.
- `start_s`, `end_s`: ghi lại độ lệch, chấp nhận ±1.0 s.
- Sai số của chính người gán: gán lại cùng clip sau vài ngày, hoặc nhờ người thứ hai gán. Nếu tagger lệch ít hơn khoảng hai lần gán lệch nhau thì coi như ngang người.

## Tagger đo các mốc thế nào (hiện tại và cần sửa)

| Mốc | Hiện tại | Khác guideline |
|---|---|---|
| `start_s` | Lùi từ `enter_s` khi vận tốc ngang về phía làn > 0.2 m/s | Thiếu điều kiện "đã ở sát làn", nên xe từ đường nhánh cho start = frame đầu tiên |
| `enter_s` | Điểm giữa đáy khung 2D qua biên làn | Muộn hơn "bánh xe chạm vạch" |
| `end_s` | Cả hai góc đáy khung 2D trong làn | Khung 2D của xe nhìn chéo rộng hơn thân xe, nên end bị trễ |

## Câu hỏi cho mentor

- Định nghĩa trên có dùng được không, đặc biệt là xe từ đường nhánh?
- Khi export, clip lấy rộng ra hai phía bao nhiêu giây?
