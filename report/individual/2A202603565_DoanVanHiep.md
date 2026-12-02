# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Đoàn Văn Hiệp
- MSSV: 2A202603565
- Link repo và commit code đã chạy: https://github.com/hiep0405/K5-L3A-Track3-DOANVANHIEP-2A202603565-DAY18-MemorySystems4Agent — log trong `lab/results/` được chạy trên commit gốc `fab9df1` cộng các thay đổi chưa commit ở các file bài làm (4 module `lab/src`, `test_agents.py`, `test_bonus.py`); [điền hash commit nộp bài sau khi commit].
- Môi trường: Windows 11 Home (10.0.26300), Python 3.12.7 trong `.venv`, chỉ cài `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0). Toàn bộ chạy offline, không API key.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.venv\Scripts\python.exe lab/tools/check_frozen.py
.venv\Scripts\python.exe lab/tools/test_lab.py -q
.venv\Scripts\python.exe lab/src/benchmark.py
# bonus B1/B2 (log riêng)
.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student/test_bonus.py -q
.venv\Scripts\python.exe lab/src/benchmark.py --bonus
```

Log được lưu bằng Git Bash với `set -o pipefail` và `tee` (UTF-8). Cách này giữ mã lỗi Python; `Tee-Object` của PowerShell 5.1 thì ghi UTF-16.

## Thiết kế CP1–CP3

**Ba lớp memory tách riêng.**

| Lớp | Nằm ở đâu | Sống bao lâu | Ai dùng |
|---|---|---|---|
| Short-term | `SessionState.messages` (Baseline) / `CompactMemoryManager.state` (Advanced), khoá theo `(user_id, thread_id)` | Một instance, một thread | Cả hai |
| Persistent | `<state_dir>/profiles/<user>/User.md` qua `UserProfileStore` | Qua instance mới, thread mới | Chỉ Advanced |
| Compact | `summary` + `compactions` trong `CompactMemoryManager` | Một thread dài | Chỉ Advanced |

Khoá short-term là `json.dumps([user_id, thread_id])`. Vì vậy hai user dùng cùng tên thread không thấy lịch sử của nhau. Các counter `token_usage(thread_id)` vẫn tính theo `thread_id` như interface.

**Estimator** (`memory_store.estimate_tokens`): chuẩn hoá NFC và gộp khoảng trắng, chuỗi rỗng cho 0, còn lại `ceil(len/4)` (tối thiểu 1). Cả hai agent và benchmark dùng chung một hàm này. Đây không phải tokenizer thật: tiếng Việt có dấu thường tốn token BPE hơn con số này.

**User.md và đường dẫn** (`UserProfileStore`):

- Mỗi fact hiện hành là một dòng `- location (Nơi ở hiện tại): Huế <!-- conf=0.90 hits=2 seen=2026-12-02 -->`. `facts()` đọc lại các dòng này thành dict. Comment cuối dòng là metadata cho bonus B1/B2: không hiện khi render markdown và bị bỏ trước khi đưa vào prompt (`strip_profile_metadata`).
- `upsert_facts()` nối dòng cho field mới. Với field đã có, nó gọi `edit_text()` để thay đúng dòng cũ, nên hồ sơ không còn giữ giá trị hết hiệu lực.
- `edit_text` chỉ thay lần xuất hiện đầu tiên; không tìm thấy thì trả False.
- Ghi file qua file tạm rồi `replace`, dạng bytes UTF-8, nên `file_size` khớp đúng số byte.
- `_user_slug`: ID dạng `[a-z0-9_-]` giữ nguyên. ID còn lại (`../x`, `C:/x`, `CON`, có chữ hoa hoặc dấu) thành `<slug>.<sha256[:12]>`. Dấu `.` không có trong ID "đẹp" nên hai nhánh không đụng nhau. `UserA` và `usera` cũng không dùng chung file trên NTFS (không phân biệt hoa thường).
- `path_for` kiểm tra lại rằng đường dẫn đã resolve vẫn nằm trong `root_dir`.

**Trích fact** (`extract_profile_updates`, rule-based, không đọc dataset hay đáp án):

1. Tách câu bằng `split_sentences` và bỏ câu hỏi: có `?`, kết bằng "không/chưa/gì/đâu/ai…" (so phân biệt hoa thường, để "startup AI." không bị nhầm thành câu hỏi), hoặc chứa "là gì/ở đâu/là ai/phải không…". Câu bắt đầu bằng "Nếu/Giả sử…" chỉ được lấy style trả lời.
2. **Nơi ở và nghề** xét theo từng mệnh đề, tách bởi `,;:` và "chứ/nhưng/dù". Một giá trị được nhận khi:
   - ngay trước nó có tín hiệu khẳng định ("ở/sống/tại/chuyển đến/nơi ở hiện tại là…" cho nơi ở; "làm/là/nghề/sang/thành" cho nghề);
   - không có phủ định hay mốc cũ ("không còn", "trước đó", "lúc đầu", "từ X sang", "cũ");
   - chủ ngữ không phải người khác ("bạn mình", "anh ấy");
   - mệnh đề không phải nhiễu ("chỉ là nơi đi họp", "công tác", "câu đùa").

   Nếu nhiều giá trị hợp lệ, lấy giá trị nhắc sau cùng. Địa danh lấy từ `find_known_locations`. Ngoài danh sách đó, chỉ nhận cụm viết hoa sau "sống ở/chuyển đến/dọn về".
3. **Tên/đồ uống/món ăn/thú cưng**: mẫu câu khẳng định có chủ ngữ là user ("mình tên là", "đồ uống yêu thích là", "mình vẫn uống", "mình nuôi một bé…"). Giá trị là từ để hỏi ("gì", "nào") thì bị loại.
4. **Style và interests** là tập đặc điểm nên được gộp, không ghi đè:
   - Style có 3 chiều. *Độ dài*: cùng chiều thì giữ cụm cụ thể hơn, nên "gọn" không xoá "ngắn gọn"; ngược chiều ("chi tiết") thì thay. *Định dạng*: "3 bullet" thắng "bullet" chung chung. *Nội dung*: tối đa 4 mục mới nhất.
   - Interests chỉ nhận mục có thuật ngữ kỹ thuật, tối đa 6 mục (LRU). Vì vậy "cà phê sữa đá" trong "Mình thích Python, AI ứng dụng và cà phê sữa đá" không thành mối quan tâm kỹ thuật.

**Compact** (`CompactMemoryManager`):

- Sau mỗi `append`, nếu `tokens(summary) + Σ tokens(messages) > threshold_tokens` và còn message ngoài `keep_messages` message cuối, phần cũ được đưa qua `summarize_messages` rồi `merge_summaries` với summary trước. Counter của thread đó tăng 1.
- Summary có 3 dòng:
  - `Facts:`: cùng bộ trích fact, áp đính chính theo thời gian, nên fact từ lần nén đầu được kế thừa;
  - `Notes:`: câu đầu ≤ 80 ký tự của 6 tin nhắn user gần nhất;
  - `Compressed messages:`: số message đã được nén.
- Ngưỡng chỉ là điều kiện kích hoạt: message rất dài vẫn được giữ nguyên trong phần recent.

**Agent.**

- `BaselineAgent._reply_offline`: prompt = toàn bộ lịch sử của session + message hiện tại. Câu trả lời dùng fact trích từ *chính* lịch sử session đó, nên nhớ trong thread và quên ở thread hoặc instance mới. Không tạo file.
- `AdvancedAgent._reply_offline` theo đúng thứ tự: trích fact → `upsert_facts` → append user → `_estimate_prompt_context_tokens` (User.md + summary + recent, message hiện tại đã nằm trong recent nên chỉ đếm một lần) → `_offline_response` từ `User.md` → append assistant → cộng counter.
- Cả hai dùng chung `compose_offline_reply`. Với câu hỏi hay yêu cầu nhắc lại, mỗi field được hỏi thành một bullet và chỉ nêu giá trị hiện hành; field chưa biết thì ghi "mình chưa có thông tin". Với lời kể thường, agent trả "Đã ghi nhận: …". Như vậy khác biệt giữa hai agent chỉ nằm ở phạm vi bộ nhớ.

## Hai bảng benchmark CP4

Log gốc: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt). Cấu hình mặc định: `compact_threshold_tokens=600`, `compact_keep_messages=4`.

**Standard** — `conversations.json`: 10 conversations, 101 turns, 14 recall questions

| Agent    | Agent tokens only   | Prompt tokens processed   | Cross-session recall   | Response quality   | Memory growth (bytes)   | Compactions   |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline | 2753                | 12011                     | 0.000                  | 0.00               | 0                       | 0             |
| Advanced | 2707                | 23848                     | 1.000                  | 5.00               | 895                     | 0             |

**Long-context stress** — `advanced_long_context.json`: 1 conversation, 16 turns, 3 recall questions

| Agent    | Agent tokens only   | Prompt tokens processed   | Cross-session recall   | Response quality   | Memory growth (bytes)   | Compactions   |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline | 2737                | 22300                     | 0.000                  | 0.00               | 0                       | 0             |
| Advanced | 2741                | 8989                      | 1.000                  | 5.00               | 569                     | 12            |

**Response quality (0–5)**, heuristic tự định nghĩa trong `benchmark.heuristic_quality`: `3 × coverage` (tỉ lệ chuỗi kỳ vọng có trong câu trả lời), cộng 1 nếu coverage > 0 và câu trả lời ≤ 80 token ước lượng (gọn), cộng 1 nếu coverage > 0 và không chứa cụm né tránh ("chưa có thông tin", "không biết"…). Đây **không** phải đánh giá ngữ nghĩa của model thật. Heuristic không bắt được fact cũ sai đứng cạnh fact đúng, cũng không kiểm câu trả lời có thật sự theo style "3 bullet" hay không.

**Recall**: chuẩn hoá NFC + `casefold()` cả câu trả lời lẫn chuỗi kỳ vọng. Đủ mọi chuỗi cho 1, một phần cho 0.5, không có cho 0; danh sách rỗng cho 0. Điểm của suite là trung bình theo câu hỏi.

**Phạm vi đếm:**

- *Agent tokens only*: tổng `estimate(user) + estimate(response)` của mọi lượt, gồm cả lượt recall.
- *Prompt tokens processed*: tổng context từng lượt. Baseline = lịch sử thread + message hiện tại. Advanced = User.md (không tính comment metadata) + summary + recent. Bản offline không có system prompt.
- *Compactions*: tổng của mọi training thread và recall thread.
- *Memory growth*: Σ(kích thước hồ sơ sau − trước) của mọi user trong suite.

**Giao thức** (`run_agent_benchmark`, `run_suite`):

- Mỗi cặp (suite, agent) có một `TemporaryDirectory` riêng, gắn vào config bằng `dataclasses.replace(config, state_dir=tmp)`, và tự dọn khi xong. Không đụng tới `state/` thật.
- Conversation được nạp theo thứ tự vào thread `NN:<id>:train`. Ngay sau đó hỏi từng câu recall, mỗi câu một thread mới `NN:<id>:recall-k`.
- Agent chỉ nhận `question`; `expected_contains` chỉ đi vào hàm chấm.
- Hồ sơ của cùng user được giữ qua các conversation trong một suite.

**Hai lần chạy:** chạy `benchmark.py` hai lần trên state sạch, `diff` hai output thì giống nhau từng byte.

## Phân tích và test CP5

**Recall qua instance mới.** Advanced đạt recall 1.0 ở cả hai suite vì câu hỏi recall luôn ở thread mới. Thứ duy nhất mang fact sang là `User.md` trên đĩa. Bằng chứng là test tạo `AdvancedAgent` mới từ cùng `state_dir` rồi hỏi lại. Baseline đạt 0 vì thread mới không có lịch sử nào. Đây là kết quả mong đợi của một hệ đối chứng chỉ có within-session memory, không phải lỗi.

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn.** Ở Standard, mỗi thread chỉ khoảng 20 message ngắn, chưa vượt 600 token, nên không có lần compact nào. Advanced vì thế vẫn mang toàn bộ lịch sử thread như Baseline, cộng thêm User.md mỗi lượt. Phần hồ sơ đưa vào prompt (đã bỏ metadata) lớn dần tới khoảng 560 byte (≈ 140 token). Kết quả: 23 848 so với 12 011 prompt token (+98.6%), tức trung bình khoảng 103 token mỗi lượt trên 115 lượt (101 training + 14 recall). Đổi lại, recall tăng từ 0 lên 1.0. Với hội thoại ngắn, chi phí của persistent memory là cố định mỗi lượt, còn lợi ích chỉ xuất hiện khi user quay lại ở phiên mới.

**Compact thay đổi prompt load ở thread dài.** Ở Stress, Advanced giảm prompt từ 22 300 xuống 8 989 (−59.7%) với 12 lần compact. Theo từng lượt của training thread:

| Lượt | 0 | 3 | 6 | 9 | 12 | 15 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline prompt | 187 | 692 | 1169 | 1628 | 2088 | 2526 |
| Advanced prompt | 236 | 427 | 652 | 538 | 556 | 672 |

Baseline tăng tuyến tính theo lượt, nên tổng tăng bậc hai. Advanced vượt Baseline ở 3 lượt đầu (thêm User.md) rồi đi ngang quanh 520–670, vì summary (≈ 160 token) + hồ sơ (≈ 76 token) + 4 message recent có giới hạn. "Agent tokens only" gần như bằng nhau giữa hai agent (2 737 / 2 741), vì token hội thoại không phụ thuộc kiến trúc bộ nhớ. Đó là lý do phải tách riêng cột prompt.

**Memory growth.** Hồ sơ là chi phí thật: phần nội dung bị gửi lại ở mọi lượt. Thiết kế giữ nó có chặn trên: một dòng mỗi field, đính chính thay dòng cũ thay vì nối thêm, interests tối đa 6, style tối đa 4 đặc điểm nội dung. Standard dừng ở 895 byte cho 8 field, Stress ở 569 byte cho 5 field.

Trong đó khoảng 42 byte mỗi dòng là metadata của bonus (`conf/hits/seen`). Trước khi thêm bonus, hai con số là 558 và 359 byte. Metadata làm file trên đĩa lớn hơn khoảng 60% nhưng không làm tăng prompt, vì bị bỏ trước khi đưa vào ngữ cảnh. Mọi cột khác của hai bảng giữ nguyên.

**Rủi ro và giới hạn.**

- *Fact sai được lưu bền*: nếu bộ trích hiểu nhầm, lỗi nằm trong User.md cho tới khi có đính chính. Ví dụ lỗi "chuyển sang MLOps" thành nơi ở ở dưới.
- *Summary mất chi tiết*: `Notes` chỉ giữ câu đầu ≤ 80 ký tự của 6 tin nhắn user gần nhất. Ở Stress, chi tiết các tin Artemis III / X-59 / WMO / BC energy ngoài câu đầu bị mất, chỉ fact ổn định được giữ đầy đủ.
- *So khớp chuỗi*: một câu trả lời liệt kê cả "Đà Nẵng" lẫn "Huế" vẫn được 1 điểm recall dù sai ý. Câu trả lời của mình chỉ nêu giá trị hiện hành, và test có assert giá trị cũ *không* xuất hiện.
- *Rule-based*: chỉ hiểu các cách nói đã liệt kê. Tên cần viết hoa; nghề tiếng Anh cần đuôi chức danh (engineer, manager…); địa danh lạ chỉ được nhận sau "sống ở/chuyển đến". Mọi lời "nhắc lại" có cấu trúc lạ đều có thể bị bỏ sót.

**Bốn test cá nhân và ca ngoài dataset** ([`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py), log [`pytest-student.txt`](../../lab/results/pytest-student.txt): 11 passed, gồm 5 test trong file này và 6 test bonus trong `test_bonus.py`; log core [`pytest-core.txt`](../../lab/results/pytest-core.txt): 27 passed). Mỗi test dùng `tmp_path` qua `make_config` (threshold 60, keep 2, ép offline).

1. `test_user_markdown_read_write_edit`: đọc user chưa có file; ghi rồi đọc lại; edit chỉ thay lần đầu; chuỗi không có trả False và không đổi file; `file_size` đúng byte; đính chính qua `upsert_facts` làm giá trị cũ biến mất; `Minh` và `minh` khác file; `../escape`, `C:/outside`, `CON` vẫn nằm trong thư mục profiles; instance mới đọc lại đúng.
2. `test_compact_trigger`: dưới ngưỡng thì không nén; vượt ngưỡng thì nén ≥ 2 lần; recent đúng nội dung và thứ tự; summary vẫn chứa "Trần Minh/Cần Thơ" từ lần nén đầu và ngắn hơn phần bị thay; thread khác không bị ảnh hưởng; counter của `AdvancedAgent` tính theo thread.
3. `test_cross_session_recall`, dùng dữ liệu ngoài dataset:
   - Baseline nhớ trong thread, quên ở thread mới và ở instance mới, không tạo User.md.
   - Advanced học "Trần Minh, Cần Thơ, data engineer", rồi nhận đính chính sang Đà Lạt, nhiễu "Vũng Tàu chỉ là nơi đi công tác", câu đùa "data scientist", và câu hỏi chứa địa danh cũ.
   - Một user khác dùng *cùng* thread `s1`.
   - Instance mới, thread mới phải trả lời Đà Lạt + data engineer và không chứa bất kỳ giá trị cũ hay giá trị của user khác.
4. `test_compact_reduces_prompt_load_on_long_thread`: 26 lượt dài; tổng prompt của mỗi agent bằng đúng tổng prompt từng lượt (không bỏ lượt, không đếm đôi); prompt Baseline tăng hơn 10 lần, Advanced bị chặn và gần như phẳng; sau khi nén vẫn trả lời đúng tên và nơi ở.
5. Thêm `test_extraction_cases_outside_dataset`: câu hỏi không có dấu `?`; "bạn mình sống ở…"; "làm việc với product manager"; "thích Rust và chạy bộ"; "chuyển sang QA lead engineer"; "chuyển từ Huế vào Sài Gòn"; "Quê mình ở Huế" (không phải nơi ở); "đã nghỉ làm tester"; "Đùa thôi chứ làm CEO thì mệt"; "có một con chó" so với "có một con dao".

Ngoài test, mình chạy một bộ thử end-to-end với 37 cách diễn đạt không có trong dataset. Mỗi ca dạy ở một thread, tạo instance mới, rồi hỏi ở thread mới, gồm: "Tôi tên Hoàng Nam", "sống tại TP.HCM", "chuyển nhà ra Hà Nội", "dọn về Quy Nhơn", "nơi ở mới là Biên Hòa", "bay ra Hà Nội công tác", "đi du lịch ở Nha Trang", "có nên chuyển tới Hải Phòng không?", "Nghề của tôi là giáo viên toán", "Mình là kỹ sư phần mềm", "đổi tên thành", "mê uống trà sữa", "Sếp mình là product manager", "Chồng mình tên là Khang"… Lần đầu được 28/31: lỗi "chuyển từ Huế vào Sài Gòn", "Đùa thôi chứ làm CEO" và "Mình có một con chó". Sau khi sửa và thêm ca phủ định, kết quả là 37/37. Profile cuối của cả hai dataset không đổi và bảng benchmark giữ nguyên từng byte.

Để chắc test bắt được hành vi sai, mình chạy test cá nhân với 7 lỗi cố ý, chèn bằng một plugin pytest tạm (không nộp): bỏ summary cũ khi nén, Baseline dùng chung session giữa các thread, Advanced không đọc hồ sơ, tắt compact, edit thay mọi lần xuất hiện, không áp đính chính, prompt bỏ qua User.md. Lỗi nào cũng làm ít nhất một test fail.

**Một lỗi đã tìm và sửa.**

- *Phát hiện*: chạy bộ trích fact qua từng turn của dataset thì câu "Mình không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer." cho ra `{'location': 'MLOps'}` và không có `profession`.
- *Nguyên nhân 1*: regex chức danh tiếng Anh gom các từ ASCII đứng trước, nên "sang" (tiếng Việt không dấu) bị gộp thành "sang MLOps engineer". Từ ngay trước cụm khi đó là "chuyển", không phải tín hiệu nghề.
- *Nguyên nhân 2*: nhánh địa danh dự phòng nhận "chuyển sang" + cụm viết hoa.
- *Sửa*: thêm stoplist từ không dấu (`sang`, `qua`, `va`…) cho tiền tố chức danh; bỏ "chuyển sang" khỏi nhánh địa danh dự phòng; yêu cầu tín hiệu nghề đứng ngay trước chức danh. Thay đổi cuối cũng sửa luôn "đây là phần sinh viên học được" bị nhận thành nghề.
- *Kiểm lại*: chạy lại bộ trích cho ra `{'profession': 'MLOps engineer'}`, và ca "chuyển sang QA lead engineer" được khoá trong test số 5.

Các lỗi khác cũng tìm được trong quá trình làm:

- "giải thích" bị bắt như từ "thích", khiến "benchmark" thành sở thích.
- "markdown" trong câu không nói về cách trả lời ghi đè "bullet".
- Câu hỏi "nơi mình đang sống là gì?" không được nhận là hỏi nơi ở. Lỗi này làm `test_advanced_recalls_after_instance_restart` fail; sửa regex truy vấn rồi chạy lại thì pass.
- Bộ thử 37 cách diễn đạt phát hiện thêm ba lỗi:
  - "chuyển từ Huế vào Sài Gòn" giữ Huế: động từ "chuyển" và hướng "vào" bị nơi cũ chen giữa. Đã thêm mẫu "chuyển … vào/ra/về/đến".
  - "Đùa thôi chứ làm CEO" lưu CEO: câu đùa và nghề nằm ở hai mệnh đề khác nhau. Giờ trong câu có nói đùa, nghề chỉ được nhận ở mệnh đề có "nghề/vẫn/thực ra".
  - "Mình có một con chó" không được nhận là thú cưng. Đã thêm mẫu "có + tên loài vật".
- Cũng từ bộ thử đó, thêm "quê" và "nghỉ làm" vào nhóm phủ định.
- Khi làm bonus: lúc đầu bước dọn decay (B2) xoá luôn fact *vừa ghi* có confidence thấp (0.15 < 0.3). Vì vậy phép đối chứng B1 "không có ngưỡng" cho ra MISSING thay vì WRONG: B2 đã che lỗi mà B1 cần chứng minh. Đã sửa: `forget_decayed` chỉ xoá fact thật sự đã cũ (`seen < today`), và phép đối chứng B1 chạy với `decay_enabled=False` để cô lập tác dụng.

## Bonus và tự đánh giá

Làm **B1** (confidence threshold) và **B2** (memory decay). Không làm B3 (live mode) vì cần API key và chi phí gọi model; `_maybe_build_langchain_agent` vẫn để trống.

Bằng chứng nằm trong log riêng:

- [`lab/results/bonus.txt`](../../lab/results/bonus.txt): `python lab/src/benchmark.py --bonus`, xác định, chạy 2 lần giống nhau từng byte;
- [`lab/results/pytest-bonus.txt`](../../lab/results/pytest-bonus.txt): 6 test trong [`test_bonus.py`](../../lab/tests/student/test_bonus.py).

Phần bonus không dùng mạng nên không có secret.

### B1 — Confidence threshold

**Cách làm.**

- `extract_profile_candidates` trả mỗi fact kèm độ tin cậy, tính bằng `score_confidence`: lấy base của mẫu câu, trừ 0.35 nếu có rào đón ("hình như", "có lẽ", "chắc là"…), trừ 0.40 nếu là kế hoạch tương lai ("sẽ", "sắp", "năm sau", "có thể"…), và cộng 0.05 nếu có nhấn mạnh ("đính chính", "cập nhật", "thực ra").
- Base của mẫu câu:
  - "mình tên là X": 0.95; "mình là X": 0.75;
  - "sống ở/tại X": 0.9; "ở X": 0.8;
  - "nghề … là X": 0.9; "làm X": 0.85;
  - "đồ uống yêu thích là X": 0.95; "vẫn uống X": 0.75.
- Với nơi ở và nghề, rào đón chỉ tính trong *mệnh đề* chứa thực thể. Vì vậy "Mình sống ở Huế, có lẽ năm sau sẽ chuyển ra Hà Nội" giữ Huế (0.9) và bỏ Hà Nội.
- `AdvancedAgent` chỉ ghi fact có confidence ≥ `config.confidence_threshold`. Giá trị này đọc từ `PROFILE_CONFIDENCE_THRESHOLD`, mặc định 0.7. Fact bị bỏ được báo lại trong câu trả lời ("Chưa lưu vì chưa chắc chắn: …") và trong key `low_confidence` của kết quả.
- Summary của compact dùng cùng ngưỡng này.
- Không có fact nào trong hai dataset dưới 0.7, nên bảng benchmark chính không đổi.

**Đối chứng trước/sau.** Cùng 8 ca ngoài dataset; dạy xong thì tạo instance mới và hỏi ở thread mới. WRONG = khẳng định fact chưa chắc chắn; MISSING = mất fact đúng.

| Scenario              | threshold=0.0 (trước) | threshold=0.7 (mặc định) | threshold=0.9 |
|-----------------------|-----------------|-----------------|-----------------|
| hedged move           | WRONG           | OK              | OK              |
| planned job change    | WRONG           | OK              | MISSING         |
| unsure drink          | WRONG           | OK              | OK              |
| unsure nickname       | WRONG           | OK              | OK              |
| emphasised correction | OK              | OK              | OK              |
| explicit name         | OK              | OK              | OK              |
| self-intro name       | OK              | OK              | MISSING         |
| habit drink           | OK              | OK              | MISSING         |
| **correct**           | **4/8**         | **8/8**         | **5/8**         |

Recall của Advanced trên hai dataset chính: 1.000 / 1.000 ở ngưỡng 0.0 và 0.7. Ở ngưỡng 0.9 chỉ còn 0.500 (Standard) và 0.667 (Stress), vì các câu "Mình ở Đà Nẵng" (0.8) và "đang làm backend engineer" (0.85) bị chặn.

Kết luận:

- Không có ngưỡng thì câu rào đón ghi đè fact thật.
- Ngưỡng quá chặt thì mất fact đúng nói theo kiểu gián tiếp.
- 0.7 là điểm cân bằng *trên các ca này*.
- Giới hạn: confidence là heuristic theo từ khoá, không phải xác suất đã hiệu chỉnh. Câu rào đón không có từ trong danh sách vẫn được 0.9.

### B2 — Memory decay có kiểm soát

**Cách làm.**

- Mỗi dòng User.md lưu `conf`, `hits` (số lần nhắc) và `seen` (ngày nhắc cuối).
- Độ tin cậy hiện tại = `conf × 0.5^(tuổi / half-life hiệu dụng)`, với half-life hiệu dụng = half-life của field × min(4, 1 + 0.5 × (hits − 1)). Nhắc càng nhiều lần thì quên càng chậm.
- Half-life theo field:
  - tên: không decay;
  - nơi ở, nghề, thú cưng: 730 ngày;
  - style, đồ uống, món ăn: 365 ngày;
  - interests: 240 ngày.
- Fact đi qua ba trạng thái:
  1. *active* (≥ ngưỡng 0.7): khẳng định;
  2. *stale*: không khẳng định, mà hỏi "lần cuối bạn nói là X … còn đúng không?";
  3. dưới 0.3: `forget_decayed` xoá khỏi User.md, nên memory growth giảm.
- Nhắc lại cùng giá trị là củng cố (hits + 1, cập nhật `seen`). Đính chính sang giá trị khác thì bắt đầu lại từ hits = 1.
- Đồng hồ `AdvancedAgent.today` thay được trong test, nên kết quả xác định. Trong benchmark mọi thứ xảy ra trong cùng một ngày, nên decay không ảnh hưởng bảng chính.

**Đối chứng theo thời gian và tần suất.** User "once" nói mỗi fact một lần ở ngày 0. User "reinforced" nhắc thêm interest Rust ở ngày 20 và 40. Thứ tự field: tên, nơi ở, nghề, đồ uống, interests. A = khẳng định, S = hỏi xác nhận, - = đã quên.

| Ngày | once | reinforced | once: User.md bytes |
|---:|---|---|---:|
| 0 | A A A A A | A A A A A | 455 |
| 60 | A A A A **S** | A A A A **A** | 455 |
| 200 | A A A S S | A A A S S | 455 |
| 300 | A S S S S | A S S S S | 455 |
| 400 | A S S S **-** | A S S S **S** | 364 |
| 700 | A S S - - | A S S - S | 266 |
| 1200 | A - - - - | A - - - - | 76 |

Nếu không có decay (`decay_enabled=False`), mọi dòng đều là "A A A A A" mãi mãi.

**Tác động lên recall và rủi ro.**

- *Lợi ích*: decay giảm nguy cơ khẳng định fact đã cũ, như một địa chỉ hay nghề từ 3 năm trước mà user không còn xác nhận. Nó cũng giữ User.md và prompt không phình mãi.
- *Rủi ro*: quên một fact vẫn còn đúng nhưng ít được nhắc. Ví dụ nơi ở thật sự không đổi nhưng user không nói lại trong 3 năm thì bị xoá; "asserted" của user "once" rơi từ 1.0 xuống 0.2.
- *Cách giảm rủi ro*:
  - có bậc *stale*: hỏi xác nhận trước khi xoá, khoảng 900 ngày cho nơi ở;
  - half-life dài cho fact ổn định, tên không decay;
  - nhắc lại thì quên chậm hơn (bảng cho thấy interest nhắc 3 lần giữ trạng thái active tới khoảng ngày 132 so với ngày 46).
- *Giới hạn*: decay tính theo cả field nên interests decay chung, không theo từng mục. Half-life là con số chọn tay, chưa được hiệu chỉnh bằng dữ liệu thật.

**Test bonus** ([`test_bonus.py`](../../lab/tests/student/test_bonus.py)):

- B1:
  - thứ tự confidence: rõ ràng > gián tiếp > rào đón;
  - đối chứng ngưỡng 0.0 / 0.7 trên cùng hội thoại;
  - ngưỡng đọc từ `PROFILE_CONFIDENCE_THRESHOLD`.
- B2:
  - decay theo ngày với đồng hồ cố định (30/60/400/1500);
  - củng cố theo tần suất và xác nhận lại fact stale;
  - cùng ngày thì không decay; tắt decay thì vẫn khẳng định; dòng viết tay không decay.
- Ba lỗi cố ý đều bị bắt: bỏ qua ngưỡng, tắt decay, bỏ củng cố.

Tự chấm (ước lượng, TA quyết định điểm cuối):

| Mã | Điểm tự chấm | Ghi chú |
|---|---:|---|
| C1 | 5/5 | Estimator dùng chung, 0 cho chuỗi rỗng |
| C2 | 10/10 | CRUD, edit một lần, chặn path, tách user kể cả khác hoa/thường |
| C3 | 15/15 | Kế thừa summary, giữ recent, counter theo thread, giảm 59.7% prompt ở Stress |
| C4 | 10/10 | Nhớ cùng thread, quên thread mới, không tạo User.md |
| C5 | 15/15 | Đọc lại sau instance mới; prompt gồm profile + summary + recent |
| C6 | 9/10 | Đúng các ca trong đề và ca ngoài dataset, nhưng rule-based nên cách diễn đạt lạ có thể lọt |
| C7 | 10/10 | Đủ 6 cột, công thức và phạm vi đo ghi rõ |
| C8 | 10/10 | Test spy pass, recall thread riêng, state tạm, hai lần chạy giống nhau |
| C9 | 5/5 | 4 test + 1 test bổ sung, đã kiểm bằng lỗi cố ý |
| C10 | 9/10 | Đủ mục; còn thiếu hash commit cuối |
| **Tổng** | **98/100** | |

| Bonus | Điểm tự chấm | Ghi chú |
|---|---:|---|
| B1 | 3/3 | Có ca thấp/cao, đối chứng 0.0/0.7/0.9 trên ca riêng và trên dataset, ngưỡng đọc từ config/env |
| B2 | 3/3 | Test thời gian và tần suất xác định, có bậc stale, phân tích tác động recall và nguy cơ quên fact đúng |
| B3 | 0/4 | Không làm |
| **Tổng bonus** | **6/10** | Ghi riêng, không bù phần bắt buộc |

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code (model Claude Opus 5.5) trong Claude desktop app. AI đã đọc đề, viết code cho `memory_store.py`, `agent_baseline.py`, `agent_advanced.py`, `benchmark.py` (gồm phần bonus B1/B2 và `--bonus`), viết các test cá nhân và `test_bonus.py`, chạy test/benchmark, lưu log và soạn nháp báo cáo này.
- **Cách kiểm chứng:**
  - toàn bộ autograder và test cá nhân chạy thật (log trong `lab/results/`);
  - chạy bộ trích fact qua từng turn của cả hai dataset và đọc kết quả;
  - đọc từng câu trả lời recall cùng nội dung User.md và summary cuối;
  - chạy benchmark hai lần rồi `diff`;
  - kiểm test cá nhân bằng 7 lỗi cố ý, và test bonus bằng 3 lỗi cố ý;
  - chạy `benchmark.py --bonus` hai lần rồi `diff`;
  - chạy bộ thử 37 cách diễn đạt ngoài dataset qua instance mới, thread mới;
  - `check_frozen.py` báo 39/39 file khoá khớp.
  - Học viên cần đọc lại và tự giải thích được từng hàm trước khi nộp.
- **Tài liệu tham khảo:** đề bài trong repo (`docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/CHECKPOINTS.md`), helper `lab/src/vi_text.py`. Không dùng nguồn ngoài.
- **Khó khăn và quyết định:**
  - Khó nhất là phân biệt fact thật với đính chính, nhiễu và câu hỏi trong tiếng Việt khi không có LLM. Mình chọn xét theo mệnh đề, cộng tín hiệu ngay trước thực thể, thay vì từ khoá trên cả câu: "giờ mình đang ở Huế chứ không còn ở Đà Nẵng" có hai địa danh với hai vai trò ngược nhau.
  - Style trả lời phải gộp chứ không ghi đè, nếu không "giữ câu trả lời gọn" sẽ xoá "ngắn gọn" đã biết.
  - Không nén thì tốn prompt, nén quá tay thì mất fact. Mình tách fact (giữ vĩnh viễn trong summary) khỏi notes (giới hạn 6).
