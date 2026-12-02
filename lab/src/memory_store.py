from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

PROFILE_FILENAME = "User.md"
PROFILE_HEADER = "# User.md\n\n"

# Giới hạn để hồ sơ/summary không phình vô hạn.
MAX_INTERESTS = 6
MAX_STYLE_CONTENT_TRAITS = 4
# Field là tập đặc điểm (gộp), các field còn lại là fact đơn (giá trị mới thay giá trị cũ).
SET_FIELDS = frozenset({"response_style", "interests"})

# ---- Bonus B1: confidence -------------------------------------------------------------
# Mỗi fact trích ra có độ tin cậy = độ mạnh của mẫu câu (bảng base ở phần trích fact)
# trừ đi khi người dùng nói rào đón/kế hoạch tương lai, cộng nhẹ khi nhấn mạnh/đính chính.
HEDGE_PENALTY = 0.35  # "hình như", "có lẽ", "chắc là", "không chắc"...
FUTURE_PENALTY = 0.40  # "sẽ", "sắp", "dự định", "năm sau"... (chưa phải sự thật hiện tại)
EMPHASIS_BONUS = 0.05  # "chắc chắn", "đính chính", "cập nhật", "thực ra"
STYLE_CONFIDENCE = 0.85  # yêu cầu style là chỉ dẫn trực tiếp, không trừ điểm rào đón
INTEREST_CONFIDENCE = 0.80

# ---- Bonus B2: decay -----------------------------------------------------------------
# Độ tin cậy hiện tại = confidence * 0.5 ** (số ngày từ lần nhắc cuối / half-life hiệu dụng).
# Half-life hiệu dụng = half-life của field * min(4, 1 + 0.5 * (hits - 1)): nhắc càng nhiều
# lần càng lâu quên. Tên không decay (đổi tên hiếm, quên tên rất đắt).
FIELD_HALF_LIFE_DAYS: dict[str, float | None] = {
    "name": None,
    "location": 730,
    "profession": 730,
    "pet": 730,
    "response_style": 365,
    "favorite_drink": 365,
    "favorite_food": 365,
    "interests": 240,
}
DEFAULT_HALF_LIFE_DAYS = 365
REINFORCEMENT_STEP = 0.5
MAX_REINFORCEMENT = 4.0
# Dưới ngưỡng confidence -> "stale" (hỏi lại thay vì khẳng định); dưới mức này -> xoá khỏi User.md.
DECAY_DROP_BELOW = 0.30


# --------------------------------------------------------------------------------------
# Estimator (CP1)
# --------------------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token dùng chung cho cả hai agent và benchmark.

    - Chuẩn hoá NFC + gộp khoảng trắng để cùng nội dung luôn cho cùng một số.
    - Chuỗi rỗng / chỉ có khoảng trắng -> 0.
    - Còn lại: ceil(số ký tự / 4), tối thiểu 1 (xấp xỉ quen thuộc ~4 ký tự/token).

    Đây là ước lượng xác định, không phải tokenizer thật của provider: tiếng Việt có dấu
    thường tốn nhiều token BPE hơn con số này, nhưng mọi phép so sánh trong lab đều dùng
    cùng một hàm nên vẫn công bằng giữa hai agent.
    """

    cleaned = normalize_text(text or "")
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


# --------------------------------------------------------------------------------------
# Persistent profile: User.md (CP1)
# --------------------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul"} | {f"com{i}" for i in range(1, 10)} | {f"lpt{i}" for i in range(1, 10)}
_FACT_LINE = re.compile(r"^- ([a-z_]+)(?: \([^)\n]*\))?: (.*)$", re.MULTILINE)


def _user_slug(user_id: str) -> str:
    """Đổi user id thành tên thư mục an toàn, không trùng giữa hai user khác nhau.

    - ID "đẹp" (chữ thường ASCII, số, `_`, `-`) giữ nguyên để dễ đọc: `dungct` -> `dungct`.
    - ID còn lại (có `/`, `\\`, `..`, `:`, chữ hoa, dấu tiếng Việt, tên thiết bị Windows...)
      thành `<slug-ascii>.<sha256[:12]>`. Dấu `.` không có trong ID "đẹp" nên hai nhánh
      không thể đụng nhau; hash giữ cho `UserA` và `usera` không dùng chung file trên
      hệ thống file không phân biệt hoa thường.
    """

    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    raw = unicodedata.normalize("NFC", user_id)
    if _SAFE_USER_ID.fullmatch(raw) and raw not in _WINDOWS_RESERVED:
        return raw
    folded = raw.replace("đ", "d").replace("Đ", "D")
    ascii_text = unicodedata.normalize("NFKD", folded).encode("ascii", "ignore").decode("ascii").lower()
    readable = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")[:40] or "user"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{readable}.{digest}"


_META = re.compile(r"\s*<!--(.*?)-->\s*$")
_META_ANYWHERE = re.compile(r"[ \t]*<!--.*?-->")


@dataclass
class FactRecord:
    """Một fact trong User.md cùng metadata cho bonus B1/B2.

    Metadata nằm trong comment HTML cuối dòng (không hiện khi render markdown, không đưa vào
    prompt): `<!-- conf=0.90 hits=2 seen=2026-12-02 -->`. Dòng viết tay không có metadata
    được coi là conf=1.0 và không decay.
    """

    value: str
    confidence: float = 1.0
    hits: int = 1
    seen: date | None = None

    def meta(self) -> str:
        seen = self.seen.isoformat() if self.seen else "-"
        return f"<!-- conf={self.confidence:.2f} hits={self.hits} seen={seen} -->"


def _parse_record(raw: str) -> FactRecord:
    match = _META.search(raw)
    record = FactRecord((raw[: match.start()] if match else raw).strip())
    if match:
        for pair in match.group(1).split():
            key, _, value = pair.partition("=")
            try:
                if key == "conf":
                    record.confidence = float(value)
                elif key == "hits":
                    record.hits = max(1, int(value))
                elif key == "seen" and value != "-":
                    record.seen = date.fromisoformat(value)
            except ValueError:
                continue
    return record


def parse_profile_records(text: str) -> dict[str, FactRecord]:
    """Đọc các dòng `- field (Nhãn): giá trị <!-- metadata -->` trong User.md."""

    records: dict[str, FactRecord] = {}
    for match in _FACT_LINE.finditer(text or ""):
        record = _parse_record(match.group(2))
        if record.value:
            records[match.group(1)] = record
    return records


def parse_profile_facts(text: str) -> dict[str, str]:
    """Đọc các dòng `- field (Nhãn): giá trị` trong User.md thành dict (bỏ metadata)."""

    return {key: record.value for key, record in parse_profile_records(text).items()}


def strip_profile_metadata(text: str) -> str:
    """Phần User.md thực sự đưa vào prompt: bỏ comment metadata dành cho bộ nhớ."""

    return _META_ANYWHERE.sub("", text or "")


def effective_confidence(key: str, record: FactRecord, today: date | None) -> float:
    """B2: độ tin cậy sau decay theo thời gian và tần suất nhắc lại."""

    half_life = FIELD_HALF_LIFE_DAYS.get(key, DEFAULT_HALF_LIFE_DAYS)
    if record.seen is None or today is None or half_life is None:
        return record.confidence
    age_days = max(0, (today - record.seen).days)
    boost = min(MAX_REINFORCEMENT, 1 + REINFORCEMENT_STEP * (record.hits - 1))
    return record.confidence * 0.5 ** (age_days / (half_life * boost))


def days_until_below(key: str, confidence: float, hits: int, level: float) -> float | None:
    """Số ngày không được nhắc lại trước khi độ tin cậy rơi xuống dưới `level` (None = không bao giờ)."""

    half_life = FIELD_HALF_LIFE_DAYS.get(key, DEFAULT_HALF_LIFE_DAYS)
    if half_life is None or confidence < level:
        return None if half_life is None else 0.0
    boost = min(MAX_REINFORCEMENT, 1 + REINFORCEMENT_STEP * (hits - 1))
    return half_life * boost * math.log2(confidence / level)


def _render_fact_line(key: str, record: FactRecord) -> str:
    label = PROFILE_FIELDS.get(key)
    head = f"- {key} ({label})" if label else f"- {key}"
    return f"{head}: {record.value} {record.meta()}"


def _find_fact_line(text: str, key: str) -> str | None:
    match = re.search(rf"^- {re.escape(key)}(?: \([^)\n]*\))?: .*$", text or "", re.MULTILINE)
    return match.group(0) if match else None


def _clean_value(value: object) -> str:
    return normalize_text(str(value or "")).replace("\n", " ")


@dataclass
class UserProfileStore:
    """Lưu hồ sơ bền vững: mỗi user một file `<root_dir>/<slug>/User.md`.

    Định dạng là markdown dễ đọc, mỗi fact hiện hành một dòng (comment cuối dòng là metadata
    cho bonus B1/B2, không đưa vào prompt):

        # User.md

        - name (Tên): Lan Anh <!-- conf=0.95 hits=1 seen=2026-12-02 -->
        - location (Nơi ở hiện tại): Huế <!-- conf=0.90 hits=2 seen=2026-12-02 -->

    Khi có đính chính, `upsert_facts` dùng `edit_text` để thay đúng dòng cũ, nên file chỉ
    giữ giá trị mới nhất (fact hết hiệu lực không còn nằm trong hồ sơ để bị trả lời nhầm).
    """

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        root = self.root_dir
        path = root / _user_slug(user_id) / PROFILE_FILENAME
        try:
            path.resolve().relative_to(root.resolve())
        except ValueError as exc:  # phòng thủ thêm: slug đã an toàn nhưng vẫn kiểm tra lại
            raise ValueError(f"unsafe user id: {user_id!r}") from exc
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.is_file():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes UTF-8 (không đổi newline theo OS) qua file tạm rồi replace để không để lại
        # file ghi dở nếu tiến trình dừng giữa chừng.
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_bytes(str(content).encode("utf-8"))
        tmp_path.replace(path)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0

    # ---- helpers dùng bởi AdvancedAgent ----

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile_facts(self.read_text(user_id))

    def records(self, user_id: str) -> dict[str, FactRecord]:
        return parse_profile_records(self.read_text(user_id))

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        confidences: dict[str, float] | None = None,
        today: date | None = None,
    ) -> dict[str, str]:
        """Gộp fact mới vào User.md; trả về các field có giá trị thay đổi.

        - Field chưa có: nối thêm một dòng.
        - Field đã có: `merge_fact_value` quyết định giá trị mới (thay thế cho fact đơn như
          nơi ở/nghề; gộp có giới hạn cho style và interests), rồi `edit_text` thay đúng dòng cũ.
        - B2: nhắc lại cùng giá trị (hoặc gộp thêm vào style/interests) là "củng cố": hits + 1,
          cập nhật ngày `seen`, giữ confidence cao hơn. Đính chính sang giá trị khác thì đếm lại
          từ hits = 1 với confidence của lần nói mới.
        """

        clean = {key: _clean_value(value) for key, value in (updates or {}).items() if key and _clean_value(value)}
        if not clean:
            return {}
        today = today or date.today()
        changed: dict[str, str] = {}
        for key, value in clean.items():
            text = self.read_text(user_id)
            old = parse_profile_records(text).get(key)
            confidence = float((confidences or {}).get(key, 1.0))
            merged = merge_fact_value(key, old.value if old else "", value)
            if not merged:
                continue
            if old and (merged == old.value or key in SET_FIELDS):
                record = FactRecord(merged, max(old.confidence, confidence), old.hits + 1, today)
            else:
                record = FactRecord(merged, confidence, 1, today)
            new_line = _render_fact_line(key, record)
            old_line = _find_fact_line(text, key)
            if old_line == new_line:
                continue
            if old_line is not None:
                self.edit_text(user_id, old_line, new_line)
            else:
                base = text or PROFILE_HEADER
                if not base.endswith("\n"):
                    base += "\n"
                self.write_text(user_id, base + new_line + "\n")
            if not old or merged != old.value:
                changed[key] = merged
        return changed

    def active_facts(
        self, user_id: str, today: date | None = None, threshold: float = 0.0, decay: bool = True
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Chia fact thành (active, stale) theo độ tin cậy hiện tại so với ngưỡng.

        Active: được khẳng định trong câu trả lời. Stale: đã cũ/không chắc nên agent hỏi lại
        thay vì khẳng định (B2), hoặc không đạt ngưỡng hiện hành (B1).
        """

        active: dict[str, str] = {}
        stale: dict[str, str] = {}
        for key, record in self.records(user_id).items():
            score = effective_confidence(key, record, today) if decay else record.confidence
            (active if score >= threshold else stale)[key] = record.value
        return active, stale

    def forget_decayed(self, user_id: str, today: date, drop_below: float = DECAY_DROP_BELOW) -> list[str]:
        """B2: xoá khỏi User.md các fact đã decay dưới `drop_below`; trả về các field bị xoá.

        Chỉ xoá fact thật sự đã cũ (seen < today): fact vừa ghi không bị "quên" ngay chỉ vì
        confidence ban đầu thấp — việc chặn fact thấp là của ngưỡng B1, không phải decay.
        """

        removed: list[str] = []
        text = self.read_text(user_id)
        for key, record in parse_profile_records(text).items():
            if record.seen is None or record.seen >= today:
                continue
            if effective_confidence(key, record, today) >= drop_below:
                continue
            line = _find_fact_line(text, key)
            if line is not None and (self.edit_text(user_id, line + "\n", "") or self.edit_text(user_id, line, "")):
                removed.append(key)
                text = self.read_text(user_id)
        return removed


# --------------------------------------------------------------------------------------
# Fact extraction (CP1)
# --------------------------------------------------------------------------------------

_QUESTION_END_WORDS = {"không", "chưa", "gì", "nào", "đâu", "ai", "sao", "hả", "nhỉ", "à"}
_QUESTION_PHRASES = re.compile(
    r"(?<!\w)(?:là gì|làm gì|ở đâu|con gì|món gì|là ai|thế nào|ra sao|bao nhiêu|phải không|hay không|được không)(?!\w)",
    re.IGNORECASE,
)
_CONDITIONAL_START = re.compile(r"^(?:nếu|giả sử|giả như|lỡ như|biết đâu)(?!\w)", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"\s*[,;:]\s*|\s+(?:chứ|nhưng|dù|mặc dù|tuy nhiên|song)\s+", re.IGNORECASE)
_QUESTION_VALUES = {"gì", "nào", "đâu", "ai", "chi", "sao"}

# Phủ định / mốc thời gian cũ xuất hiện TRƯỚC thực thể trong cùng mệnh đề.
_NEG_BEFORE = re.compile(
    r"(?<!\w)(?:không còn|không phải|không sống|không ở|không làm|chẳng còn|đừng|thôi|trước đây|trước đó|"
    r"lúc đầu|ban đầu|hồi trước|từng|(?<!như )cũ|nghỉ làm|nghỉ việc|bỏ nghề|quê)(?!\w)",
    re.IGNORECASE,
)
_NEG_IMMEDIATE = re.compile(r"(?<!\w)(?:từ|khỏi|rời|ngoài)\s*$", re.IGNORECASE)
_NEG_AFTER = re.compile(r"(?<!\w)(?:(?<!như )cũ|trước đây|trước kia|ngày xưa)(?!\w)", re.IGNORECASE)
_JOKE = re.compile(r"(?<!\w)(?:đùa|giỡn)(?!\w)", re.IGNORECASE)
# Trong câu có nói đùa, nghề chỉ được nhận ở mệnh đề khẳng định lại rõ ràng
# ("..., nghề của mình vẫn là backend engineer"), không nhận "đùa thôi chứ làm CEO thì mệt".
_JOKE_REAFFIRM = re.compile(r"(?<!\w)(?:nghề|vẫn|thật ra|thực ra|thực sự)(?!\w)", re.IGNORECASE)
_LOCATION_NOISE = re.compile(
    r"(?<!\w)(?:đùa|giỡn|chỉ là nơi|đi họp|ra họp|bay ra|bay vào|họp|công tác|du lịch|đi chơi|đi biển|ghé|"
    r"nghỉ dưỡng|quá cảnh)(?!\w)",
    re.IGNORECASE,
)
# Chủ ngữ là người khác ("bạn mình", "vợ mình", "anh ấy"...): không phải fact của user.
_THIRD_PERSON = re.compile(
    r"(?<!\w)(?:(?:bạn|vợ|chồng|sếp|mẹ|bố|ba|má|anh|chị|em|con|cô|chú|đồng nghiệp|người yêu|gia đình) "
    r"(?:mình|tôi|tớ|em)|anh ấy|chị ấy|cô ấy|ông ấy|bà ấy|họ)(?!\w)",
    re.IGNORECASE,
)
_LOCATION_CUE = re.compile(
    r"(?:(?<!\w)ở|(?<!\w)sống|(?<!\w)tại|(?<!\w)chuyển(?: nhà)?(?: sang| đến| tới| về| ra| vào)?(?: sống)?(?: ở| tại)?|"
    r"(?<!\w)dọn(?: nhà)?(?: về| đến| tới| sang)|(?<!\w)sang|"
    # "chuyển từ Huế vào Sài Gòn": động từ di chuyển và hướng đi bị tách bởi nơi cũ
    r"(?<!\w)(?:chuyển|dọn)(?: nhà)?(?:\s+\S+){1,4}?\s+(?:đến|tới|về|ra|vào)|"
    r"nơi ở(?: hiện tại| hiện giờ| bây giờ| mới)?(?: của (?:mình|tôi|em|tớ))?(?: vẫn| thì)?(?: là|:)?)\s*$",
    re.IGNORECASE,
)
# Địa danh ngoài danh sách `vi_text`: chỉ nhận sau cụm cư trú rõ ràng. Không dùng "chuyển sang"
# vì cụm này hay đi với nghề ("chuyển sang MLOps engineer").
_LOCATION_FALLBACK = re.compile(
    r"(?<!\w)(?:sống ở|sống tại|chuyển(?: nhà)? (?:đến|tới|về)(?: sống)?(?: ở)?|dọn(?: nhà)? (?:về|đến|tới|sang))\s+",
    re.IGNORECASE,
)

_ROLE_HEADS_EN = (
    "engineer|developer|dev|programmer|manager|scientist|analyst|designer|architect|researcher|consultant|"
    "intern|tester|specialist|administrator|admin|officer|director|founder|owner|lecturer|teacher|ceo|cto|cfo"
)
_ROLE_EN = re.compile(rf"(?<![\w+#./-])((?:[A-Za-z0-9+#./-]+\s+){{0,3}})(?:{_ROLE_HEADS_EN})(?![\w-])", re.IGNORECASE)
_ROLE_VI = re.compile(
    r"(?<!\w)(?:kỹ sư|kĩ sư|lập trình viên|giáo viên|giảng viên|bác sĩ|y tá|dược sĩ|sinh viên|học sinh|"
    r"nhà nghiên cứu|nhà thiết kế|kế toán|luật sư|kiến trúc sư|nhân viên|trưởng nhóm|thực tập sinh|chuyên viên|"
    r"giám đốc|nhà báo|phóng viên)"
    r"(?:\s+(?!(?:cho|ở|tại|và|của|nữa|nhé|rồi|với|trong|thì|là|mà)(?!\w))[^\s,.;!?]+){0,2}",
    re.IGNORECASE,
)
# Từ ASCII đứng trước chức danh nhưng không thuộc chức danh (kể cả tiếng Việt không dấu
# như "sang" trong "chuyển sang MLOps engineer").
_ROLE_PREFIX_STOP = {"a", "an", "the", "as", "i", "am", "is", "my", "la", "lam", "sang", "qua", "va", "cho", "voi", "nghe"}
_ROLE_CUE_WORDS = {"làm", "là", "nghề", "sang", "thành", "qua", "job", "role"}
_ROLE_CUE_FILLERS = {"một", "vẫn", "đang", "hiện", "giờ", "chính", "đã"}

_NAME_PREFIX = re.compile(
    r"(?<!\w)(?:(?:mình|tôi|em|tớ) tên(?: là|:)?|tên (?:của )?(?:mình|tôi|em|tớ) là|"
    r"tên mới (?:của (?:mình|tôi|em|tớ) )?là|đổi tên thành|(?:cứ |hãy )?gọi (?:mình|tôi|em|tớ) là)\s+",
    re.IGNORECASE,
)
_SELF_INTRO = re.compile(r"(?<!\w)(?:mình|tôi|em|tớ) là\s+", re.IGNORECASE)
_POSSESSOR_BEFORE = re.compile(
    r"(?<!\w)(?:bạn|vợ|chồng|sếp|mẹ|bố|ba|má|anh|chị|em|con|cô|chú|người yêu|đồng nghiệp|gia đình)\s+$",
    re.IGNORECASE,
)

_DRINK_PATTERNS = (
    re.compile(
        r"đồ uống (?:yêu thích|ưa thích|ruột|khoái khẩu)(?: nhất)?(?: của (?:mình|tôi|em|tớ))?(?: (?:vẫn |hiện )?là|:)\s+",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)(?:mình|tôi|em|tớ) (?:(?:rất |cực |vẫn |hay |thường )?(?:thích|mê|nghiện) uống|"
        r"(?:vẫn |hay |thường |chỉ |luôn )?uống)\s+",
        re.IGNORECASE,
    ),
)
_FOOD_PATTERNS = (
    re.compile(
        r"món (?:ăn )?(?:yêu thích|ưa thích|ruột|khoái khẩu|tủ)(?: nhất)?(?: của (?:mình|tôi|em|tớ))?(?: (?:vẫn |hiện )?là|:)\s+",
        re.IGNORECASE,
    ),
    re.compile(r"(?<!\w)(?:mình|tôi|em|tớ) (?:rất |cực |vẫn |hay |thường )?(?:thích|mê|nghiện) ăn\s+", re.IGNORECASE),
)
_PET_PATTERNS = (
    re.compile(
        r"(?<!\w)(?:mình|tôi|em|tớ|nhà mình|nhà tôi) (?:đang |có |vẫn )?nuôi\s+"
        r"(?:(?:một|1|hai|2|ba|3) )?(?:(?:bé|con|chú|em|cô|bạn) )?",
        re.IGNORECASE,
    ),
    # "Mình có một con chó tên Lu": chỉ nhận khi ngay sau là tên loài vật, tránh "có một con dao".
    re.compile(
        r"(?<!\w)(?:mình|tôi|em|tớ|nhà mình|nhà tôi) (?:có|đang có|vẫn có) "
        r"(?:(?:một|1|hai|2|ba|3) )?(?:(?:bé|con|chú|em|cô) )?"
        r"(?=(?:chó|mèo|cún|corgi|poodle|husky|shiba|alaska|hamster|thỏ|rùa|vẹt|chim|cá)(?!\w))",
        re.IGNORECASE,
    ),
)
# B1: độ tin cậy gốc theo từng mẫu (mẫu đầu: câu khai báo rõ ràng; mẫu sau: thói quen/gián tiếp).
_DRINK_BASES = (0.95, 0.75)
_FOOD_BASES = (0.95, 0.75)
_PET_BASES = (0.90, 0.80)
_STRONG_LOCATION_CUE = re.compile(r"(?<!\w)(?:sống|nơi ở|chuyển|dọn|tại)(?!\w)", re.IGNORECASE)
_STRONG_ROLE_CUE = re.compile(r"(?<!\w)(?:nghề|công việc|vị trí)(?!\w)", re.IGNORECASE)
_HEDGE = re.compile(
    r"(?<!\w)(?:hình như|có lẽ|chắc là|không chắc|chưa chắc|đoán là|nghĩ là|có khi|có vẻ|biết đâu|không nhớ rõ)(?!\w)",
    re.IGNORECASE,
)
_FUTURE = re.compile(
    r"(?<!\w)(?:sắp|sẽ|dự định|đang định|định chuyển|định đổi|định làm|đang tính|đang cân nhắc|có thể|"
    r"năm sau|năm tới|tháng sau|tháng tới)(?!\w)",
    re.IGNORECASE,
)
_EMPHASIS = re.compile(r"(?<!\w)(?:chắc chắn|đính chính|cập nhật|thực ra|thật ra)(?!\w)", re.IGNORECASE)
_VALUE_STOP = re.compile(
    r"[,.;!?…]|\s(?:nhưng|và|như|mỗi|vì|để|lúc|khi|vào|buổi|hơn|rồi|nữa|nhé|nha|đó)(?!\w)",
    re.IGNORECASE,
)

_STYLE_CONTEXT = re.compile(r"trả lời|giải thích|trình bày|phản hồi|style|văn phong|cách viết", re.IGNORECASE)
_SHORT_STYLES = ("ngắn gọn", "súc tích", "không lan man", "ngắn", "gọn")
_LONG_STYLES = ("chi tiết", "đầy đủ", "dài hơn", "kỹ hơn")
_LENGTH_RE = re.compile(r"(?<!\w)(ngắn gọn|súc tích|ngắn|gọn|chi tiết|đầy đủ|dài hơn|kỹ hơn|lan man)(?!\w)", re.IGNORECASE)
_FORMAT_NUM_RE = re.compile(r"(?<!\w)(\d+)\s*(bullet|gạch đầu dòng|ý chính)(?!\w)", re.IGNORECASE)
_FORMAT_RE = re.compile(r"(?<!\w)(bullet|gạch đầu dòng)(?!\w)", re.IGNORECASE)
_STYLE_CONTENT_RES = (
    re.compile(r"(?<!\w)ví dụ (?:thực tế|thực chiến|minh họa|minh hoạ|số liệu|cụ thể|code)(?!\w)", re.IGNORECASE),
    re.compile(r"(?<!\w)(?:so sánh )?trade-?off(?!\w)", re.IGNORECASE),
    re.compile(r"(?<!\w)rõ (?:ý|ràng)(?!\w)", re.IGNORECASE),
    re.compile(r"(?<!\w)có cấu trúc(?!\w)", re.IGNORECASE),
    re.compile(r"(?<!\w)định lượng(?!\w)", re.IGNORECASE),
)
_TRAIT_NEGATED = re.compile(r"(?<!\w)(?:không|đừng|bỏ|chẳng|tránh)\s+(?:\S+\s+)?$", re.IGNORECASE)

_INTEREST_CUE = re.compile(
    r"(?<!\w)(?:(?<!giải )thích(?! hợp)|quan tâm(?: nhiều)?(?: nhất)?(?: đến| tới| về)?|đam mê|đang học(?: thêm)?(?: về)?|"
    r"học thêm(?: về)?|nghiên cứu(?: về)?|tìm hiểu(?: về)?)\s+",
    re.IGNORECASE,
)
_INTEREST_NEGATED = re.compile(r"(?<!\w)(?:không|chẳng|chưa|hết)\s+(?:còn\s+)?$", re.IGNORECASE)
_INTEREST_STOP = re.compile(r"[.;!?]|\s(?:vì|để|khi|nếu|hơn|nhưng)(?!\w)", re.IGNORECASE)
_ITEM_SPLIT = re.compile(r"\s*,\s*|\s+(?:và|hoặc|với|cùng)\s+", re.IGNORECASE)
_ITEM_FILLER = re.compile(r"^(?:các|những|cả|nhiều|về|đến|tới|nhất|thêm|lắm)\s+", re.IGNORECASE)
_TECH_ACRONYMS = re.compile(r"(?<!\w)(?:AI|ML|LLMs?|NLP|RAG|SQL|API|MLOps|DevOps|IoT|GenAI)(?!\w)")
_TECH_WORDS = re.compile(
    r"(?<!\w)(?:python|java|javascript|typescript|rust|golang|kotlin|swift|c\+\+|c#|machine learning|deep learning|"
    r"data|database|backend|frontend|fullstack|web|mobile|cloud|kubernetes|docker|devops|mlops|agents?|llms?|chatbot|"
    r"pytorch|tensorflow|langchain|langgraph|react|node\.?js|evaluation|benchmark|memory|security|blockchain|"
    r"robotics|automation|microservices?|async|computer vision)(?!\w)",
    re.IGNORECASE,
)


def is_question(sentence: str) -> bool:
    """Câu hỏi không phải lời khẳng định, nên không được ghi thành fact."""

    text = normalize_text(sentence)
    if not text:
        return False
    if text.endswith("?"):
        return True
    words = text.rstrip(" .!…").split()
    # So khớp có phân biệt hoa thường: "startup AI." không phải câu hỏi "... ai".
    if words and words[-1] in _QUESTION_END_WORDS:
        return True
    return bool(_QUESTION_PHRASES.search(text))


def _is_question_value(value: str) -> bool:
    words = value.casefold().split()
    return not words or words[0] in _QUESTION_VALUES or words[-1] in _QUESTION_VALUES


def _clauses(sentence: str) -> list[str]:
    return [normalize_text(part) for part in _CLAUSE_SPLIT.split(sentence) if part and part.strip()]


def _capitalized_phrase(text: str, start: int, max_tokens: int = 4) -> tuple[str, int]:
    """Lấy cụm từ viết hoa liên tiếp bắt đầu từ `start` (tên người/địa danh)."""

    tokens: list[str] = []
    end = start
    for match in re.finditer(r"\S+", text[start:]):
        raw = match.group(0)
        core = raw.rstrip(",.;:!?…)\"'")
        if not core or not core[0].isupper():
            break
        tokens.append(core)
        end = start + match.start() + len(core)
        if core != raw or len(tokens) >= max_tokens:
            break
    return " ".join(tokens), end


def _short_value(text: str, max_words: int = 6) -> str:
    stop = _VALUE_STOP.search(text)
    value = text[: stop.start()] if stop else text
    return " ".join(value.split()[:max_words]).strip()


def _extract_name(sentence: str) -> tuple[str, float] | None:
    """Trả về (tên, độ tin cậy gốc): "mình tên là X" 0.95, "mình là X" 0.75 (gián tiếp hơn)."""

    for pattern, strict in ((_NAME_PREFIX, False), (_SELF_INTRO, True)):
        for match in pattern.finditer(sentence):
            if _POSSESSOR_BEFORE.search(sentence[: match.start()]):
                continue  # "bạn mình tên là..." là tên của người khác
            phrase, end = _capitalized_phrase(sentence, match.end())
            if not phrase:
                continue
            if strict:
                # "Mình là X" chỉ là tên khi X đứng cuối mệnh đề và không phải nghề/địa danh
                # ("Mình là MLOps engineer" bị loại vì sau "MLOps" còn chữ thường).
                rest = sentence[end:].lstrip()
                if rest and rest[0] not in ",.;!?…":
                    continue
                if find_known_locations(phrase) or _ROLE_EN.search(phrase):
                    continue
            return phrase, (0.75 if strict else 0.95)
    return None


def _entity_rejected(clause: str, start: int, end: int) -> bool:
    before, after = clause[:start], clause[end:]
    return bool(
        _NEG_BEFORE.search(before)
        or _NEG_IMMEDIATE.search(before)
        or _NEG_AFTER.search(after)
        or _THIRD_PERSON.search(before)
    )


def _extract_location(clause: str) -> tuple[str, float] | None:
    """Nơi ở hiện tại trong một mệnh đề; None nếu chỉ là nhắc tới/nơi cũ/nơi đi họp.

    Độ tin cậy gốc: 0.9 với "sống/tại/nơi ở/chuyển/dọn", 0.8 với "ở/sang" chung chung,
    0.75 với địa danh ngoài danh sách `vi_text`.
    """

    if _LOCATION_NOISE.search(clause):
        return None
    found = None
    candidates = find_known_locations(clause)
    for name, pos in candidates:
        end = pos + len(name)
        before = clause[:pos]
        if _entity_rejected(clause, pos, end) or not _LOCATION_CUE.search(before):
            continue
        found = (name, 0.9 if _STRONG_LOCATION_CUE.search(before[-30:]) else 0.8)
    if candidates:
        return found
    for match in _LOCATION_FALLBACK.finditer(clause):
        phrase, end = _capitalized_phrase(clause, match.end())
        if phrase and not _entity_rejected(clause, match.start(), end):
            found = (phrase, 0.75)
    return found


def _has_role_cue(before: str) -> bool:
    """Chức danh phải đứng ngay sau từ khẳng định nghề: "làm/là/nghề/sang/thành"
    (cho phép chen "một/vẫn/đang..."). Vì vậy "làm việc với product manager" hay
    "đây là phần sinh viên học" không bị coi là nghề của user."""

    words = re.findall(r"[\w-]+", before.casefold())
    while words and words[-1] in _ROLE_CUE_FILLERS:
        words.pop()
    if not words:
        return False
    return words[-1] in _ROLE_CUE_WORDS or " ".join(words[-2:]) in {"vị trí", "công việc"}


def _role_mentions(clause: str) -> list[tuple[int, int, str]]:
    mentions: list[tuple[int, int, str]] = []
    for match in _ROLE_EN.finditer(clause):
        words = match.group(0).split()
        while len(words) > 1 and words[0].casefold() in _ROLE_PREFIX_STOP:
            words.pop(0)
        phrase = " ".join(words)
        start = match.end() - len(phrase)
        mentions.append((start, match.end(), phrase))
    for match in _ROLE_VI.finditer(clause):
        mentions.append((match.start(), match.end(), match.group(0)))
    return sorted(mentions)


def _extract_profession(clause: str, sentence_has_joke: bool = False) -> tuple[str, float] | None:
    """Nghề hiện tại; độ tin cậy gốc 0.9 khi có "nghề/công việc/vị trí", 0.85 với "làm/là/sang"."""

    if _JOKE.search(clause) or (sentence_has_joke and not _JOKE_REAFFIRM.search(clause)):
        return None
    found = None
    for start, end, phrase in _role_mentions(clause):
        before = clause[:start]
        if _entity_rejected(clause, start, end) or not _has_role_cue(before):
            continue
        found = (phrase, 0.9 if _STRONG_ROLE_CUE.search(before[-30:]) else 0.85)
    return found


def _extract_with_patterns(
    sentence: str, patterns: tuple[re.Pattern[str], ...], bases: tuple[float, ...]
) -> tuple[str, float] | None:
    for pattern, base in zip(patterns, bases):
        for match in pattern.finditer(sentence):
            value = _short_value(sentence[match.end():])
            if value and not _is_question_value(value):
                return value, base
    return None


def _length_polarity(trait: str) -> str | None:
    key = trait.casefold()
    if key in _SHORT_STYLES:
        return "short"
    if key in _LONG_STYLES:
        return "long"
    return None


def _merge_length(old: str | None, new: str | None) -> str | None:
    """Cùng chiều (ngắn/ngắn gọn/gọn) thì giữ cụm cụ thể hơn; ngược chiều thì lấy cái mới."""

    if not new:
        return old
    if not old or _length_polarity(old) != _length_polarity(new):
        return new
    order = _SHORT_STYLES if _length_polarity(new) == "short" else _LONG_STYLES
    return old if order.index(old.casefold()) <= order.index(new.casefold()) else new


def _dedupe_traits(traits: list[str]) -> list[str]:
    result: list[str] = []
    for trait in traits:
        key = trait.casefold()
        if any(key in other.casefold() for other in traits if other.casefold() != key):
            continue  # "trade-off" đã nằm trong "so sánh trade-off"
        if key not in {item.casefold() for item in result}:
            result.append(trait)
    return result


def _split_style(value: str) -> tuple[str | None, str | None, list[str]]:
    length = fmt = None
    content: list[str] = []
    for trait in (item.strip() for item in (value or "").split(",")):
        if not trait:
            continue
        if _length_polarity(trait):
            length = trait
        elif _FORMAT_NUM_RE.fullmatch(trait) or _FORMAT_RE.fullmatch(trait):
            fmt = trait
        else:
            content.append(trait)
    return length, fmt, content


def _merge_recent(old: list[str], new: list[str], limit: int) -> list[str]:
    """Gộp danh sách kiểu LRU: mục nhắc lại được đưa về cuối, giữ tối đa `limit` mục mới nhất."""

    result = list(old)
    for item in new:
        result = [existing for existing in result if existing.casefold() != item.casefold()]
        result.append(item)
    return result[-limit:]


def _merge_style(old: str, new: str) -> str:
    old_length, old_fmt, old_content = _split_style(old)
    new_length, new_fmt, new_content = _split_style(new)
    length = _merge_length(old_length, new_length)
    if not new_fmt:
        fmt = old_fmt
    elif _FORMAT_NUM_RE.fullmatch(new_fmt) or not (old_fmt and _FORMAT_NUM_RE.fullmatch(old_fmt)):
        fmt = new_fmt
    else:
        fmt = old_fmt  # "bullet" chung chung không xoá "3 bullet" cụ thể đã biết
    content = _merge_recent(old_content, new_content, MAX_STYLE_CONTENT_TRAITS)
    return ", ".join(_dedupe_traits([item for item in (length, fmt) if item] + content))


def merge_fact_value(key: str, old: str, new: str) -> str:
    """Quy tắc gộp một field: fact đơn thì giá trị mới thay giá trị cũ (đính chính);
    style và interests là tập đặc điểm nên gộp có giới hạn."""

    old, new = _clean_value(old), _clean_value(new)
    if not new:
        return old
    if not old:
        return new
    if key == "response_style":
        return _merge_style(old, new)
    if key == "interests":
        items = lambda text: [item.strip() for item in text.split(",") if item.strip()]  # noqa: E731
        return ", ".join(_merge_recent(items(old), items(new), MAX_INTERESTS))
    return new


def merge_profile_facts(base: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    merged = dict(base)
    for key, value in (updates or {}).items():
        combined = merge_fact_value(key, merged.get(key, ""), value)
        if combined:
            merged[key] = combined
    return merged


def _extract_style(sentence: str) -> str | None:
    if not _STYLE_CONTEXT.search(sentence):
        return None
    length = None
    for match in _LENGTH_RE.finditer(sentence):
        word = match.group(1).casefold()
        if word == "lan man":
            candidate = "không lan man"  # người dùng nhắc "lan man" để phàn nàn/tránh nó
        elif _TRAIT_NEGATED.search(sentence[: match.start()]):
            continue
        else:
            candidate = word
        if length and _length_polarity(length) != _length_polarity(candidate):
            length = candidate
        else:
            length = _merge_length(length, candidate)
    fmt = None
    numbered = _FORMAT_NUM_RE.search(sentence)
    if numbered and not _TRAIT_NEGATED.search(sentence[: numbered.start()]):
        fmt = f"{numbered.group(1)} {numbered.group(2).casefold()}"
    else:
        generic = _FORMAT_RE.search(sentence)
        if generic and not _TRAIT_NEGATED.search(sentence[: generic.start()]):
            fmt = generic.group(1).casefold()
    content = [
        match.group(0).casefold()
        for pattern in _STYLE_CONTENT_RES
        for match in pattern.finditer(sentence)
        if not _TRAIT_NEGATED.search(sentence[: match.start()])
    ]
    traits = _dedupe_traits([item for item in (length, fmt) if item] + content)
    return ", ".join(traits) or None


def _is_tech_interest(item: str) -> bool:
    return bool(_TECH_ACRONYMS.search(item) or _TECH_WORDS.search(item))


def _extract_interests(sentence: str) -> list[str]:
    items: list[str] = []
    for match in _INTEREST_CUE.finditer(sentence):
        if _INTEREST_NEGATED.search(sentence[: match.start()]):
            continue
        rest = sentence[match.end():]
        stop = _INTEREST_STOP.search(rest)
        rest = rest[: stop.start()] if stop else rest
        for part in _ITEM_SPLIT.split(rest):
            item = part.strip()
            while _ITEM_FILLER.match(item):
                item = _ITEM_FILLER.sub("", item, count=1)
            item = " ".join(item.split()[:4])
            if item and _is_tech_interest(item) and item.casefold() not in {x.casefold() for x in items}:
                items.append(item)
    return items


@dataclass(frozen=True)
class FactCandidate:
    """Một fact trích từ tin nhắn kèm độ tin cậy (B1) và đoạn văn làm bằng chứng."""

    field: str
    value: str
    confidence: float
    evidence: str


def score_confidence(base: float, scope: str) -> float:
    """B1: base của mẫu câu − rào đón − kế hoạch tương lai + nhấn mạnh, kẹp trong [0.05, 0.99]."""

    score = base
    if _HEDGE.search(scope):
        score -= HEDGE_PENALTY
    if _FUTURE.search(scope):
        score -= FUTURE_PENALTY
    if _EMPHASIS.search(scope):
        score += EMPHASIS_BONUS
    return round(min(0.99, max(0.05, score)), 2)


def extract_profile_candidates(message: str) -> list[FactCandidate]:
    """Biến lời khẳng định của user thành các fact ứng viên theo `PROFILE_FIELDS`.

    Quy tắc (không đọc dataset hay đáp án benchmark):
    1. Tách câu; bỏ câu hỏi (có "?", hoặc kết bằng "không/chưa/gì/đâu...", hoặc chứa
       "là gì/ở đâu/là ai..."). Câu điều kiện "Nếu..." chỉ được lấy style trả lời.
    2. Nơi ở và nghề xét theo từng mệnh đề (tách bởi dấu phẩy, "chứ", "nhưng", "dù"):
       - cần tín hiệu khẳng định ngay trước thực thể ("ở/sống/chuyển sang..." hoặc "làm/là/nghề");
       - bỏ nếu có phủ định/mốc cũ ("không còn", "trước đó", "lúc đầu", "từ X sang"), là
         người khác ("bạn mình"), hoặc là nhiễu ("chỉ là nơi đi họp", "câu đùa").
       - nhiều giá trị hợp lệ thì lấy giá trị nhắc sau cùng.
    3. Tên/đồ uống/món ăn/thú cưng: mẫu câu khẳng định có chủ ngữ là user.
    4. Style và interests là tập đặc điểm, gộp lại thay vì ghi đè.
    5. (B1) Mỗi ứng viên có độ tin cậy = base của mẫu, trừ khi rào đón/tương lai trong cùng
       mệnh đề (nơi ở, nghề) hoặc cùng câu (field khác). Style không bị trừ.
    """

    candidates: list[FactCandidate] = []

    def add(key: str, found: tuple[str, float] | None, scope: str) -> None:
        if found and found[0]:
            candidates.append(FactCandidate(key, found[0], score_confidence(found[1], scope), normalize_text(scope)))

    for sentence in split_sentences(message or ""):
        if is_question(sentence):
            continue
        style = _extract_style(sentence)
        if style:
            candidates.append(FactCandidate("response_style", style, STYLE_CONFIDENCE, sentence))
        if _CONDITIONAL_START.match(sentence):
            continue
        add("name", _extract_name(sentence), sentence)
        joking = bool(_JOKE.search(sentence))
        for clause in _clauses(sentence):
            add("location", _extract_location(clause), clause)
            add("profession", _extract_profession(clause, joking), clause)
        add("favorite_drink", _extract_with_patterns(sentence, _DRINK_PATTERNS, _DRINK_BASES), sentence)
        add("favorite_food", _extract_with_patterns(sentence, _FOOD_PATTERNS, _FOOD_BASES), sentence)
        add("pet", _extract_with_patterns(sentence, _PET_PATTERNS, _PET_BASES), sentence)
        interests = _extract_interests(sentence)
        if interests:
            add("interests", (", ".join(interests), INTEREST_CONFIDENCE), sentence)
    return candidates


def select_confident_updates(
    candidates: list[FactCandidate], threshold: float = 0.0
) -> tuple[dict[str, str], dict[str, float], list[FactCandidate]]:
    """B1: chỉ giữ ứng viên có confidence >= threshold (theo thứ tự nói, giá trị sau thắng).

    Trả về (updates, confidence của từng field được giữ, các ứng viên bị loại).
    """

    updates: dict[str, str] = {}
    confidences: dict[str, float] = {}
    rejected: list[FactCandidate] = []
    for candidate in candidates:
        if candidate.confidence < threshold:
            rejected.append(candidate)
            continue
        key = candidate.field
        updates[key] = merge_fact_value(key, updates.get(key, ""), candidate.value)
        if key in SET_FIELDS:
            confidences[key] = max(confidences.get(key, 0.0), candidate.confidence)
        else:
            confidences[key] = candidate.confidence
    return updates, confidences, rejected


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Fact ổn định trong tin nhắn dưới dạng dict field -> giá trị.

    Mặc định (min_confidence = 0) trả mọi fact trích được; AdvancedAgent truyền ngưỡng
    `config.confidence_threshold` qua `select_confident_updates` trước khi ghi User.md (B1).
    """

    return select_confident_updates(extract_profile_candidates(message), min_confidence)[0]


# --------------------------------------------------------------------------------------
# Offline response helpers (dùng chung cho Baseline và Advanced)
# --------------------------------------------------------------------------------------

ANSWER_LABELS = {
    "name": "Tên của bạn",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời bạn thích",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}
UNKNOWN_MARKER = "mình chưa có thông tin"

_RECALL_REQUEST = re.compile(
    r"(?:^|[,:;]\s*)(?:bạn\s+)?(?:hãy\s+)?(?:thử\s+)?(?:nhắc lại|nhắc|nhớ lại|tóm tắt|mô tả|kể lại|"
    r"cho (?:mình|tôi|em) biết)(?!\w)",
    re.IGNORECASE,
)
_FIELD_QUERIES = {
    "name": re.compile(r"(?<!\w)tên(?!\w)", re.IGNORECASE),
    # "nơi ở", "nơi sống", "nơi mình đang sống", "sống ở đâu", "còn ở Huế không"...
    "location": re.compile(
        r"ở đâu|nơi\s+(?:\S+\s+){0,2}(?:ở|sống)(?!\w)|sống ở|sống tại|đang sống|đang ở|còn ở|chỗ ở", re.IGNORECASE
    ),
    "profession": re.compile(r"nghề|làm gì|công việc|vị trí", re.IGNORECASE),
    "response_style": re.compile(
        r"style|kiểu trả lời|cách trả lời|trả lời như thế nào|trả lời ra sao|phong cách|văn phong", re.IGNORECASE
    ),
    "interests": re.compile(r"quan tâm|sở thích", re.IGNORECASE),
    "favorite_drink": re.compile(r"đồ uống|thức uống|uống gì", re.IGNORECASE),
    "favorite_food": re.compile(r"món ăn|ăn gì|món gì|món yêu thích", re.IGNORECASE),
    "pet": re.compile(r"(?<!\w)nuôi(?!\w)|thú cưng|con gì", re.IGNORECASE),
}
_IDENTITY_QUERY = re.compile(r"là ai|mô tả .*mình|biết [^?.]* không", re.IGNORECASE)
_EVERYTHING_QUERY = re.compile(r"nhớ gì|biết gì về (?:mình|tôi|em)", re.IGNORECASE)


def is_recall_request(message: str) -> bool:
    return any(is_question(s) or _RECALL_REQUEST.search(s) for s in split_sentences(message or ""))


def requested_fields(message: str, known_facts: dict[str, str] | None = None) -> list[str]:
    text = normalize_text(message)
    wanted = {key for key, pattern in _FIELD_QUERIES.items() if pattern.search(text)}
    if "location" not in wanted and is_recall_request(text) and find_known_locations(text):
        wanted.add("location")  # "Mình có còn ở Huế không?"
    if _IDENTITY_QUERY.search(text):
        wanted |= {"name", "profession", "interests"}
    if _EVERYTHING_QUERY.search(text):
        wanted |= set(known_facts or {})
    return [key for key in ANSWER_LABELS if key in wanted]


def compose_offline_reply(
    facts: dict[str, str],
    message: str,
    new_facts: dict[str, str] | None = None,
    stale_facts: dict[str, str] | None = None,
    rejected: dict[str, str] | None = None,
) -> str:
    """Câu trả lời offline xác định, chỉ dựa trên fact có trong ngữ cảnh của agent.

    - Câu hỏi/yêu cầu nhắc lại: mỗi field được hỏi một bullet, chỉ nêu giá trị hiện hành;
      field chưa biết thì nói rõ là chưa có thông tin (không đoán, không liệt kê giá trị cũ).
    - (B2) Field "stale" (đã lâu chưa xác nhận): nêu giá trị lần cuối kèm câu hỏi xác nhận,
      thay vì khẳng định hoặc im lặng quên.
    - Lời kể bình thường: xác nhận ngắn, kèm fact vừa ghi và (B1) fact bị bỏ vì chưa chắc chắn.
    """

    stale = stale_facts or {}
    if is_recall_request(message):
        fields = requested_fields(message, {**stale, **facts})
        if not fields:
            return "Mình chưa xác định được bạn muốn nhắc lại thông tin nào."
        lines = []
        for key in fields:
            label = ANSWER_LABELS[key]
            if facts.get(key):
                lines.append(f"- {label}: {facts[key]}")
            elif stale.get(key):
                lines.append(f"- {label}: lần cuối bạn nói là {stale[key]} nhưng đã lâu chưa xác nhận, còn đúng không?")
            else:
                lines.append(f"- {label}: {UNKNOWN_MARKER}.")
        return "\n".join(lines)
    parts = []
    if new_facts:
        noted = "; ".join(f"{ANSWER_LABELS.get(key, key).lower()} = {value}" for key, value in new_facts.items())
        parts.append(f"Đã ghi nhận: {noted}.")
    if rejected:
        skipped = "; ".join(f"{ANSWER_LABELS.get(key, key).lower()} = {value}" for key, value in rejected.items())
        parts.append(f"Chưa lưu vì chưa chắc chắn: {skipped}.")
    return " ".join(parts) or "Đã ghi nhận."


# --------------------------------------------------------------------------------------
# Compact memory (CP1)
# --------------------------------------------------------------------------------------

_SUMMARY_FACTS = "Facts: "
_SUMMARY_NOTES = "Notes: "
_SUMMARY_COUNT = "Compressed messages: "
_NOTE_LIMIT_CHARS = 80


def _gist(text: str, limit: int = _NOTE_LIMIT_CHARS) -> str:
    sentences = split_sentences(text)
    first = sentences[0] if sentences else normalize_text(text)
    if len(first) > limit:
        first = (first[:limit].rsplit(" ", 1)[0] or first[:limit]).rstrip(",;:") + "…"
    return first.replace("|", "/")


def _render_summary(facts: dict[str, str], notes: list[str], count: int) -> str:
    lines = []
    if facts:
        lines.append(_SUMMARY_FACTS + "; ".join(f"{key}={value.replace(';', ',')}" for key, value in facts.items()))
    if notes:
        lines.append(_SUMMARY_NOTES + " | ".join(notes))
    lines.append(f"{_SUMMARY_COUNT}{count}")
    return "\n".join(lines)


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str], int]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    count = 0
    for line in (summary or "").splitlines():
        if line.startswith(_SUMMARY_FACTS):
            for pair in line[len(_SUMMARY_FACTS):].split("; "):
                key, sep, value = pair.partition("=")
                if sep and key.strip() and value.strip():
                    facts[key.strip()] = value.strip()
        elif line.startswith(_SUMMARY_NOTES):
            notes = [note.strip() for note in line[len(_SUMMARY_NOTES):].split(" | ") if note.strip()]
        elif line.startswith(_SUMMARY_COUNT):
            digits = line[len(_SUMMARY_COUNT):].strip()
            count = int(digits) if digits.isdigit() else 0
    return facts, notes, count


def _append_notes(notes: list[str], new_notes: list[str], max_items: int) -> list[str]:
    merged = list(notes)
    for note in new_notes:
        if not merged or merged[-1] != note:
            merged.append(note)
    return merged[-max_items:] if max_items > 0 else []


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6, *, min_confidence: float = 0.0) -> str:
    """Tóm tắt heuristic phần lịch sử cũ, gồm 3 dòng:

    - `Facts:` fact ổn định trích từ tin nhắn user (cùng bộ trích với User.md, cùng ngưỡng
      tin cậy `min_confidence`), áp dụng đính chính theo thứ tự thời gian;
    - `Notes:` câu đầu (≤ 80 ký tự) của tối đa `max_items` tin nhắn user gần nhất;
    - `Compressed messages:` số message đã được nén.

    Câu trả lời của assistant không đưa vào notes vì nó suy ra được từ facts/notes.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        content = str(message.get("content", ""))
        facts = merge_profile_facts(facts, extract_profile_updates(content, min_confidence))
        notes = _append_notes(notes, [_gist(content)] if content.strip() else [], max_items)
    return _render_summary(facts, notes, len(messages))


def merge_summaries(previous: str, new: str, max_items: int = 6) -> str:
    """Kế thừa summary cũ: fact cũ được giữ trừ khi bị đính chính, notes nối tiếp có giới hạn."""

    old_facts, old_notes, old_count = _parse_summary(previous)
    new_facts, new_notes, new_count = _parse_summary(new)
    return _render_summary(
        merge_profile_facts(old_facts, new_facts),
        _append_notes(old_notes, new_notes, max_items),
        old_count + new_count,
    )


@dataclass
class CompactMemoryManager:
    """Short-term memory theo thread có compact.

    Mỗi thread: `messages` (phần recent giữ nguyên văn), `summary` (phần cũ đã nén) và
    `compactions`. Sau mỗi `append`, nếu summary + messages vượt `threshold_tokens` và còn
    message ngoài phần recent, các message cũ hơn `keep_messages` message cuối được nén vào
    summary (gộp với summary trước) và counter tăng 1. Ngưỡng là điều kiện kích hoạt, không
    phải trần tuyệt đối: một message rất dài vẫn được giữ nguyên trong phần recent.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    summary_items: int = 6
    min_confidence: float = 0.0  # B1: fact chưa chắc không được nén thành fact trong summary

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": str(role), "content": str(content)})  # type: ignore[union-attr]
        self._maybe_compact(thread)

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(message) for message in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]

    def context_tokens(self, thread_id: str) -> int:
        ctx = self.context(thread_id)
        return estimate_tokens(str(ctx["summary"])) + sum(
            estimate_tokens(message["content"]) for message in ctx["messages"]  # type: ignore[union-attr]
        )

    def _maybe_compact(self, thread: dict[str, object]) -> bool:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        keep = max(0, int(self.keep_messages))
        if len(messages) <= keep:
            return False
        total = estimate_tokens(str(thread["summary"])) + sum(estimate_tokens(m["content"]) for m in messages)
        if total <= self.threshold_tokens:
            return False
        cut = len(messages) - keep
        older, recent = messages[:cut], messages[cut:]
        thread["summary"] = merge_summaries(
            str(thread["summary"]),
            summarize_messages(older, self.summary_items, min_confidence=self.min_confidence),
            self.summary_items,
        )
        thread["messages"] = recent
        thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]
        return True
