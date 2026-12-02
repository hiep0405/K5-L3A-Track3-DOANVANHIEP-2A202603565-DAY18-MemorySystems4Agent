from __future__ import annotations

import json
import sys
import unicodedata
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    ANSWER_LABELS,
    DECAY_DROP_BELOW,
    FIELD_HALF_LIFE_DAYS,
    UNKNOWN_MARKER,
    days_until_below,
    estimate_tokens,
    extract_profile_candidates,
)


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)
SUITES = (
    ("Standard benchmark", "conversations.json"),
    ("Long-context stress benchmark", "advanced_long_context.json"),
)

# Response quality (0-5), heuristic offline do học viên định nghĩa:
#   3 * coverage                                   (tỉ lệ chuỗi kỳ vọng xuất hiện)
# + 1 nếu coverage > 0 và câu trả lời <= 80 token ước lượng   (gọn)
# + 1 nếu coverage > 0 và không có cụm "chưa có thông tin"...  (không né/không bỏ trống field)
# Không phải đánh giá ngữ nghĩa: không bắt được fact cũ sai nằm cạnh fact đúng.
QUALITY_CONCISE_TOKENS = 80
QUALITY_HEDGES = ("chưa có thông tin", "không biết", "không nhớ", "chưa xác định")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _hits(answer: str, expected: list[str]) -> int:
    text = _norm(answer)
    return sum(1 for item in expected if _norm(item).strip() and _norm(item) in text)


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation) và kiểm tra các key cần dùng."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("conversations", [])
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of conversations")
    for index, conversation in enumerate(data):
        missing = {"user_id", "turns", "recall_questions"} - set(conversation)
        if missing:
            raise ValueError(f"{path}: conversation #{index} is missing {sorted(missing)}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có (NFC + casefold).
    Danh sách kỳ vọng rỗng cho 0."""

    if not expected:
        return 0.0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm 0–5: 3*coverage + 1 (gọn) + 1 (không né), hai điểm sau chỉ khi coverage > 0."""

    if not _norm(answer).strip() or not expected:
        return 0.0
    coverage = _hits(answer, expected) / len(expected)
    score = 3.0 * coverage
    if coverage > 0 and estimate_tokens(answer) <= QUALITY_CONCISE_TOKENS:
        score += 1.0
    if coverage > 0 and not any(hedge in _norm(answer) for hedge in QUALITY_HEDGES):
        score += 1.0
    return round(min(5.0, max(0.0, score)), 3)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ conversation của một suite.

    1. Với từng conversation theo thứ tự: nạp các turn vào training thread riêng, rồi hỏi
       ngay các câu recall, mỗi câu một thread mới chưa có message nào.
    2. Chỉ truyền `question` vào agent; `expected_contains` chỉ dùng để chấm.
    3. Cộng token hội thoại, prompt và compaction của MỌI thread (training + recall).
    4. Memory growth = tổng kích thước hồ sơ sau − trước của mọi user trong suite.
    """

    users = list(dict.fromkeys(str(conversation["user_id"]) for conversation in conversations))
    sizes_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conversation in enumerate(conversations, start=1):
        user_id = str(conversation["user_id"])
        conversation_id = str(conversation.get("id") or f"conversation-{index}")
        train_thread = f"{index:02d}:{conversation_id}:train"
        threads.append(train_thread)
        for turn in conversation["turns"]:
            agent.reply(user_id, train_thread, str(turn))
        for q_index, item in enumerate(conversation["recall_questions"], start=1):
            recall_thread = f"{index:02d}:{conversation_id}:recall-{q_index}"
            threads.append(recall_thread)
            answer = str(agent.reply(user_id, recall_thread, str(item["question"]))["response"])
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user) - sizes_before[user] for user in users),
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    try:
        from tabulate import tabulate

        return tabulate(table, headers=COLUMNS, tablefmt="github", disable_numparse=True)
    except ImportError:  # tabulate có trong requirements; fallback để format_rows luôn dùng được
        lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
        lines += ["| " + " | ".join(str(cell) for cell in line) + " |" for line in table]
        return "\n".join(lines)


def run_suite(conversations: list[dict[str, Any]], config) -> list[BenchmarkRow]:
    """Baseline và Advanced nhận cùng input; mỗi agent có state tạm mới, tự dọn khi xong."""

    rows = []
    for name, factory in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp), live_mode=False)
            agent = factory(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def describe(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(conversation["turns"]) for conversation in conversations)
    questions = sum(len(conversation["recall_questions"]) for conversation in conversations)
    return f"{len(conversations)} conversations, {turns} turns, {questions} recall questions"


# --------------------------------------------------------------------------------------
# Bonus B1/B2: phép đối chứng trước/sau (chạy bằng `python lab/src/benchmark.py --bonus`)
# --------------------------------------------------------------------------------------

BONUS_THRESHOLDS = (0.0, 0.7, 0.9)  # 0.0 = "trước" (không lọc), 0.7 = mặc định, 0.9 = quá chặt
# (tên ca, các câu dạy, câu hỏi ở thread mới sau khi tạo lại instance, phải có, không được có)
B1_SCENARIOS = (
    ("hedged move", ["Mình sống ở Đà Lạt.", "Hình như năm sau mình sẽ chuyển ra Hà Nội."],
     "Mình đang ở đâu?", ["Đà Lạt"], ["Hà Nội"]),
    ("planned job change", ["Mình làm data engineer.", "Có lẽ tháng sau mình sẽ chuyển sang product manager."],
     "Mình làm nghề gì?", ["data engineer"], ["product manager"]),
    ("unsure drink", ["Đồ uống yêu thích của mình là trà đào.", "Hình như mình thích uống cà phê đen hơn."],
     "Đồ uống yêu thích của mình là gì?", ["trà đào"], ["cà phê đen"]),
    ("unsure nickname", ["Mình tên là Minh An.", "Hình như mọi người gọi mình là Bin."],
     "Mình tên gì?", ["Minh An"], ["Bin"]),
    ("emphasised correction", ["Mình sống ở Huế.", "Mình đính chính: giờ mình sống ở Cần Thơ."],
     "Mình đang ở đâu?", ["Cần Thơ"], ["Huế"]),
    ("explicit name", ["Mình tên là Minh An."], "Mình tên gì?", ["Minh An"], []),
    ("self-intro name", ["Mình là Bảo Ngọc."], "Mình tên gì?", ["Bảo Ngọc"], []),
    ("habit drink", ["Mình vẫn uống trà sữa."], "Đồ uống yêu thích của mình là gì?", ["trà sữa"], []),
)
BONUS_DAY0 = date(2026, 1, 1)
B2_CHECKPOINTS = (0, 30, 60, 120, 200, 300, 400, 700, 1200)
B2_FIELDS = ("name", "location", "profession", "favorite_drink", "interests")
B2_TEACH = ("Mình tên là Minh An. Mình sống ở Đà Lạt và làm data engineer.",
            "Đồ uống yêu thích của mình là trà đào.", "Mình đang học Rust.")
B2_REINFORCE = ((20, "Mình đang học Rust."), (40, "Mình đang học Rust."))
B2_QUESTION = "Nhắc lại giúp mình: tên, nơi ở, nghề nghiệp, đồ uống yêu thích và mối quan tâm."
B2_EXAMPLE_CONFIDENCE = {
    "name": 0.95, "location": 0.90, "profession": 0.85, "pet": 0.90, "response_style": 0.85,
    "favorite_drink": 0.95, "favorite_food": 0.95, "interests": 0.80,
}


def _outcome(answer: str, expected: list[str], forbidden: list[str]) -> str:
    text = _norm(answer)
    if any(_norm(item) in text for item in forbidden):
        return "WRONG"  # ghi nhận fact chưa chắc chắn và khẳng định sai
    if all(_norm(item) in text for item in expected):
        return "OK"
    return "MISSING"  # bỏ mất một fact đúng vì ngưỡng quá chặt


def _field_status(answer: str, key: str) -> str:
    """A = khẳng định giá trị, S = hỏi xác nhận (stale), - = không còn thông tin."""

    for line in answer.splitlines():
        if line.startswith(f"- {ANSWER_LABELS[key]}:"):
            if "lần cuối bạn nói là" in line:
                return "S"
            return "-" if UNKNOWN_MARKER in line else "A"
    return "?"


def bonus_b1(config) -> str:
    lines = ["## B1 - confidence threshold: before (0.0) vs default (0.7) vs strict (0.9)", ""]
    lines.append("Candidate confidences (extract_profile_candidates):")
    for name, turns, *_ in B1_SCENARIOS:
        scored = [f"{c.field}={c.value}@{c.confidence:.2f}" for turn in turns for c in extract_profile_candidates(turn)]
        lines.append(f"- {name}: " + "; ".join(scored))
    lines.append("")
    table, totals = [], {threshold: 0 for threshold in BONUS_THRESHOLDS}
    for name, turns, question, expected, forbidden in B1_SCENARIOS:
        row = [name]
        for threshold in BONUS_THRESHOLDS:
            with TemporaryDirectory(prefix="day18-b1-") as tmp:
                scenario_config = replace(config, state_dir=Path(tmp), confidence_threshold=threshold, live_mode=False)
                agent = AdvancedAgent(scenario_config, force_offline=True)
                agent.decay_enabled = False  # cô lập tác dụng của B1
                for turn in turns:
                    agent.reply("b1-user", "learn", turn)
                restarted = AdvancedAgent(scenario_config, force_offline=True)
                restarted.decay_enabled = False
                answer = restarted.reply("b1-user", "fresh", question)["response"]
            outcome = _outcome(answer, expected, forbidden)
            totals[threshold] += outcome == "OK"
            row.append(outcome)
        table.append(row)
    table.append(["correct", *[f"{totals[t]}/{len(B1_SCENARIOS)}" for t in BONUS_THRESHOLDS]])
    headers = ["Scenario", *[f"threshold={t:.1f}" for t in BONUS_THRESHOLDS]]
    lines.append(_tabulate(table, headers))
    lines.append("")
    lines.append("Advanced recall on the core datasets at each threshold (same protocol as the main benchmark):")
    lines.append("")
    root = Path(__file__).resolve().parents[2]
    dataset_rows = []
    for _, filename in SUITES:
        conversations = load_conversations(root / "lab" / "raw-data" / filename)
        row = [filename]
        for threshold in BONUS_THRESHOLDS:
            with TemporaryDirectory(prefix="day18-b1-suite-") as tmp:
                suite_config = replace(config, state_dir=Path(tmp), confidence_threshold=threshold, live_mode=False)
                result = run_agent_benchmark("Advanced", AdvancedAgent(suite_config, force_offline=True), conversations, suite_config)
            row.append(f"{result.recall_score:.3f}")
        dataset_rows.append(row)
    lines.append(_tabulate(dataset_rows, ["Dataset", *[f"recall@{t:.1f}" for t in BONUS_THRESHOLDS]]))
    return "\n".join(lines)


def bonus_b2(config) -> str:
    lines = ["## B2 - memory decay (deterministic clock, day 0 = " + BONUS_DAY0.isoformat() + ")", ""]
    params = []
    for key, half_life in FIELD_HALF_LIFE_DAYS.items():
        confidence = B2_EXAMPLE_CONFIDENCE[key]
        cells = [days_until_below(key, confidence, hits, level)
                 for hits, level in ((1, config.confidence_threshold), (3, config.confidence_threshold), (1, DECAY_DROP_BELOW))]
        params.append([key, "never" if half_life is None else half_life, f"{confidence:.2f}",
                       *["never" if cell is None else f"{cell:.0f}" for cell in cells]])
    lines.append(_tabulate(params, ["Field", "Half-life (days)", "Example conf", "Stale after (hits=1)",
                                    "Stale after (hits=3)", f"Dropped after (hits=1, <{DECAY_DROP_BELOW})"]))
    lines.append("")
    lines.append("Timeline: user 'once' says each fact on day 0; user 'reinforced' also repeats the Rust")
    lines.append("interest on days 20 and 40. Each checkpoint asks in a fresh thread of a new instance.")
    lines.append("Status: A = asserted, S = stale (asks to confirm), - = forgotten (removed from User.md).")
    lines.append("")
    events: list[tuple[int, int, str, str]] = []  # (day, order, user, message)
    for user in ("once", "reinforced"):
        events += [(0, 0, user, message) for message in B2_TEACH]
    events += [(day, 0, "reinforced", message) for day, message in B2_REINFORCE]
    events += [(day, 1, "?", "") for day in B2_CHECKPOINTS]
    table = []
    with TemporaryDirectory(prefix="day18-b2-") as tmp:
        b2_config = replace(config, state_dir=Path(tmp), live_mode=False)
        for day, order, user, message in sorted(events, key=lambda item: (item[0], item[1])):
            current = BONUS_DAY0 + timedelta(days=day)
            agent = AdvancedAgent(b2_config, force_offline=True)
            agent.today = lambda current=current: current
            if order == 0:
                agent.reply(user, f"teach-day{day}", message)
                continue
            row = [day]
            for who in ("once", "reinforced"):
                answer = agent.reply(who, f"check-day{day}", B2_QUESTION)["response"]
                statuses = [_field_status(answer, key) for key in B2_FIELDS]
                row.append(" ".join(statuses))
                row.append(f"{statuses.count('A') / len(B2_FIELDS):.1f}")
            row.append(agent.memory_file_size("once"))
            table.append(row)
    lines.append("Field order: " + ", ".join(B2_FIELDS))
    lines.append("")
    lines.append(_tabulate(table, ["Day", "once: status", "once: asserted", "reinforced: status",
                                   "reinforced: asserted", "once: User.md bytes"]))
    lines.append("")
    lines.append("Without decay (decay_enabled=False) every row would be 'A A A A A' with asserted=1.0 forever,")
    lines.append("i.e. the agent would keep asserting a 3-year-old address or job that the user never re-confirmed.")
    return "\n".join(lines)


def _tabulate(rows: list[list[Any]], headers: list[str]) -> str:
    try:
        from tabulate import tabulate

        return tabulate(rows, headers=headers, tablefmt="github", disable_numparse=True)
    except ImportError:
        out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
        out += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
        return "\n".join(out)


def bonus_report() -> None:
    """In bằng chứng B1/B2 (UTF-8 vì có giá trị tiếng Việt). Kết quả xác định, không cần mạng."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    config = load_config(Path(__file__).resolve().parents[2])
    print("# Day18 Track3 bonus evidence (offline, deterministic)")
    print()
    print(bonus_b1(config))
    print()
    print(bonus_b2(config))


def main() -> None:
    """Chạy hai suite Standard và Long-context stress, in bảng Baseline/Advanced với 6 chỉ số.

    Output chỉ dùng ký tự ASCII để log lưu qua pipe/Tee trên Windows không bị lỗi mã hoá.
    `--bonus` in phép đối chứng B1/B2 thay cho bảng chính.
    """

    if "--bonus" in sys.argv[1:]:
        bonus_report()
        return

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    data_dir = root / "lab" / "raw-data"

    print("# Day18 Track3 benchmark (offline, deterministic)")
    print(
        f"compact_threshold_tokens={config.compact_threshold_tokens}, "
        f"compact_keep_messages={config.compact_keep_messages}, estimator=ceil(chars/4)"
    )
    print(
        "Response quality (0-5) = 3*coverage + 1*(coverage>0 and <= "
        f"{QUALITY_CONCISE_TOKENS} est. tokens) + 1*(coverage>0 and no 'unknown' hedge)"
    )
    for title, filename in SUITES:
        conversations = load_conversations(data_dir / filename)
        print()
        print(f"## {title}: lab/raw-data/{filename} ({describe(conversations)})")
        print()
        print(format_rows(run_suite(conversations, config)))


if __name__ == "__main__":
    main()
