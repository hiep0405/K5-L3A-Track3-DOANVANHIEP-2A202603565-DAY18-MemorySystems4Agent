"""Bonus B1 (confidence threshold) và B2 (memory decay) — test xác định, không cần mạng."""

from __future__ import annotations

import unicodedata
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import (
    UserProfileStore,
    days_until_below,
    effective_confidence,
    extract_profile_candidates,
    select_confident_updates,
)

DAY0 = date(2026, 1, 1)


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, threshold: float = 0.7):
    state_dir = tmp_path / "bonus-state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(load_config(tmp_path), state_dir=state_dir, confidence_threshold=threshold, live_mode=False)


def agent_on(config, day: int) -> AdvancedAgent:
    agent = AdvancedAgent(config, force_offline=True)
    agent.today = lambda: DAY0 + timedelta(days=day)
    return agent


def ask(config, user: str, day: int, question: str) -> str:
    return norm(agent_on(config, day).reply(user, f"ask-{day}-{question}", question)["response"])


# ---------------------------------------------------------------- B1


def test_b1_confidence_ranks_clear_statements_above_hedged_ones() -> None:
    def conf(message: str, key: str) -> float:
        return next(c.confidence for c in extract_profile_candidates(message) if c.field == key)

    explicit = conf("Mình tên là Minh An.", "name")
    indirect = conf("Mình là Bảo Ngọc.", "name")
    hedged = conf("Hình như mọi người gọi mình là Bin.", "name")
    assert explicit > indirect > 0.7 > hedged
    assert conf("Mình sống ở Đà Lạt.", "location") >= 0.9
    assert conf("Hình như năm sau mình sẽ chuyển ra Hà Nội.", "location") < 0.3  # rào đón + tương lai
    # rào đón chỉ tính trong mệnh đề chứa thực thể
    candidates = extract_profile_candidates("Mình sống ở Huế, có lẽ năm sau sẽ chuyển ra Hà Nội.")
    by_value = {c.value: c.confidence for c in candidates if c.field == "location"}
    assert by_value["Huế"] >= 0.9 and by_value["Hà Nội"] < 0.7

    updates, confidences, rejected = select_confident_updates(candidates, 0.7)
    assert updates == {"location": "Huế"} and confidences["location"] >= 0.9
    assert [c.value for c in rejected] == ["Hà Nội"]


def test_b1_threshold_before_after_on_same_conversation(tmp_path: Path) -> None:
    turns = ["Mình sống ở Đà Lạt và làm data engineer.", "Hình như năm sau mình sẽ chuyển ra Hà Nội."]
    answers = {}
    for threshold in (0.0, 0.7):
        config = make_config(tmp_path / f"t{threshold}", threshold)
        agent = AdvancedAgent(config, force_offline=True)
        results = [agent.reply("minh", "learn", turn) for turn in turns]
        answers[threshold] = norm(AdvancedAgent(config, force_offline=True).reply("minh", "fresh", "Mình đang ở đâu?")["response"])
        if threshold == 0.7:
            assert results[1]["low_confidence"] == {"location": "Hà Nội"}
            assert results[1]["profile_updates"] == {}
            assert "chưa lưu vì chưa chắc chắn" in norm(results[1]["response"])
            assert "hà nội" not in norm(agent.profile_store.read_text("minh"))
    assert "hà nội" in answers[0.0] and "đà lạt" not in answers[0.0]  # trước: fact rào đón ghi đè fact thật
    assert "đà lạt" in answers[0.7] and "hà nội" not in answers[0.7]  # sau: giữ fact chắc chắn


def test_b1_threshold_comes_from_config_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PROFILE_CONFIDENCE_THRESHOLD", "0.9")
    config = replace(load_config(tmp_path), state_dir=tmp_path / "strict")
    agent = AdvancedAgent(config, force_offline=True)
    assert agent.confidence_threshold == 0.9
    agent.reply("minh", "learn", "Mình là Bảo Ngọc.")  # 0.75: bị chặn ở ngưỡng 0.9
    assert agent.profile_store.facts("minh") == {}
    agent.reply("minh", "learn", "Mình tên là Bảo Ngọc.")  # 0.95: được ghi
    assert agent.profile_store.facts("minh") == {"name": "Bảo Ngọc"}


# ---------------------------------------------------------------- B2


def test_b2_decay_over_time_is_deterministic(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    teacher = agent_on(config, 0)
    teacher.reply("minh", "learn", "Mình tên là Minh An. Mình sống ở Đà Lạt và làm data engineer.")
    teacher.reply("minh", "learn", "Mình đang học Rust.")
    question = "Nhắc lại giúp mình: tên, nơi ở và mối quan tâm."

    day30 = ask(config, "minh", 30, question)
    assert "minh an" in day30 and "đà lạt" in day30 and "rust" in day30 and "còn đúng không" not in day30

    # interests (half-life 240, conf 0.8) qua ngưỡng 0.7 sau ~46 ngày: hỏi lại, không khẳng định
    day60 = ask(config, "minh", 60, question)
    assert "lần cuối bạn nói là rust" in day60 and "đà lạt" in day60 and "lần cuối bạn nói là đà lạt" not in day60

    # ~340 ngày: interests bị xoá khỏi User.md; nơi ở đã stale (~265 ngày) nhưng chưa bị xoá
    size_before = config.state_dir.joinpath("profiles", "minh", "User.md").stat().st_size
    day400 = ask(config, "minh", 400, question)
    profile = norm(UserProfileStore(config.state_dir / "profiles").read_text("minh"))
    assert "rust" not in profile and "rust" not in day400
    assert "lần cuối bạn nói là đà lạt" in day400
    assert config.state_dir.joinpath("profiles", "minh", "User.md").stat().st_size < size_before

    # tên không decay; nơi ở bị xoá sau ~1157 ngày không được nhắc lại
    day1500 = ask(config, "minh", 1500, question)
    assert "minh an" in day1500 and "đà lạt" not in day1500


def test_b2_frequency_reinforcement_and_reconfirmation(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent_on(config, 0).reply("once", "learn", "Mình đang học Rust.")
    for day in (0, 20, 40):
        agent_on(config, day).reply("often", "learn", "Mình đang học Rust.")

    store = UserProfileStore(config.state_dir / "profiles")
    once, often = store.records("once")["interests"], store.records("often")["interests"]
    assert (once.hits, often.hits) == (1, 3) and often.seen == DAY0 + timedelta(days=40)
    day70 = DAY0 + timedelta(days=70)
    assert effective_confidence("interests", once, day70) < 0.7 <= effective_confidence("interests", often, day70)
    assert days_until_below("interests", 0.8, 3, 0.7) == 2 * days_until_below("interests", 0.8, 1, 0.7)

    assert "lần cuối bạn nói là rust" in ask(config, "once", 70, "Mình quan tâm gì?")
    assert "lần cuối" not in ask(config, "often", 70, "Mình quan tâm gì?")

    # xác nhận lại fact stale: củng cố, trở lại trạng thái khẳng định
    agent_on(config, 70).reply("once", "learn", "Mình vẫn đang học Rust.")
    assert store.records("once")["interests"].hits == 2
    assert "lần cuối" not in ask(config, "once", 71, "Mình quan tâm gì?")


def test_b2_same_day_behaviour_and_switch_off(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent_on(config, 0).reply("minh", "learn", "Mình sống ở Đà Lạt.")
    assert "lần cuối" not in ask(config, "minh", 0, "Mình đang ở đâu?")  # cùng ngày: không decay

    no_decay = agent_on(config, 2000)
    no_decay.decay_enabled = False  # đối chứng: không decay thì vẫn khẳng định sau 5 năm
    answer = norm(no_decay.reply("minh", "q", "Mình đang ở đâu?")["response"])
    assert "đà lạt" in answer and "lần cuối" not in answer
    assert no_decay.profile_store.facts("minh") == {"location": "Đà Lạt"}  # không bị xoá

    # dòng viết tay (không có metadata) không decay
    store = UserProfileStore(config.state_dir / "profiles")
    store.write_text("manual", "# User.md\n\n- location (Nơi ở hiện tại): Huế\n")
    assert "huế" in ask(config, "manual", 5000, "Mình đang ở đâu?")
