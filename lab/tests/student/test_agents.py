from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập cho từng test: state nằm trong tmp_path, ngưỡng compact nhỏ, ép offline."""

    state_dir = tmp_path / "student-state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        load_config(tmp_path),
        state_dir=state_dir,
        compact_threshold_tokens=60,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, đọc lại sau instance mới, edit đúng một lần, đính chính, tách user, chặn path."""

    config = make_config(tmp_path)
    store = UserProfileStore(config.state_dir / "profiles")

    assert store.read_text("minh") == ""
    assert store.file_size("minh") == 0

    original = "# User.md\n\n- location: Cần Thơ\n- note: Cần Thơ mùa nước nổi\n"
    path = store.write_text("minh", original)
    assert path == store.path_for("minh") and path.name == "User.md" and path.is_file()
    assert store.read_text("minh") == original

    # edit chỉ thay lần xuất hiện đầu tiên; chuỗi không có thì trả False và không đổi file
    assert store.edit_text("minh", "Cần Thơ", "Vũng Tàu") is True
    edited = store.read_text("minh")
    assert "- location: Vũng Tàu" in edited and "- note: Cần Thơ mùa nước nổi" in edited
    assert store.edit_text("minh", "không tồn tại", "x") is False
    assert store.read_text("minh") == edited
    assert store.file_size("minh") == len(edited.encode("utf-8"))

    # đính chính qua upsert: giá trị cũ biến mất khỏi hồ sơ, không chỉ thêm dòng mới
    store.upsert_facts("minh", {"profession": "data engineer"})
    store.upsert_facts("minh", {"profession": "data scientist"})
    assert store.facts("minh")["profession"] == "data scientist"
    assert "data engineer" not in store.read_text("minh")
    assert store.read_text("minh").count("- profession") == 1

    # user khác (kể cả chỉ khác hoa/thường) không dùng chung file
    store.write_text("Minh", "hồ sơ khác")
    assert store.path_for("Minh") != store.path_for("minh")
    assert "data scientist" in store.read_text("minh")

    # id nguy hiểm không ghi ra ngoài thư mục profiles
    root = store.root_dir.resolve()
    for unsafe in ("../escape", "..\\escape", "/etc/passwd", "C:/outside", "CON"):
        written = store.write_text(unsafe, "x")
        assert written.resolve().is_relative_to(root)

    # instance mới đọc lại đúng nội dung trên đĩa
    assert UserProfileStore(config.state_dir / "profiles").read_text("minh") == store.read_text("minh")


def test_compact_trigger(tmp_path: Path) -> None:
    """Compact chỉ chạy khi vượt ngưỡng, giữ đúng recent, kế thừa fact cũ qua nhiều lần nén."""

    config = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=config.compact_threshold_tokens, keep_messages=config.compact_keep_messages
    )

    # dưới ngưỡng: không nén dù số message > keep_messages
    for role, text in (("user", "Xin chào"), ("assistant", "Chào bạn"), ("user", "Hôm nay trời đẹp")):
        manager.append("short", role, text)
    assert manager.compaction_count("short") == 0
    assert manager.context("short")["summary"] == ""
    assert len(manager.context("short")["messages"]) == 3

    first = "Mình tên là Trần Minh. Mình sống ở Cần Thơ."
    manager.append("long", "user", first)
    history = [f"Ghi chú số {i} về pipeline dữ liệu và kiểm thử hệ thống. " * 6 for i in range(12)]
    for text in history:
        manager.append("long", "user", text)

    ctx = manager.context("long")
    assert manager.compaction_count("long") >= 2
    assert ctx["compactions"] == manager.compaction_count("long")
    assert ctx["messages"] == [{"role": "user", "content": text} for text in history[-2:]]
    summary = norm(ctx["summary"])
    assert "trần minh" in summary and "cần thơ" in summary  # fact từ lần nén đầu vẫn còn
    replaced = sum(estimate_tokens(text) for text in [first, *history[:-2]])
    assert 0 < estimate_tokens(ctx["summary"]) < replaced  # summary thật sự ngắn hơn phần bị thay
    assert manager.compaction_count("short") == 0  # thread khác không bị ảnh hưởng

    # cùng cơ chế trong AdvancedAgent: đếm theo thread, thread chưa dùng = 0
    agent = AdvancedAgent(config, force_offline=True)
    for i in range(6):
        agent.reply("minh", "dài", ("Ghi chú kỹ thuật rất dài về hệ thống. " * 12) + str(i))
    assert agent.compaction_count("dài") > 0
    assert agent.compaction_count("chưa dùng") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới, áp dụng đính chính, bỏ nhiễu; Baseline thì không."""

    config = make_config(tmp_path)

    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("minh", "s1", "Mình tên là Trần Minh.")
    assert "trần minh" in norm(baseline.reply("minh", "s1", "Mình tên gì?")["response"])
    assert "trần minh" not in norm(baseline.reply("minh", "s2", "Mình tên gì?")["response"])
    assert "trần minh" not in norm(BaselineAgent(config, force_offline=True).reply("minh", "s1", "Mình tên gì?")["response"])
    assert baseline.memory_file_size("minh") == 0
    assert not list(config.state_dir.rglob("User.md"))

    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("minh", "s1", "Chào bạn, mình tên là Trần Minh. Mình sống ở Cần Thơ và làm data engineer.")
    advanced.reply("minh", "s1", "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Đà Lạt.")
    advanced.reply("minh", "s1", "Vũng Tàu chỉ là nơi đi công tác tuần trước thôi.")
    advanced.reply("minh", "s1", "Data scientist chỉ là câu đùa của team, mình vẫn là data engineer.")
    advanced.reply("minh", "s1", "Mình có còn ở Cần Thơ không?")  # câu hỏi chứa địa danh cũ
    # user khác dùng CÙNG tên thread "s1"
    advanced.reply("other", "s1", "Mình tên là Bảo Ngọc. Mình ở Hải Phòng.")

    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("minh", "s2", "Tên mình là gì, mình đang ở đâu và làm nghề gì?")["response"])
    assert "trần minh" in answer and "đà lạt" in answer and "data engineer" in answer
    for stale in ("cần thơ", "vũng tàu", "data scientist", "bảo ngọc", "hải phòng"):
        assert stale not in answer

    other = norm(restarted.reply("other", "s3", "Mình tên gì và ở đâu?")["response"])
    assert "bảo ngọc" in other and "hải phòng" in other and "trần minh" not in other


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Baseline mang toàn bộ lịch sử mỗi lượt, Advanced giữ prompt gần như không đổi."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    opening = "Mình tên là Trần Minh, mình sống ở Cần Thơ."
    base_prompts = [baseline.reply("minh", "long", opening)["prompt_tokens"]]
    adv_prompts = [advanced.reply("minh", "long", opening)["prompt_tokens"]]
    for i in range(25):
        text = ("Bản tin kỹ thuật dài về hệ thống dữ liệu, độ trễ và chi phí vận hành. " * 8) + f"Mốc {i}."
        base_prompts.append(baseline.reply("minh", "long", text)["prompt_tokens"])
        adv_prompts.append(advanced.reply("minh", "long", text)["prompt_tokens"])

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
    # counter tổng đúng bằng tổng prompt từng lượt (không bỏ lượt, không đếm đôi)
    assert advanced.prompt_token_usage("long") == sum(adv_prompts)
    assert baseline.prompt_token_usage("long") == sum(base_prompts)
    assert base_prompts[-1] > 10 * base_prompts[1]  # Baseline tăng tuyến tính theo lượt
    assert max(adv_prompts[6:]) < base_prompts[-1] / 5  # Advanced bị chặn bởi summary + recent
    assert max(adv_prompts[6:]) - min(adv_prompts[6:]) < estimate_tokens(text)  # gần như phẳng

    # nén không làm mất fact: hỏi lại ngay trong thread dài vẫn đúng
    answer = norm(advanced.reply("minh", "long", "Mình tên gì và đang ở đâu?")["response"])
    assert "trần minh" in answer and "cần thơ" in answer


def test_extraction_cases_outside_dataset() -> None:
    """Ca ngoài dataset: câu hỏi không dấu '?', người thứ ba, nghề trong câu 'làm việc với', sở thích lẫn."""

    assert extract_profile_updates("Mình có đang ở Huế không") == {}
    assert extract_profile_updates("Bạn mình sống ở Hà Nội.") == {}
    facts = extract_profile_updates("Mình là Trần Minh, mình làm việc với product manager.")
    assert facts.get("name") == "Trần Minh" and "profession" not in facts
    facts = extract_profile_updates("Mình thích Rust và chạy bộ.")
    assert "rust" in norm(facts["interests"]) and "chạy bộ" not in norm(facts["interests"])
    facts = extract_profile_updates("Mình không còn làm tester nữa, giờ chuyển sang QA lead engineer.")
    assert facts.get("profession") == "QA lead engineer" and "location" not in facts
    assert extract_profile_updates("Mình đã chuyển từ Huế vào Sài Gòn.") == {"location": "Sài Gòn"}
    assert extract_profile_updates("Quê mình ở Huế.") == {}  # quê quán không phải nơi ở hiện tại
    assert extract_profile_updates("Mình đã nghỉ làm tester.") == {}
    assert extract_profile_updates("Đùa thôi chứ làm CEO thì mệt lắm.") == {}
    assert extract_profile_updates("Mình có một con chó tên Lu.") == {"pet": "chó tên Lu"}
    assert extract_profile_updates("Mình có một con dao rất sắc.") == {}
