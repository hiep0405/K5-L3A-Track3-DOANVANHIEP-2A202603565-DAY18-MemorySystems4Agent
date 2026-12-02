from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    compose_offline_reply,
    estimate_tokens,
    extract_profile_candidates,
    select_confident_updates,
    strip_profile_metadata,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B — ba lớp memory:

    1. within-session: `CompactMemoryManager` giữ message gần nhất của từng (user, thread);
    2. persistent: `User.md` riêng từng user qua `UserProfileStore` (đọc lại sau khi tạo
       instance mới, vì nằm trên đĩa chứ không trên RAM);
    3. compact: phần lịch sử cũ của thread dài được nén thành summary.

    Prompt mỗi lượt = User.md (bỏ comment metadata) + summary + recent messages (đã gồm
    message hiện tại).

    Bonus:
    - B1: chỉ ghi fact có độ tin cậy >= `config.confidence_threshold` (env
      `PROFILE_CONFIDENCE_THRESHOLD`, mặc định 0.7); fact rào đón/kế hoạch bị báo "chưa lưu".
    - B2: fact decay theo thời gian kể từ lần nhắc cuối và theo số lần nhắc; dưới ngưỡng thì
      hỏi xác nhận thay vì khẳng định, dưới `DECAY_DROP_BELOW` thì xoá khỏi User.md.
      `today` là đồng hồ có thể thay trong test để kết quả xác định; `decay_enabled=False`
      dùng để đối chứng "không decay".
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.confidence_threshold = float(self.config.confidence_threshold)
        self.decay_enabled = True
        self.today: Callable[[], date] = date.today
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
            min_confidence=self.confidence_threshold,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id -> các khoá (user, thread) trong compact memory dùng thread đó.
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    @staticmethod
    def _memory_key(user_id: str, thread_id: str) -> str:
        # Tách tên thread theo user để hai user dùng cùng thread_id không lẫn lịch sử/summary.
        return json.dumps([user_id, thread_id], ensure_ascii=False)

    def thread_context(self, user_id: str, thread_id: str) -> dict[str, object]:
        """Context compact (messages, summary, compactions) của một (user, thread)."""

        return self.compact_memory.context(self._memory_key(user_id, thread_id))

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response": str, "mode", "prompt_tokens", "profile_updates", "low_confidence",
        "forgotten", "memory_path"}`.

        Live mode là bonus chưa triển khai, nên mọi lượt đi qua nhánh offline xác định.
        """

        key = self._memory_key(user_id, thread_id)
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        result = self._reply_offline(user_id, thread_id, message)
        context = AgentContext(user_id=user_id, memory_path=str(self.profile_store.path_for(user_id)))
        result["memory_path"] = context.memory_path
        return result

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, []))

    def _confident_updates(self, message: str) -> tuple[dict[str, str], dict[str, float], dict[str, str]]:
        updates, confidences, rejected = select_confident_updates(
            extract_profile_candidates(message), self.confidence_threshold
        )
        low = {c.field: c.value for c in rejected if updates.get(c.field) != c.value}
        return updates, confidences, low

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Thứ tự cố định của một lượt:

        0. (B2) Xoá khỏi User.md các fact đã decay quá sâu.
        1. Trích fact ổn định từ message kèm độ tin cậy; (B1) bỏ fact dưới ngưỡng.
        2. Ghi vào `User.md` (đính chính = edit đúng dòng cũ; nhắc lại = củng cố).
        3. Append message user vào compact memory (có thể kích hoạt compact).
        4. Ước lượng prompt = User.md + summary + recent (message hiện tại nằm trong recent).
        5. Sinh câu trả lời từ hồ sơ bền vững.
        6. Append câu trả lời, cộng token hội thoại và prompt cho thread.
        """

        message = str(message)
        key = self._memory_key(user_id, thread_id)
        today = self.today()

        forgotten = self.profile_store.forget_decayed(user_id, today) if self.decay_enabled else []
        updates, confidences, low_confidence = self._confident_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates, confidences, today)

        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        recent = self.compact_memory.context(key)["messages"]
        if not recent or recent[-1]["content"] != message:  # type: ignore[index]
            # Chỉ xảy ra khi keep_messages = 0: message hiện tại vẫn phải có trong prompt đúng một lần.
            prompt_tokens += estimate_tokens(message)

        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)

        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {
            "response": response,
            "mode": "offline",
            "prompt_tokens": prompt_tokens,
            "profile_updates": updates,
            "confidences": confidences,
            "low_confidence": low_confidence,
            "forgotten": forgotten,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Ngữ cảnh mang vào một lượt: User.md (không tính comment metadata) + summary + recent."""

        context = self.thread_context(user_id, thread_id)
        profile_tokens = estimate_tokens(strip_profile_metadata(self.profile_store.read_text(user_id)))
        summary_tokens = estimate_tokens(str(context["summary"]))
        recent_tokens = sum(estimate_tokens(item["content"]) for item in context["messages"])  # type: ignore[union-attr]
        return profile_tokens + summary_tokens + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Câu trả lời xác định dựa trên fact hiện hành trong `User.md`.

        Hồ sơ đã được cập nhật ở bước 2 nên câu hỏi trong thread mới (hoặc instance mới) vẫn
        trả lời được; câu trả lời chỉ khẳng định fact còn đủ tin cậy (B1/B2) và hỏi xác nhận
        với fact đã cũ.
        """

        active, stale = self.profile_store.active_facts(
            user_id, self.today(), self.confidence_threshold, decay=self.decay_enabled
        )
        updates, _, low_confidence = self._confident_updates(message)
        return compose_offline_reply(active, message, updates, stale_facts=stale, rejected=low_confidence)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
