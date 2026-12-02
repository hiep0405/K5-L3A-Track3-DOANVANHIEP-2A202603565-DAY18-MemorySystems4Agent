from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import compose_offline_reply, estimate_tokens, extract_profile_updates, merge_profile_facts
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A — chỉ có within-session memory.

    - Mỗi cặp (user, thread) có một `SessionState` riêng trên RAM; thread mới bắt đầu trống,
      kể cả khi cùng user. Không đọc/ghi `User.md`, nên tạo instance mới là quên hết.
    - Mỗi lượt, toàn bộ lịch sử của thread + message hiện tại được coi là prompt (không nén),
      nên prompt load tăng tuyến tính theo số lượt và tổng prompt tăng bậc hai.
    - Offline: "đọc" lịch sử thread bằng cùng bộ trích fact và cùng hàm sinh câu trả lời với
      Advanced, để khác biệt giữa hai agent chỉ nằm ở phạm vi ngữ cảnh/bộ nhớ.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        # thread_id -> các session key (user, thread) dùng thread đó; counter tính theo thread_id.
        self._thread_sessions: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    @staticmethod
    def _session_key(user_id: str, thread_id: str) -> str:
        # Tên thread được tách theo user: user khác dùng cùng thread_id không thấy lịch sử của nhau.
        return json.dumps([user_id, thread_id], ensure_ascii=False)

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response": str, "mode", "prompt_tokens"}`.

        Live mode là bonus chưa triển khai, nên mọi lượt đi qua nhánh offline xác định.
        """

        key = self._session_key(user_id, thread_id)
        keys = self._thread_sessions.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return self._reply_offline(key, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].token_usage for key in self._thread_sessions.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].prompt_tokens_processed for key in self._thread_sessions.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Một lượt offline. `thread_id` ở đây là session key đã gắn user (xem `reply`).

        1. Prompt của lượt = toàn bộ message cũ của session + message hiện tại (đếm một lần).
        2. Fact chỉ lấy từ chính lịch sử session này + message hiện tại.
        3. Sinh câu trả lời xác định, lưu cả hai message, cộng counter.
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        message = str(message)

        history_facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                history_facts = merge_profile_facts(history_facts, extract_profile_updates(item["content"]))
        updates = extract_profile_updates(message)
        facts = merge_profile_facts(history_facts, updates)

        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages) + estimate_tokens(message)
        response = compose_offline_reply(facts, message, updates)

        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
