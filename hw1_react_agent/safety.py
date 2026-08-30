"""Захисні механізми для Travel Planning ReAct Agent.

Модуль реалізує:
- обмеження максимальної кількості кроків;
- загальний timeout через time.monotonic();
- детекцію повторюваних однакових tool calls.
"""

from __future__ import annotations

import json
import time
from collections import deque
from typing import Any


MAX_STEPS = 10
TIMEOUT_SECONDS = 120.0
LOOP_REPEAT_LIMIT = 3


class AgentSafetyError(RuntimeError):
    """Базова помилка захисного механізму агента."""


class MaxStepsExceeded(AgentSafetyError):
    """Агент досяг максимально дозволеної кількості кроків."""


class AgentTimeoutExceeded(AgentSafetyError):
    """Агент перевищив загальний дозволений час виконання."""


class AgentLoopDetected(AgentSafetyError):
    """Виявлено повторення однакового tool call."""


def check_max_steps(
    step_count: int,
    max_steps: int = MAX_STEPS,
) -> None:
    """Перевіряє, чи не вичерпано ліміт кроків агента."""
    if step_count >= max_steps:
        raise MaxStepsExceeded(
            f"Досягнуто максимальний ліміт кроків: {max_steps}."
        )


def check_timeout(
    start_time: float,
    timeout_seconds: float = TIMEOUT_SECONDS,
) -> None:
    """Перевіряє загальний timeout виконання агента."""
    elapsed = time.monotonic() - start_time

    if elapsed >= timeout_seconds:
        raise AgentTimeoutExceeded(
            f"Перевищено timeout {timeout_seconds:.0f} секунд. "
            f"Фактичний час: {elapsed:.2f} секунд."
        )


class LoopDetector:
    """Виявляє повторення однакових послідовних tool calls.

    Tool call вважається однаковим, якщо збігаються:
    - назва tool;
    - аргументи tool.

    Якщо той самий виклик повторюється LOOP_REPEAT_LIMIT разів
    поспіль, агент повинен завершити виконання.
    """

    def __init__(
        self,
        repeat_limit: int = LOOP_REPEAT_LIMIT,
    ) -> None:
        if repeat_limit < 2:
            raise ValueError("repeat_limit повинен бути не менше 2.")

        self.repeat_limit = repeat_limit
        self._history: deque[str] = deque(maxlen=repeat_limit)

    @staticmethod
    def _make_signature(
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        """Створює стабільний підпис tool call."""
        normalized_arguments = json.dumps(
            arguments,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

        return f"{tool_name}:{normalized_arguments}"

    def register(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> None:
        """Реєструє tool call і перевіряє повторення."""
        signature = self._make_signature(tool_name, arguments)
        self._history.append(signature)

        if (
            len(self._history) == self.repeat_limit
            and len(set(self._history)) == 1
        ):
            raise AgentLoopDetected(
                f"Виявлено зациклення: tool '{tool_name}' "
                f"з однаковими аргументами було викликано "
                f"{self.repeat_limit} рази поспіль."
            )

    def reset(self) -> None:
        """Очищає історію між незалежними запусками агента."""
        self._history.clear()


# =====================================================================
# Локальні перевірки safety-механізмів
# =====================================================================

if __name__ == "__main__":
    print("=== Перевірка safety mechanisms ===")

    # 1. Нормальний step count
    try:
        check_max_steps(5)
        print("[PASS] step_count у дозволених межах")
    except MaxStepsExceeded:
        print("[FAIL] Коректний step_count був відхилений")

    # 2. Max steps
    try:
        check_max_steps(MAX_STEPS)
        print("[FAIL] max_steps не спрацював")
    except MaxStepsExceeded as exc:
        print(f"[PASS] max_steps: {exc}")

    # 3. Нормальний timeout
    try:
        start = time.monotonic()
        check_timeout(start)
        print("[PASS] timeout не спрацьовує передчасно")
    except AgentTimeoutExceeded:
        print("[FAIL] timeout спрацював передчасно")

    # 4. Примусовий timeout без реального очікування 120 секунд
    try:
        fake_start = time.monotonic() - (TIMEOUT_SECONDS + 1)
        check_timeout(fake_start)
        print("[FAIL] timeout не спрацював")
    except AgentTimeoutExceeded as exc:
        print(f"[PASS] timeout: {exc}")

    # 5. Loop detection
    detector = LoopDetector()

    try:
        detector.register("get_weather", {"city": "Warsaw"})
        detector.register("get_weather", {"city": "Warsaw"})

        print("[PASS] два однакові виклики ще дозволені")

        detector.register("get_weather", {"city": "Warsaw"})

        print("[FAIL] loop detector не спрацював")

    except AgentLoopDetected as exc:
        print(f"[PASS] loop detector: {exc}")

    # 6. Різні calls не повинні вважатися циклом
    detector.reset()

    try:
        detector.register("get_weather", {"city": "Warsaw"})
        detector.register("get_weather", {"city": "Prague"})
        detector.register("get_weather", {"city": "Warsaw"})

        print("[PASS] різні tool calls не вважаються циклом")

    except AgentLoopDetected:
        print("[FAIL] loop detector дав false positive")