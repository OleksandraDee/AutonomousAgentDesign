"""JSON-логування повної траєкторії ReAct-агента."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_TRAJECTORY_FILE = "trajectory.json"


def _truncate(value: Any, max_length: int = 500) -> str:
    """Перетворює значення на текст і обмежує його довжину."""
    if value is None:
        return ""

    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )
        except (TypeError, ValueError):
            text = str(value)

    return text[:max_length]


class TrajectoryLogger:
    """Зберігає хронологічну траєкторію виконання агента у JSON.

    Кожен запис містить поля, визначені умовою домашнього завдання:
    step_number, node_name, input, output, tool_calls,
    timestamp та duration_ms.
    """

    def __init__(
        self,
        file_path: str | Path = DEFAULT_TRAJECTORY_FILE,
    ) -> None:
        self.file_path = Path(file_path)
        self.entries: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Очищає траєкторію поточного запуску."""
        self.entries.clear()

    def log_step(
        self,
        *,
        step_number: int,
        node_name: str,
        input_data: Any,
        output_data: Any,
        tool_calls: list[dict[str, Any]] | None,
        duration_ms: float,
    ) -> None:
        """Додає один структурований запис до траєкторії."""
        entry = {
            "step_number": step_number,
            "node_name": node_name,
            "input": _truncate(input_data),
            "output": _truncate(output_data),
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "duration_ms": round(duration_ms, 2),
        }

        self.entries.append(entry)

    def save(self) -> None:
        """Записує поточну траєкторію у JSON-файл."""
        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.file_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                self.entries,
                file,
                ensure_ascii=False,
                indent=2,
            )

    def log_and_save(
        self,
        *,
        step_number: int,
        node_name: str,
        input_data: Any,
        output_data: Any,
        tool_calls: list[dict[str, Any]] | None,
        duration_ms: float,
    ) -> None:
        """Додає запис і відразу зберігає trajectory.json."""
        self.log_step(
            step_number=step_number,
            node_name=node_name,
            input_data=input_data,
            output_data=output_data,
            tool_calls=tool_calls,
            duration_ms=duration_ms,
        )
        self.save()


# =====================================================================
# Локальна перевірка logger
# =====================================================================

if __name__ == "__main__":
    logger = TrajectoryLogger("trajectory_test.json")

    logger.reset()

    logger.log_step(
        step_number=1,
        node_name="agent",
        input_data={
            "query": "Яка погода у Warsaw?",
        },
        output_data={
            "action": "get_weather",
        },
        tool_calls=[
            {
                "name": "get_weather",
                "args": {
                    "city": "Warsaw",
                },
            }
        ],
        duration_ms=125.43,
    )

    logger.log_step(
        step_number=2,
        node_name="tools",
        input_data={
            "name": "get_weather",
            "args": {
                "city": "Warsaw",
            },
        },
        output_data={
            "ok": True,
            "temperature_c": 12,
        },
        tool_calls=[],
        duration_ms=2.18,
    )

    logger.save()

    required_fields = {
        "step_number",
        "node_name",
        "input",
        "output",
        "tool_calls",
        "timestamp",
        "duration_ms",
    }

    if len(logger.entries) != 2:
        print("[FAIL] Logger повинен містити 2 записи")

    elif all(
        required_fields.issubset(entry.keys())
        for entry in logger.entries
    ):
        print("[PASS] TrajectoryLogger створив 2 валідні записи")
        print("[PASS] Усі обов'язкові поля присутні")
        print("[PASS] Файл trajectory_test.json створено")

    else:
        print("[FAIL] У trajectory відсутні обов'язкові поля")