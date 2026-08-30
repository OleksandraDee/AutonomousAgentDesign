"""Автоматичне тестування Travel Planning ReAct Agent.

Можливі режими запуску:

    python test_runner.py
        Запускає всі test cases.

    python test_runner.py --test TC-005
        Запускає тільки вказаний test case.

При вибірковому запуску попередні результати з test_results.json
зберігаються, а результат вибраного тесту оновлюється.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from agent import run_agent


OUTPUT_FILE = Path("test_results.json")


# =====================================================================
# Test cases
# =====================================================================

TEST_CASES = [
    {
        "test_id": "TC-001",
        "complexity": "simple",
        "query": "Яка погода у Warsaw?",
        "expected": (
            "Агент повинен використати get_weather для Warsaw "
            "та повідомити погоду."
        ),
        "required_tools": [
            "get_weather",
        ],
    },
    {
        "test_id": "TC-002",
        "complexity": "simple",
        "query": (
            "Розкажи основну туристичну інформацію про Vienna."
        ),
        "expected": (
            "Агент повинен використати get_destination_info "
            "для Vienna та повернути інформацію про напрямок."
        ),
        "required_tools": [
            "get_destination_info",
        ],
    },
    {
        "test_id": "TC-003",
        "complexity": "medium",
        "query": (
            "Порівняй погоду у Warsaw та Prague. "
            "Скажи, де тепліше і де менша ймовірність дощу."
        ),
        "expected": (
            "Агент повинен отримати погоду для Warsaw і Prague "
            "та порівняти результати."
        ),
        "required_tools": [
            "get_weather",
        ],
        "minimum_tool_calls": 2,
    },
    {
        "test_id": "TC-004",
        "complexity": "medium",
        "query": (
            "Я хочу полетіти з Warsaw до Prague економ-класом. "
            "Знайди рейс і також перевір погоду у Prague."
        ),
        "expected": (
            "Агент повинен використати search_flights "
            "для Warsaw -> Prague та get_weather для Prague."
        ),
        "required_tools": [
            "search_flights",
            "get_weather",
        ],
    },
    {
        "test_id": "TC-005",
        "complexity": "complex",
        "query": (
            "Сплануй триденну подорож з Warsaw до Prague "
            "для одного мандрівника. "
            "Знайди економ-рейс, перевір погоду у Prague, "
            "отримай рекомендований денний бюджет для Prague "
            "і порахуй загальну вартість подорожі, "
            "включно з перельотом."
        ),
        "expected": (
            "Агент повинен використати search_flights, "
            "get_weather, get_destination_info та "
            "calculate_trip_budget, після чого сформувати "
            "підсумковий план подорожі."
        ),
        "required_tools": [
            "search_flights",
            "get_weather",
            "get_destination_info",
            "calculate_trip_budget",
        ],
    },
]


# =====================================================================
# Tool-call extraction
# =====================================================================


def extract_tool_calls(
    trajectory: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Витягує фактично виконані tool calls із trajectory."""
    calls: list[dict[str, Any]] = []

    for entry in trajectory:
        if entry.get("node_name") != "tools":
            continue

        for call in entry.get("tool_calls", []):
            calls.append(
                {
                    "name": call.get("name"),
                    "args": call.get("args", {}),
                }
            )

    return calls


# =====================================================================
# Evaluation
# =====================================================================


def evaluate_test(
    *,
    result: dict[str, Any],
    required_tools: list[str],
    minimum_tool_calls: int | None = None,
) -> tuple[bool, list[str]]:
    """Оцінює тест за реально виконаними tool calls."""
    reasons: list[str] = []

    tool_calls = extract_tool_calls(
        result["trajectory"]
    )

    used_tool_names = [
        call["name"]
        for call in tool_calls
    ]

    # Перевірка required tools.
    missing_tools = [
        tool_name
        for tool_name in required_tools
        if tool_name not in used_tool_names
    ]

    if missing_tools:
        reasons.append(
            "Не використано required tools: "
            + ", ".join(missing_tools)
        )

    # Перевірка мінімальної кількості tool calls.
    if (
        minimum_tool_calls is not None
        and len(tool_calls) < minimum_tool_calls
    ):
        reasons.append(
            "Недостатня кількість tool calls: "
            f"{len(tool_calls)} < {minimum_tool_calls}"
        )

    # Перевірка structured status.
    if result.get("status") != "success":
        reasons.append(
            "Фінальний status не success: "
            f"{result.get('status')}"
        )

    # Перевірка фінальної відповіді.
    if not result.get("answer", "").strip():
        reasons.append(
            "Фінальна відповідь порожня."
        )

    return len(reasons) == 0, reasons


# =====================================================================
# Single test execution
# =====================================================================


def run_test_case(
    test_case: dict[str, Any],
) -> dict[str, Any]:
    """Запускає один test case."""
    print("\n" + "=" * 70)

    print(
        f"{test_case['test_id']} "
        f"[{test_case['complexity'].upper()}]"
    )

    print(
        f"Query: {test_case['query']}"
    )

    started_at = time.monotonic()

    try:
        result = run_agent(
            test_case["query"]
        )

        elapsed_ms = (
            time.monotonic() - started_at
        ) * 1000

        tool_calls = extract_tool_calls(
            result["trajectory"]
        )

        passed, reasons = evaluate_test(
            result=result,
            required_tools=test_case["required_tools"],
            minimum_tool_calls=test_case.get(
                "minimum_tool_calls"
            ),
        )

        status = "PASS" if passed else "FAIL"

        print(
            f"Result: {status}"
        )

        print(
            f"Agent status: {result['status']}"
        )

        print(
            f"Steps: {result['steps']}"
        )

        print(
            "Tools: "
            + (
                ", ".join(
                    call["name"]
                    for call in tool_calls
                )
                if tool_calls
                else "none"
            )
        )

        print(
            f"Elapsed: {elapsed_ms:.2f} ms"
        )

        print(
            f"Answer: {result['answer']}"
        )

        if reasons:
            print("Reasons:")

            for reason in reasons:
                print(
                    f"  - {reason}"
                )

        return {
            "test_id": test_case["test_id"],
            "complexity": test_case["complexity"],
            "query": test_case["query"],
            "expected": test_case["expected"],
            "required_tools": test_case["required_tools"],
            "actual": result["answer"],
            "status": status,
            "agent_status": result["status"],
            "steps": result["steps"],
            "tool_calls": tool_calls,
            "tool_call_count": len(tool_calls),
            "elapsed_ms": round(
                elapsed_ms,
                2,
            ),
            "stop_reason": result.get(
                "stop_reason"
            ),
            "evaluation_notes": reasons,
        }

    except Exception as exc:
        elapsed_ms = (
            time.monotonic() - started_at
        ) * 1000

        error_message = (
            f"{type(exc).__name__}: {exc}"
        )

        print("Result: ERROR")

        print(
            f"Error: {error_message}"
        )

        return {
            "test_id": test_case["test_id"],
            "complexity": test_case["complexity"],
            "query": test_case["query"],
            "expected": test_case["expected"],
            "required_tools": test_case["required_tools"],
            "actual": None,
            "status": "ERROR",
            "agent_status": "error",
            "steps": 0,
            "tool_calls": [],
            "tool_call_count": 0,
            "elapsed_ms": round(
                elapsed_ms,
                2,
            ),
            "stop_reason": error_message,
            "evaluation_notes": [
                error_message
            ],
        }


# =====================================================================
# Existing results
# =====================================================================


def load_existing_results() -> list[dict[str, Any]]:
    """Завантажує попередні test results, якщо файл існує."""
    if not OUTPUT_FILE.exists():
        return []

    try:
        with OUTPUT_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        return data.get(
            "tests",
            []
        )

    except (
        json.JSONDecodeError,
        OSError,
    ):
        print(
            "[WARNING] Не вдалося прочитати "
            "існуючий test_results.json."
        )

        return []


def merge_results(
    existing_results: list[dict[str, Any]],
    new_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Оновлює тільки повторно запущені test cases."""
    results_by_id = {
        result["test_id"]: result
        for result in existing_results
    }

    for result in new_results:
        results_by_id[
            result["test_id"]
        ] = result

    # Зберігаємо порядок TC-001 ... TC-005.
    ordered_results = []

    for test_case in TEST_CASES:
        test_id = test_case["test_id"]

        if test_id in results_by_id:
            ordered_results.append(
                results_by_id[test_id]
            )

    return ordered_results


# =====================================================================
# JSON output
# =====================================================================


def save_results(
    results: list[dict[str, Any]],
) -> None:
    """Зберігає test_results.json."""
    passed = sum(
        result["status"] == "PASS"
        for result in results
    )

    failed = sum(
        result["status"] == "FAIL"
        for result in results
    )

    errors = sum(
        result["status"] == "ERROR"
        for result in results
    )

    output = {
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "errors": errors,
        },
        "tests": results,
    }

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2,
        )


# =====================================================================
# CLI
# =====================================================================


def parse_arguments() -> argparse.Namespace:
    """Читає command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Test runner для Travel Planning "
            "ReAct Agent."
        )
    )

    parser.add_argument(
        "--test",
        type=str,
        default=None,
        help=(
            "Запустити тільки один test case, "
            "наприклад TC-005."
        ),
    )

    return parser.parse_args()


# =====================================================================
# Main
# =====================================================================


def main() -> None:
    """Запускає повний або вибірковий набір тестів."""
    args = parse_arguments()

    print(
        "=== Travel Planning ReAct Agent Tests ==="
    )

    # ---------------------------------------------------------------
    # Вибір test cases
    # ---------------------------------------------------------------

    if args.test:
        selected_test_id = (
            args.test.strip().upper()
        )

        selected_cases = [
            test_case
            for test_case in TEST_CASES
            if (
                test_case["test_id"]
                == selected_test_id
            )
        ]

        if not selected_cases:
            available = ", ".join(
                test_case["test_id"]
                for test_case in TEST_CASES
            )

            raise ValueError(
                f"Невідомий test id: "
                f"{selected_test_id}. "
                f"Доступні: {available}"
            )

        print(
            "Selective mode: "
            f"{selected_test_id}"
        )

    else:
        selected_cases = TEST_CASES

        print(
            "Full test suite mode"
        )

    # ---------------------------------------------------------------
    # Run selected cases
    # ---------------------------------------------------------------

    new_results = []

    for test_case in selected_cases:
        result = run_test_case(
            test_case
        )

        new_results.append(
            result
        )

    # ---------------------------------------------------------------
    # Merge with previous results
    # ---------------------------------------------------------------

    if args.test:
        existing_results = (
            load_existing_results()
        )

        final_results = merge_results(
            existing_results,
            new_results,
        )

    else:
        final_results = new_results

    # ---------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------

    save_results(
        final_results
    )

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------

    passed = sum(
        result["status"] == "PASS"
        for result in final_results
    )

    failed = sum(
        result["status"] == "FAIL"
        for result in final_results
    )

    errors = sum(
        result["status"] == "ERROR"
        for result in final_results
    )

    print("\n" + "=" * 70)

    print("TEST SUMMARY")

    print(
        f"Total stored: {len(final_results)}"
    )

    print(
        f"PASS:         {passed}"
    )

    print(
        f"FAIL:         {failed}"
    )

    print(
        f"ERROR:        {errors}"
    )

    print(
        "\nResults saved to "
        "test_results.json"
    )


if __name__ == "__main__":
    main()