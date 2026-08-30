"""Travel Planning ReAct Agent на LangGraph.

Архітектура:
    START
      |
      v
    agent ---- tool calls ----> tools
      ^                         |
      |_________________________|
      |
      +---- no tool calls ----> finalize ----> END

Агент використовує Gemini через LangChain та LangGraph.

Реалізовано:
- LLM -> tools -> LLM ReAct loop;
- 4 tools із tools.py;
- conditional routing;
- structured final output через Pydantic;
- max_steps;
- timeout;
- loop detection;
- JSON trajectory logging.
"""

from __future__ import annotations

import os
import time
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from logger import TrajectoryLogger
from safety import (
    AgentLoopDetected,
    AgentTimeoutExceeded,
    LoopDetector,
    MAX_STEPS,
    MaxStepsExceeded,
    TIMEOUT_SECONDS,
    check_max_steps,
    check_timeout,
)
from tools import TOOLS, TOOLS_BY_NAME


# =====================================================================
# Конфігурація
# =====================================================================

load_dotenv()

MODEL_NAME = "gemini-3.6-flash"


SYSTEM_PROMPT = """
You are a Travel Planning ReAct Agent.

Your goal is to help the user plan trips using the provided tools.

Important rules:

1. Use tools whenever the user asks for factual information that a
   provided tool can supply.

2. Do not invent weather, flight prices, destination information,
   or calculated budgets.

3. If several tool calls are necessary, perform all necessary calls.

4. Use observations returned by tools before deciding the next action.

5. Do not repeat the same tool call when its result is already available.

6. If a tool reports that data is unavailable, explain this honestly.

7. When enough information has been collected, provide a concise
   answer in Ukrainian.

8. Never claim that a tool was executed if it was not actually executed.

9. The available travel data is demonstration data. Do not present it
   as guaranteed real-time external data.

10. For a complex trip-planning request, collect all necessary
    information before producing the final answer.
""".strip()


FINALIZER_PROMPT = """
You are the final response formatter for a Travel Planning ReAct Agent.

Based only on the conversation and tool observations provided to you,
create the final answer.

Rules:
- Answer in Ukrainian.
- Do not invent information.
- Preserve numeric values returned by tools.
- If the requested information was successfully obtained, use
  status="success".
- If only part of the requested information was obtained, use
  status="partial".
- If the request could not be completed, use status="error".
- Keep the answer concise but informative.
""".strip()


# =====================================================================
# Structured output
# =====================================================================


class StructuredAgentResponse(BaseModel):
    """Структурована фінальна відповідь агента."""

    status: Literal["success", "partial", "error"] = Field(
        description=(
            "Статус виконання запиту: success, partial або error."
        )
    )

    answer: str = Field(
        description=(
            "Фінальна відповідь користувачу українською мовою."
        )
    )


# =====================================================================
# LangGraph state
# =====================================================================


class AgentState(TypedDict, total=False):
    """Стан, який передається між LangGraph nodes."""

    messages: Annotated[list[BaseMessage], add_messages]

    # Кількість виконаних graph nodes.
    step_count: int

    # Початок виконання для total timeout.
    start_time: float

    # Причина safety termination.
    stop_reason: str | None

    # Structured final response.
    final_response: dict | None


# =====================================================================
# Runtime objects
# =====================================================================


trajectory_logger = TrajectoryLogger("trajectory.json")
loop_detector = LoopDetector()

llm_with_tools = None
structured_llm = None


# =====================================================================
# LLM factories
# =====================================================================


def create_tool_llm():
    """Створює Gemini та прив'язує доступні tools."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY не знайдено. "
            "Створи файл .env і додай GOOGLE_API_KEY."
        )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
    )

    return llm.bind_tools(TOOLS)


def create_structured_llm():
    """Створює Gemini для Pydantic structured output."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "GOOGLE_API_KEY не знайдено. "
            "Створи файл .env і додай GOOGLE_API_KEY."
        )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
    )

    return llm.with_structured_output(
        StructuredAgentResponse
    )


# =====================================================================
# Helper functions
# =====================================================================


def _message_to_text(message: BaseMessage) -> str:
    """Витягує чистий текст із LangChain/Gemini message."""
    content = getattr(message, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict):
                text = block.get("text")

                if text:
                    text_parts.append(str(text))

        return "\n".join(text_parts)

    return str(content)


def _serialize_tool_calls(
    tool_calls: list[dict] | None,
) -> list[dict]:
    """Нормалізує tool calls для JSON logger."""
    result = []

    for call in tool_calls or []:
        result.append(
            {
                "name": call.get("name"),
                "args": call.get("args", {}),
                "id": call.get("id"),
            }
        )

    return result


def _safety_response(reason: str) -> dict:
    """Створює deterministic structured response при safety stop."""
    return {
        "status": "partial",
        "answer": (
            "Виконання агента було зупинено захисним механізмом. "
            f"Причина: {reason}"
        ),
    }


# =====================================================================
# Node: agent
# =====================================================================


def agent_node(state: AgentState) -> dict:
    """LLM reasoning/action node ReAct-циклу."""
    global llm_with_tools

    node_start = time.monotonic()
    step_count = state.get("step_count", 0)

    # ---------------------------------------------------------------
    # Safety checks before LLM invocation
    # ---------------------------------------------------------------

    try:
        check_max_steps(
            step_count,
            MAX_STEPS,
        )

        check_timeout(
            state["start_time"],
            TIMEOUT_SECONDS,
        )

    except (MaxStepsExceeded, AgentTimeoutExceeded) as exc:
        reason = str(exc)

        duration_ms = (
            time.monotonic() - node_start
        ) * 1000

        trajectory_logger.log_and_save(
            step_number=step_count + 1,
            node_name="agent",
            input_data="Safety check before LLM invocation",
            output_data=reason,
            tool_calls=[],
            duration_ms=duration_ms,
        )

        return {
            "step_count": step_count,
            "stop_reason": reason,
            "final_response": _safety_response(reason),
        }

    # ---------------------------------------------------------------
    # Lazy initialization
    # ---------------------------------------------------------------

    if llm_with_tools is None:
        llm_with_tools = create_tool_llm()

    # ---------------------------------------------------------------
    # LLM invocation
    # ---------------------------------------------------------------

    llm_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"],
    ]

    response = llm_with_tools.invoke(
        llm_messages
    )

    tool_calls = (
        getattr(response, "tool_calls", None)
        or []
    )

    new_step = step_count + 1

    duration_ms = (
        time.monotonic() - node_start
    ) * 1000

    trajectory_logger.log_and_save(
        step_number=new_step,
        node_name="agent",
        input_data=_message_to_text(
            state["messages"][-1]
        ),
        output_data=_message_to_text(response),
        tool_calls=_serialize_tool_calls(
            tool_calls
        ),
        duration_ms=duration_ms,
    )

    return {
        "messages": [response],
        "step_count": new_step,
        "stop_reason": None,
    }


# =====================================================================
# Node: tools
# =====================================================================


def tools_node(state: AgentState) -> dict:
    """Виконує tool calls, які вибрала LLM."""
    from langchain_core.messages import ToolMessage

    node_start = time.monotonic()
    step_count = state.get("step_count", 0)

    # ---------------------------------------------------------------
    # Timeout before tool execution
    # ---------------------------------------------------------------

    try:
        check_timeout(
            state["start_time"],
            TIMEOUT_SECONDS,
        )

    except AgentTimeoutExceeded as exc:
        reason = str(exc)

        duration_ms = (
            time.monotonic() - node_start
        ) * 1000

        trajectory_logger.log_and_save(
            step_number=step_count + 1,
            node_name="tools",
            input_data="Safety check before tool execution",
            output_data=reason,
            tool_calls=[],
            duration_ms=duration_ms,
        )

        return {
            "step_count": step_count,
            "stop_reason": reason,
            "final_response": _safety_response(reason),
        }

    # ---------------------------------------------------------------
    # Read tool calls from last AI message
    # ---------------------------------------------------------------

    last_message = state["messages"][-1]

    tool_calls = (
        getattr(last_message, "tool_calls", None)
        or []
    )

    observations = []
    executed_calls = []

    # ---------------------------------------------------------------
    # Execute selected tools
    # ---------------------------------------------------------------

    for call in tool_calls:
        tool_name = call.get("name")
        arguments = call.get("args", {})
        tool_call_id = call.get("id") or tool_name

        # -----------------------------------------------------------
        # Loop detection
        # -----------------------------------------------------------

        try:
            loop_detector.register(
                tool_name,
                arguments,
            )

        except AgentLoopDetected as exc:
            reason = str(exc)

            duration_ms = (
                time.monotonic() - node_start
            ) * 1000

            trajectory_logger.log_and_save(
                step_number=step_count + 1,
                node_name="tools",
                input_data={
                    "name": tool_name,
                    "args": arguments,
                },
                output_data=reason,
                tool_calls=[
                    {
                        "name": tool_name,
                        "args": arguments,
                    }
                ],
                duration_ms=duration_ms,
            )

            return {
                "step_count": step_count,
                "stop_reason": reason,
                "final_response": _safety_response(reason),
            }

        # -----------------------------------------------------------
        # Find and execute tool
        # -----------------------------------------------------------

        tool = TOOLS_BY_NAME.get(tool_name)

        if tool is None:
            result = {
                "ok": False,
                "error": (
                    f"Невідомий tool: {tool_name}"
                ),
            }

        else:
            try:
                result = tool.invoke(arguments)

            except Exception as exc:
                # Validation/runtime errors become observations.
                # LLM can see the error and correct its action.
                result = {
                    "ok": False,
                    "error": (
                        f"Помилка виконання tool "
                        f"'{tool_name}': "
                        f"{type(exc).__name__}: {exc}"
                    ),
                }

        # -----------------------------------------------------------
        # Observation -> ToolMessage
        # -----------------------------------------------------------

        observations.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call_id,
                name=tool_name,
            )
        )

        executed_calls.append(
            {
                "name": tool_name,
                "args": arguments,
            }
        )

    # ---------------------------------------------------------------
    # Log tools node
    # ---------------------------------------------------------------

    new_step = step_count + 1

    duration_ms = (
        time.monotonic() - node_start
    ) * 1000

    trajectory_logger.log_and_save(
        step_number=new_step,
        node_name="tools",
        input_data=executed_calls,
        output_data=[
            _message_to_text(message)
            for message in observations
        ],
        tool_calls=executed_calls,
        duration_ms=duration_ms,
    )

    return {
        "messages": observations,
        "step_count": new_step,
        "stop_reason": None,
    }


# =====================================================================
# Node: finalize
# =====================================================================


def finalize_node(state: AgentState) -> dict:
    """Формує Pydantic structured final response."""
    global structured_llm

    node_start = time.monotonic()
    step_count = state.get("step_count", 0)

    # Якщо safety вже зупинив агента,
    # не робимо додатковий LLM call.
    if state.get("stop_reason"):
        final_response = (
            state.get("final_response")
            or _safety_response(
                state["stop_reason"]
            )
        )

        return {
            "final_response": final_response,
        }

    # ---------------------------------------------------------------
    # Timeout before structured finalization
    # ---------------------------------------------------------------

    try:
        check_timeout(
            state["start_time"],
            TIMEOUT_SECONDS,
        )

    except AgentTimeoutExceeded as exc:
        reason = str(exc)

        final_response = _safety_response(reason)

        duration_ms = (
            time.monotonic() - node_start
        ) * 1000

        trajectory_logger.log_and_save(
            step_number=step_count + 1,
            node_name="finalize",
            input_data="Safety check before structured output",
            output_data=final_response,
            tool_calls=[],
            duration_ms=duration_ms,
        )

        return {
            "stop_reason": reason,
            "final_response": final_response,
        }

    # ---------------------------------------------------------------
    # Lazy initialization
    # ---------------------------------------------------------------

    if structured_llm is None:
        structured_llm = create_structured_llm()

    # ---------------------------------------------------------------
    # Перетворюємо попередню conversation у текст.
    #
    # Gemini 3.6 Flash не дозволяє починати новий request,
    # якщо останній turn є model/assistant message.
    # Тому finalizer отримує conversation як новий HumanMessage.
    # ---------------------------------------------------------------

    conversation_lines = []

    for message in state["messages"]:
        text = _message_to_text(message)

        if isinstance(message, HumanMessage):
            role = "USER"

        elif isinstance(message, AIMessage):
            role = "AGENT"

        else:
            # Тут знаходяться ToolMessage observations.
            role = "TOOL OBSERVATION"

        if text:
            conversation_lines.append(
                f"{role}:\n{text}"
            )

    conversation_text = "\n\n".join(
        conversation_lines
    )

    finalizer_input = (
        "Нижче наведена завершена траєкторія роботи "
        "Travel Planning Agent.\n\n"
        f"{conversation_text}\n\n"
        "Сформуй структуровану фінальну відповідь "
        "користувачу, використовуючи тільки інформацію "
        "з цієї траєкторії."
    )

    # ---------------------------------------------------------------
    # Structured LLM invocation
    # Останній turn тепер HumanMessage -> Gemini compatible.
    # ---------------------------------------------------------------

    structured_response = structured_llm.invoke(
        [
            SystemMessage(
                content=FINALIZER_PROMPT
            ),
            HumanMessage(
                content=finalizer_input
            ),
        ]
    )

    # ---------------------------------------------------------------
    # Normalize Pydantic/dict result
    # ---------------------------------------------------------------

    if isinstance(
        structured_response,
        StructuredAgentResponse,
    ):
        final_response = (
            structured_response.model_dump()
        )

    elif isinstance(
        structured_response,
        dict,
    ):
        final_response = (
            StructuredAgentResponse(
                **structured_response
            ).model_dump()
        )

    else:
        raise TypeError(
            "Structured LLM повернув "
            "неочікуваний тип: "
            f"{type(structured_response).__name__}"
        )

    # ---------------------------------------------------------------
    # Log finalize node
    # ---------------------------------------------------------------

    new_step = step_count + 1

    duration_ms = (
        time.monotonic() - node_start
    ) * 1000

    trajectory_logger.log_and_save(
        step_number=new_step,
        node_name="finalize",
        input_data=conversation_text,
        output_data=final_response,
        tool_calls=[],
        duration_ms=duration_ms,
    )

    return {
        "step_count": new_step,
        "final_response": final_response,
        "stop_reason": None,
    }

    # ---------------------------------------------------------------
    # Timeout before finalizer
    # ---------------------------------------------------------------

    try:
        check_timeout(
            state["start_time"],
            TIMEOUT_SECONDS,
        )

    except AgentTimeoutExceeded as exc:
        reason = str(exc)

        final_response = _safety_response(
            reason
        )

        duration_ms = (
            time.monotonic() - node_start
        ) * 1000

        trajectory_logger.log_and_save(
            step_number=step_count + 1,
            node_name="finalize",
            input_data="Safety check before structured output",
            output_data=final_response,
            tool_calls=[],
            duration_ms=duration_ms,
        )

        return {
            "stop_reason": reason,
            "final_response": final_response,
        }

    # ---------------------------------------------------------------
    # Lazy initialization
    # ---------------------------------------------------------------

    if structured_llm is None:
        structured_llm = create_structured_llm()

    # ---------------------------------------------------------------
    # Structured LLM invocation
    # ---------------------------------------------------------------

    finalizer_messages = [
        SystemMessage(
            content=FINALIZER_PROMPT
        ),
        *state["messages"],
    ]

    structured_response = (
        structured_llm.invoke(
            finalizer_messages
        )
    )

    if isinstance(
        structured_response,
        StructuredAgentResponse,
    ):
        final_response = (
            structured_response.model_dump()
        )

    elif isinstance(
        structured_response,
        dict,
    ):
        # Defensive fallback for provider-specific behavior.
        final_response = (
            StructuredAgentResponse(
                **structured_response
            ).model_dump()
        )

    else:
        raise TypeError(
            "Structured LLM повернув "
            "неочікуваний тип: "
            f"{type(structured_response).__name__}"
        )

    # ---------------------------------------------------------------
    # Log finalizer
    # ---------------------------------------------------------------

    new_step = step_count + 1

    duration_ms = (
        time.monotonic() - node_start
    ) * 1000

    trajectory_logger.log_and_save(
        step_number=new_step,
        node_name="finalize",
        input_data=(
            _message_to_text(
                state["messages"][-1]
            )
        ),
        output_data=final_response,
        tool_calls=[],
        duration_ms=duration_ms,
    )

    return {
        "step_count": new_step,
        "final_response": final_response,
        "stop_reason": None,
    }


# =====================================================================
# Routing
# =====================================================================


def route_after_agent(
    state: AgentState,
) -> str:
    """Визначає наступний node після agent."""
    if state.get("stop_reason"):
        return "finalize"

    last_message = state["messages"][-1]

    if (
        isinstance(last_message, AIMessage)
        and getattr(
            last_message,
            "tool_calls",
            None,
        )
    ):
        return "tools"

    return "finalize"


def route_after_tools(
    state: AgentState,
) -> str:
    """Повертає execution до agent або завершує safety run."""
    if state.get("stop_reason"):
        return "finalize"

    return "agent"


# =====================================================================
# Graph
# =====================================================================


def build_graph():
    """Створює та компілює LangGraph StateGraph."""
    builder = StateGraph(AgentState)

    # Nodes
    builder.add_node(
        "agent",
        agent_node,
    )

    builder.add_node(
        "tools",
        tools_node,
    )

    builder.add_node(
        "finalize",
        finalize_node,
    )

    # START -> agent
    builder.add_edge(
        START,
        "agent",
    )

    # agent -> tools/finalize
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "finalize": "finalize",
        },
    )

    # tools -> agent/finalize
    builder.add_conditional_edges(
        "tools",
        route_after_tools,
        {
            "agent": "agent",
            "finalize": "finalize",
        },
    )

    # finalize -> END
    builder.add_edge(
        "finalize",
        END,
    )

    return builder.compile()


graph = build_graph()


# =====================================================================
# Public API
# =====================================================================


def run_agent(query: str) -> dict:
    """Запускає незалежну ReAct-сесію."""
    query = query.strip()

    if not query:
        raise ValueError(
            "Query не може бути порожнім."
        )

    # Новий незалежний run.
    trajectory_logger.reset()
    loop_detector.reset()

    initial_state: AgentState = {
        "messages": [
            HumanMessage(
                content=query
            )
        ],
        "step_count": 0,
        "start_time": time.monotonic(),
        "stop_reason": None,
        "final_response": None,
    }

    result = graph.invoke(
        initial_state
    )

    trajectory_logger.save()

    final_response = (
        result.get("final_response")
        or {
            "status": "error",
            "answer": (
                "Агент завершив виконання без "
                "структурованої відповіді."
            ),
        }
    )

    return {
        "status": final_response["status"],
        "answer": final_response["answer"],
        "steps": result.get(
            "step_count",
            0,
        ),
        "stop_reason": result.get(
            "stop_reason"
        ),
        "messages": result.get(
            "messages",
            [],
        ),
        "trajectory": (
            trajectory_logger.entries.copy()
        ),
    }


# =====================================================================
# Manual demonstration
# =====================================================================


if __name__ == "__main__":
    query = "Яка погода у Warsaw?"

    print(
        "=== Travel Planning ReAct Agent ==="
    )

    print(
        f"User: {query}"
    )

    try:
        result = run_agent(
            query
        )

        print("\nAgent:")
        print(
            result["answer"]
        )

        print(
            f"\nStatus: "
            f"{result['status']}"
        )

        print(
            f"Steps: "
            f"{result['steps']}"
        )

        if result["stop_reason"]:
            print(
                "Stop reason: "
                f"{result['stop_reason']}"
            )

        print(
            "\nTrajectory saved to "
            "trajectory.json"
        )

    except Exception as exc:
        print(
            "\n[ERROR] "
            f"{type(exc).__name__}: "
            f"{exc}"
        )