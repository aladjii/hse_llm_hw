import contextlib
from datetime import date
from unittest import mock

import agents
import pytest
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from travel_agent.patterns.plan_and_execute import create_plan_and_execute_agent
from travel_agent.patterns.reflection import create_reflection_agent
from travel_agent.runner import run_agent


def _response(text: str) -> agents.ModelResponse:
    return agents.ModelResponse(
        output=[
            ResponseOutputMessage(
                id="message-1",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText(type="output_text", text=text, annotations=[])
                ],
            )
        ],
        usage=agents.Usage(),
        response_id=None,
    )


@pytest.fixture
def model():
    model = mock.create_autospec(agents.Model, instance=True)
    model.get_retry_advice.return_value = None
    with mock.patch.object(agents.OpenAIProvider, "get_model", return_value=model):
        yield model


@pytest.mark.asyncio
@pytest.mark.parametrize("feedback", ["APPROVED", "Include the total price."])
async def test_reflection_reviews_and_only_revises_when_needed(model, feedback):
    agent = create_reflection_agent([], "test-model")
    outputs = ["Draft with options", feedback]
    if feedback != "APPROVED":
        outputs.append("Revised options with total")
    model.get_response.side_effect = [_response(output) for output in outputs]

    with contextlib.closing(agents.SQLiteSession("reflection")) as session:
        answer = await run_agent(
            agent, "Find a hotel for three.", session, tracing_disabled=True
        )
        history = await session.get_items()

    calls = model.get_response.await_args_list
    assert len(calls) == len(outputs)
    assert "Draft with options" in calls[1].kwargs["system_instructions"]
    assert "Find a hotel for three." in str(calls[1].kwargs["input"])
    assert not calls[1].kwargs["tools"]
    if len(calls) == 3:
        assert feedback in calls[2].kwargs["system_instructions"]
        assert "Draft with options" in str(calls[2].kwargs["input"])
    assert answer == (outputs[0] if feedback == "APPROVED" else outputs[-1])
    assert [item["content"] for item in history] == [
        "Find a hotel for three.",
        answer,
    ]


@pytest.mark.asyncio
async def test_plan_passes_findings_between_steps_and_keeps_visible_history(model):
    agent = create_plan_and_execute_agent([], "test-model")
    model.get_response.side_effect = [
        _response(text)
        for text in (
            "Find flights\nFind accommodation",
            "Flight arrives at 18:00.",
            "Hotel has late check-in.",
            "Take the flight and book the hotel.",
        )
    ]

    with contextlib.closing(agents.SQLiteSession("plan")) as session:
        await session.add_items(
            [
                {"role": "user", "content": "My budget is EUR 800."},
                {"role": "assistant", "content": "Which destination?"},
            ]
        )
        answer = await run_agent(agent, "Lisbon.", session, tracing_disabled=True)
        history = await session.get_items()

    calls = model.get_response.await_args_list
    assert len(calls) == 4
    assert all("My budget is EUR 800." in str(call.kwargs["input"]) for call in calls)
    assert "Current step: Find flights" in calls[1].kwargs["system_instructions"]
    assert "Current step: Find accommodation" in calls[2].kwargs["system_instructions"]
    assert "Flight arrives at 18:00." in calls[2].kwargs["system_instructions"]
    assert "Flight arrives at 18:00." in calls[3].kwargs["system_instructions"]
    assert "Hotel has late check-in." in calls[3].kwargs["system_instructions"]
    assert not calls[0].kwargs["tools"]
    assert not calls[3].kwargs["tools"]
    assert answer == "Take the flight and book the hotel."
    assert [item["content"] for item in history] == [
        "My budget is EUR 800.",
        "Which destination?",
        "Lisbon.",
        answer,
    ]


@pytest.mark.asyncio
async def test_tool_limit_finishes_with_available_results(model):
    agent = create_reflection_agent([], "test-model")
    model.get_response.side_effect = [
        agents.ModelResponse(
            output=[
                ResponseFunctionToolCall(
                    type="function_call",
                    call_id="date-1",
                    name="get_current_date",
                    arguments="{}",
                )
            ],
            usage=agents.Usage(),
            response_id=None,
        ),
        _response("I verified the date."),
        _response("APPROVED"),
    ]

    with contextlib.closing(agents.SQLiteSession("limit")) as session:
        answer = await run_agent(
            agent, "What is today's date?", session, max_turns=1, tracing_disabled=True
        )

    finish = model.get_response.await_args_list[1].kwargs
    reviewer = model.get_response.await_args_list[2].kwargs
    assert not finish["tools"]
    for call in (finish, reviewer):
        assert date.today().isoformat() in call["system_instructions"]
        assert call["input"] == [{"role": "user", "content": "What is today's date?"}]
    assert answer == "I verified the date."
