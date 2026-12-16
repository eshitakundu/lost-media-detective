import time

import pytest
from langchain_core.runnables import RunnableLambda

from src import llm
from src.llm import with_deadline


def test_slow_model_is_abandoned():
    slow = with_deadline(RunnableLambda(lambda _: time.sleep(5)), seconds=0.05)
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        slow.invoke("hi")
    assert time.monotonic() - started < 2


def test_answers_and_errors_pass_through():
    assert with_deadline(RunnableLambda(str.upper), seconds=5).invoke("hi") == "HI"
    with pytest.raises(ZeroDivisionError):
        with_deadline(RunnableLambda(lambda _: 1 / 0), seconds=5).invoke("hi")


class ApiError(Exception):
    status_code = 429


@pytest.mark.parametrize(("message", "calls"), [("try again", 3), ("free-models-per-day", 1)])
def test_retries_a_busy_model_but_not_the_daily_limit(monkeypatch, message, calls):
    monkeypatch.setattr(llm, "BUSY_WAIT_SECONDS", 0.01)
    made = []

    def chat(_):
        made.append(1)
        if len(made) < 3:
            raise ApiError(message)
        return "ok"

    model = with_deadline(RunnableLambda(chat), seconds=5)
    if calls == 1:
        with pytest.raises(ApiError):
            model.invoke("hi")
    else:
        assert model.invoke("hi") == "ok"
    assert len(made) == calls
