import contextvars
import os
import time
from queue import Empty, Queue
from threading import Thread

from dotenv import load_dotenv
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_openrouter import ChatOpenRouter

load_dotenv()

# Pinned: the "openrouter/free" router can hand a request to a tiny model, so quality swings.
DEFAULT_MODEL = "z-ai/glm-5.3:free"
DEADLINE_SECONDS = 150
BUSY = {429, 502, 503, 529}
BUSY_WAIT_SECONDS = 6


def model_name() -> str:
    return os.getenv("MODEL") or DEFAULT_MODEL


def get_llm() -> Runnable:
    chat = ChatOpenRouter(
        model=model_name(),
        temperature=0,
        reasoning={"effort": "low"},
        max_retries=0,  # retried below, where the daily limit can be told apart from a busy moment
    )
    return with_deadline(chat, DEADLINE_SECONDS)


def with_deadline(chat: Runnable, seconds: float) -> Runnable:
    """Give up on a call after a fixed time.

    The client's own timeout only fires on silence, and OpenRouter sends keep-alive bytes while
    a request waits in a queue, so a busy free model could otherwise hang for many minutes.
    """

    def call(messages, config: RunnableConfig):
        answer: Queue = Queue()
        end = time.monotonic() + seconds

        def work():
            while True:
                try:
                    return answer.put((chat.invoke(messages, config), None))
                except Exception as error:  # noqa: BLE001 - handed to the caller below
                    if not is_busy(error) or time.monotonic() + BUSY_WAIT_SECONDS > end:
                        return answer.put((None, error))
                time.sleep(BUSY_WAIT_SECONDS)

        # copy_context keeps LangSmith tracing attached to the right run
        Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
        try:
            message, error = answer.get(timeout=seconds)
        except Empty:
            raise TimeoutError(f"The model did not answer within {seconds:g} seconds") from None
        if error:
            raise error
        return message

    return RunnableLambda(call)


def is_busy(error: Exception) -> bool:
    """True for a short overload. The free daily limit is also a 429, but waiting won't help."""
    return getattr(error, "status_code", None) in BUSY and "per-day" not in str(error)
