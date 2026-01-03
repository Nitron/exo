# Check tasks are complete before runner is ever ready.
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Callable

import pytest

import exo.worker.runner.runner as mlx_runner
from exo.shared.types.api import ChatCompletionMessage
from exo.shared.types.chunks import TokenChunk
from exo.shared.types.events import (
    ChunkGenerated,
    Event,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskStatusUpdated,
)
from exo.shared.types.tasks import (
    ChatCompletion,
    ChatCompletionTaskParams,
    ConnectToGroup,
    LoadModel,
    Shutdown,
    StartWarmup,
    Task,
    TaskStatus,
)
from exo.shared.types.worker.runners import (
    RunnerConnected,
    RunnerConnecting,
    RunnerIdle,
    RunnerLoaded,
    RunnerLoading,
    RunnerReady,
    RunnerRunning,
    RunnerShutdown,
    RunnerWarmingUp,
)
from exo.utils.channels import mp_channel

from ...constants import (
    CHAT_COMPLETION_TASK_ID,
    COMMAND_1_ID,
    INITIALIZATION_TASK_ID,
    INSTANCE_1_ID,
    LOAD_TASK_ID,
    MODEL_A_ID,
    NODE_A,
    RUNNER_1_ID,
    SHUTDOWN_TASK_ID,
    WARMUP_TASK_ID,
)
from ..conftest import get_bound_mlx_ring_instance


def make_nothin[T, U, V](res: T) -> Callable[[], T]:
    def nothin(*_1: U, **_2: V) -> T:
        return res

    return nothin


nothin = make_nothin(None)


@dataclass
class FakeBatchResponse:
    """Fake response from BatchGenerator.next()"""

    uid: int
    token: int
    logprobs: object
    finish_reason: str | None
    prompt_cache: Callable[[], list[object]]


class FakeBatchGenerator:
    """Mock BatchGenerator for testing."""

    def __init__(self, *args: object, **kwargs: object):
        self._uid_counter = 0
        self._pending: dict[int, int] = {}  # uid -> tokens_remaining
        self.active_batch: bool = False

    def insert(
        self,
        prompts: list[object],
        max_tokens: list[int] | None = None,
        caches: object = None,
    ) -> list[int]:
        uids = []
        for i, _ in enumerate(prompts):
            uid = self._uid_counter
            self._uid_counter += 1
            # Each request will generate 1 token then finish
            self._pending[uid] = 1
            uids.append(uid)
        self.active_batch = len(self._pending) > 0
        return uids

    def next(self) -> list[FakeBatchResponse]:
        responses = []
        completed = []
        for uid, remaining in self._pending.items():
            # Generate one token per request
            finish_reason = "stop" if remaining <= 1 else None
            responses.append(
                FakeBatchResponse(
                    uid=uid,
                    token=0,
                    logprobs=None,
                    finish_reason=finish_reason,
                    prompt_cache=lambda: [],
                )
            )
            if finish_reason:
                completed.append(uid)
            else:
                self._pending[uid] = remaining - 1

        for uid in completed:
            del self._pending[uid]

        self.active_batch = len(self._pending) > 0
        return responses

    def remove(self, uids: list[int]) -> None:
        for uid in uids:
            self._pending.pop(uid, None)
        self.active_batch = len(self._pending) > 0


INIT_TASK = ConnectToGroup(
    task_id=INITIALIZATION_TASK_ID,
    instance_id=INSTANCE_1_ID,
)

LOAD_TASK = LoadModel(
    task_id=LOAD_TASK_ID,
    instance_id=INSTANCE_1_ID,
)

WARMUP_TASK = StartWarmup(
    task_id=WARMUP_TASK_ID,
    instance_id=INSTANCE_1_ID,
)

SHUTDOWN_TASK = Shutdown(
    task_id=SHUTDOWN_TASK_ID,
    instance_id=INSTANCE_1_ID,
    runner_id=RUNNER_1_ID,
)

CHAT_PARAMS = ChatCompletionTaskParams(
    model=str(MODEL_A_ID),
    messages=[ChatCompletionMessage(role="user", content="hello")],
    stream=True,
    max_tokens=4,
    temperature=0.0,
)

CHAT_TASK = ChatCompletion(
    task_id=CHAT_COMPLETION_TASK_ID,
    command_id=COMMAND_1_ID,
    task_params=CHAT_PARAMS,
    instance_id=INSTANCE_1_ID,
)


def assert_events_equal(test_events: Iterable[Event], true_events: Iterable[Event]):
    for test_event, true_event in zip(test_events, true_events, strict=True):
        test_event.event_id = true_event.event_id
        assert test_event == true_event, f"{test_event} != {true_event}"


@pytest.fixture
def patch_out_mlx(monkeypatch: pytest.MonkeyPatch):
    # initialize_mlx returns a "group" equal to 1
    monkeypatch.setattr(mlx_runner, "initialize_mlx", make_nothin(1))
    monkeypatch.setattr(mlx_runner, "load_mlx_items", make_nothin((1, 1, 1)))
    monkeypatch.setattr(mlx_runner, "warmup_inference", make_nothin(1))
    monkeypatch.setattr(mlx_runner, "_check_for_debug_prompts", nothin)
    monkeypatch.setattr(mlx_runner, "apply_chat_template", make_nothin("fake prompt"))
    monkeypatch.setattr(mlx_runner, "mx_barrier", nothin)

    # Mock BatchGenerator with our fake implementation
    monkeypatch.setattr(mlx_runner, "BatchGenerator", FakeBatchGenerator)

    # Mock tokenizer.encode to return a list of tokens
    class FakeTokenizer:
        eos_token_ids: list[int] = [2]  # Fake EOS token

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3]

        def decode(self, tokens: list[int]) -> str:
            return "hi"

    # Mock TokenizerWrapper isinstance check to accept FakeTokenizer
    monkeypatch.setattr(mlx_runner, "TokenizerWrapper", FakeTokenizer)

    # Update load_mlx_items to return our fake tokenizer
    monkeypatch.setattr(
        mlx_runner, "load_mlx_items", lambda *args, **kwargs: (1, FakeTokenizer(), 1)
    )


def _run(tasks: Iterable[Task]):
    bound_instance = get_bound_mlx_ring_instance(
        instance_id=INSTANCE_1_ID,
        model_id=MODEL_A_ID,
        runner_id=RUNNER_1_ID,
        node_id=NODE_A,
    )

    task_sender, task_receiver = mp_channel[Task]()
    event_sender, event_receiver = mp_channel[Event]()

    with task_sender, event_receiver:
        for t in tasks:
            task_sender.send(t)

        # worst monkeypatch known to man
        # this is some c++ nonsense
        event_sender.close = nothin
        event_sender.join = nothin
        task_receiver.close = nothin
        task_receiver.join = nothin

        mlx_runner.main(bound_instance, event_sender, task_receiver)

        return event_receiver.collect()


def test_events_processed_in_correct_order(patch_out_mlx: pytest.MonkeyPatch):
    events = _run([INIT_TASK, LOAD_TASK, WARMUP_TASK, CHAT_TASK, SHUTDOWN_TASK])

    expected_chunk = ChunkGenerated(
        command_id=COMMAND_1_ID,
        chunk=TokenChunk(
            idx=0,
            model=MODEL_A_ID,
            text="hi",
            token_id=0,
            finish_reason="stop",
        ),
    )

    assert_events_equal(
        events,
        [
            RunnerStatusUpdated(runner_id=RUNNER_1_ID, runner_status=RunnerIdle()),
            TaskStatusUpdated(
                task_id=INITIALIZATION_TASK_ID, task_status=TaskStatus.Running
            ),
            TaskAcknowledged(task_id=INITIALIZATION_TASK_ID),
            RunnerStatusUpdated(
                runner_id=RUNNER_1_ID, runner_status=RunnerConnecting()
            ),
            TaskStatusUpdated(
                task_id=INITIALIZATION_TASK_ID, task_status=TaskStatus.Complete
            ),
            RunnerStatusUpdated(runner_id=RUNNER_1_ID, runner_status=RunnerConnected()),
            TaskStatusUpdated(task_id=LOAD_TASK_ID, task_status=TaskStatus.Running),
            TaskAcknowledged(task_id=LOAD_TASK_ID),
            RunnerStatusUpdated(runner_id=RUNNER_1_ID, runner_status=RunnerLoading()),
            TaskStatusUpdated(task_id=LOAD_TASK_ID, task_status=TaskStatus.Complete),
            RunnerStatusUpdated(runner_id=RUNNER_1_ID, runner_status=RunnerLoaded()),
            TaskStatusUpdated(task_id=WARMUP_TASK_ID, task_status=TaskStatus.Running),
            TaskAcknowledged(task_id=WARMUP_TASK_ID),
            RunnerStatusUpdated(runner_id=RUNNER_1_ID, runner_status=RunnerWarmingUp()),
            TaskStatusUpdated(task_id=WARMUP_TASK_ID, task_status=TaskStatus.Complete),
            RunnerStatusUpdated(runner_id=RUNNER_1_ID, runner_status=RunnerReady()),
            TaskStatusUpdated(
                task_id=CHAT_COMPLETION_TASK_ID, task_status=TaskStatus.Running
            ),
            TaskAcknowledged(task_id=CHAT_COMPLETION_TASK_ID),
            RunnerStatusUpdated(runner_id=RUNNER_1_ID, runner_status=RunnerRunning()),
            expected_chunk,
            TaskStatusUpdated(
                task_id=CHAT_COMPLETION_TASK_ID, task_status=TaskStatus.Complete
            ),
            # CHAT COMPLETION TASK SHOULD COMPLETE BEFORE RUNNER READY
            RunnerStatusUpdated(runner_id=RUNNER_1_ID, runner_status=RunnerReady()),
            TaskStatusUpdated(task_id=SHUTDOWN_TASK_ID, task_status=TaskStatus.Running),
            TaskAcknowledged(task_id=SHUTDOWN_TASK_ID),
            TaskStatusUpdated(
                task_id=SHUTDOWN_TASK_ID, task_status=TaskStatus.Complete
            ),
            # SPECIAL EXCEPTION FOR RUNNER SHUTDOWN
            RunnerStatusUpdated(runner_id=RUNNER_1_ID, runner_status=RunnerShutdown()),
        ],
    )
