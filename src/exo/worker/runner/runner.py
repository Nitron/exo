import os
import time

from anyio import WouldBlock
from mlx_lm.generate import BatchGenerator

from exo.shared.types.api import ChatCompletionMessageText, FinishReason
from exo.shared.types.chunks import TokenChunk
from exo.shared.types.common import CommandId
from exo.shared.types.events import (
    ChunkGenerated,
    Event,
    RunnerStatusUpdated,
    TaskAcknowledged,
    TaskStatusUpdated,
)
from exo.shared.types.tasks import (
    CancelTask,
    ChatCompletion,
    ConnectToGroup,
    LoadModel,
    Shutdown,
    StartWarmup,
    Task,
    TaskId,
    TaskStatus,
)
from exo.shared.types.worker.instances import BoundInstance
from exo.shared.types.worker.runners import (
    RunnerConnected,
    RunnerConnecting,
    RunnerFailed,
    RunnerIdle,
    RunnerLoaded,
    RunnerLoading,
    RunnerReady,
    RunnerRunning,
    RunnerShutdown,
    RunnerStatus,
    RunnerWarmingUp,
)
from exo.utils.channels import ClosedResourceError, MpReceiver, MpSender
from exo.worker.engines.mlx.generator.generate import warmup_inference
from exo.worker.engines.mlx.utils_mlx import (
    apply_chat_template,
    initialize_mlx,
    load_mlx_items,
    mlx_force_oom,
    mx_barrier,
)
from exo.worker.runner.bootstrap import logger


def main(
    bound_instance: BoundInstance,
    event_sender: MpSender[Event],
    task_receiver: MpReceiver[Task],
):
    instance, runner_id, shard_metadata = (
        bound_instance.instance,
        bound_instance.bound_runner_id,
        bound_instance.bound_shard,
    )
    try:
        logger.info("hello from the runner")
        if getattr(shard_metadata, "immediate_exception", False):
            raise Exception("Fake exception - runner failed to spin up.")
        if timeout := getattr(shard_metadata, "should_timeout", 0):
            time.sleep(timeout)

        setup_start_time = time.time()

        model = None
        tokenizer = None
        sampler = None
        group = None
        batch_gen: BatchGenerator | None = None
        stop_tokens: set[int] | None = None
        pending_tasks: dict[int, tuple[CommandId, TaskId]] = {}

        current_status: RunnerStatus = RunnerIdle()
        logger.info("runner created")
        event_sender.send(
            RunnerStatusUpdated(runner_id=runner_id, runner_status=current_status)
        )
        with task_receiver:
            while True:
                # Collect tasks to process this iteration
                tasks_to_process: list[Task] = []

                # If no active work, block for at least one task
                if batch_gen is None or not pending_tasks:
                    try:
                        task = task_receiver.receive()
                        tasks_to_process.append(task)
                    except Exception:
                        break

                # Drain ALL available tasks from queue (non-blocking)
                while True:
                    try:
                        task = task_receiver.receive_nowait()
                        tasks_to_process.append(task)
                    except WouldBlock:
                        break

                # Batch window: wait briefly to collect more requests before processing
                batch_window_ms = int(os.environ.get("EXO_BATCH_WINDOW_MS", "0"))
                if tasks_to_process and batch_window_ms > 0 and batch_gen is not None:
                    deadline = time.time() + (batch_window_ms / 1000)
                    while time.time() < deadline:
                        try:
                            task = task_receiver.receive_nowait()
                            tasks_to_process.append(task)
                        except WouldBlock:
                            time.sleep(0.005)  # 5ms sleep to avoid busy-wait

                # Process all collected tasks
                for task in tasks_to_process:
                    event_sender.send(
                        TaskStatusUpdated(
                            task_id=task.task_id, task_status=TaskStatus.Running
                        )
                    )
                    event_sender.send(TaskAcknowledged(task_id=task.task_id))

                    match task:
                        case ConnectToGroup() if isinstance(
                            current_status, (RunnerIdle, RunnerFailed)
                        ):
                            logger.info("runner connecting")
                            current_status = RunnerConnecting()
                            event_sender.send(
                                RunnerStatusUpdated(
                                    runner_id=runner_id, runner_status=current_status
                                )
                            )
                            group = initialize_mlx(bound_instance)

                            logger.info("runner connected")
                            current_status = RunnerConnected()

                        # we load the model if it's connected with a group, or idle without a group. we should never tell a model to connect if it doesn't need to
                        case LoadModel() if (
                            isinstance(current_status, RunnerConnected)
                            and group is not None
                        ) or (isinstance(current_status, RunnerIdle) and group is None):
                            current_status = RunnerLoading()
                            logger.info("runner loading")
                            event_sender.send(
                                RunnerStatusUpdated(
                                    runner_id=runner_id, runner_status=current_status
                                )
                            )

                            model, tokenizer, sampler = load_mlx_items(
                                bound_instance, group
                            )

                            current_status = RunnerLoaded()
                            logger.info("runner loaded")
                        case StartWarmup() if isinstance(current_status, RunnerLoaded):
                            assert model
                            assert tokenizer
                            assert sampler
                            current_status = RunnerWarmingUp()
                            logger.info("runner warming up")
                            event_sender.send(
                                RunnerStatusUpdated(
                                    runner_id=runner_id, runner_status=current_status
                                )
                            )

                            logger.info(f"warming up inference for instance: {instance}")
                            toks = warmup_inference(
                                model=model,
                                tokenizer=tokenizer,
                                sampler=sampler,
                                # kv_prefix_cache=kv_prefix_cache,  # supply for warmup-time prefix caching
                            )
                            logger.info(f"warmed up by generating {toks} tokens")
                            logger.info(
                                f"runner initialized in {time.time() - setup_start_time} seconds"
                            )

                            prefill_batch_size = int(os.environ.get("EXO_PREFILL_BATCH_SIZE", "4"))
                            completion_batch_size = int(os.environ.get("EXO_COMPLETION_BATCH_SIZE", "8"))

                            # Get stop tokens from tokenizer for proper generation termination
                            # Use duck typing - tokenizer may be from mlx_lm or our wrapper
                            eos_ids: list[int] | None = getattr(tokenizer, "eos_token_ids", None)
                            if eos_ids:
                                stop_tokens = set(eos_ids)

                            batch_gen = BatchGenerator(
                                model=model,
                                max_tokens=4096,
                                sampler=sampler,
                                stop_tokens=stop_tokens,
                                prefill_batch_size=prefill_batch_size,
                                completion_batch_size=completion_batch_size,
                            )
                            logger.info(f"BatchGenerator initialized with prefill_batch_size={prefill_batch_size}, completion_batch_size={completion_batch_size}, stop_tokens={stop_tokens}")
                            logger.info("batch generator initialized")

                            current_status = RunnerReady()
                            logger.info("runner ready")
                        case ChatCompletion(
                            task_params=task_params, command_id=command_id, task_id=task_id
                        ) if isinstance(current_status, (RunnerReady, RunnerRunning)):
                            assert model
                            assert tokenizer
                            assert sampler
                            assert batch_gen
                            logger.info(f"received chat request: {str(task)[:500]}")

                            if isinstance(current_status, RunnerReady):
                                current_status = RunnerRunning()
                                logger.info("runner running")
                                event_sender.send(
                                    RunnerStatusUpdated(
                                        runner_id=runner_id, runner_status=current_status
                                    )
                                )

                            assert task_params.messages[0].content is not None
                            _check_for_debug_prompts(task_params.messages[0].content)

                            prompt = apply_chat_template(
                                tokenizer=tokenizer, chat_task_data=task_params
                            )

                            prompts_encoded = tokenizer.encode(prompt)  # type: ignore

                            max_tokens = task_params.max_tokens or 4096
                            uids = batch_gen.insert(  # type: ignore
                                prompts=[prompts_encoded], max_tokens=[max_tokens]
                            )
                            uid = int(uids[0])  # type: ignore
                            pending_tasks[uid] = (command_id, task_id)
                        case CancelTask(target_task_id=target_task_id) if batch_gen is not None:
                            # Find the uid for this task_id and remove from batch
                            uid_to_remove = None
                            for uid, (cmd_id, tsk_id) in pending_tasks.items():
                                if tsk_id == target_task_id:
                                    uid_to_remove = uid
                                    break

                            if uid_to_remove is not None:
                                batch_gen.remove([uid_to_remove])
                                del pending_tasks[uid_to_remove]
                                logger.info(f"Cancelled task {target_task_id}")
                                event_sender.send(
                                    TaskStatusUpdated(
                                        task_id=target_task_id,
                                        task_status=TaskStatus.Complete,
                                    )
                                )
                        case Shutdown():
                            logger.info("runner shutting down")
                            event_sender.send(
                                TaskStatusUpdated(
                                    task_id=task.task_id, task_status=TaskStatus.Complete
                                )
                            )
                            break
                        case _:
                            raise ValueError(
                                f"Received {task.__class__.__name__} outside of state machine in {current_status=}"
                            )

                    if not isinstance(task, ChatCompletion):
                        event_sender.send(
                            TaskStatusUpdated(
                                task_id=task.task_id, task_status=TaskStatus.Complete
                            )
                        )
                        event_sender.send(
                            RunnerStatusUpdated(
                                runner_id=runner_id, runner_status=current_status
                            )
                        )

                # Log batch size only when it changes
                if pending_tasks and len(pending_tasks) != getattr(main, '_last_batch_size', 0):
                    main._last_batch_size = len(pending_tasks)  # type: ignore[attr-defined]
                    logger.info(f"Batch size: {len(pending_tasks)} pending tasks")

                if batch_gen is not None and pending_tasks:
                    # Synchronize all nodes before generating (for distributed inference)
                    if group is not None:
                        mx_barrier(group)

                    for response in batch_gen.next():  # type: ignore
                        if response.uid in pending_tasks:  # type: ignore
                            cmd_id, tsk_id = pending_tasks[response.uid]  # type: ignore

                            if shard_metadata.device_rank == 0 and tokenizer is not None:
                                # Don't decode EOS tokens - they produce garbage text
                                token_id = int(response.token)  # type: ignore[arg-type]
                                is_stop_token = stop_tokens and token_id in stop_tokens
                                if is_stop_token:
                                    text = ""
                                else:
                                    text = str(tokenizer.decode([token_id]))  # type: ignore[arg-type]

                                # Determine finish_reason: use BatchGenerator's if set,
                                # otherwise set "stop" when we hit a stop token
                                batch_gen_finish = response.finish_reason  # type: ignore[reportUnknownMemberType]
                                if batch_gen_finish is None and is_stop_token:
                                    chunk_finish_reason: FinishReason | None = "stop"
                                elif batch_gen_finish is not None:
                                    chunk_finish_reason = batch_gen_finish  # type: ignore[assignment]
                                else:
                                    chunk_finish_reason = None

                                event_sender.send(
                                    ChunkGenerated(
                                        command_id=cmd_id,
                                        chunk=TokenChunk(
                                            idx=token_id,
                                            model=shard_metadata.model_meta.model_id,
                                            text=text,
                                            token_id=token_id,
                                            finish_reason=chunk_finish_reason,  # type: ignore[reportUnknownArgumentType]
                                        ),
                                    )
                                )

                            # Clean up when generation is complete
                            is_complete = response.finish_reason is not None or (stop_tokens and int(response.token) in stop_tokens)  # type: ignore[arg-type]
                            if is_complete:
                                del pending_tasks[response.uid]  # type: ignore
                                event_sender.send(
                                    TaskStatusUpdated(
                                        task_id=tsk_id,
                                        task_status=TaskStatus.Complete,
                                    )
                                )

                    if not pending_tasks and isinstance(current_status, RunnerRunning):
                        current_status = RunnerReady()
                        logger.info("runner ready")
                        event_sender.send(
                            RunnerStatusUpdated(
                                runner_id=runner_id, runner_status=current_status
                            )
                        )
        event_sender.send(
            RunnerStatusUpdated(runner_id=runner_id, runner_status=RunnerShutdown())
        )
    except ClosedResourceError:
        logger.warning("runner communication closed unexpectedly")
    except Exception as e:
        logger.opt(exception=e).warning(
            f"Runner {runner_id} crashed with critical exception {e}"
        )
        event_sender.send(
            RunnerStatusUpdated(
                runner_id=runner_id,
                runner_status=RunnerFailed(error_message=str(e)),
            )
        )
    finally:
        event_sender.close()
        task_receiver.close()
        event_sender.join()
        task_receiver.join()
        logger.info("bye from the runner")


EXO_RUNNER_MUST_FAIL = "EXO RUNNER MUST FAIL"
EXO_RUNNER_MUST_OOM = "EXO RUNNER MUST OOM"
EXO_RUNNER_MUST_TIMEOUT = "EXO RUNNER MUST TIMEOUT"


def _check_for_debug_prompts(
    prompt: str | ChatCompletionMessageText | list[ChatCompletionMessageText],
):
    if isinstance(prompt, list):
        if len(prompt) == 0:
            logger.debug("Empty message prompt received in debug prompt")
            return
        prompt = prompt[0]

    if isinstance(prompt, ChatCompletionMessageText):
        prompt = prompt.text

    if EXO_RUNNER_MUST_FAIL in prompt:
        logger.info("raising exception")
        raise Exception("Artificial runner exception - for testing purposes only.")
    if EXO_RUNNER_MUST_OOM in prompt:
        mlx_force_oom()
    if EXO_RUNNER_MUST_TIMEOUT in prompt:
        time.sleep(100)
