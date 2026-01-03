import time
from collections.abc import AsyncGenerator, AsyncIterable
from typing import cast

import anyio
from anyio import create_task_group
from anyio.abc import TaskGroup
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from hypercorn.asyncio import serve  # pyright: ignore[reportUnknownVariableType]
from hypercorn.config import Config
from hypercorn.typing import ASGIFramework
from loguru import logger
from openai_harmony import (  # pyright: ignore[reportMissingTypeStubs]
    HarmonyEncodingName,
    Role,
    StreamableParser,
    load_harmony_encoding,
)

from exo.master.placement import place_instance as get_instance_placements
from exo.master.reasoning_parsers import get_reasoning_parser
from exo.master.tool_parsers import ToolCall, get_parser
from exo.shared.apply import apply
from exo.shared.election import ElectionMessage
from exo.shared.logging import InterceptLogger
from exo.shared.models.model_cards import MODEL_CARDS
from exo.shared.models.model_meta import get_model_meta
from exo.shared.types.api import (
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionResponse,
    CreateInstanceParams,
    CreateInstanceResponse,
    DeleteInstanceResponse,
    FinishReason,
    ModelList,
    ModelListModel,
    PlaceInstanceParams,
    PlacementPreview,
    PlacementPreviewResponse,
    StreamingChoiceResponse,
    ToolCallFunction,
    ToolCallObject,
)
from exo.shared.types.chunks import TokenChunk
from exo.shared.types.commands import (
    ChatCompletion,
    Command,
    CreateInstance,
    DeleteInstance,
    ForwarderCommand,
    PlaceInstance,
    TaskFinished,
)
from exo.shared.types.common import CommandId, NodeId, SessionId
from exo.shared.types.events import ChunkGenerated, Event, ForwarderEvent, IndexedEvent
from exo.shared.types.memory import Memory
from exo.shared.types.models import ModelId, ModelMetadata
from exo.shared.types.state import State
from exo.shared.types.tasks import ChatCompletionTaskParams
from exo.shared.types.worker.instances import Instance, InstanceId, InstanceMeta
from exo.shared.types.worker.shards import Sharding
from exo.utils.banner import print_startup_banner
from exo.utils.channels import Receiver, Sender, channel
from exo.utils.dashboard_path import find_dashboard
from exo.utils.event_buffer import OrderedBuffer

encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)


def chunk_to_response(
    chunk: TokenChunk, command_id: CommandId
) -> ChatCompletionResponse:
    # Build the delta message
    delta = ChatCompletionMessage(role="assistant", content=chunk.text if chunk.text else None)

    # Add tool calls if present
    if chunk.tool_calls:
        delta.tool_calls = tool_calls_to_response(chunk.tool_calls)

    # Add reasoning content if present
    if chunk.reasoning_content:
        delta.reasoning_content = chunk.reasoning_content

    return ChatCompletionResponse(
        id=command_id,
        created=int(time.time()),
        model=chunk.model,
        choices=[
            StreamingChoiceResponse(
                index=0,
                delta=delta,
                finish_reason=chunk.finish_reason,
            )
        ],
    )


async def resolve_model_meta(model_id: str) -> ModelMetadata:
    if model_id in MODEL_CARDS:
        model_card = MODEL_CARDS[model_id]
        return model_card.metadata
    else:
        return await get_model_meta(model_id)


def tool_calls_to_response(tool_calls: list[ToolCall]) -> list[ToolCallObject]:
    """Convert parsed ToolCalls to OpenAI response format."""
    return [
        ToolCallObject(
            index=i,
            id=call.id,
            function=ToolCallFunction(
                name=call.name,
                arguments=call.arguments,
            ),
        )
        for i, call in enumerate(tool_calls)
    ]


class API:
    def __init__(
        self,
        node_id: NodeId,
        session_id: SessionId,
        *,
        port: int,
        # Ideally this would be a MasterForwarderEvent but type system says no :(
        global_event_receiver: Receiver[ForwarderEvent],
        command_sender: Sender[ForwarderCommand],
        # This lets us pause the API if an election is running
        election_receiver: Receiver[ElectionMessage],
    ) -> None:
        self.state = State()
        self._event_log: list[Event] = []
        self.command_sender = command_sender
        self.global_event_receiver = global_event_receiver
        self.election_receiver = election_receiver
        self.event_buffer: OrderedBuffer[Event] = OrderedBuffer[Event]()
        self.node_id: NodeId = node_id
        self.session_id: SessionId = session_id
        self.last_completed_election: int = 0
        self.port = port

        self.paused: bool = False
        self.paused_ev: anyio.Event = anyio.Event()

        self.app = FastAPI()
        self._setup_cors()
        self._setup_routes()

        self.app.mount(
            "/",
            StaticFiles(
                directory=find_dashboard(),
                html=True,
            ),
            name="dashboard",
        )

        self._chat_completion_queues: dict[CommandId, Sender[TokenChunk]] = {}
        self._tg: TaskGroup | None = None

    def reset(self, new_session_id: SessionId, result_clock: int):
        logger.info("Resetting API State")
        self.state = State()
        self.session_id = new_session_id
        self.event_buffer = OrderedBuffer[Event]()
        self._chat_completion_queues = {}
        self.unpause(result_clock)

    def unpause(self, result_clock: int):
        logger.info("Unpausing API")
        self.last_completed_election = result_clock
        self.paused = False
        self.paused_ev.set()
        self.paused_ev = anyio.Event()

    def _setup_cors(self) -> None:
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def _setup_routes(self) -> None:
        self.app.get("/node_id")(lambda: self.node_id)
        self.app.post("/instance")(self.create_instance)
        self.app.post("/place_instance")(self.place_instance)
        self.app.get("/instance/placement")(self.get_placement)
        self.app.get("/instance/previews")(self.get_placement_previews)
        self.app.get("/instance/{instance_id}")(self.get_instance)
        self.app.delete("/instance/{instance_id}")(self.delete_instance)
        self.app.get("/models")(self.get_models)
        self.app.get("/v1/models")(self.get_models)
        self.app.post("/v1/chat/completions", response_model=None)(
            self.chat_completions
        )
        self.app.get("/state")(lambda: self.state)
        self.app.get("/events")(lambda: self._event_log)

    async def place_instance(self, payload: PlaceInstanceParams):
        command = PlaceInstance(
            model_meta=await resolve_model_meta(payload.model_id),
            sharding=payload.sharding,
            instance_meta=payload.instance_meta,
            min_nodes=payload.min_nodes,
        )
        await self._send(command)

        return CreateInstanceResponse(
            message="Command received.",
            command_id=command.command_id,
            model_meta=command.model_meta,
        )

    async def create_instance(
        self, payload: CreateInstanceParams
    ) -> CreateInstanceResponse:
        instance = payload.instance
        model_meta = await resolve_model_meta(instance.shard_assignments.model_id)
        required_memory = model_meta.storage_size
        available_memory = self._calculate_total_available_memory()

        if required_memory > available_memory:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient memory to create instance. Required: {required_memory.in_gb:.1f}GB, Available: {available_memory.in_gb:.1f}GB",
            )

        command = CreateInstance(
            instance=instance,
        )
        await self._send(command)

        return CreateInstanceResponse(
            message="Command received.",
            command_id=command.command_id,
            model_meta=model_meta,
        )

    async def get_placement(
        self,
        model_id: str,
        sharding: Sharding = Sharding.Pipeline,
        instance_meta: InstanceMeta = InstanceMeta.MlxRing,
        min_nodes: int = 1,
    ) -> Instance:
        model_meta = await resolve_model_meta(model_id)

        try:
            placements = get_instance_placements(
                PlaceInstance(
                    model_meta=model_meta,
                    sharding=sharding,
                    instance_meta=instance_meta,
                    min_nodes=min_nodes,
                ),
                topology=self.state.topology,
                current_instances=self.state.instances,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        current_ids = set(self.state.instances.keys())
        new_ids = [
            instance_id for instance_id in placements if instance_id not in current_ids
        ]
        if len(new_ids) != 1:
            raise HTTPException(
                status_code=500,
                detail="Expected exactly one new instance from placement",
            )

        return placements[new_ids[0]]

    async def get_placement_previews(
        self, model_id: ModelId
    ) -> PlacementPreviewResponse:
        seen: set[tuple[ModelId, Sharding, InstanceMeta, int]] = set()
        previews: list[PlacementPreview] = []
        if len(list(self.state.topology.list_nodes())) == 0:
            return PlacementPreviewResponse(previews=[])

        cards = [card for card in MODEL_CARDS.values() if card.short_id == model_id]
        if not cards:
            raise HTTPException(status_code=404, detail=f"Model {model_id} not found")

        instance_combinations: list[tuple[Sharding, InstanceMeta, int]] = []
        for sharding in (Sharding.Pipeline, Sharding.Tensor):
            for instance_meta in (InstanceMeta.MlxRing, InstanceMeta.MlxJaccl):
                instance_combinations.extend(
                    [
                        (sharding, instance_meta, i)
                        for i in range(
                            1, len(list(self.state.topology.list_nodes())) + 1
                        )
                    ]
                )
        # TODO: PDD
        # instance_combinations.append((Sharding.PrefillDecodeDisaggregation, InstanceMeta.MlxRing, 1))

        for card in cards:
            model_meta = card.metadata
            for sharding, instance_meta, min_nodes in instance_combinations:
                try:
                    placements = get_instance_placements(
                        PlaceInstance(
                            model_meta=model_meta,
                            sharding=sharding,
                            instance_meta=instance_meta,
                            min_nodes=min_nodes,
                        ),
                        topology=self.state.topology,
                        current_instances=self.state.instances,
                    )
                except ValueError as exc:
                    if (card.model_id, sharding, instance_meta, 0) not in seen:
                        previews.append(
                            PlacementPreview(
                                model_id=card.model_id,
                                sharding=sharding,
                                instance_meta=instance_meta,
                                instance=None,
                                error=str(exc),
                            )
                        )
                    seen.add((card.model_id, sharding, instance_meta, 0))
                    continue

                current_ids = set(self.state.instances.keys())
                new_instances = [
                    instance
                    for instance_id, instance in placements.items()
                    if instance_id not in current_ids
                ]

                if len(new_instances) != 1:
                    if (card.model_id, sharding, instance_meta, 0) not in seen:
                        previews.append(
                            PlacementPreview(
                                model_id=card.model_id,
                                sharding=sharding,
                                instance_meta=instance_meta,
                                instance=None,
                                error="Expected exactly one new instance from placement",
                            )
                        )
                    seen.add((card.model_id, sharding, instance_meta, 0))
                    continue

                instance = new_instances[0]
                shard_assignments = instance.shard_assignments
                node_ids = list(shard_assignments.node_to_runner.keys())

                memory_delta_by_node: dict[str, int] = {}
                if node_ids:
                    total_bytes = model_meta.storage_size.in_bytes
                    per_node = total_bytes // len(node_ids)
                    remainder = total_bytes % len(node_ids)
                    for index, node_id in enumerate(sorted(node_ids, key=str)):
                        extra = 1 if index < remainder else 0
                        memory_delta_by_node[str(node_id)] = per_node + extra

                if (
                    card.model_id,
                    sharding,
                    instance_meta,
                    len(node_ids),
                ) not in seen:
                    previews.append(
                        PlacementPreview(
                            model_id=card.model_id,
                            sharding=sharding,
                            instance_meta=instance_meta,
                            instance=instance,
                            memory_delta_by_node=memory_delta_by_node or None,
                            error=None,
                        )
                    )
                seen.add((card.model_id, sharding, instance_meta, len(node_ids)))

        return PlacementPreviewResponse(previews=previews)

    def get_instance(self, instance_id: InstanceId) -> Instance:
        if instance_id not in self.state.instances:
            raise HTTPException(status_code=404, detail="Instance not found")
        return self.state.instances[instance_id]

    async def delete_instance(self, instance_id: InstanceId) -> DeleteInstanceResponse:
        if instance_id not in self.state.instances:
            raise HTTPException(status_code=404, detail="Instance not found")

        command = DeleteInstance(
            instance_id=instance_id,
        )
        await self._send(command)
        return DeleteInstanceResponse(
            message="Command received.",
            command_id=command.command_id,
            instance_id=instance_id,
        )

    async def _process_gpt_oss(self, token_chunks: AsyncIterable[TokenChunk]):
        stream = StreamableParser(encoding, role=Role.ASSISTANT)
        thinking = False

        async for chunk in token_chunks:
            stream.process(chunk.token_id)

            delta = stream.last_content_delta
            ch = stream.current_channel

            if ch == "analysis" and not thinking:
                thinking = True
                yield chunk.model_copy(update={"text": "<think>"})

            if ch != "analysis" and thinking:
                thinking = False
                yield chunk.model_copy(update={"text": "</think>"})

            if delta:
                yield chunk.model_copy(update={"text": delta})

            if chunk.finish_reason is not None:
                if thinking:
                    yield chunk.model_copy(update={"text": "</think>"})
                yield chunk
                break

    async def _process_tool_calls(
        self,
        token_chunks: AsyncIterable[TokenChunk],
        tool_format: str,
    ) -> AsyncGenerator[TokenChunk, None]:
        """Process token stream for tool calls.

        Buffers tokens when tool call markers are detected, parses complete
        tool calls, and yields modified chunks with tool_calls data.
        """
        parser = get_parser(tool_format)
        if parser is None:
            async for chunk in token_chunks:
                yield chunk
            return

        buffer = ""
        buffering_tools = False
        last_chunk: TokenChunk | None = None

        async for chunk in token_chunks:
            buffer += chunk.text
            last_chunk = chunk

            if not buffering_tools and parser.detect_tool_start(buffer):
                # Tool call started - stop streaming content
                # (previous chunks were already yielded in the elif branch)
                buffering_tools = True

            elif not buffering_tools:
                # Normal content, pass through
                yield chunk

            # When buffering, check if we have complete tool calls
            if buffering_tools and parser.detect_tool_end(buffer):
                tool_calls = parser.extract_tool_calls(buffer)
                if tool_calls and last_chunk:
                    # Yield a final chunk with tool_calls info
                    # The actual tool_calls will be added in the response formatting
                    yield last_chunk.model_copy(
                        update={
                            "text": "",
                            "finish_reason": "tool_calls",
                            "tool_calls": tool_calls,
                        }
                    )
                return

        # If we reach here while buffering, yield what we have
        if buffering_tools and last_chunk:
            yield last_chunk.model_copy(update={"text": buffer})

    async def _process_reasoning(
        self,
        token_chunks: AsyncIterable[TokenChunk],
        reasoning_format: str,
    ) -> AsyncGenerator[TokenChunk, None]:
        """Process token stream to extract reasoning/thinking content.

        Extracts <think>...</think> blocks and moves their content to
        the reasoning_content field, stripping them from the main text.

        Handles models where the chat template adds <think> prefix,
        so the model output starts implicitly inside a reasoning block.
        """
        parser = get_reasoning_parser(reasoning_format)
        if parser is None:
            async for chunk in token_chunks:
                yield chunk
            return

        buffer = ""
        accumulated_reasoning = ""
        # Assume we start in reasoning mode - chat templates often add <think> prefix
        in_initial_reasoning = True
        seen_end_tag = False

        async for chunk in token_chunks:
            buffer += chunk.text

            # Extract reasoning blocks, assuming initial reasoning for first extraction
            result = parser.extract_reasoning(buffer, assume_initial_reasoning=in_initial_reasoning)

            # Check if we've now seen our first </think>
            if in_initial_reasoning and result.reasoning:
                seen_end_tag = True
                in_initial_reasoning = False

            # Accumulate reasoning content
            if result.reasoning:
                accumulated_reasoning += result.reasoning

            # Update buffer with remaining content
            buffer = result.content

            # Decide what to yield based on current state
            if seen_end_tag:
                # We've exited initial reasoning - yield content if we have any
                if buffer and not parser.is_in_reasoning(buffer):
                    yield chunk.model_copy(
                        update={
                            "text": buffer,
                            "reasoning_content": accumulated_reasoning if accumulated_reasoning else None,
                        }
                    )
                    buffer = ""
                    accumulated_reasoning = ""
                elif accumulated_reasoning and not parser.is_in_reasoning(buffer):
                    # We have reasoning to yield but no content yet
                    yield chunk.model_copy(
                        update={
                            "text": "",
                            "reasoning_content": accumulated_reasoning,
                        }
                    )
                    accumulated_reasoning = ""
                elif chunk.finish_reason is not None:
                    # EOS token received - yield it to signal stream completion
                    yield chunk.model_copy(
                        update={
                            "text": "",
                            "reasoning_content": None,
                        }
                    )
            else:
                # Still in initial reasoning - yield reasoning chunks to keep stream alive
                # This prevents clients from timing out during long thinking phases
                yield chunk.model_copy(
                    update={
                        "text": "",
                        "reasoning_content": chunk.text,
                    }
                )

        # Yield any remaining buffer at end of stream
        if buffer or accumulated_reasoning:
            yield TokenChunk(
                idx=0,
                model=ModelId(""),
                text=buffer,
                token_id=0,
                reasoning_content=accumulated_reasoning if accumulated_reasoning else None,
            )

    async def _chat_chunk_stream(
        self, command_id: CommandId, parse_gpt_oss: bool, model_meta: ModelMetadata | None = None
    ) -> AsyncGenerator[TokenChunk, None]:
        """Yield `TokenChunk`s for a given command until completion."""

        try:
            self._chat_completion_queues[command_id], recv = channel[TokenChunk]()

            with recv as token_chunks:
                # Layer 1: GPT-OSS harmony parsing
                if parse_gpt_oss:
                    token_chunks = self._process_gpt_oss(token_chunks)

                # Layer 2: Tool call parsing
                if model_meta and model_meta.tool_format:
                    token_chunks = self._process_tool_calls(token_chunks, model_meta.tool_format)

                # Layer 3: Reasoning content extraction
                if model_meta and model_meta.reasoning_format:
                    token_chunks = self._process_reasoning(token_chunks, model_meta.reasoning_format)

                async for chunk in token_chunks:
                    yield chunk
                    if chunk.finish_reason is not None:
                        break

        except anyio.get_cancelled_exc_class():
            # TODO: TaskCancelled
            """
            self.command_sender.send_nowait(
                ForwarderCommand(origin=self.node_id, command=command)
            )
            """
            raise
        finally:
            command = TaskFinished(finished_command_id=command_id)
            await self._send(command)
            del self._chat_completion_queues[command_id]

    async def _generate_chat_stream(
        self, command_id: CommandId, parse_gpt_oss: bool, model_meta: ModelMetadata | None = None
    ) -> AsyncGenerator[str, None]:
        """Generate chat completion stream as JSON strings."""

        async for chunk in self._chat_chunk_stream(command_id, parse_gpt_oss, model_meta):
            chunk_response: ChatCompletionResponse = chunk_to_response(
                chunk, command_id
            )
            logger.debug(f"chunk_response: {chunk_response}")

            yield f"data: {chunk_response.model_dump_json()}\n\n"

            if chunk.finish_reason is not None:
                yield "data: [DONE]\n\n"

    async def _collect_chat_completion(
        self, command_id: CommandId, parse_gpt_oss: bool, model_meta: ModelMetadata | None = None
    ) -> ChatCompletionResponse:
        """Collect all token chunks for a chat completion and return a single response."""

        text_parts: list[str] = []
        model: str | None = None
        finish_reason: FinishReason | None = None
        collected_tool_calls: list[ToolCall] = []

        async for chunk in self._chat_chunk_stream(command_id, parse_gpt_oss, model_meta):
            if model is None:
                model = chunk.model

            text_parts.append(chunk.text)

            if chunk.tool_calls:
                collected_tool_calls.extend(chunk.tool_calls)

            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason

        combined_text = "".join(text_parts)
        assert model is not None

        # Build response
        message = ChatCompletionMessage(
            role="assistant",
            content=combined_text if combined_text else None,
        )

        if collected_tool_calls:
            message.tool_calls = tool_calls_to_response(collected_tool_calls)

        return ChatCompletionResponse(
            id=command_id,
            created=int(time.time()),
            model=model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=message,
                    finish_reason=finish_reason,
                )
            ],
        )

    async def _trigger_notify_user_to_download_model(self, model_id: str) -> None:
        logger.warning(
            "TODO: we should send a notification to the user to download the model"
        )

    async def chat_completions(
        self, payload: ChatCompletionTaskParams
    ) -> ChatCompletionResponse | StreamingResponse:
        """Handle chat completions, supporting both streaming and non-streaming responses."""
        model_meta = await resolve_model_meta(payload.model)
        payload.model = model_meta.model_id
        parse_gpt_oss = "gpt-oss" in model_meta.model_id.lower()
        logger.info(f"{parse_gpt_oss=}")

        if not any(
            instance.shard_assignments.model_id == payload.model
            for instance in self.state.instances.values()
        ):
            await self._trigger_notify_user_to_download_model(payload.model)
            raise HTTPException(
                status_code=404, detail=f"No instance found for model {payload.model}"
            )

        command = ChatCompletion(
            request_params=payload,
        )
        await self._send(command)
        if payload.stream:
            return StreamingResponse(
                self._generate_chat_stream(command.command_id, parse_gpt_oss, model_meta),
                media_type="text/event-stream",
            )

        return await self._collect_chat_completion(command.command_id, parse_gpt_oss, model_meta)

    def _calculate_total_available_memory(self) -> Memory:
        """Calculate total available memory across all nodes in bytes."""
        total_available = Memory()

        for node in self.state.topology.list_nodes():
            if node.node_profile is not None:
                total_available += node.node_profile.memory.ram_available

        return total_available

    async def get_models(self) -> ModelList:
        """Returns list of available models."""
        return ModelList(
            data=[
                ModelListModel(
                    id=card.short_id,
                    hugging_face_id=card.model_id,
                    name=card.name,
                    description=card.description,
                    tags=card.tags,
                    storage_size_megabytes=int(card.metadata.storage_size.in_mb),
                    supports_tensor=card.metadata.supports_tensor,
                )
                for card in MODEL_CARDS.values()
            ]
        )

    async def run(self):
        cfg = Config()
        cfg.bind = f"0.0.0.0:{self.port}"
        # nb: shared.logging needs updating if any of this changes
        cfg.accesslog = None
        cfg.errorlog = "-"
        cfg.logger_class = InterceptLogger

        async with create_task_group() as tg:
            self._tg = tg
            logger.info("Starting API")
            tg.start_soon(self._apply_state)
            tg.start_soon(self._pause_on_new_election)
            print_startup_banner(self.port)
            await serve(
                cast(ASGIFramework, self.app),
                cfg,
                shutdown_trigger=lambda: anyio.sleep_forever(),
            )

        self.command_sender.close()
        self.global_event_receiver.close()

    async def _apply_state(self):
        with self.global_event_receiver as events:
            async for f_event in events:
                if f_event.origin != self.session_id.master_node_id:
                    continue
                self.event_buffer.ingest(f_event.origin_idx, f_event.event)
                for idx, event in self.event_buffer.drain_indexed():
                    self._event_log.append(event)
                    self.state = apply(self.state, IndexedEvent(event=event, idx=idx))
                    if (
                        isinstance(event, ChunkGenerated)
                        and event.command_id in self._chat_completion_queues
                    ):
                        assert isinstance(event.chunk, TokenChunk)
                        await self._chat_completion_queues[event.command_id].send(
                            event.chunk
                        )

    async def _pause_on_new_election(self):
        with self.election_receiver as ems:
            async for message in ems:
                if message.clock > self.last_completed_election:
                    self.paused = True

    async def _send(self, command: Command):
        while self.paused:
            await self.paused_ev.wait()
        await self.command_sender.send(
            ForwarderCommand(origin=self.node_id, command=command)
        )
