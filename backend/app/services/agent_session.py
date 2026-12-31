# Thin session wrapper — the route is lifecycle plumbing only; orchestration lives here.
import asyncio
import contextlib
import logging
from typing import Any, ClassVar

from fastapi import WebSocket, WebSocketDisconnect
from pydantic_ai import (
    Agent,
    FinalResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPartDelta,
    ToolCallPartDelta,
)
from pydantic_ai.messages import (
    BinaryContent,
    TextPart,
    ThinkingPart,
    ThinkingPartDelta,
)

from app.agents.assistant import Deps, get_agent
from app.api.deps import get_conversation_service
from app.core.exceptions import AuthorizationError, NotFoundError
from app.db.models.user import User
from app.db.session import get_db_context
from app.services.agent import (
    build_message_history,
    load_conversation_history,
    persist_assistant_turn,
    persist_user_turn,
    send_event,
)
from app.services.file_storage import get_file_storage
from app.services.finance.qa import FinanceQAService, format_friendly_llm_error
from app.services.finance.query_understanding import (
    is_financial_research_question,
    is_uploaded_file_question,
    resolve_followup_question,
)

logger = logging.getLogger(__name__)


class AgentSession:
    """One WebSocket session with the AI agent."""

    # Control frames this session implements, beyond `stop`. Anything else with
    # a `type` is ignored rather than treated as a prompt.
    _HANDLED_FRAME_TYPES: ClassVar[frozenset[str]] = frozenset({"message", "ask_user_response"})

    def __init__(
        self,
        websocket: WebSocket,
        user: User,
    ) -> None:
        self.websocket = websocket
        self.user = user
        self.conversation_history: list[dict[str, str]] = []
        self.deps = Deps()
        self.deps.ask_user = self._ask_user
        self.current_conversation_id: str | None = None
        # The conversation ``conversation_history`` belongs to.
        self._history_conversation_id: str | None = None
        self._uploaded_file_ids: list[str] = []
        self._turn_task: asyncio.Task[None] | None = None
        self._ask_user_future: asyncio.Future[list[dict[str, Any]]] | None = None

    async def handle_frame(self, data: dict[str, Any]) -> None:
        """Dispatch one incoming WebSocket frame.

        A ``stop`` cancels the running turn; an ``ask_user_response`` unblocks a
        paused run; any other control frame is ignored; a bare message starts a
        new turn as a cancellable background task.
        """
        msg_type = data.get("type")

        if msg_type == "stop":
            await self._cancel_turn()
            return

        if msg_type == "ask_user_response":
            fut = self._ask_user_future
            if fut is not None and not fut.done():
                answers = data.get("answers")
                fut.set_result(answers if isinstance(answers, list) else [])
            return

        # A frame carrying a `type` this session does not implement is a control
        # frame, not a prompt — the shared frontend hook emits `resume`
        # regardless of which framework is generated. Falling through would
        # start a turn with an empty message and answer with "Empty message".
        if msg_type is not None and msg_type not in self._HANDLED_FRAME_TYPES:
            logger.debug("Ignoring unsupported control frame: %s", msg_type)
            return

        if self._turn_task is not None and not self._turn_task.done():
            logger.warning("Ignoring message received while a turn is already in progress")
            return
        task = asyncio.create_task(self._run_turn(data))
        self._turn_task = task
        task.add_done_callback(self._on_turn_done)

    def _on_turn_done(self, task: asyncio.Task[None]) -> None:
        """Clear the turn slot and surface unexpected crashes."""
        if self._turn_task is task:
            self._turn_task = None
        if not task.cancelled():
            exc = task.exception()
            if isinstance(exc, WebSocketDisconnect):
                logger.info("Client disconnected during agent turn")
            elif exc is not None:
                logger.error("Agent turn task crashed", exc_info=exc)

    async def _run_turn(self, data: dict[str, Any]) -> None:
        """Run one turn, emitting a terminal ``complete`` even when stopped."""
        try:
            await self.process_message(data)
        except asyncio.CancelledError:
            await send_event(
                self.websocket,
                "complete",
                {
                    "conversation_id": self.current_conversation_id,
                    "stopped": True,
                },
            )
            raise

    async def _cancel_turn(self) -> None:
        """Cancel the in-flight turn task and wait for it to unwind."""
        task = self._turn_task
        if task is None or task.done():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def shutdown(self) -> None:
        """Cancel any in-flight turn."""
        await self._cancel_turn()

    async def process_message(self, data: dict[str, Any]) -> None:
        """Process one user turn: persist input, run the agent, stream events, persist output."""
        user_message = data.get("message", "")
        file_ids = data.get("file_ids", [])

        if not user_message and not file_ids:
            await send_event(self.websocket, "error", {"message": "Empty message"})
            return
        try:
            self.current_conversation_id, newly_created, organization_id = await persist_user_turn(
                self.user,
                user_message,
                file_ids,
                requested_conversation_id=data.get("conversation_id"),
                current_conversation_id=self.current_conversation_id,
            )
        except (NotFoundError, AuthorizationError) as e:
            # A conversation this user may not write to: refuse the turn, so
            # nothing - the prompt or the agent's reply - lands in it.
            await send_event(self.websocket, "error", {"message": e.message})
            return
        if newly_created and self.current_conversation_id:
            await send_event(
                self.websocket,
                "conversation_created",
                {"conversation_id": self.current_conversation_id},
            )
        if self.current_conversation_id != self._history_conversation_id:
            # Another conversation, or this one resumed on a new connection: the
            # model gets its stored history, not the previous conversation's.
            self.conversation_history = (
                await load_conversation_history(
                    self.current_conversation_id, current_prompt=user_message
                )
                if self.current_conversation_id and not newly_created
                else []
            )
            self._history_conversation_id = self.current_conversation_id
            self._uploaded_file_ids = []

        if file_ids:
            for fid in file_ids:
                s_fid = str(fid)
                if s_fid not in self._uploaded_file_ids:
                    self._uploaded_file_ids.append(s_fid)

        await send_event(self.websocket, "user_prompt", {"content": user_message})

        # Private uploaded PDF/DOCX/TXT questions MUST NEVER route to the SEC pipeline
        # (even if the user asks about "revenue" inside their uploaded file).
        if is_uploaded_file_question(
            user_message,
            has_attached_files=bool(file_ids),
            conversation_has_files=bool(self._uploaded_file_ids),
        ):
            # Re-attach owner's private uploaded file(s) from earlier in this conversation
            # when asking a follow-up without re-uploading.
            effective_file_ids = file_ids if file_ids else list(self._uploaded_file_ids[-2:])
            file_ids = effective_file_ids
        else:
            # Resolve short elliptical follow-ups (e.g. "What about Q2?" after an Apple question).
            expanded_q, followup_note = resolve_followup_question(user_message, self.conversation_history)
            if is_financial_research_question(expanded_q):
                await self._handle_finance_turn(
                    user_message=user_message,
                    effective_question=expanded_q,
                    followup_note=followup_note,
                    explicit_tickers=data.get("tickers"),
                )
                return

        try:
            from app.core.config import settings as _settings
            from app.services.finance.qa import _is_transient_gemini_error

            primary_model = data.get("model") or _settings.AI_MODEL
            models_to_try = [primary_model]
            fallback_order = list(getattr(_settings, "AI_FALLBACK_MODELS", []) or [])
            if _settings.AI_FALLBACK_MODEL and _settings.AI_FALLBACK_MODEL not in fallback_order:
                fallback_order.insert(0, _settings.AI_FALLBACK_MODEL)
            for fb in fallback_order:
                if fb and fb not in models_to_try:
                    models_to_try.append(fb)

            model_history = build_message_history(self.conversation_history)
            user_input = await self._build_multimodal_input(user_message, file_ids)

            assistant = None
            agent_run = None
            collected_tool_calls: list[dict[str, Any]] = []
            collected_thinking: list[str] = []
            last_exc: Exception | None = None

            for idx, model_name in enumerate(models_to_try):
                assistant = get_agent(
                    model_name=model_name,
                    thinking_effort=data.get("thinking_effort"),
                )
                collected_tool_calls = []
                collected_thinking = []
                try:
                    async with assistant.agent.iter(
                        user_input, deps=self.deps, message_history=model_history
                    ) as run:
                        await self._stream_agent_run(
                            run, user_message, collected_tool_calls, collected_thinking
                        )
                        agent_run = run
                    last_exc = None
                    break
                except WebSocketDisconnect:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if idx + 1 < len(models_to_try) and _is_transient_gemini_error(exc):
                        logger.warning(
                            "General/upload turn failed on %s (%s); retrying with fallback model %s",
                            model_name,
                            format_friendly_llm_error(exc, model_name),
                            models_to_try[idx + 1],
                        )
                        continue
                    raise

            if last_exc is not None or agent_run is None:
                raise last_exc or RuntimeError("Agent returned no result.")

            # Update in-memory history only after a complete agent run
            if agent_run.result is not None:
                self.conversation_history.append({"role": "user", "content": user_message})
                self.conversation_history.append(
                    {"role": "assistant", "content": agent_run.result.output}
                )
            assistant_msg_id: str | None = None
            if self.current_conversation_id and agent_run.result is not None:
                assistant_msg_id = await persist_assistant_turn(
                    self.current_conversation_id,
                    agent_run.result.output,
                    getattr(assistant, "model_name", None),
                    collected_tool_calls,
                    thinking="".join(collected_thinking) or None,
                )

            if assistant_msg_id:
                await send_event(
                    self.websocket,
                    "message_saved",
                    {
                        "message_id": assistant_msg_id,
                        "conversation_id": self.current_conversation_id,
                    },
                )

            await send_event(
                self.websocket,
                "complete",
                {"conversation_id": self.current_conversation_id},
            )
        except WebSocketDisconnect:
            raise
        except Exception as e:
            logger.exception("Error processing agent request")
            await send_event(self.websocket, "error", {"message": format_friendly_llm_error(e)})

    async def _handle_finance_turn(
        self,
        *,
        user_message: str,
        effective_question: str,
        followup_note: str | None = None,
        explicit_tickers: list[str] | None = None,
    ) -> None:
        """Execute a financial chat turn through FinanceQAService + Phase 6 verification."""
        try:
            # Emit model_request_start FIRST so the frontend creates the streaming assistant bubble!
            await send_event(self.websocket, "model_request_start", {})
            await send_event(
                self.websocket,
                "tool_call",
                {
                    "tool_call_id": "finance_pipeline",
                    "tool_name": "answer_finance_question",
                    "args": {"question": effective_question},
                },
            )

            async def _on_progress(step: str, detail: str) -> None:
                await send_event(
                    self.websocket,
                    "progress",
                    {"step": step, "detail": detail},
                )

            async with get_db_context() as db:
                result = await FinanceQAService(
                    db,
                    use_reranker=True,
                    synthesize=True,
                    run_verification=True,
                    run_llm_judge=True,
                ).answer_question(
                    effective_question,
                    tickers=explicit_tickers,
                    progress_callback=_on_progress,
                )

            answer_text = result["answer"]
            if followup_note:
                answer_text = f"*{followup_note}*\n\n" + answer_text
            ver = result.get("verification")
            if ver is not None:
                badge = (
                    f"\n\n---\n*Verification: **{ver['status']}** "
                    f"(faithfulness score: {ver['faithfulness_score']:.2f}, threshold: {ver['threshold']:.2f})*"
                )
                answer_text = answer_text + badge

            await send_event(
                self.websocket,
                "tool_result",
                {
                    "tool_call_id": "finance_pipeline",
                    "content": (
                        f"intent={result['intent']}, figures={len(result['figures'])}, "
                        f"citations={len(result['citations'])}, missing={result['missing_periods']}"
                    ),
                },
            )
            if ver is not None:
                await send_event(self.websocket, "verification", ver)
            if result.get("citations"):
                await send_event(self.websocket, "finance_citations", {"citations": result["citations"]})
            if result.get("chart_data"):
                await send_event(self.websocket, "finance_chart", {"chart_data": result["chart_data"]})

            await send_event(
                self.websocket,
                "part_start",
                {"index": 0, "part_type": "TextPart"},
            )
            await send_event(
                self.websocket,
                "text_delta",
                {"index": 0, "content": answer_text},
            )
            await send_event(self.websocket, "final_result", {"output": answer_text})

            # Store effective_question? Keep user_message for accurate UI history, plus persist metadata.
            self.conversation_history.append({"role": "user", "content": user_message})
            self.conversation_history.append({"role": "assistant", "content": answer_text})

            assistant_msg_id: str | None = None
            if self.current_conversation_id:
                assistant_msg_id = await persist_assistant_turn(
                    self.current_conversation_id,
                    answer_text,
                    result.get("model"),
                    [
                        {
                            "tool_call_id": "finance_pipeline",
                            "tool_name": "answer_finance_question",
                            "args": {"question": effective_question},
                            "result": f"citations={len(result['citations'])}, figures={len(result['figures'])}",
                        }
                    ],
                )
            if assistant_msg_id:
                await send_event(
                    self.websocket,
                    "message_saved",
                    {
                        "message_id": assistant_msg_id,
                        "conversation_id": self.current_conversation_id,
                    },
                )
            await send_event(
                self.websocket,
                "complete",
                {"conversation_id": self.current_conversation_id},
            )
        except WebSocketDisconnect:
            raise
        except Exception as e:
            logger.exception("Error processing finance chat request")
            await send_event(self.websocket, "error", {"message": format_friendly_llm_error(e)})

    async def _ask_user(self, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Pause the run: ask the client questions and block until they answer.

        Emits an ``ask_user`` event with the whole batch, then awaits a future the
        frame dispatcher completes when the matching ``ask_user_response`` arrives.
        The client returns a list of answers parallel to the questions.
        """
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[list[dict[str, Any]]] = loop.create_future()
        self._ask_user_future = fut
        try:
            await send_event(self.websocket, "ask_user", {"questions": questions})
            return await fut
        finally:
            self._ask_user_future = None

    async def _build_multimodal_input(
        self, user_message: str, file_ids: list[Any]
    ) -> str | list[Any]:
        """Fold attached images and parsed file text into the user message."""
        if not file_ids:
            return user_message

        storage = get_file_storage()
        image_parts: list[BinaryContent] = []
        file_context_parts: list[str] = []
        async with get_db_context() as file_db:
            attached_files = await get_conversation_service(file_db).list_attached_files(file_ids)
            for chat_file in attached_files:
                # Enforce strict per-owner isolation before exposing any parsed content to the LLM.
                if str(chat_file.user_id) != str(self.user.id):
                    logger.warning("Blocked unauthorized file access attempt: user=%s file=%s", self.user.id, chat_file.id)
                    continue
                try:
                    if chat_file.file_type == "image":
                        file_data = await storage.load(chat_file.storage_path)
                        image_parts.append(
                            BinaryContent(data=file_data, media_type=chat_file.mime_type)
                        )
                    elif chat_file.parsed_content:
                        file_context_parts.append(
                            f"\n---\nAttached file: {chat_file.filename}\n```\n{chat_file.parsed_content}\n```"
                        )
                except Exception:
                    logger.warning("Failed to load file %s", chat_file.id, exc_info=True)

        full_text = user_message + "".join(file_context_parts)
        if image_parts:
            return [full_text, *image_parts]
        return full_text

    async def _stream_agent_run(
        self,
        agent_run: Any,
        user_message: str,
        collected_tool_calls: list[dict[str, Any]],
        collected_thinking: list[str],
    ) -> None:
        """Drive the agent_run iterator, dispatching each node to its streaming helper."""
        async for node in agent_run:
            if Agent.is_user_prompt_node(node):
                prompt_text = (
                    node.user_prompt if isinstance(node.user_prompt, str) else user_message
                )
                await send_event(self.websocket, "user_prompt_processed", {"prompt": prompt_text})
            elif Agent.is_model_request_node(node):
                await send_event(self.websocket, "model_request_start", {})
                async with node.stream(agent_run.ctx) as request_stream:
                    await self._stream_request_events(request_stream, collected_thinking)
            elif Agent.is_call_tools_node(node):
                await send_event(self.websocket, "call_tools_start", {})
                async with node.stream(agent_run.ctx) as handle_stream:
                    await self._stream_tool_events(handle_stream, collected_tool_calls)
            elif Agent.is_end_node(node) and agent_run.result is not None:
                await send_event(
                    self.websocket, "final_result", {"output": agent_run.result.output}
                )

    async def _stream_request_events(
        self, request_stream: Any, collected_thinking: list[str]
    ) -> None:
        """Forward model-request events (text/thinking/tool deltas + final-result start)."""
        async for event in request_stream:
            if isinstance(event, PartStartEvent):
                await send_event(
                    self.websocket,
                    "part_start",
                    {"index": event.index, "part_type": type(event.part).__name__},
                )
                if isinstance(event.part, TextPart) and event.part.content:
                    await send_event(
                        self.websocket,
                        "text_delta",
                        {"index": event.index, "content": event.part.content},
                    )
                elif isinstance(event.part, ThinkingPart) and event.part.content:
                    if collected_thinking:
                        collected_thinking.append(" ")
                    collected_thinking.append(event.part.content)
                    await send_event(
                        self.websocket,
                        "thinking_delta",
                        {"index": event.index, "content": event.part.content},
                    )
            elif isinstance(event, PartDeltaEvent):
                if isinstance(event.delta, TextPartDelta):
                    await send_event(
                        self.websocket,
                        "text_delta",
                        {"index": event.index, "content": event.delta.content_delta},
                    )
                elif isinstance(event.delta, ThinkingPartDelta):
                    if event.delta.content_delta:
                        collected_thinking.append(event.delta.content_delta)
                        await send_event(
                            self.websocket,
                            "thinking_delta",
                            {"index": event.index, "content": event.delta.content_delta},
                        )
                elif isinstance(event.delta, ToolCallPartDelta):
                    await send_event(
                        self.websocket,
                        "tool_call_delta",
                        {"index": event.index, "args_delta": event.delta.args_delta},
                    )
            elif isinstance(event, FinalResultEvent):
                await send_event(
                    self.websocket,
                    "final_result_start",
                    {"tool_name": event.tool_name},
                )

    async def _stream_tool_events(
        self,
        handle_stream: Any,
        collected_tool_calls: list[dict[str, Any]],
    ) -> None:
        """Forward tool-call/result events; collect tool calls (with results) for persistence."""
        pending: dict[str, dict[str, Any]] = {}
        async for tool_event in handle_stream:
            if isinstance(tool_event, FunctionToolCallEvent):
                tc = {
                    "tool_call_id": tool_event.part.tool_call_id,
                    "tool_name": tool_event.part.tool_name,
                    "args": tool_event.part.args_as_dict(raise_if_invalid=False),
                }
                collected_tool_calls.append(tc)
                pending[tool_event.part.tool_call_id] = tc
                await send_event(self.websocket, "tool_call", tc)
            elif isinstance(tool_event, FunctionToolResultEvent):
                tc = pending.get(tool_event.tool_call_id)
                if tc is not None:
                    tc["result"] = str(tool_event.part.content)
                await send_event(
                    self.websocket,
                    "tool_result",
                    {
                        "tool_call_id": tool_event.tool_call_id,
                        "content": str(tool_event.part.content),
                    },
                )
