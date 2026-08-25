"""Records what a browser-use agent does, one entry per action.

Attaches to the agent through two of its own hooks: ``register_new_step_callback``
fires once the model has chosen its actions but before ``multi_act`` runs them,
which is the only point where the selector map still matches the chosen indices,
and ``on_step_end`` fires afterwards with the results.

The trace it builds serves both consumers: the improver agent compiles it into
nodes, and the log lines let someone write those nodes by hand instead.
"""

import hashlib
import json
import logging

import aiofiles

from optexity.inference.memory_layer.selectors import candidates_for
from optexity.schema.memory_layer import (
    ActionRecord,
    ActionVerdict,
    ElementFacts,
    RunTrace,
)
from optexity.schema.task import Task

logger = logging.getLogger(__name__)

_MAX_NEARBY_TEXTS = 4
_MAX_NEARBY_TEXT_LEN = 80
# A control's own text is its options or its value, never a label for the field
# beside it, so those branches are skipped when looking for label text.
_CONTROL_TAGS = {"select", "input", "textarea", "button", "option"}
_TRACE_FILENAME = "memory_layer_trace.json"


def _holds_a_control(node, depth: int = 3) -> bool:
    if (getattr(node, "tag_name", "") or "").lower() in _CONTROL_TAGS:
        return True
    if depth <= 0:
        return False
    return any(
        _holds_a_control(child, depth - 1)
        for child in getattr(node, "children_nodes", None) or []
    )


def _nearby_text(node) -> list[str]:
    """Loose label text sitting around the element.

    A field's visible label is often a plain sibling rather than a wired-up
    <label>, in which case it appears in neither the attributes nor the
    accessible name. Walking up two levels and reading the other branches picks
    it up.
    """
    found: list[str] = []
    current = node
    for _ in range(2):
        parent = getattr(current, "parent_node", None)
        if parent is None:
            break
        for sibling in getattr(parent, "children_nodes", None) or []:
            if sibling is current or _holds_a_control(sibling):
                continue
            try:
                text = " ".join(
                    (sibling.get_all_children_text(max_depth=3) or "").split()
                )
            except Exception:
                continue
            if text and len(text) <= _MAX_NEARBY_TEXT_LEN and text not in found:
                found.append(text)
        if found:
            break
        current = parent
    return found[:_MAX_NEARBY_TEXTS]


def _element_text(node) -> str | None:
    getter = getattr(node, "get_meaningful_text_for_llm", None)
    if not callable(getter):
        return None
    try:
        return " ".join((getter() or "").split()) or None
    except Exception:
        return None


def _view_fingerprint(selector_map) -> str:
    """What the page is showing, as one short string.

    Counts the interactive elements and hashes what they are, so a react route
    that swaps the whole view without touching the url still reads as a change.
    """
    parts = sorted(
        f"{getattr(node, 'tag_name', '')}:"
        f"{getattr(getattr(node, 'ax_node', None), 'role', '') or ''}:"
        f"{(getattr(getattr(node, 'ax_node', None), 'name', '') or '')[:40]}"
        for node in selector_map.values()
    )
    digest = hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]
    return f"{len(parts)}:{digest}"


def _element_facts(node) -> ElementFacts:
    ax_node = getattr(node, "ax_node", None)
    return ElementFacts(
        tag=getattr(node, "tag_name", None),
        attributes=dict(getattr(node, "attributes", None) or {}),
        role=getattr(ax_node, "role", None),
        ax_name=getattr(ax_node, "name", None),
        text=_element_text(node),
        xpath=getattr(node, "xpath", None),
        nearby_text=_nearby_text(node),
        frame_id=getattr(node, "frame_id", None),
    )


class StepCapture:
    """Buffers the trace for one agentic node."""

    def __init__(self, task: Task, agentic_task: str | None = None):
        self.task = task
        self.trace = RunTrace(task=agentic_task)
        self._pending: list[ActionRecord] = []
        self._tab_count: int | None = None

    async def on_new_step(self, browser_state_summary, model_output, step_number: int):
        try:
            self._record_step(browser_state_summary, model_output, step_number)
        except Exception as e:
            logger.warning(f"Memory layer could not record step {step_number}: {e}")

    async def on_step_end(self, agent):
        try:
            self._record_verdicts(agent)
        except Exception as e:
            logger.warning(f"Memory layer could not record step verdicts: {e}")

    def _record_step(self, browser_state_summary, model_output, step_number: int):
        selector_map = browser_state_summary.dom_state.selector_map or {}
        view = _view_fingerprint(selector_map)
        tabs = getattr(browser_state_summary, "tabs", None) or []
        opened_new_tab = self._tab_count is not None and len(tabs) > self._tab_count
        self._tab_count = len(tabs)

        self._pending = []
        for action in model_output.action:
            params = action.model_dump(exclude_none=True)
            name = next(iter(params), "unknown")
            index = action.get_index()
            node = selector_map.get(index) if index is not None else None
            record = ActionRecord(
                step=step_number,
                action=name,
                params=params.get(name) or {},
                index=index,
                url=browser_state_summary.url,
                view=view,
                element=_element_facts(node) if node is not None else None,
                opened_new_tab=opened_new_tab,
                next_goal=model_output.next_goal,
                thinking=model_output.thinking,
            )
            if node is not None:
                record.candidates = candidates_for(node)
            self._pending.append(record)

        self.trace.actions.extend(self._pending)
        self._log_step(step_number, browser_state_summary, model_output)

    def _record_verdicts(self, agent):
        results = agent.state.last_result or []
        for position, record in enumerate(self._pending):
            if position >= len(results):
                # multi_act stops early when the page changes mid step, so the
                # remaining actions of that step never ran.
                record.verdict = ActionVerdict(executed=False)
                continue
            result = results[position]
            record.verdict = ActionVerdict(
                error=result.error,
                extracted_content=result.extracted_content,
                is_done=bool(result.is_done),
            )
            logger.info(
                f"[memory] verdict {record.action}: "
                f"error={result.error!r} is_done={bool(result.is_done)}"
            )

    def _log_step(self, step_number: int, browser_state_summary, model_output):
        logger.info(f"[memory] step {step_number} | url={browser_state_summary.url}")
        logger.info(f"[memory]   goal: {model_output.next_goal}")
        if model_output.thinking:
            logger.info(f"[memory]   thinking: {model_output.thinking}")
        for record in self._pending:
            logger.info(
                f"[memory]   action: {record.action} index={record.index} "
                f"params={record.params}"
            )
            if record.element is None:
                continue
            element = record.element
            logger.info(
                f"[memory]     element: tag={element.tag} role={element.role!r} "
                f"name={element.ax_name!r} attrs={element.attributes}"
            )
            if element.nearby_text:
                logger.info(f"[memory]     nearby: {element.nearby_text}")
            for candidate in record.candidates[:4]:
                logger.info(
                    f"[memory]     command: score={candidate.score:>3} "
                    f"kind={candidate.kind:<12} {candidate.command}"
                )

    async def save(self):
        """Write the trace next to the task's other logs so it ships with them."""
        try:
            self.task.logs_directory.mkdir(parents=True, exist_ok=True)
            path = self.task.logs_directory / _TRACE_FILENAME
            async with aiofiles.open(path, "w") as f:
                await f.write(
                    json.dumps(self.trace.model_dump(), indent=4, default=str)
                )
            logger.info(f"[memory] wrote {len(self.trace.actions)} action(s) to {path}")
        except Exception as e:
            logger.warning(f"Memory layer could not write trace: {e}")
