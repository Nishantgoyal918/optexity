"""Compiles a captured trace into automation nodes."""

import logging

from optexity.inference.agents.automation_improver.automation_improver import (
    AutomationImproverAgent,
    CompiledNode,
)
from optexity.inference.models import get_llm_model_with_fallback
from optexity.schema.actions.extraction_action import ExtractionAction, LLMExtraction
from optexity.schema.actions.interaction_action import (
    AgenticTask,
    ClickElementAction,
    GoBackAction,
    GoToUrlAction,
    InputTextAction,
    InteractionAction,
    KeyPressAction,
    ScrollAction,
    SelectOptionAction,
)
from optexity.schema.actions.misc_action import SleepAction
from optexity.schema.automation import ActionNode
from optexity.schema.memory import Memory
from optexity.schema.memory_layer import ActionRecord, RunTrace
from optexity.schema.task import Task

logger = logging.getLogger(__name__)

_ACTIONS_PER_CALL = 30
_AGENTIC_MAX_STEPS = 10

_improver_cache: dict[tuple, AutomationImproverAgent] = {}


def _get_improver_agent(task: Task) -> AutomationImproverAgent:
    cache_key = (task.llm_provider, task.llm_model_name)
    if cache_key not in _improver_cache:
        model = get_llm_model_with_fallback(
            task.llm_provider, task.llm_model_name, True
        )
        _improver_cache[cache_key] = AutomationImproverAgent(model)
    return _improver_cache[cache_key]


def _describe(
    record: ActionRecord,
    previous: ActionRecord | None,
    following: ActionRecord | None,
) -> str:
    lines = [f"- action: {record.action} {record.params}"]
    if following is not None:
        moved = bool(record.url and following.url and record.url != following.url)
        # Compare what the page is showing, not just its address: a react route
        # can replace the whole view without the url ever changing.
        changed = bool(record.view and following.view and record.view != following.view)
        if moved:
            lines.append(f"  the page moved to {following.url} afterwards")
        elif changed:
            lines.append("  the page showed something different afterwards")
        elif record.view and following.view:
            lines.append("  nothing on the page changed afterwards")
    if (
        previous is not None
        and previous.action == record.action
        and previous.element is not None
        and record.element is not None
        and previous.element.xpath == record.element.xpath
    ):
        lines.append("  this repeats the previous action on the same element")
    if record.url:
        lines.append(f"  page: {record.url}")
    if record.next_goal:
        lines.append(f"  agent was trying to: {record.next_goal}")
    element = record.element
    if element is not None:
        lines.append(
            f"  element: <{element.tag}> role={element.role!r} "
            f"name={element.ax_name!r} attributes={element.attributes}"
        )
        if element.text:
            lines.append(f"  element text: {element.text}")
        if element.nearby_text:
            lines.append(f"  label text beside it: {', '.join(element.nearby_text)}")
        for candidate in record.candidates:
            lines.append(f"  command (score {candidate.score}): {candidate.command}")
    if record.opened_new_tab:
        lines.append("  this opened a new tab")
    if record.verdict is not None:
        if not record.verdict.executed:
            lines.append("  outcome: never ran, the step was cut short")
        elif record.verdict.error:
            lines.append(f"  outcome: failed with {record.verdict.error}")
        else:
            lines.append("  outcome: succeeded")
    return "\n".join(lines)


def _to_node(compiled: CompiledNode, allowed_commands: set[str]) -> ActionNode | None:
    command = compiled.command or None
    if command and command not in allowed_commands:
        # The command has to be one we captured off a real element; anything
        # else was written by the model and cannot be trusted to resolve.
        logger.warning(f"Memory layer dropped an invented command: {command!r}")
        command = None

    shared = {
        "command": command,
        "prompt_instructions": compiled.prompt_instructions,
    }
    interaction = None

    if compiled.action == "input_text":
        interaction = InteractionAction(
            input_text=InputTextAction(input_text=compiled.value, **shared)
        )
    elif compiled.action == "click_element":
        interaction = InteractionAction(click_element=ClickElementAction(**shared))
    elif compiled.action == "select_option":
        interaction = InteractionAction(
            select_option=SelectOptionAction(
                select_values=[compiled.value] if compiled.value else None, **shared
            )
        )
    elif compiled.action == "go_to_url":
        if not compiled.value:
            return None
        interaction = InteractionAction(go_to_url=GoToUrlAction(url=compiled.value))
    elif compiled.action == "go_back":
        interaction = InteractionAction(go_back=GoBackAction())
    elif compiled.action == "scroll":
        interaction = InteractionAction(
            scroll=ScrollAction(
                down=(compiled.value or "down").lower() != "up",
                prompt_instructions=compiled.prompt_instructions,
            )
        )
    elif compiled.action == "key_press":
        if not compiled.value:
            return None
        interaction = InteractionAction(
            key_press=KeyPressAction(type=compiled.value, **shared)
        )
    elif compiled.action == "agentic_task":
        interaction = InteractionAction(
            agentic_task=AgenticTask(
                task=compiled.value or compiled.prompt_instructions,
                max_steps=_AGENTIC_MAX_STEPS,
            )
        )
    elif compiled.action == "extract_data":
        if not compiled.extract_fields:
            return None
        fields = {name: "str" for name in compiled.extract_fields}
        return ActionNode(
            type="action_node",
            extraction_action=ExtractionAction(
                allow_none=True,
                llm=LLMExtraction(
                    source=["axtree"],
                    extraction_format=fields,
                    extraction_instructions=compiled.prompt_instructions,
                    output_variable_names=list(fields),
                ),
            ),
        )
    elif compiled.action == "sleep":
        try:
            sleep_time = float(compiled.value or 0)
        except ValueError:
            return None
        return ActionNode(
            type="action_node", sleep_action=SleepAction(sleep_time=sleep_time)
        )

    if interaction is None:
        return None

    return ActionNode(
        type="action_node",
        interaction_action=interaction,
        expect_new_tab=compiled.expect_new_tab,
    )


def compile_trace(trace: RunTrace, task: Task, memory: Memory) -> list[ActionNode]:
    """The nodes that replace the agentic step this trace came from."""
    if not trace.actions:
        return []

    agent = _get_improver_agent(task)
    allowed_commands = {
        candidate.command for record in trace.actions for candidate in record.candidates
    }

    nodes: list[ActionNode] = []
    summary: str | None = None

    for start in range(0, len(trace.actions), _ACTIONS_PER_CALL):
        chunk = trace.actions[start : start + _ACTIONS_PER_CALL]
        described = "\n".join(
            _describe(
                record,
                trace.actions[start + offset - 1] if start + offset > 0 else None,
                (
                    trace.actions[start + offset + 1]
                    if start + offset + 1 < len(trace.actions)
                    else None
                ),
            )
            for offset, record in enumerate(chunk)
        )
        try:
            _, response, token_usage = agent.improve(
                task=trace.task or "",
                trace=described,
                previous_summary=summary,
            )
        except Exception as e:
            logger.error(f"Memory layer could not compile actions: {e}")
            return []

        memory.token_usage += token_usage
        summary = response.summary

        for compiled in response.nodes:
            node = _to_node(compiled, allowed_commands)
            if node is None:
                logger.warning(
                    f"Memory layer skipped an unusable step: {compiled.action}"
                )
                continue
            nodes.append(node)

    logger.info(
        f"[memory] compiled {len(trace.actions)} action(s) into {len(nodes)} node(s)"
    )
    return nodes
