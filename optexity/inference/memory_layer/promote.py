"""Writes back what a run learned about its own automation.

Runs once, after everything else has finished: compiling replaces an agentic node
with the steps the agent turned out to take, repairing swaps commands that failed
for the ones that worked. Both leave the automation a little more deterministic
than it was, and neither can affect the run that produced them.
"""

import logging
from urllib.parse import urljoin

import httpx

from optexity.inference.memory_layer.improve import compile_trace
from optexity.inference.memory_layer.repair import repair_automation
from optexity.schema.automation import Automation
from optexity.schema.memory import Memory
from optexity.schema.task import Task
from optexity.utils.settings import settings

logger = logging.getLogger(__name__)

_SAVE_TIMEOUT_SECONDS = 30.0


def _replace_agentic_node(
    automation: Automation, agentic_task: str | None, nodes: list
) -> bool:
    for position, node in enumerate(automation.nodes):
        interaction = getattr(node, "interaction_action", None)
        agentic = getattr(interaction, "agentic_task", None) if interaction else None
        if agentic is not None and agentic.task == agentic_task:
            automation.nodes[position : position + 1] = nodes
            return True
    return False


async def improve_automation(task: Task, memory: Memory) -> None:
    automation = task.automation
    if automation is None:
        return

    try:
        changed = repair_automation(automation, memory)

        for trace in memory.memory_layer_traces:
            nodes = compile_trace(trace, task, memory)
            if not nodes:
                continue
            if _replace_agentic_node(automation, trace.task, nodes):
                changed += len(nodes)
            else:
                logger.warning(
                    "[memory] compiled steps have no agentic node to replace"
                )

        if not changed:
            return

        await _save(task, automation)
    except Exception as e:
        logger.error(f"Memory layer could not improve the automation: {e}")


async def _save(task: Task, automation: Automation) -> None:
    """Send the improved automation back so the next run starts from it."""
    try:
        Automation.model_validate(automation.model_dump())
    except Exception as e:
        logger.error(
            f"[memory] improved automation is not valid, keeping the old one: {e}"
        )
        return

    url = urljoin(settings.SERVER_URL, settings.UPDATE_EXAMPLE_ENDPOINT)
    payload = {
        "automation": automation.model_dump(exclude_none=True, exclude_defaults=True),
        "endpoint_name": task.endpoint_name,
        "recording_id": task.recording_id,
        "description": automation.automation_description or "",
    }
    try:
        async with httpx.AsyncClient(timeout=_SAVE_TIMEOUT_SECONDS) as client:
            response = await client.post(
                url, json=payload, headers={"x-api-key": task.api_key}
            )
            response.raise_for_status()
        logger.info(
            f"[memory] saved improved automation for recording {task.recording_id} "
            f"({len(automation.nodes)} nodes)"
        )
    except Exception as e:
        detail = ""
        try:
            detail = f" - {response.text[:200]}"
        except Exception:
            pass
        logger.error(f"[memory] could not save improved automation: {e}{detail}")
