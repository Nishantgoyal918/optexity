"""Writes back what a run learned about its own automation.

Runs once, after everything else has finished: compiling replaces an agentic node
with the steps the agent turned out to take, repairing swaps commands that failed
for the ones that worked. Both leave the automation a little more deterministic
than it was, and neither can affect the run that produced them.
"""

import logging

from optexity.inference.memory_layer.improve import compile_trace
from optexity.inference.memory_layer.repair import repair_automation
from optexity.schema.automation import Automation
from optexity.schema.memory import Memory
from optexity.schema.task import Task
from optexity.utils.settings import settings

logger = logging.getLogger(__name__)


def _replace_agentic_node(automation: Automation, agentic_task: str | None, nodes: list) -> bool:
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

        _write(automation)
    except Exception as e:
        logger.error(f"Memory layer could not improve the automation: {e}")


def _write(automation: Automation) -> None:
    """Local runs keep the automation in a file; a hosted one would send it back
    to the server instead."""
    path = settings.TEST_AUTOMATION_PATH
    if not path:
        logger.info("[memory] nothing to write the improved automation to")
        return
    try:
        Automation.model_validate(automation.model_dump())
    except Exception as e:
        logger.error(f"[memory] improved automation is not valid, keeping the old one: {e}")
        return
    with open(path, "w") as f:
        f.write(automation.model_dump_json(exclude_none=True, exclude_defaults=True, indent=2))
    logger.info(f"[memory] wrote improved automation to {path}")
