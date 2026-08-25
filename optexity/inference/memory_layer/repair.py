"""Swaps a node's command for the one that actually worked.

When a node's command fails, optexity asks an LLM to point at the element in the
axtree instead, and records the locator it ended up interacting with. That
recording is the repair: the command is known to be broken and the locator is
known to have worked, so the swap needs no model of its own.
"""

import logging
import re

from optexity.inference.core.interaction.handle_command import _action_method
from optexity.inference.memory_layer.selectors import command_uses_valid_role
from optexity.schema.actions.interaction_action import InteractionAction
from optexity.schema.automation import Automation
from optexity.schema.memory import Memory

logger = logging.getLogger(__name__)

# The recorded locator is written for a human to copy, as
# ``page.<locator>.<method>(...)``; a node's command holds neither end.
_PAGE_PREFIX = "page."
_TAG_RE = re.compile(r'^(?:locator\(["\'])([a-zA-Z][a-zA-Z0-9]*)[\[.#]')

# Beyond this the run is not a healthy one with a stale command in it.
_MAX_RESCUES_TO_TRUST = 1

# Which elements an action makes sense on, when the command names a tag at all.
_TAGS_FOR_ACTION = {
    "input_text": {"input", "textarea"},
    "select_option": {"select"},
    "check": {"input"},
    "uncheck": {"input"},
    "upload_file": {"input"},
}


def _bare_command(locator: str, action) -> str | None:
    command = locator.strip()
    if command.startswith(_PAGE_PREFIX):
        command = command[len(_PAGE_PREFIX) :]
    # Whatever call was appended when the locator was recorded is the same one
    # this action would append itself, so ask for it rather than keeping a list.
    method = _action_method(action).split("(")[0]
    if method:
        cut = command.rfind(f"{method}(")
        if cut != -1:
            command = command[:cut]
    return command or None


def _tag_of(command: str | None) -> str | None:
    match = _TAG_RE.match(command or "")
    return match.group(1).lower() if match else None


def _plausible(command: str, action_name: str, previous_command: str | None) -> bool:
    if not command_uses_valid_role(command):
        # The rescue was recorded straight off the accessibility tree, which
        # names roles that get_by_role does not accept.
        return False
    was = _tag_of(previous_command)
    now = _tag_of(command)
    if was and now and was != now:
        # The element that answered is a different kind of thing entirely, so
        # this is a different element rather than a renamed one.
        return False
    allowed = _TAGS_FOR_ACTION.get(action_name)
    if allowed is None or now is None:
        return True
    return now in allowed


def _element_actions(nodes: list) -> list[tuple[str, object]]:
    """Every action in the automation that targets an element, loops included."""
    found: list[tuple[str, object]] = []
    for node in nodes:
        interaction = getattr(node, "interaction_action", None)
        if interaction is not None:
            # Anything the schema offers that carries prompt_instructions is an
            # action aimed at an element, so there is no list to keep in step.
            for name in InteractionAction.model_fields:
                action = getattr(interaction, name, None)
                if action is not None and getattr(action, "prompt_instructions", None):
                    found.append((name, action))
        for attribute in ("nodes", "if_nodes", "else_nodes", "reset_nodes"):
            children = getattr(node, attribute, None)
            if children:
                found.extend(_element_actions(children))
    return found


def repair_automation(automation: Automation, memory: Memory) -> int:
    """Rewrite commands that failed this run. Returns how many were replaced."""
    actions = _element_actions(automation.nodes)
    if not actions:
        return 0

    rescued = [
        state
        for state in memory.browser_states
        if state.llm_response and state.locator_candidates and state.final_prompt
    ]
    if len(rescued) > _MAX_RESCUES_TO_TRUST:
        # One stale command is a site that renamed something. Several means the
        # run had already wandered off, and every rescue after the first came
        # from whatever page it wandered to — evidence worth nothing.
        logger.info(
            f"[memory] not repairing: {len(rescued)} steps needed rescuing, so the "
            f"automation is out of date rather than holding one stale command"
        )
        return 0

    repaired = 0
    for state in rescued:
        matched = [
            (name, action)
            for name, action in actions
            if action.prompt_instructions
            and action.prompt_instructions in state.final_prompt
        ]
        if len(matched) != 1:
            # Either no node owns this rescue or several describe their element
            # the same way, and guessing would rewrite the wrong node.
            continue
        action_name, action = matched[0]

        for candidate in state.locator_candidates:
            command = _bare_command(candidate.get("locator", ""), action)
            if not command or command == action.command:
                continue
            if not _plausible(command, action_name, action.command):
                logger.info(
                    f"[memory] ignoring rescue locator for {action_name}: {command}"
                )
                continue
            logger.info(
                f"[memory] repaired {action_name}: {action.command!r} -> {command!r}"
            )
            action.command = command
            repaired += 1
            break

    return repaired
