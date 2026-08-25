"""Ranked optexity ``command`` strings for an element.

The ladder itself is optexity's, from ``LocatorExtraction``. What differs is the
policy: that one drops any candidate whose identifier looks auto-generated,
while the memory layer keeps it and ranks it down, because a command that turns
out to be unstable is caught by the fallback and repaired on the next run,
whereas a candidate that was never offered cannot be. Commands are bare
Playwright expressions: optexity runs ``page.{command}``.
"""

import re
import typing

from playwright.async_api import Page

from optexity.inference.core.interaction.utils import LocatorExtraction
from optexity.schema.memory_layer import CandidateCommand

# Formats optexity's own prefix check does not already cover.
_EXTRA_DYNAMIC_RE = re.compile(r"«r[0-9a-z]+»|^_ngcontent|^ng-tns-", re.I)

# Enough to sink a suspicious identifier below its neighbours, not below xpath.
_SUSPICION_PENALTY = 40

# get_by_role only accepts these, and the accessibility tree also carries
# internal role names ("LabelText") that would fail at runtime.
_ARIA_ROLES = set(typing.get_args(typing.get_type_hints(Page.get_by_role)["role"]))

# Their "text" is the option list or the typed value, which identifies nothing.
_UNTEXTABLE_TAGS = {"select", "input", "textarea"}

_ROLE_KINDS = {"role+name", "role+text"}
_ROLE_CALL_RE = re.compile(r"""get_by_role\(\s*["']([^"']+)["']""")
_TEXT_KINDS = {"text", "role+text", "css+text"}
_TEST_ID_ATTRS = ("data-testid", "data-test-id", "data-test", "data-cy", "data-qa")


def looks_dynamic(value: str) -> bool:
    """Does this identifier look machine-generated rather than human-written?"""
    if not value:
        return True
    value = value.strip()
    if (
        LocatorExtraction._UUID_RE.search(value)
        or LocatorExtraction._DYNAMIC_PREFIX_RE.match(value)
        or _EXTRA_DYNAMIC_RE.search(value)
    ):
        return True
    if re.search(r"\d{4,}", value):  # counter / timestamp
        return True

    for segment in re.split(r"[\s_\-]+", value):
        # Humans number a name at its edges ("02email", "line1"), crossing between
        # letters and digits once or twice; hashes keep crossing ("4f7a2b91").
        transitions = sum(
            1
            for left, right in zip(segment, segment[1:])
            if left.isalnum() and right.isalnum() and left.isdigit() != right.isdigit()
        )
        if transitions >= 3:
            return True
    return False


class _KeepEverything(LocatorExtraction):
    """The same ladder, minus the drop: suspicious values are ranked below."""

    @classmethod
    def _looks_dynamic(cls, value: str) -> bool:
        return False


def command_uses_valid_role(command: str) -> bool:
    """Whether a command that calls get_by_role names a role it will accept.

    The accessibility tree also carries internal role names ("LabelText"), and a
    command built on one of those raises rather than missing quietly.
    """
    match = _ROLE_CALL_RE.search(command or "")
    return match is None or match.group(1).strip().lower() in _ARIA_ROLES


def _identifier(kind: str, node) -> str | None:
    """The value a candidate of this kind leans on, when there is one to judge."""
    attributes = getattr(node, "attributes", None) or {}
    if kind == "test-id":
        return next((attributes[a] for a in _TEST_ID_ATTRS if attributes.get(a)), None)
    if kind == "role+name":
        ax_node = getattr(node, "ax_node", None)
        return getattr(ax_node, "name", None)
    if kind == "css":
        classes = (attributes.get("class") or "").split()
        return None if any(not looks_dynamic(c) for c in classes) else "dynamic"
    return attributes.get(kind)


def candidates_for(node) -> list[CandidateCommand]:
    """Every way to find this element, best first; xpath is always last.

    Takes the element as the agent hands it over, so nothing has to be flattened
    and rebuilt on the way in.
    """
    ax_node = getattr(node, "ax_node", None)
    role = (getattr(ax_node, "role", None) or "").strip().lower()
    tag = (getattr(node, "tag_name", None) or "").lower()

    found: list[CandidateCommand] = []
    for score, kind, command in _KeepEverything._scored_candidates(node):
        if kind in _ROLE_KINDS and role not in _ARIA_ROLES:
            continue
        if kind in _TEXT_KINDS and tag in _UNTEXTABLE_TAGS:
            continue
        identifier = _identifier(kind, node)
        if identifier and looks_dynamic(identifier):
            score -= _SUSPICION_PENALTY
        found.append(CandidateCommand(kind=kind, score=score, command=command))

    found.sort(key=lambda candidate: candidate.score, reverse=True)
    return found
