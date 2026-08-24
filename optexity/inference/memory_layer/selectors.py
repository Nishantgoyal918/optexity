"""Ranked optexity ``command`` strings for an element.

Kept separate from ``LocatorExtraction``, which drops candidates whose
identifier looks auto-generated: the memory layer ranks them instead, since a
bad command is rescued by the fallback ladder and repaired on the next run.
Commands are bare Playwright expressions — optexity runs ``page.{command}``.
"""

import json
import re

from optexity.schema.memory_layer import CandidateCommand, ElementFacts

_UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I
)
_DYNAMIC_PREFIX_RE = re.compile(r"^(css-|sc-|jss|makeStyles-|emotion-|ng-tns-|_ngcontent)")
# React's useId, and every library that wraps it (radix, headlessui, mui, chakra).
_REACT_ID_RE = re.compile(r"[:«]r[0-9a-z]+[:»]", re.I)

# Enough to sink a suspicious identifier below its neighbours, not below xpath.
_SUSPICION_PENALTY = 40

_TEST_ID_ATTRS = ("data-testid", "data-test-id", "data-test", "data-cy", "data-qa")

_MAX_TEXT_LEN = 60

# Their "text" is the option list or the typed value, which identifies nothing.
_UNTEXTABLE_TAGS = {"select", "input", "textarea"}

# get_by_role only accepts these; the accessibility tree also carries internal
# role names ("LabelText", "GenericContainer") that would fail at runtime.
_ARIA_ROLES = {
    "alert", "alertdialog", "application", "article", "banner", "blockquote",
    "button", "caption", "cell", "checkbox", "code", "columnheader", "combobox",
    "complementary", "contentinfo", "definition", "deletion", "dialog",
    "directory", "document", "emphasis", "feed", "figure", "form", "generic",
    "grid", "gridcell", "group", "heading", "img", "insertion", "link", "list",
    "listbox", "listitem", "log", "main", "marquee", "math", "menu", "menubar",
    "menuitem", "menuitemcheckbox", "menuitemradio", "meter", "navigation",
    "none", "note", "option", "paragraph", "presentation", "progressbar",
    "radio", "radiogroup", "region", "row", "rowgroup", "rowheader", "scrollbar",
    "search", "searchbox", "separator", "slider", "spinbutton", "status",
    "strong", "subscript", "superscript", "switch", "tab", "table", "tablist",
    "tabpanel", "term", "textbox", "time", "timer", "toolbar", "tooltip", "tree",
    "treegrid", "treeitem",
}


def looks_dynamic(value: str) -> bool:
    """Does this identifier look machine-generated rather than human-written?"""
    if not value:
        return True
    value = value.strip()
    if (
        _UUID_RE.search(value)
        or _DYNAMIC_PREFIX_RE.match(value)
        or _REACT_ID_RE.search(value)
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
            if left.isalnum()
            and right.isalnum()
            and left.isdigit() != right.isdigit()
        )
        if transitions >= 3:
            return True
    return False


def _score(base: int, value: str) -> int:
    return base - _SUSPICION_PENALTY if looks_dynamic(value) else base


def _py(value: str) -> str:
    """The command is eval'd, so values go in as python literals."""
    return json.dumps(value)


def _css_attr(tag: str, attribute: str, value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"{tag}[{attribute}='{escaped}']"


def _short_text(text: str | None) -> str | None:
    if not text:
        return None
    collapsed = " ".join(text.split())
    if not collapsed or len(collapsed) > _MAX_TEXT_LEN:
        return None
    return collapsed


def candidates_for(element: ElementFacts) -> list[CandidateCommand]:
    """Every way to find this element, best first; xpath is always last."""
    attributes = element.attributes or {}
    tag = (element.tag or "*").lower()
    found: list[CandidateCommand] = []

    def add(kind: str, base: int, command: str, judged: str | None = None) -> None:
        # judged is the identifier the command leans on, None when it has none
        # to weigh (xpath position, an already-vetted class).
        score = base if judged is None else _score(base, judged)
        found.append(CandidateCommand(kind=kind, score=score, command=command))

    for attribute in _TEST_ID_ATTRS:
        value = (attributes.get(attribute) or "").strip()
        if not value:
            continue
        if attribute == "data-testid":
            add("test-id", 100, f"get_by_test_id({_py(value)})", value)
        else:
            add(
                "test-id",
                98,
                f"locator({_py(_css_attr(tag, attribute, value))})",
                value,
            )

    element_id = (attributes.get("id") or "").strip()
    if element_id:
        selector = (
            f"#{element_id}"
            if re.match(r"^[A-Za-z][\w-]*$", element_id)
            else _css_attr(tag, "id", element_id)
        )
        add("id", 92, f"locator({_py(selector)})", element_id)

    name = (attributes.get("name") or "").strip()
    if name:
        add("name", 84, f"locator({_py(_css_attr(tag, 'name', name))})", name)

    aria_label = (attributes.get("aria-label") or "").strip()
    if aria_label:
        add("aria-label", 76, f"get_by_label({_py(aria_label)})", aria_label)

    role = (element.role or "").strip().lower()
    if role not in _ARIA_ROLES:
        role = ""
    ax_name = (element.ax_name or "").strip()
    if role and ax_name:
        add(
            "role+name",
            72,
            f"get_by_role({_py(role)}, name={_py(ax_name)})",
            ax_name,
        )

    placeholder = (attributes.get("placeholder") or "").strip()
    if placeholder:
        add("placeholder", 64, f"get_by_placeholder({_py(placeholder)})", placeholder)

    classes = [c for c in (attributes.get("class") or "").split() if c]
    if classes:
        stable = [c for c in classes if not looks_dynamic(c)][:3]
        chosen = stable or classes[:1]
        selector = tag + "".join(f".{c}" for c in chosen)
        base = 50 + min(len(chosen), 3) * 3
        add("css", base if stable else base - _SUSPICION_PENALTY, f"locator({_py(selector)})")

    text = None if tag in _UNTEXTABLE_TAGS else _short_text(element.text)
    if text:
        if role:
            add("role+text", 40, f"get_by_role({_py(role)}, name={_py(text)})", text)
        else:
            add("text", 38, f"get_by_text({_py(text)})", text)

    xpath = (element.xpath or "").strip()
    if xpath:
        add("xpath", 10, f"locator({_py('xpath=' + xpath)})")

    found.sort(key=lambda candidate: candidate.score, reverse=True)
    return found
