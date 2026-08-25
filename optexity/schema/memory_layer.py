from typing import Literal, get_args

from pydantic import BaseModel, Field

from optexity.schema.actions.interaction_action import InteractionAction

# The step kinds the compiler knows how to build. All but the last two name an
# InteractionAction field exactly; sleep and extract_data sit on the node.
CompiledActionName = Literal[
    "input_text",
    "click_element",
    "select_option",
    "go_to_url",
    "go_back",
    "scroll",
    "key_press",
    "agentic_task",
    "sleep",
    "extract_data",
]

COMPILED_ACTIONS: tuple[str, ...] = get_args(CompiledActionName)

assert set(COMPILED_ACTIONS) - {"sleep", "extract_data"} <= set(
    InteractionAction.model_fields
), "CompiledActionName has drifted from InteractionAction"


class CandidateCommand(BaseModel):
    kind: str = Field(...)
    score: int = Field(...)
    command: str = Field(...)


class ElementFacts(BaseModel):
    tag: str | None = Field(default=None)
    attributes: dict[str, str] = Field(default_factory=dict)
    role: str | None = Field(default=None)
    ax_name: str | None = Field(default=None)
    text: str | None = Field(default=None)
    xpath: str | None = Field(default=None)
    # Sibling text, for fields whose visible label is loose text rather than a
    # wired-up <label> — invisible in both attributes and ax_name.
    nearby_text: list[str] = Field(default_factory=list)
    frame_id: str | None = Field(default=None)


class ActionVerdict(BaseModel):
    # False when the agent aborted the step before reaching this action.
    executed: bool = Field(default=True)
    error: str | None = Field(default=None)
    extracted_content: str | None = Field(default=None)
    is_done: bool = Field(default=False)


class ActionRecord(BaseModel):
    step: int = Field(...)
    action: str = Field(...)
    params: dict = Field(default_factory=dict)
    index: int | None = Field(default=None)
    url: str | None = Field(default=None)
    # Fingerprint of the interactive elements on the page, so a change of view
    # is visible even where the url never changes.
    view: str | None = Field(default=None)
    element: ElementFacts | None = Field(default=None)
    candidates: list[CandidateCommand] = Field(default_factory=list)
    verdict: ActionVerdict | None = Field(default=None)
    opened_new_tab: bool = Field(default=False)
    # Step level, copied onto each of the step's actions: context for writing
    # prompts, never a prompt itself.
    next_goal: str | None = Field(default=None)
    thinking: str | None = Field(default=None)


class RunTrace(BaseModel):
    task: str | None = Field(default=None)
    actions: list[ActionRecord] = Field(default_factory=list)
