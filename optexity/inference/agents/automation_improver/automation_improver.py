from typing import Literal, Optional

from pydantic import BaseModel, Field

from optexity.inference.agents.automation_improver.prompt import system_prompt
from optexity.inference.models.llm_model import LLMModel
from optexity.schema.token_usage import TokenUsage


class CompiledNode(BaseModel):
    action: Literal[
        "input_text",
        "click_element",
        "select_option",
        "go_to_url",
        "go_back",
        "scroll",
        "key_press",
        "sleep",
        "extract_data",
        "agentic_task",
    ] = Field(description="Which kind of step this is.")
    command: str | None = Field(
        default=None,
        description="One of the listed commands for this element, copied exactly. Empty when none is trustworthy.",
    )
    prompt_instructions: str = Field(
        description="Plain English describing the one element this step acts on, so another model can find it without the command."
    )
    value: str | None = Field(
        default=None,
        description="Text to type, url to open, key to press, seconds to sleep, or the instruction for an agentic step.",
    )
    extract_fields: list[str] = Field(
        default_factory=list,
        description="For extract_data only: a name for each value to read off the page, such as [\"stock_price\", \"stock_symbol\"].",
    )
    wait_before_seconds: float = Field(
        default=0.0,
        description="Seconds to wait before this step, for when the step before it moved to another page.",
    )
    expect_new_tab: bool = Field(
        default=False, description="True if this step opened a new tab."
    )


class AutomationImproverOutput(BaseModel):
    nodes: list[CompiledNode] = Field(
        description="The deterministic steps replacing the recorded actions, in order."
    )
    summary: str = Field(
        description="What these steps accomplished and where the page ended up."
    )


class AutomationImproverAgent:
    def __init__(self, model: LLMModel):
        self.model = model

    def improve(
        self,
        task: str,
        trace: str,
        previous_summary: Optional[str] = None,
    ) -> tuple[str, AutomationImproverOutput, TokenUsage]:

        final_prompt = f"""
        [INPUT]
        Task: {task}

        Previous steps: {previous_summary or "none, this is the start of the recording"}

        [TRACE]
        {trace}
        [/TRACE]

        [/INPUT]
        """

        system_instruction = f"""
        {system_prompt}
        """

        response, token_usage = self.model.get_model_response_with_structured_output(
            prompt=final_prompt,
            response_schema=AutomationImproverOutput,
            system_instruction=system_instruction,
        )

        return final_prompt, response, token_usage
