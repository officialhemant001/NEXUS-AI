"""
JARVIS AI — Task Planner
==========================
Breaks complex multi-step user requests into ordered tool-call sequences.
Uses DeepSeek to analyse intent and generate an execution plan.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ai.deepseek_client import DeepSeekClient
from ai.prompts import PLANNER_PROMPT

logger = logging.getLogger(__name__)


@dataclass
class PlanStep:
    """A single step in a multi-step execution plan."""

    step: int
    description: str
    tool: str
    parameters: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    completed: bool = False

    def __repr__(self) -> str:
        status = "✓" if self.completed else "○"
        return f"[{status}] Step {self.step}: {self.description} (tool={self.tool})"


@dataclass
class ExecutionPlan:
    """A complete execution plan for a user request."""

    user_request: str
    steps: list[PlanStep] = field(default_factory=list)
    is_simple: bool = True  # True if no tool calls needed (pure Q&A)

    @property
    def pending_steps(self) -> list[PlanStep]:
        return [s for s in self.steps if not s.completed]

    @property
    def is_complete(self) -> bool:
        return all(s.completed for s in self.steps)

    def mark_step_complete(self, step_num: int, result: Any = None) -> None:
        for step in self.steps:
            if step.step == step_num:
                step.completed = True
                step.result = result
                break


class TaskPlanner:
    """
    Plans complex, multi-step tasks by decomposing user requests into
    ordered tool call sequences using DeepSeek.

    For simple Q&A, returns a plan with no steps (DeepSeek answers directly).
    For actions (open Chrome, search and open top result, etc.), returns steps.
    """

    def __init__(self, client: DeepSeekClient) -> None:
        self._client = client
        logger.info("TaskPlanner initialised.")

    async def plan(self, user_request: str) -> ExecutionPlan:
        """
        Analyse a user request and return an ExecutionPlan.

        Args:
            user_request: The transcribed user input.

        Returns:
            ExecutionPlan with zero or more PlanSteps.
        """
        logger.debug("Planning for: %s", user_request)

        prompt = f"User request: {user_request}"

        try:
            raw = await self._client.chat_json(
                user_message=prompt,
                system_prompt=PLANNER_PROMPT,
            )
        except Exception as e:
            logger.warning("Planner API call failed: %s. Returning empty plan.", str(e))
            return ExecutionPlan(user_request=user_request, steps=[], is_simple=True)

        steps = self._parse_plan(raw)

        plan = ExecutionPlan(
            user_request=user_request,
            steps=steps,
            is_simple=len(steps) == 0,
        )

        if steps:
            logger.info(
                "Plan created with %d steps for: %.60s", len(steps), user_request
            )
            for step in steps:
                logger.debug("  %s", step)
        else:
            logger.info("Simple Q&A request — no tool steps needed.")

        return plan

    def _parse_plan(self, raw: dict | list | str) -> list[PlanStep]:
        """Parse planner output into PlanStep objects."""
        if not raw:
            return []

        # Planner returns a list directly
        if isinstance(raw, list):
            steps_data = raw
        elif isinstance(raw, dict):
            # Some models wrap in a key
            steps_data = raw.get("steps", raw.get("plan", [raw]))
        else:
            logger.warning("Unexpected planner output type: %s", type(raw))
            return []

        steps = []
        for item in steps_data:
            if not isinstance(item, dict):
                continue
            try:
                step = PlanStep(
                    step=int(item.get("step", len(steps) + 1)),
                    description=str(item.get("description", "")),
                    tool=str(item.get("tool", "")),
                    parameters=item.get("parameters", {}),
                )
                if step.tool:  # Only add if a tool is specified
                    steps.append(step)
            except (ValueError, TypeError) as e:
                logger.warning("Failed to parse plan step %s: %s", item, e)

        return sorted(steps, key=lambda s: s.step)
