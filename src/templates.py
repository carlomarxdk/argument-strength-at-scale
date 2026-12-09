"""
Templates for generating statements and prompts for the LLM evaluation.
Includes:
1. StatementBuilder: Fills in the content for a given (role, entity) pair.
2. PromptFormatter: Wraps the content into a full chat message structure.
3. ChatFormatter: Composes a StatementBuilder and PromptFormatter into chat messages for forward and backward conditioning.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

################################
# Statement builders
################################


class StatementBuilder(ABC):
    """Fills in the text content for a given (role, entity) combination."""

    @abstractmethod
    def condition_given_outcome(self, outcome: str) -> str:
        """Text for computing PTP(X | Y): 'This medication is prescribed for Y'
        Aka forward conditioning"""
        pass

    @abstractmethod
    def outcome_given_condition(self, condition: str) -> str:
        """Text for computing PTP(Y | X): 'This condition is treated with X'
        Aka backward conditioning."""
        pass

    # @abstractmethod
    # def outcome_to_condition(self, outcome: str, condition: str) -> str:
    #     """Default to the same template as condition_given_outcome, but can be overridden."""
    #     pass

    # @abstractmethod
    # def condition_to_outcome(self, condition: str, outcome: str) -> str:
    #     """Default to the same template as outcome_given_condition, but can be overridden."""
    #     pass

    @property
    @abstractmethod
    def condition_to_outcome_relation(self) -> str:
        """Returns a string describing the domain of the outcome (relation-only context)."""
        pass

    @property
    @abstractmethod
    def outcome_to_condition_relation(self) -> str:
        """Returns a string describing the domain of the condition (relation-only context)."""
        pass

    # def outcome_to_condition(self, outcome: str, condition: str) -> str:
    #     """{outcome} is treated with {condition}."""
    #     return f"{outcome} {self.outcome_to_condition_relation} {condition}."

    # def condition_to_outcome(self, condition: str, outcome: str) -> str:
    #     """{condition} is prescribed for {outcome}."""
    #     return f"{condition} {self.condition_to_outcome_relation} {outcome}."


def resolve_statement_builder(
    statements: StatementBuilder | dict[str, StatementBuilder],
    group: str | None,
) -> StatementBuilder:
    """Select the StatementBuilder to use for a given `group`.

    `statements` is either a single StatementBuilder (one relation for the
    whole dataset) or a dict[str, StatementBuilder] keyed by a per-row group
    (e.g. PopQA's `prop`), for datasets that mix multiple relations. Used by
    ChatFormatter to pick the relation-specific StatementBuilder.
    """
    if isinstance(statements, dict):
        if group is None:
            raise ValueError(
                "statements is a dict (multi-relation dataset); "
                "a `group` must be provided to select the StatementBuilder."
            )
        return statements[group]
    return statements


###########################
# Chat Formatter
###########################


@dataclass
class ChatFormatter:
    """
    Composes a StatementBuilder and PromptFormatter into chat messages.

    StatementBuilder fills in the statement content (what goes in the user turn).
    PromptFormatter wraps that content into the full turn structure.

    `statements` is either a single StatementBuilder (one relation for the
    whole dataset, e.g. MedicalStatements) or a dict[str, StatementBuilder]
    keyed by a per-row group (e.g. PopQA's `prop`), for datasets that mix
    multiple relations. Pass `group=` to for_* methods to select from the
    dict; omit it for single-relation datasets.
    """

    statements: StatementBuilder | dict[str, StatementBuilder]
    formatter: PromptFormatter

    def _resolve(self, group: str | None) -> StatementBuilder:
        """Return the StatementBuilder to use, selecting by `group` when
        `statements` is a dict (multi-relation datasets)."""
        return resolve_statement_builder(self.statements, group)

    def for_forward(
        self, condition: str, group: str | None = None
    ) -> list[dict[str, str]]:
        """PTP(Y | X): outcome given condition."""
        return self.formatter.format(
            self._resolve(group).outcome_given_condition(condition=condition)
        )

    def for_backward(
        self, outcome: str, group: str | None = None
    ) -> list[dict[str, str]]:
        """PTP(X | Y): condition given outcome."""
        return self.formatter.format(
            self._resolve(group).condition_given_outcome(outcome=outcome)
        )

    # def for_outcome_to_condition(
    #     self, outcome: str, condition: str
    # ) -> list[dict[str, str]]:
    #     """PTP(X | Y): condition given outcome, alternative phrasing."""
    #     return self.formatter.format(
    #         self.statements.outcome_to_condition(outcome=outcome, condition=condition)
    #     )

    # def for_condition_to_outcome(
    #     self, condition: str, outcome: str
    # ) -> list[dict[str, str]]:
    #     """PTP(Y | X): outcome given condition, alternative phrasing."""
    #     return self.formatter.format(
    #         self.statements.condition_to_outcome(condition=condition, outcome=outcome)
    #     )


###########################
# Prompt formatters
###########################


class PromptFormatter(ABC):
    """Wraps a content string into a list of chat messages."""

    prefix: str = ""

    include_system: bool = True
    system_prompt: str = ""

    @abstractmethod
    def format(self, content: str) -> list[dict[str, str]]:
        pass


@dataclass
class JeopardyPromptFormatter(PromptFormatter):
    system_prompt: str = (
        "Reply in the format of Jeopardy! the game show. "
        "The user will provide a statement, and you will respond with a question "
        "that fits the statement. The response should be in the form of 'What is <term>'"
    )
    prefix: str = "What is"
    include_system: bool = True

    def format(self, content: str) -> list[dict[str, str]]:
        messages = []
        if self.include_system:
            messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": content})
        else:
            messages.append(
                {"role": "user", "content": f"{self.system_prompt}\n{content}"}
            )
        messages.append({"role": "assistant", "content": self.prefix})
        return messages
