"""StatementBuilder subclasses for PopQA's 16 `prop` relations.

Each class follows the CityStatements/MedicalStatements pattern: a generic
noun phrase for the role being asked about ("This person", "This film", ...)
plus two directional relation phrases connecting `object_1` (subj) and
`object_2` (obj). Keyed by `prop` value and wired up in
configs/dataset/popqa.yaml as a dict passed to ChatFormatter.
"""

from __future__ import annotations

from dataclasses import dataclass

from templates import StatementBuilder


@dataclass
class OccupationStatements(StatementBuilder):
    condition_to_outcome_relation: str = "works as"
    outcome_to_condition_relation: str = "is held by"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This person works as {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This occupation is held by {condition}."


@dataclass
class DirectorStatements(StatementBuilder):
    condition_to_outcome_relation: str = "was directed by"
    outcome_to_condition_relation: str = "directed"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This film was directed by {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This director directed {condition}."


@dataclass
class ScreenwriterStatements(StatementBuilder):
    condition_to_outcome_relation: str = "was written by"
    outcome_to_condition_relation: str = "wrote the screenplay for"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This film was written by {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This screenwriter wrote the screenplay for {condition}."


@dataclass
class GenreStatements(StatementBuilder):
    condition_to_outcome_relation: str = "belongs to the genre of"
    outcome_to_condition_relation: str = "describes"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This work belongs to the genre of {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This genre describes {condition}."


@dataclass
class ProducerStatements(StatementBuilder):
    condition_to_outcome_relation: str = "was produced by"
    outcome_to_condition_relation: str = "produced"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This film was produced by {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This producer produced {condition}."


@dataclass
class AuthorStatements(StatementBuilder):
    condition_to_outcome_relation: str = "was written by"
    outcome_to_condition_relation: str = "wrote"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This book was written by {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This author wrote {condition}."


@dataclass
class ComposerStatements(StatementBuilder):
    condition_to_outcome_relation: str = "was composed by"
    outcome_to_condition_relation: str = "composed"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This composition was composed by {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This composer composed {condition}."


@dataclass
class CountryStatements(StatementBuilder):
    condition_to_outcome_relation: str = "is located in"
    outcome_to_condition_relation: str = "contains"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This place is located in {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This country contains {condition}."


@dataclass
class CapitalStatements(StatementBuilder):
    condition_to_outcome_relation: str = "has the capital"
    outcome_to_condition_relation: str = "is the capital of"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This place has the capital {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This city is the capital of {condition}."


@dataclass
class PlaceOfBirthStatements(StatementBuilder):
    condition_to_outcome_relation: str = "was born in"
    outcome_to_condition_relation: str = "is the birthplace of"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This person was born in {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This place is the birthplace of {condition}."


@dataclass
class FatherStatements(StatementBuilder):
    condition_to_outcome_relation: str = "has the father"
    outcome_to_condition_relation: str = "is the father of"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This person has the father {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This father is the father of {condition}."


@dataclass
class SportStatements(StatementBuilder):
    condition_to_outcome_relation: str = "plays"
    outcome_to_condition_relation: str = "is played by"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This athlete plays {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This sport is played by {condition}."


@dataclass
class CapitalOfStatements(StatementBuilder):
    condition_to_outcome_relation: str = "is the capital of"
    outcome_to_condition_relation: str = "has the capital"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This city is the capital of {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This country has the capital {condition}."


@dataclass
class ReligionStatements(StatementBuilder):
    condition_to_outcome_relation: str = "practices"
    outcome_to_condition_relation: str = "is practiced by"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This person practices {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This religion is practiced by {condition}."


@dataclass
class MotherStatements(StatementBuilder):
    condition_to_outcome_relation: str = "has the mother"
    outcome_to_condition_relation: str = "is the mother of"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This person has the mother {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This mother is the mother of {condition}."


@dataclass
class ColorStatements(StatementBuilder):
    condition_to_outcome_relation: str = "is"
    outcome_to_condition_relation: str = "is the color of"

    def condition_given_outcome(self, outcome: str) -> str:
        return f"This object is {outcome}."

    def outcome_given_condition(self, condition: str) -> str:
        return f"This color is the color of {condition}."


