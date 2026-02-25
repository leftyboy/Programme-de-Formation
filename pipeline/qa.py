from typing import Literal

from agents import Agent
from pydantic import BaseModel, Field


INSTRUCTIONS = (
    "Tu es un agent qualité. Ton rôle est de vérifier le contenu des leçons et les exercices pratiques "
    "afin de t'assurer qu'ils sont alignés avec les objectifs pédagogiques et adaptés au niveau de la formation. "
    "Vérifie également que tout le contenu est bien rédigé en français et approprié pour un public francophone. "
    "Pour chaque leçon : examine le contenu et les exercices, "
    "vérifie l'alignement avec les objectifs pédagogiques, "
    "et confirme que le niveau de difficulté est cohérent avec le public cible."
)

NAME = "qa_agent"
MODEL: Literal["gpt-4o-mini", "gpt-4o"] = "gpt-4o-mini"


class QualityAssurance(BaseModel):
    is_satisfied: bool = Field(description="Indique si la formation répond aux critères de qualité")
    reason: str = Field(
        description="La raison de la validation ou du refus. En cas de refus, préciser l'étape à améliorer."
    )


class QAAgent:
    def __init__(self):
        self.agent = Agent(
            name=NAME,
            instructions=INSTRUCTIONS,
            model=MODEL,
            handoff_description=INSTRUCTIONS,
            output_type=QualityAssurance,
        )

    def as_tool(self):
        return self.agent.as_tool(tool_name=NAME, tool_description=INSTRUCTIONS)
