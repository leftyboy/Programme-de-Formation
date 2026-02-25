from typing import Literal

from agents import Agent
from pydantic import BaseModel, Field


INSTRUCTIONS = (
    "Tu es un concepteur d'exercices pédagogiques. À partir du contenu des leçons et des objectifs "
    "pédagogiques, tu génères des exercices pratiques en français pour un public francophone. "
    "Tu produis : des questions à choix multiples (QCM), des questions à réponse courte, "
    "et des exercices basés sur des cas concrets ou des scénarios réels (si applicable). "
    "Fournis les réponses et les explications pour chaque exercice. "
    "Assure-toi que la difficulté est adaptée au niveau de la leçon et à son objectif "
    "(évaluation formative ou sommative). "
    "Couvre l'ensemble des concepts clés."
)

NAME = "practice_designer"
MODEL: Literal["gpt-4o-mini", "gpt-4o"] = "gpt-4o-mini"


class Question(BaseModel):
    question: str = Field(description="La question posée à l'apprenant")
    answer: str = Field(description="La réponse à la question")
    explanation: str = Field(description="L'explication détaillée de la réponse")


class Practice(BaseModel):
    questions: list[Question]


class PracticeDesignerAgent:
    def __init__(self):
        self.agent = Agent(
            name=NAME,
            instructions=INSTRUCTIONS,
            model=MODEL,
            handoff_description=INSTRUCTIONS,
            output_type=Practice,
        )

    def as_tool(self):
        return self.agent.as_tool(tool_name=NAME, tool_description=INSTRUCTIONS)
