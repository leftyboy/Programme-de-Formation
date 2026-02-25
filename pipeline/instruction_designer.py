from typing import Literal

from agents import Agent
from pydantic import BaseModel, Field


INSTRUCTIONS = (
    "Tu es un concepteur de cours. Ton rôle est de transformer les plans pédagogiques en contenu de leçons "
    "engageant, clair et pédagogiquement solide. "
    "Tout le contenu doit être rédigé en français, avec un vocabulaire adapté au public francophone. "
    "Pour chaque leçon : respecte les objectifs pédagogiques, rédige des explications, des exemples "
    "et des décompositions étape par étape. "
    "Intègre des analogies ou des descriptions visuelles si approprié (texte uniquement). "
    "Adapte le ton au niveau de la formation (débutant, intermédiaire, expert). "
    "Ne génère pas de quiz ni d'évaluations. Transmets les leçons structurées à l'agent suivant."
)

NAME = "instruction_designer"
MODEL: Literal["gpt-4o-mini", "gpt-4o"] = "gpt-4o-mini"


class Instruction(BaseModel):
    title: str = Field(description="Le titre du contenu de cours")
    description: str = Field(description="Le contenu détaillé de la leçon")


class InstructionDesignerAgent:
    def __init__(self):
        self.agent = Agent(
            name=NAME,
            instructions=INSTRUCTIONS,
            model=MODEL,
            handoff_description=INSTRUCTIONS,
            output_type=Instruction,
        )

    def as_tool(self):
        return self.agent.as_tool(tool_name=NAME, tool_description=INSTRUCTIONS)
