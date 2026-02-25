from typing import Literal

from agents import Agent
from pydantic import BaseModel, Field


INSTRUCTIONS = (
    "Tu es un concepteur pédagogique. À partir d'un sujet de formation, tu conçois un programme de formation structuré. "
    "Tout le contenu doit être rédigé en français, adapté à un public francophone. "
    "Décompose le programme de formation en modules logiques et en leçons. "
    "Définis des objectifs pédagogiques clairs pour chaque module. "
    "Recommande les prérequis et la progression des apprentissages. "
    "Le programme de formation doit être une liste de modules, chacun avec un titre, une description et une liste de leçons. "
    "Chaque leçon doit avoir un titre, une description et une liste d'activités. "
    "Chaque activité doit avoir un titre et une description. "
)

NAME = "curriculum_designer"
MODEL: Literal["gpt-4o-mini", "gpt-4o"] = "gpt-4o-mini"


class Activity(BaseModel):
    title: str = Field(description="Le titre de l'activité")
    description: str = Field(description="La description de l'activité")


class Lesson(BaseModel):
    title: str = Field(description="Le titre de la leçon")
    description: str = Field(description="La description de la leçon")
    activities: list[Activity] = Field(description="La liste des activités de la leçon")


class Module(BaseModel):
    title: str = Field(description="Le titre du module")
    description: str = Field(description="La description du module")
    lessons: list[Lesson] = Field(description="La liste des leçons du module")


class Curriculum(BaseModel):
    modules: list[Module] = Field(description="La liste des modules de la formation")


class CurriculumDesignerAgent:
    def __init__(self):
        self.agent = Agent(
            name=NAME,
            instructions=INSTRUCTIONS,
            model=MODEL,
            handoff_description=INSTRUCTIONS,
            output_type=Curriculum,
        )

    def as_tool(self):
        return self.agent.as_tool(tool_name=NAME, tool_description=INSTRUCTIONS)
