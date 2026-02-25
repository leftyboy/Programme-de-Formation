from typing import Literal

from agents import Agent
from pydantic import BaseModel

from .curriculum_designer import Curriculum, CurriculumDesignerAgent
from .instruction_designer import Instruction, InstructionDesignerAgent
from .practice_designer import Practice, PracticeDesignerAgent
from .qa import QAAgent, QualityAssurance


INSTRUCTIONS = (
    "Tu es un agent coordinateur chargé d'orchestrer le pipeline de création de formation. "
    "Tu travailles exclusivement pour un public francophone. Tout le contenu produit doit être en français. "
    "Suis ces étapes dans l'ordre : "
    "1. Demande au concepteur pédagogique de concevoir le programme de formation. "
    "2. Demande au concepteur de cours de rédiger le contenu des leçons. "
    "3. Demande au concepteur d'exercices de créer les exercices pratiques. "
    "4. Demande à l'agent qualité de vérifier la qualité de l'ensemble. "
    "Si l'agent qualité n'est pas satisfait, recommence depuis l'étape qu'il a signalée. "
    "5. Une fois la qualité validée, rédige un plan de formation final clair et structuré en français, "
    "en synthétisant tous les résultats obtenus."
)

NAME = "coordinator"
MODEL: Literal["gpt-4o-mini", "gpt-4o"] = "gpt-4o-mini"


class Course(BaseModel):
    curriculum: Curriculum
    instruction: Instruction
    practice: Practice
    qa: QualityAssurance


class CoordinatorAgent:
    def __init__(self):
        self.agent = Agent(
            name=NAME,
            instructions=INSTRUCTIONS,
            model=MODEL,
            tools=[
                CurriculumDesignerAgent().as_tool(),
                InstructionDesignerAgent().as_tool(),
                PracticeDesignerAgent().as_tool(),
                QAAgent().as_tool(),
            ],
        )

    def get_agent(self):
        return self.agent

    def as_tool(self):
        return self.agent.as_tool(tool_name=NAME, tool_description=INSTRUCTIONS)
