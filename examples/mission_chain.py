import argparse
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


class MissionChainComponent:
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.3):
        self.llm = ChatOpenAI(model=model, temperature=temperature)
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Eres un asistente de ejecución. Convierte una misión en un plan claro, "
                    "priorizado y accionable para un desarrollador.",
                ),
                (
                    "human",
                    "Misión: {mission}\n"
                    "Contexto: {context}\n"
                    "Restricciones: {constraints}\n\n"
                    "Responde en español con este formato:\n"
                    "1) Objetivo resumido\n"
                    "2) Plan en 5 pasos\n"
                    "3) Riesgos y mitigaciones\n"
                    "4) Primer siguiente paso (concreto)",
                ),
            ]
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    def run(self, mission: str, context: str = "", constraints: str = "") -> str:
        return self.chain.invoke(
            {
                "mission": mission,
                "context": context or "Sin contexto adicional.",
                "constraints": constraints or "Sin restricciones específicas.",
            }
        )


if __name__ == "__main__":
    load_dotenv()

    parser = argparse.ArgumentParser(description="Componente base de misión con LangChain")
    parser.add_argument("--mission", required=True, help="Misión u objetivo principal")
    parser.add_argument("--context", default="", help="Contexto técnico o de negocio")
    parser.add_argument("--constraints", default="", help="Restricciones del problema")
    parser.add_argument("--model", default="gpt-4o-mini", help="Modelo de OpenAI")
    parser.add_argument("--temperature", type=float, default=0.3, help="Temperatura del modelo")

    args = parser.parse_args()

    component = MissionChainComponent(model=args.model, temperature=args.temperature)
    result = component.run(
        mission=args.mission,
        context=args.context,
        constraints=args.constraints,
    )

    print(result)
