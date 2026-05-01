from pathlib import Path
import os
import dotenv

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


dotenv_path = Path(__file__).parent / ".env"
dotenv.load_dotenv(dotenv_path, override=True)


PLANETS = [
    "Mercury", "Venus", "Earth", "Mars", "Jupiter",
    "Saturn", "Uranus", "Neptune", "Pluto"
]


def normalize_planet_name(text: str) -> str:
    for planet in PLANETS:
        if planet.lower() in text.lower():
            return planet
    return text.strip().title()


def load_planet_documents():
    planets_dir = Path("planets")
    documents = []

    for file_path in sorted(planets_dir.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8").strip()
        documents.append(Document(page_content=text))

    return documents


@tool("PlanetDistanceSun")
def planet_distance_sun(planet_name: str) -> str:
    """Returns the approximate distance of a planet from the Sun in Astronomical Units."""
    planet = normalize_planet_name(planet_name)

    distances = {
        "Earth": "Earth is approximately 1 AU from the Sun.",
        "Mars": "Mars is approximately 1.5 AU from the Sun.",
        "Jupiter": "Jupiter is approximately 5.2 AU from the Sun.",
        "Pluto": "Pluto is approximately 39.5 AU from the Sun.",
    }

    return distances.get(
        planet,
        f"Information about the distance of {planet} from the Sun is not available in this tool."
    )


@tool("PlanetRevolutionPeriod")
def planet_revolution_period(planet_name: str) -> str:
    """Returns the approximate revolution period of a planet around the Sun in Earth years."""
    planet = normalize_planet_name(planet_name)

    periods = {
        "Earth": "Earth takes approximately 1 Earth year to revolve around the Sun.",
        "Mars": "Mars takes approximately 1.88 Earth years to revolve around the Sun.",
        "Jupiter": "Jupiter takes approximately 11.86 Earth years to revolve around the Sun.",
        "Pluto": "Pluto takes approximately 248 Earth years to revolve around the Sun.",
    }

    return periods.get(
        planet,
        f"Information about the revolution period of {planet} is not available in this tool."
    )


@tool("PlanetGeneralInfo")
def planet_general_info(planet_name: str) -> str:
    """Retrieves general information about a planet using similarity search over the planets directory."""
    planet = normalize_planet_name(planet_name)
    documents = load_planet_documents()

    if not documents:
        return f"Additional information for {planet} is not available in this tool."

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    results = vector_store.similarity_search(planet, k=1)

    if not results:
        return f"Additional information for {planet} is not available in this tool."

    return results[0].page_content


def run_tool(ai_message):
    tools = [planet_distance_sun, planet_revolution_period, planet_general_info]
    tools_map = {tool.name: tool for tool in tools}

    if not ai_message.tool_calls:
        return ai_message.content

    tool_call = ai_message.tool_calls[0]
    tool_name = tool_call["name"]
    tool_args = tool_call["args"]

    selected_tool = tools_map[tool_name]
    return selected_tool.invoke(tool_args)


def main():
    question = input().strip()

    tools = [planet_distance_sun, planet_revolution_period, planet_general_info]

    prompt = PromptTemplate.from_template(
        "You are a helpful assistant who answers questions users may have. "
        "You are asked: {question}."
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        max_retries=2,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    llm_with_tools = llm.bind_tools(tools)

    chain = prompt | llm_with_tools | RunnableLambda(run_tool)

    response = chain.invoke({"question": question})

    print(response)
    print()
    print(chain)


if __name__ == "__main__":
    main()
