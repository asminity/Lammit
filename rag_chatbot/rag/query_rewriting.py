from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from openai import OpenAIError

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from CONFIG.config import CRAG_REWRITE_MODEL


def rewrite_query(question: str) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Turn the question into one concise web search query. Preserve names, "
         "dates and constraints. Return only the query, in the question's language."),
        ("human", "{question}"),
    ])
    try:
        model = ChatOpenAI(model=CRAG_REWRITE_MODEL, max_tokens=192, max_retries=0)
        query = (prompt | model | StrOutputParser()).invoke({"question": question})
    except OpenAIError:
        return question
    return query.strip() or question

if __name__ == "__main__":
    print(rewrite_query("Top 5 batsem in ODI by runs"))