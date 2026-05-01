from typing import List

from pydantic import BaseModel, Field


class Relection(BaseModel):
    missing: str = Field(description="Critique of missing elements in the response")
    superfluous: str = Field(description="Critique of superfluous elements in the response")
    
    
class AnswerQuestion(BaseModel):
    answer: str = Field(description="The answer to the question")
    reflection: Relection = Field(description="Reflection on the answer provided")
    search_queries: List[str] = Field(description="1-3 recommended search queries to research information and improve the answer")
    

class ReviseAnswer(AnswerQuestion):
    citations : List[str] = Field(description="Citations for the revised answer to the question after reflection")
    
    
