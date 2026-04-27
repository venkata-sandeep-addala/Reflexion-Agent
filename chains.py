import datetime
from  dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser

from schemas import AnswerQuestion


parser = JsonOutputParser()
pydantic_parser = PydanticOutputParser(pydantic_object=AnswerQuestion)

actor_prompt_template = ChatPromptTemplate.from_messages([
    (
            "system",
            """You are expert researcher.
            Current time: {time}

            1. {first_instruction}
            2. Reflect and critique your answer. Be severe to maximize improvement.
            3. Recommend search queries to research information and improve your answer.""",
        ),
    MessagesPlaceholder(variable_name="messages"),
    ("system", "Answer the user's question above using the required format."),
]).partial(time = datetime.datetime.now().isoformat())


first_responder_prompt_template = actor_prompt_template.partial(first_instruction = "Provide a detailed ~250 word answer.")


llm = ChatGroq(model="llama3.3-70b-versatile").bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")

first_responder = first_responder_prompt_template | llm 




if __name__ == "__main__":
    
    human_message = HumanMessage(content="Write about AI-Powered SOC / autonomous soc  problem domain,"
        "list startups that do that and raised capital.")
    
    chain = first_responder | llm | pydantic_parser
    
    response = chain.invoke(input={'messages' : [human_message]})
    print(response)
    
