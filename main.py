from typing import Literal

from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import ToolMessage


from chains import first_responder, revisor
from tool_executor import execute_tools


MAX_ITERATIONS = 2
MAX_MESSAGES = 6

def trim_messages(messages):
    return messages[-MAX_MESSAGES:]

def draft_node(state: MessagesState):
    """Draft the initial answer, critique, and search queries."""
    trimmed_messages = trim_messages(state['messages'])
    response = first_responder.invoke(input={'messages' : trimmed_messages})
    return {"messages" : [response]}

def revise_node(state: MessagesState):
    """Revise the answer based on the critique and new information."""
    trimmed_messages = trim_messages(state['messages'])
    response = revisor.invoke(input={'messages' : trimmed_messages})
    return {"messages" : [response]}

def event_loop(state: MessagesState) -> Literal["execute_tools", END]:
    count = sum([isinstance(message, ToolMessage) for message in state['messages']])
    if count > MAX_ITERATIONS:
        return END
    return "execute_tools"
    
    

builder = StateGraph(MessagesState)
builder.add_node("draft", draft_node)
builder.add_node("revise", revise_node)
builder.add_node("execute_tools", execute_tools)
builder.set_entry_point("draft")
builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")
builder.add_conditional_edges("revise", event_loop, ["execute_tools", END])

graph = builder.compile()

graph.get_graph().draw_mermaid_png(output_file_path='graph.png')


res = graph.invoke(
    {"messages":[
        {'role':'user', 
         'content': "Write about AI-Powered SOC / autonomous soc problem domain, list startups that do that and raised capital."
        }
    ]}
)

print(res['messages'][-1].tool_calls[0]['args']['answer'])