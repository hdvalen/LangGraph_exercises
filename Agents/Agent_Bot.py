from typing import TypedDict, List, Union
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv 

load_dotenv()

class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]

llm = ChatOpenAI(model="gpt-4o")

def process(state: AgentState) -> AgentState:
    # el modelo responde a todos los mensajes en el estado
    response = llm.invoke(state["messages"])

    # agregamos la respuesta del AI al historial
    new_state = {
        "messages": state["messages"] + [AIMessage(content=response.content)]
    }

    # mostramos la respuesta
    print(f"\nAI: {response.content}")
    return new_state

# Grafo
graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END) 
agent = graph.compile()

# Historial vacío al inicio
conversation_history: List[Union[HumanMessage, AIMessage]] = []

# Bucle
user_input = input("Enter: ")
while user_input != "exit":
    conversation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({"messages": conversation_history})
    conversation_history = result["messages"]  # actualizamos historial
    user_input = input("Enter: ")
