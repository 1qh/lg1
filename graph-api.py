import operator
from io import BytesIO
from typing import Annotated, Literal

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from PIL import Image
from typing_extensions import TypedDict

from utils import llm, sys_msg, tools_by_name


class MessagesState(TypedDict):
  messages: Annotated[list[AnyMessage], operator.add]
  llm_calls: int


def llm_call(state: dict) -> dict:
  """LLM decides whether to call a tool or not."""
  return {
    'messages': [llm.invoke([sys_msg, *state['messages']])],
    'llm_calls': state.get('llm_calls', 0) + 1,
  }


def tool_node(state: dict) -> dict:
  """Performs the tool call."""
  result = []
  for tool_call in state['messages'][-1].tool_calls:
    tool = tools_by_name[tool_call['name']]
    observation = tool.invoke(tool_call['args'])
    result.append(ToolMessage(content=observation, tool_call_id=tool_call['id']))
  return {'messages': result}


def should_continue(state: MessagesState) -> Literal['tool_node', END]:
  """Decide if we should continue the loop or stop based upon whether the LLM made a tool call."""
  messages = state['messages']
  last_message = messages[-1]
  if last_message.tool_calls:
    return 'tool_node'
  return END


gr = StateGraph(MessagesState)

gr.add_node('llm_call', llm_call)
gr.add_node('tool_node', tool_node)

gr.add_edge(START, 'llm_call')
gr.add_conditional_edges('llm_call', should_continue, ['tool_node', END])
gr.add_edge('tool_node', 'llm_call')

agent = gr.compile()

Image.open(BytesIO(agent.get_graph(xray=True).draw_mermaid_png())).save('graph.png')


messages = [HumanMessage(content=input('Prompt: '))]
messages = agent.invoke({'messages': messages})
for m in messages['messages']:
  m.pretty_print()
