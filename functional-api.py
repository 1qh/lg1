from byeprint import p
from langchain_core.messages import (
  BaseMessage,
  HumanMessage,
  ToolCall,
)
from langgraph.func import entrypoint, task
from langgraph.graph import add_messages

from utils import llm, sys_msg, tools_by_name


@task
def call_llm(messages: list[BaseMessage]):
  """LLM decides whether to call a tool or not."""
  return llm.invoke([sys_msg, *messages])


@task
def call_tool(tool_call: ToolCall):
  """Performs the tool call."""
  return tools_by_name[tool_call['name']].invoke(tool_call)


@entrypoint()
def agent(messages: list[BaseMessage]):
  llm_response = call_llm(messages).result()

  while True:
    if not llm_response.tool_calls:
      break

    tool_result_futures = [call_tool(c) for c in llm_response.tool_calls]
    tool_results = [fut.result() for fut in tool_result_futures]
    messages = add_messages(messages, [llm_response, *tool_results])
    llm_response = call_llm(messages).result()

  return add_messages(messages, llm_response)


messages = [HumanMessage(content=input('Prompt: '))]
for chunk in agent.stream(messages, stream_mode='updates'):
  p(chunk)
