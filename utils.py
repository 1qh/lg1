from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

base_llm = ChatOpenAI(
  model='qwen/qwen3-4b-2507',
  base_url='http://localhost:1234/v1',
  api_key='sk',
)

sys_msg = SystemMessage(content='You are a helpful assistant tasked with performing arithmetic on a set of inputs.')


@tool
def multiply(a: int, b: int) -> int:
  """Multiply a and b.

  Args:
      a: first int
      b: second int
  """
  return a * b


@tool
def add(a: int, b: int) -> int:
  """Adds a and b.

  Args:
      a: first int
      b: second int
  """
  return a + b


@tool
def divide(a: int, b: int) -> float:
  """Divide a and b.

  Args:
      a: first int
      b: second int
  """
  return a / b


tools = [add, multiply, divide]
tools_by_name = {t.name: t for t in tools}
llm = base_llm.bind_tools(tools)
