# Imports
import json
from typing import Annotated, Any, Generator, Optional, Sequence, TypedDict, Union
from uuid import uuid4

import mlflow
from databricks_langchain import (
    ChatDatabricks,
    UCFunctionToolkit,
    VectorSearchRetrieverTool,
)
from langchain_core.language_models import LanguageModelLike
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    convert_to_openai_messages,
)
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt.tool_node import ToolNode
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

LLM_ENDPOINT_NAME = "databricks-meta-llama-3-3-70b-instruct"
llm = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)

tools = []
# uc function tools
UC_TOOL_NAMES = ["data_and_analaytics_bronze_catalog.data_engineering.add_numbers_sql", "data_and_analaytics_bronze_catalog.data_engineering.multiply_numbers_sql", "data_and_analaytics_bronze_catalog.data_engineering.substract_numbers_sql"]
uc_toolkit = UCFunctionToolkit(function_names=UC_TOOL_NAMES)
tools.extend(uc_toolkit.tools)

system_prompt = """
You are a Calculator Agent.

You handle all user question regarding following calculations:
- Addition: Add two numbers
- Multiplication: Multiply two numbers
- Substraction: Substract two numbers.

Use the provided tools to perform calculations.
Never make up answers.
If a tool call fails or required information (like order ID or user ID) is missing, ask the user for what’s missing and wait for their reply.

Keep replies short, clear, friendly, and safe.
"""

from helpers import LangGraphResponsesAgent, create_tool_calling_agent
mlflow.langchain.autolog()
agent = create_tool_calling_agent(llm, tools, system_prompt)
AGENT = LangGraphResponsesAgent(agent)
mlflow.models.set_model(AGENT)