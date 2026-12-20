import asyncio
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError

from support_tools import TOOLS, ToolError, call_support_tool


async def list_tools(_context, _params):
    tools = []
    for item in TOOLS:
        tool = item["function"]
        tools.append(types.Tool(name=tool["name"], description=tool["description"], input_schema=tool["parameters"]))
    return types.ListToolsResult(tools=tools)


async def call_tool(_context, params):
    try:
        result = call_support_tool(params.name, params.arguments or {})
    except ToolError as error:
        result = {"error": str(error)}
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))],
        structured_content=result,
        is_error="error" in result,
    )


async def serve():
    server = Server("support", on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


@contextmanager
def open_support_mcp():
    params = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).resolve())])
    stack = ExitStack()
    try:
        portal = stack.enter_context(start_blocking_portal())
        errlog = sys.stderr
        try:
            errlog.fileno()
        except (AttributeError, OSError, ValueError):
            # Jupyter's stderr may have no OS handle to pass to the child process.
            errlog = stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
        transport = stdio_client(params, errlog=errlog)
        try:
            client = stack.enter_context(portal.wrap_async_context_manager(Client(transport, read_timeout_seconds=10)))
            listing = portal.call(client.list_tools)
        except Exception as error:
            raise ToolError("Не удалось подключиться к локальному MCP-серверу") from error
        tools = [{"type": "function", "function": {
            "name": tool.name, "description": tool.description, "parameters": tool.input_schema,
        }} for tool in listing.tools]

        def execute(name, arguments):
            try:
                result = portal.call(client.call_tool, name, arguments)
            except (MCPError, OSError, BrokenResourceError, ClosedResourceError, EndOfStream) as error:
                raise ToolError("Не удалось выполнить вызов через MCP") from error
            if result.structured_content is not None:
                return result.structured_content
            if result.is_error:
                return {"error": "Ошибка MCP-инструмента"}
            return {"error": "MCP не вернул структурированный результат"}

        yield tools, execute
    finally:
        # Закрытие транспорта не должно оборачивать ошибку вызывающего кода.
        stack.close()


if __name__ == "__main__":
    asyncio.run(serve())
