import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters, types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from support_tools import TOOLS, call_support_tool


async def list_tools(_context, _params):
    tools = []
    for item in TOOLS:
        tool = item["function"]
        tools.append(types.Tool(name=tool["name"], description=tool["description"], input_schema=tool["parameters"]))
    return types.ListToolsResult(tools=tools)


async def call_tool(_context, params):
    try:
        result = call_support_tool(params.name, params.arguments or {})
    except KeyError:
        result = {"error": "Неизвестный инструмент"}
    except (ValueError, TypeError) as error:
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
    with start_blocking_portal() as portal:
        with portal.wrap_async_context_manager(Client(params, read_timeout_seconds=10)) as client:
            listing = portal.call(client.list_tools)
            tools = [{"type": "function", "function": {
                "name": tool.name, "description": tool.description, "parameters": tool.input_schema,
            }} for tool in listing.tools]

            def execute(name, arguments):
                result = portal.call(client.call_tool, name, arguments)
                if result.structured_content is not None:
                    return result.structured_content
                if result.is_error:
                    message = "\n".join(block.text for block in result.content if isinstance(block, types.TextContent))
                    return {"error": message or "Ошибка MCP-инструмента"}
                return {"error": "MCP не вернул структурированный результат"}

            yield tools, execute


if __name__ == "__main__":
    asyncio.run(serve())
