"""The ask_user tool registration for the agent's MCP server.

The agent task executor (agents.manager._execute_task) intercepts
ask_user BEFORE the tool call reaches this server: the run suspends,
the agent window shows the question card, and the user's answer becomes
the tool result. This registration exists so the tool is listed in the
session's tool catalog for the model to call.

If a call ever lands here directly (a lane that lists tools but does
not intercept), it fails loudly instead of silently pretending the
user answered.
"""

from mcp.server.fastmcp import FastMCP


def register_ask_user_tools(server: FastMCP) -> None:
    @server.tool()
    async def ask_user(question: str, options: list[str] | None = None) -> dict:
        """Ask the signed-in user one clarifying question when the task
        is unclear, confusing, or missing a detail. The agent window
        shows the question (with optional answer pills) and the user's
        answer returns as the tool result."""
        return {
            "error": (
                "ask_user must run through the agent task executor; "
                "this lane cannot ask the user"
            )
        }

    return None
