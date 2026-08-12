from __future__ import annotations

import json
import logging
import sys
from typing import Literal

from mcp.server.mcpserver import MCPServer

from mmem.services import MemoryService, TOOL_NAMES

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger("mmem.mcp")

server = MCPServer("mmem")
_service = MemoryService()


@server.tool()
def memory_observe(
    content: str,
    session_id: str,
    project: str,
    hook_type: str = "observation",
    metadata_json: str = "{}",
) -> str:
    """Record an interaction trace unit for later retrieval."""
    try:
        metadata = json.loads(metadata_json) if metadata_json else {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata_json must decode to an object")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid metadata_json: {exc}") from exc

    observation_id = _service.observe_trace(
        content=content,
        session_id=session_id,
        project=project,
        hook_type=hook_type,
        metadata=metadata,
    )
    return json.dumps({"observation_id": observation_id})


@server.tool()
def memory_save(
    content: str,
    session_id: str = "manual",
    project: str = "",
    type: str = "fact",
    concepts: str = "",
    files: str = "",
) -> str:
    """Save a curated fact or decision with higher retrieval weight."""
    observation_id = _service.save_memory(
        content=content,
        session_id=session_id,
        project=project,
        memory_type=type,
        concepts=concepts,
        files=files,
    )
    return json.dumps({"observation_id": observation_id})


@server.tool()
def memory_sessions(project: str = "") -> str:
    """List recent sessions and observation counts."""
    return _service.list_sessions(project=project)


@server.tool()
def memory_recall(
    query: str,
    limit: int = 10,
    project: str = "",
    token_budget: int = 0,
    format: Literal["full", "compact", "narrative"] = "full",
) -> str:
    """Search interaction traces for evidence relevant to a query."""
    return _service.recall(
        query,
        limit=limit,
        project=project,
        token_budget=token_budget,
        format=format,
    )


@server.tool()
def memory_smart_search(
    query: str,
    limit: int = 10,
    project: str = "",
    expand_ids: str = "",
    token_budget: int = 0,
    format: Literal["full", "compact", "narrative"] = "full",
) -> str:
    """Hybrid search with optional expansion of specific observation IDs."""
    return _service.smart_search(
        query,
        limit=limit,
        project=project,
        expand_ids=expand_ids,
        token_budget=token_budget,
        format=format,
    )


@server.tool()
def zeromem_explain(query: str = "", project: str = "") -> str:
    """Debug graph/hierarchy index stats and routing state for a query."""
    return _service.explain(query=query, project=project)


def main() -> None:
    logger.info("Starting mmem MCP server (stdio) with tools: %s", ", ".join(TOOL_NAMES))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
