from __future__ import annotations

import json
import logging
import sys
from typing import Literal

from mcp.server.mcpserver import MCPServer

from mmem import client as daemon_client
from mmem.services import TOOL_NAMES

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger("mmem.mcp")


class DaemonService:
    """Thin adapter: same surface as MemoryService, but every call goes to the
    singleton mmem daemon (warm INT4-GPU embedder + incremental index). The MCP
    process itself never loads the model or touches the store."""

    def observe_trace(self, *, content, session_id, project, hook_type="observation",
                      source_type="observation", metadata=None) -> str:
        resp = daemon_client.observe(content=content, session_id=session_id,
                                     project=project, hook_type=hook_type, metadata=metadata)
        return resp["observation_id"]

    def save_memory(self, *, content, session_id="manual", project="",
                    memory_type="fact", concepts="", files="") -> str:
        resp = daemon_client.save(content=content, session_id=session_id, project=project,
                                  memory_type=memory_type, concepts=concepts, files=files)
        return resp["observation_id"]

    def list_sessions(self, project: str = "") -> str:
        return daemon_client.sessions(project=project)["result"]

    def recall(self, query: str, *, limit: int = 10, project: str = "",
               token_budget: int = 0, format: str = "full") -> str:
        return daemon_client.recall(query, limit=limit, project=project,
                                    token_budget=token_budget, format=format)["result"]

    def smart_search(self, query: str, *, limit: int = 10, project: str = "",
                     expand_ids: str = "", token_budget: int = 0, format: str = "full") -> str:
        return daemon_client.smart_search(query, limit=limit, project=project,
                                          expand_ids=expand_ids, token_budget=token_budget,
                                          format=format)["result"]

    def explain(self, query: str = "", project: str = "") -> str:
        return daemon_client.explain(query=query, project=project)["result"]


def create_server(service=None) -> MCPServer:
    """Build an MCP server. Defaults to the daemon thin client (DaemonService);
    pass an in-process MemoryService for tests."""
    service = service if service is not None else DaemonService()
    server = MCPServer("mmem")

    @server.tool(name="memory_observe")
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

        observation_id = service.observe_trace(
            content=content,
            session_id=session_id,
            project=project,
            hook_type=hook_type,
            metadata=metadata,
        )
        return json.dumps({"observation_id": observation_id})

    @server.tool(name="memory_save")
    def memory_save(
        content: str,
        session_id: str = "manual",
        project: str = "",
        type: str = "fact",
        concepts: str = "",
        files: str = "",
    ) -> str:
        """Save a curated fact or decision with higher retrieval weight."""
        observation_id = service.save_memory(
            content=content,
            session_id=session_id,
            project=project,
            memory_type=type,
            concepts=concepts,
            files=files,
        )
        return json.dumps({"observation_id": observation_id})

    @server.tool(name="memory_sessions")
    def memory_sessions(project: str = "") -> str:
        """List recent sessions and observation counts."""
        return service.list_sessions(project=project)

    @server.tool(name="memory_recall")
    def memory_recall(
        query: str,
        limit: int = 10,
        project: str = "",
        token_budget: int = 0,
        format: Literal["full", "compact", "narrative"] = "full",
    ) -> str:
        """Search interaction traces for evidence relevant to a query."""
        return service.recall(
            query,
            limit=limit,
            project=project,
            token_budget=token_budget,
            format=format,
        )

    @server.tool(name="memory_smart_search")
    def memory_smart_search(
        query: str,
        limit: int = 10,
        project: str = "",
        expand_ids: str = "",
        token_budget: int = 0,
        format: Literal["full", "compact", "narrative"] = "full",
    ) -> str:
        """Hybrid search with optional expansion of specific observation IDs."""
        return service.smart_search(
            query,
            limit=limit,
            project=project,
            expand_ids=expand_ids,
            token_budget=token_budget,
            format=format,
        )

    @server.tool(name="zeromem_explain")
    def zeromem_explain(query: str = "", project: str = "") -> str:
        """Debug graph/hierarchy index stats and routing state for a query."""
        return service.explain(query=query, project=project)

    return server


def main() -> None:
    logger.info("Starting mmem MCP server (stdio) with tools: %s", ", ".join(TOOL_NAMES))
    create_server().run(transport="stdio")  # thin client -> mmem daemon


if __name__ == "__main__":
    main()
