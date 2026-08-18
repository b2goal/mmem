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

# format_recall_hits returns this exact sentinel for an empty result — the JIT
# curation prompt is only attached when the response actually carries hits.
_EMPTY_RECALL_RESULT = "No matching observations found."

# Just-in-time curation instructions, delivered with the data itself so the
# agent never depends on loading the curate-on-recall skill. XML-wrapped to
# keep the instruction clearly separate from the recall evidence above it.
_CURATION_JIT_PROMPT = """<action_instructions>
If any hit above is garbage, meta-envelope noise, or an outdated fact, you must curate it now:
- Garbage / meta-envelope noise ([memory_*] args=...) -> memory_invalidate(observation_id=<id>, reason="<why>")
- Outdated fact with a replacement that already exists -> memory_invalidate(observation_id=<old>, superseded_by=<new>, reason="<why>")
- Saving the current truth -> memory_save(content=<new>, supersedes=<old>, supersedes_reason="<why>")
Rules: reason is required (audit trail); prefer superseded over invalid when unsure; one unit at a time; memory_reactivate restores mistakes.
Read-only task (e.g. a research subagent)? Do not skip silently — list the curation-worthy observation_ids and the needed action in your final answer so the parent agent can curate.
</action_instructions>"""


def _with_action_instructions(result: str) -> str:
    if result.strip() == _EMPTY_RECALL_RESULT:
        return result
    return f"{result}\n\n{_CURATION_JIT_PROMPT}"


class DaemonService:
    """Thin adapter: same surface as MemoryService, but every call goes to the
    singleton mmem daemon (warm INT4-GPU embedder + incremental index). The MCP
    process itself never loads the model or touches the store."""

    def observe_trace(self, *, content, session_id, project, hook_type="observation",
                      source_type="observation", metadata=None) -> str:
        resp = daemon_client.observe(content=content, session_id=session_id,
                                     project=project, hook_type=hook_type, metadata=metadata,
                                     caller="mmem-mcp")
        return resp["observation_id"]

    def save_memory(self, *, content, session_id="manual", project="",
                    memory_type="fact", concepts="", files="", supersedes="",
                    supersedes_reason="") -> str:
        resp = daemon_client.save(content=content, session_id=session_id, project=project,
                                  memory_type=memory_type, concepts=concepts, files=files,
                                  supersedes=supersedes, supersedes_reason=supersedes_reason,
                                  caller="mmem-mcp")
        return resp["observation_id"]

    def invalidate(self, *, observation_id, reason, superseded_by="",
                   session_id="manual") -> str:
        resp = daemon_client.invalidate(observation_id=observation_id, reason=reason,
                                        superseded_by=superseded_by, session_id=session_id,
                                        caller="mmem-mcp")
        return json.dumps(resp)

    def reactivate(self, *, observation_id, session_id="manual",
                   reason="reactivated by agent") -> str:
        resp = daemon_client.reactivate(observation_id=observation_id, session_id=session_id,
                                        reason=reason, caller="mmem-mcp")
        return json.dumps(resp)

    def list_sessions(self, project: str = "") -> str:
        return daemon_client.sessions(project=project)["result"]

    def recall(self, query: str, *, limit: int = 10, project: str = "",
               token_budget: int = 0, format: str = "full",
               include_invalid: bool = False, include_meta: bool = False) -> str:
        return daemon_client.recall(query, limit=limit, project=project,
                                    token_budget=token_budget, format=format,
                                    include_invalid=include_invalid,
                                    include_meta=include_meta)["result"]

    def smart_search(self, query: str, *, limit: int = 10, project: str = "",
                     expand_ids: str = "", token_budget: int = 0, format: str = "full",
                     include_invalid: bool = False, include_meta: bool = False) -> str:
        return daemon_client.smart_search(query, limit=limit, project=project,
                                          expand_ids=expand_ids, token_budget=token_budget,
                                          format=format, include_invalid=include_invalid,
                                          include_meta=include_meta)["result"]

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
        project: str,
        session_id: str = "",
        hook_type: str = "observation",
        metadata_json: str = "{}",
    ) -> str:
        """Record an interaction trace unit for later retrieval.

        `session_id` is optional: omit it when the calling agent has no real
        session identity (the daemon stores the unit without a session rather
        than a fabricated value); pass it when you do (e.g. the current
        transcript / conversation id).
        """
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
        supersedes: str = "",
        supersedes_reason: str = "",
    ) -> str:
        """Save a curated fact or decision with higher retrieval weight.

        Pass `supersedes=<observation_id>` when this save replaces an older
        unit — the old unit becomes superseded and recall resolves chains to
        the newest live fact. `supersedes_reason` (why it was replaced) is
        shown in the recall marker `(superseded: <id> — <reason>)`; when
        omitted an automatic note is used.
        """
        observation_id = service.save_memory(
            content=content,
            session_id=session_id,
            project=project,
            memory_type=type,
            concepts=concepts,
            files=files,
            supersedes=supersedes,
            supersedes_reason=supersedes_reason,
        )
        return json.dumps({"observation_id": observation_id})

    @server.tool(name="memory_invalidate")
    def memory_invalidate(
        observation_id: str,
        reason: str,
        superseded_by: str = "",
        session_id: str = "manual",
    ) -> str:
        """Mark a unit as garbage (invalid) or replaced (superseded).

        `reason` is required (audit trail). Pass `superseded_by=<id>` when a
        newer unit already replaces this one; recall then resolves the chain
        to the live unit (with a marker) instead of returning empty. Soft
        flag — `memory_reactivate` restores it.
        """
        result = service.invalidate(
            observation_id=observation_id,
            reason=reason,
            superseded_by=superseded_by,
            session_id=session_id,
        )
        return json.dumps({"ok": True, "observation_id": observation_id})

    @server.tool(name="memory_reactivate")
    def memory_reactivate(
        observation_id: str,
        session_id: str = "manual",
        reason: str = "reactivated by agent",
    ) -> str:
        """Restore an invalidated/superseded unit to active."""
        service.reactivate(
            observation_id=observation_id,
            session_id=session_id,
            reason=reason,
        )
        return json.dumps({"ok": True, "observation_id": observation_id})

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
        include_invalid: bool = False,
        include_meta: bool = False,
    ) -> str:
        """Search interaction traces for evidence relevant to a query.

        Inactive (invalidated/superseded) units are hidden by default; set
        `include_invalid=True` for debug/audit. Set `include_meta=True` to also
        see the memory-tool call envelopes that are normally filtered.
        """
        return _with_action_instructions(
            service.recall(
                query,
                limit=limit,
                project=project,
                token_budget=token_budget,
                format=format,
                include_invalid=include_invalid,
                include_meta=include_meta,
            )
        )

    @server.tool(name="memory_smart_search")
    def memory_smart_search(
        query: str,
        limit: int = 10,
        project: str = "",
        expand_ids: str = "",
        token_budget: int = 0,
        format: Literal["full", "compact", "narrative"] = "full",
        include_invalid: bool = False,
        include_meta: bool = False,
    ) -> str:
        """Hybrid search with optional expansion of specific observation IDs.

        Same status/meta filtering as memory_recall; `expand_ids` pointing at
        an invalid unit raises a clear error, a superseded one resolves to its
        live replacement.
        """
        return _with_action_instructions(
            service.smart_search(
                query,
                limit=limit,
                project=project,
                expand_ids=expand_ids,
                token_budget=token_budget,
                format=format,
                include_invalid=include_invalid,
                include_meta=include_meta,
            )
        )

    @server.tool(name="zeromem_explain")
    def zeromem_explain(query: str = "", project: str = "") -> str:
        """Debug graph/hierarchy index stats and routing state for a query."""
        return service.explain(query=query, project=project)

    # The SDK preserves registration order. Rebuild the server with the
    # registered Tool objects sorted so tools/list remains deterministic even
    # when the function definitions above are reorganized.
    ordered_tools = sorted(server._tool_manager.list_tools(), key=lambda tool: tool.name)
    return MCPServer("mmem", tools=ordered_tools)


def main() -> None:
    logger.info("Starting mmem MCP server (stdio) with tools: %s", ", ".join(TOOL_NAMES))
    create_server().run(transport="stdio")  # thin client -> mmem daemon


if __name__ == "__main__":
    main()
