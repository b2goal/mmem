from mmem.hook_payload import build_observation


def test_codex_prompt_uses_codex_session_and_event_fields() -> None:
    record = build_observation(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "codex-session",
            "cwd": "D:/source/mmem",
            "turn_id": "turn-1",
            "prompt": "remember this prompt",
        },
        project="mmem",
    )

    assert record == {
        "project": "mmem",
        "hook_type": "user_prompt",
        "metadata": {
            "source": "codex-hook",
            "event": "UserPromptSubmit",
            "hook_event_name": "UserPromptSubmit",
            "cwd": "D:/source/mmem",
            "turn": "turn-1",
        },
        "content": "remember this prompt",
        "session_id": "codex-session",
    }


def test_codex_post_tool_use_preserves_structured_tool_context() -> None:
    record = build_observation(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "s1",
            "tool_name": "Bash",
            "tool_use_id": "tool-1",
            "tool_input": {"command": "pytest -q"},
            "tool_response": {"exit_code": 0, "stdout": "ok"},
        },
        project="mmem",
    )

    assert record is not None
    assert record["hook_type"] == "post_tool_use"
    assert record["content"] == '[Bash] args={"command": "pytest -q"}'
    assert record["metadata"]["tool_name"] == "Bash"
    assert record["metadata"]["tool_use_id"] == "tool-1"
    assert '"exit_code": 0' in record["metadata"]["tool_response"]


def test_pre_tool_use_is_inspect_only_and_subagent_uses_parent_session() -> None:
    assert build_observation(
        {"hook_event_name": "PreToolUse", "session_id": "s1"}, project="mmem"
    ) is None

    record = build_observation(
        {
            "hook_event_name": "SubagentStop",
            "session_id": "parent-session",
            "agent_id": "agent-1",
            "agent_type": "research",
            "last_assistant_message": "done",
        },
        project="mmem",
    )
    assert record is not None
    assert record["session_id"] == "parent-session"
    assert record["hook_type"] == "assistant_response"
    assert record["metadata"]["subagent"] is True


def test_cursor_lower_camel_post_tool_use_maps_to_stable_hook_type() -> None:
    record = build_observation(
        {
            "event": "postToolUse",
            "session_id": "cursor-session",
            "tool_name": "Shell",
            "tool_input": {"command": "pytest -q"},
            "tool_output": "all passed",
        },
        project="mmem",
    )

    assert record is not None
    assert record["hook_type"] == "post_tool_use"
    assert record["metadata"]["event"] == "PostToolUse"
    assert "hook_event_name" not in record["metadata"]
    assert record["metadata"]["tool_response"] == '"all passed"'


def test_cursor_tool_failure_preserves_failure_fields() -> None:
    record = build_observation(
        {
            "event": "postToolUseFailure",
            "session_id": "cursor-session",
            "tool_name": "Shell",
            "tool_input": {"command": "false"},
            "error_message": "command exited with code 1",
            "failure_type": "nonzero_exit",
        },
        project="mmem",
    )

    assert record is not None
    assert record["hook_type"] == "post_tool_use_failure"
    assert record["metadata"]["failure_type"] == "nonzero_exit"
    assert record["metadata"]["error_message"] == "command exited with code 1"
