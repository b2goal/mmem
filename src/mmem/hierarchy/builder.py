from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from mmem.models import TraceUnit

WINDOW_TURNS = 3
EPISODE_GAP_MINUTES = 30


@dataclass
class TurnNode:
    id: str
    session_id: str
    unit_ids: list[str]
    timestamp: str


@dataclass
class WindowNode:
    id: str
    session_id: str
    turn_ids: list[str]
    unit_ids: list[str]


@dataclass
class EpisodeNode:
    id: str
    session_id: str
    turn_ids: list[str]
    unit_ids: list[str]
    started_at: str
    ended_at: str


@dataclass
class Hierarchy:
    turns: list[TurnNode] = field(default_factory=list)
    windows: list[WindowNode] = field(default_factory=list)
    episodes: list[EpisodeNode] = field(default_factory=list)
    local_spans: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_ts(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)


def build_hierarchy(units: list[TraceUnit]) -> Hierarchy:
    hierarchy = Hierarchy()
    if not units:
        return hierarchy

    ordered = sorted(units, key=lambda unit: (unit.session_id, unit.timestamp, unit.id))
    turns_by_session: dict[str, list[TurnNode]] = {}

    for unit in ordered:
        session_turns = turns_by_session.setdefault(unit.session_id, [])
        if unit.hook_type == "user_prompt" or not session_turns:
            turn_id = f"turn:{unit.session_id}:{len(session_turns)}"
            session_turns.append(
                TurnNode(
                    id=turn_id,
                    session_id=unit.session_id,
                    unit_ids=[unit.id],
                    timestamp=unit.timestamp,
                )
            )
            continue
        session_turns[-1].unit_ids.append(unit.id)

    all_turns: list[TurnNode] = []
    for session_turns in turns_by_session.values():
        all_turns.extend(session_turns)
    hierarchy.turns = all_turns

    for session_id, session_turns in turns_by_session.items():
        for index in range(0, len(session_turns), WINDOW_TURNS):
            chunk = session_turns[index : index + WINDOW_TURNS]
            unit_ids = [unit_id for turn in chunk for unit_id in turn.unit_ids]
            hierarchy.windows.append(
                WindowNode(
                    id=f"window:{session_id}:{index // WINDOW_TURNS}",
                    session_id=session_id,
                    turn_ids=[turn.id for turn in chunk],
                    unit_ids=unit_ids,
                )
            )

    episodes: list[EpisodeNode] = []
    for session_id, session_turns in turns_by_session.items():
        current: EpisodeNode | None = None
        for turn in session_turns:
            turn_ts = _parse_ts(turn.timestamp)
            if current is None:
                current = EpisodeNode(
                    id=f"episode:{session_id}:0",
                    session_id=session_id,
                    turn_ids=[turn.id],
                    unit_ids=list(turn.unit_ids),
                    started_at=turn.timestamp,
                    ended_at=turn.timestamp,
                )
                continue
            prev_ts = _parse_ts(current.ended_at)
            gap_minutes = (turn_ts - prev_ts).total_seconds() / 60.0
            if gap_minutes > EPISODE_GAP_MINUTES:
                episodes.append(current)
                current = EpisodeNode(
                    id=f"episode:{session_id}:{len(episodes)}",
                    session_id=session_id,
                    turn_ids=[turn.id],
                    unit_ids=list(turn.unit_ids),
                    started_at=turn.timestamp,
                    ended_at=turn.timestamp,
                )
                continue
            current.turn_ids.append(turn.id)
            current.unit_ids.extend(turn.unit_ids)
            current.ended_at = turn.timestamp
        if current is not None:
            episodes.append(current)
    hierarchy.episodes = episodes

    turn_index = {turn.id: turn for turn in all_turns}
    turns_by_session_list = turns_by_session
    for session_id, session_turns in turns_by_session_list.items():
        for idx, turn in enumerate(session_turns):
            neighbors = session_turns[max(0, idx - 1) : idx + 2]
            hierarchy.local_spans[turn.id] = [
                unit_id for neighbor in neighbors for unit_id in neighbor.unit_ids
            ]

    _ = turn_index
    return hierarchy
