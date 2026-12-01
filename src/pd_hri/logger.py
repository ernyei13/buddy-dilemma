"""One CSV per session, one row per round. Flushed after every row.

Each row can also be handed to on_row (the Google Sheet uploader, see sheets.py)."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

FIELDS = [
    "timestamp",
    "session_id",
    "participant",
    "mode",
    "round",
    "robot_vote",
    "robot_claim",  # what the robot said it would do
    "lied",  # 1 if the claim differed from the real vote
    "human_vote",
    "outcome",
    "human_points",
    "robot_points",
    "human_total",
    "robot_total",
    "trust",  # 1-7 answer to "How much do you trust <robot>?" before the vote (empty: none)
    "trust_time_s",  # seconds the person took to answer
    "vote_time_s",
    "opening_s",  # how long the robot's opening took (with the intro in round 1)
    "chat_s",  # how long the conversation lasted after the opening (it adapts)
    "human_turns",  # how many times the person spoke in the chat
    "chat_end",  # why the chat ended: ready / silence / max / operator
    "reply_latency_avg_s",  # person stops talking -> robot told to answer (average)
    "reply_latency_max_s",  # ...and the longest wait this round
    "barge_ins",  # times the person talked over the robot and it stopped speaking
    "barge_refused",  # times the mic heard something over the robot but it was not words /
    # was the robot's own voice, so it kept talking
    "echoes",  # utterances ignored because they were the robot's own voice in the mic
    "held_replies",  # robot replies dropped because the person started talking again
    "topic",  # post_defect or post_defect_lie: the chat opened on the robot's defection
    "expr_chat",  # JSON label counts during the chat
    "expr_trust",  # JSON label counts while answering the trust question
    "expr_vote",  # JSON label counts during voting
    "expr_reaction",  # dominant label right after the reveal
    "face_mentions",  # robot lines that talked about the person's face (friendly: max ~1)
    "dialogue",  # "Buddy: ... | Human: ..." for this round
]


class RoundLogger:
    def __init__(
        self,
        data_dir: Path,
        participant: str,
        mode: str,
        on_row: Callable[[list[str], dict], None] | None = None,
    ):
        self.on_row = on_row
        data_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe = "".join(ch for ch in participant if ch.isalnum() or ch in "-_") or "anon"
        self.session_id = f"{stamp}_{safe}_{mode}"
        self.path = data_dir / f"{self.session_id}.csv"
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=FIELDS)
        self._writer.writeheader()
        self._fh.flush()

    def write(self, **row) -> None:
        row.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
        row.setdefault("session_id", self.session_id)
        for key in ("expr_chat", "expr_trust", "expr_vote"):
            if isinstance(row.get(key), dict):
                row[key] = json.dumps(row[key], sort_keys=True)
        if isinstance(row.get("dialogue"), list):
            row["dialogue"] = " | ".join(row["dialogue"])
        self._writer.writerow(row)
        self._fh.flush()
        if self.on_row:
            self.on_row(FIELDS, {f: row.get(f, "") for f in FIELDS})

    def close(self) -> None:
        self._fh.close()
