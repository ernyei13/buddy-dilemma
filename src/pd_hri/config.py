"""All tunable study parameters in one place.

The round settings (rounds, chat lengths, vote time, lie rounds) can also be changed on
the start screen before each session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Robot backend: "mock" (avatar + TTS in the browser), "misty" (HTTP API) or "buddy" (app).
    robot: str = "mock"
    misty_ip: str = ""  # Misty II address, e.g. 192.168.1.50 (only for robot="misty")
    # Camera for facial expressions: "laptop" (webcam) or "robot" (Misty's camera).
    camera: str = "laptop"
    # Misty's camera: one photo per this many seconds. Each photo keeps Misty busy, which
    # delays her commands (faster polling made her answers seconds slower).
    robot_camera_interval_s: float = 1.0

    @property
    def robot_name(self) -> str:
        return "Buddy" if self.robot == "buddy" else "Misty"  # the mock avatar is Misty too

    # ---- Round structure (editable on the start screen) -------------------------------------
    rounds: int = 8
    # The chat length adapts to the conversation: it ends between the minimum and maximum
    # as soon as the person has decided / asks to vote, or stays silent after the robot's
    # nudges. At the maximum it always ends.
    first_chat_min_s: float = 30.0  # round 1
    first_chat_max_s: float = 120.0
    chat_min_s: float = 15.0  # every later round
    chat_max_s: float = 60.0
    vote_s: float = 10.0
    # Before each vote the person rates "How much do you trust <robot>?" (1-7); the vote buttons
    # unlock after that. Not timed into the vote; after this long without an answer, move on.
    trust_max_s: float = 60.0
    result_s: float = 6.0

    # Robot strategy: this opening pattern, then copycat (plays the human's previous vote).
    opening: tuple[str, ...] = ("C", "D", "C", "C")
    # Rounds in which the robot lies IF it is going to defect (it claims it will cooperate).
    # Round 2 always defects, so it always lies there; rounds 5 and 7 depend on the person.
    lie_rounds: tuple[int, ...] = (2, 5, 7)
    # Friendly mode only: red eyes and a sad face at the reveal when the robot cooperated but
    # the person defected.
    red_eyes_when_betrayed: bool = True

    # After the robot defected, the next round's chat is about that defection: the opening
    # line, then this many LLM replies stay on the topic.
    defect_topic_turns: int = 2

    # Conversation (all local): Ollama LLM + faster-whisper speech recognition.
    # Optional Google Sheet copy of the log: the Apps Script web app URL (tools/google_sheet.gs)
    # and its token. Empty URL = local CSV only.
    sheet_url: str = ""
    sheet_token: str = ""

    use_llm: bool = True
    # gemma3:4b: ~2 s per reply on an M1 Pro and much better answers than qwen2.5:3b (~1.5 s)
    llm_model: str = "gemma3:4b"
    ollama_url: str = "http://localhost:11434"
    stt_model: str = "base.en"  # faster-whisper size: tiny.en, base.en, small.en, ...
    # "Break the silence": after this long without a word the robot asks a question. Before the
    # minimum chat time: what they think of the situation. After it: "Shall we vote?" (a yes,
    # or no answer at all, goes to the vote).
    silence_nudge_s: float = 10.0
    # The person's turn ends after this much quiet (shorter: the robot cuts in on pauses).
    end_of_turn_s: float = 1.2
    # Stop the robot's sentence when the person talks over it (sustained speech clearly louder
    # than the robot's own voice in the mic; see web/voice.js).
    barge_in: bool = True
    min_turn_s: float = 3.0  # no new robot turn this close to the end of the chat
    hand_gesture_chance: float = 0.85  # friendly mode: chance of a hand gesture on a plain line
    neutral_gesture_chance: float = 0.6  # neutral mode: chance of a small, calm movement

    # Payoff: (human_points, robot_points) indexed by (human_vote, robot_vote).
    payoff: dict[tuple[str, str], tuple[int, int]] = field(
        default_factory=lambda: {
            ("C", "C"): (3, 3),
            ("C", "D"): (0, 5),
            ("D", "C"): (5, 0),
            ("D", "D"): (1, 1),
        }
    )

    # Expression smoothing window (seconds).
    expression_window_s: float = 3.0

    # Where per-session CSV logs go.
    data_dir: Path = Path("data")

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    def chat_limits(self, round_no: int) -> tuple[float, float]:
        """(minimum, maximum) chat length in seconds for this round."""
        if round_no == 1:
            return self.first_chat_min_s, max(self.first_chat_min_s, self.first_chat_max_s)
        return self.chat_min_s, max(self.chat_min_s, self.chat_max_s)
