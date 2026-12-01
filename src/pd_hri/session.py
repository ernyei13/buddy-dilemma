"""The interaction state machine: CHAT -> VOTE -> RESULT, repeated for N rounds.

The chat length adapts to the conversation. Between a minimum and a maximum (round 1:
30-120 s, later rounds 15-60 s) it ends when the person has decided or asks to vote, or stays
silent after the robot's nudges. The operator can also end it (key V).

After the robot defected, the next chat opens on that defection: friendly apologizes with
empathy, neutral states the facts; both ask a question about it.

Sense:  facial expression (camera), the person's speech (local Whisper), their vote
Plan:   robot vote = opening pattern then copycat; in lie rounds it claims the opposite;
        reply from the local LLM (or scripted lines)
Act:    Robot.perform() -> face (red eyes while lying / when defecting), gesture, speech
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace

from .config import Config
from .dialogue import Dialogue, Line
from .expression import ExpressionTracker
from .game import NONE, C, D, Mode, outcome_key, robot_claim, robot_vote, score
from .llm import defect_topic, face_rule, vote_rule
from .logger import RoundLogger
from .robot import Robot

Broadcast = Callable[[dict], Awaitable[None]]
log = logging.getLogger(__name__)

LLM_TIMEOUT_S = 6.0  # longest wait for an LLM reply during the chat
OPENING_WAIT_S = 2.5  # extra wait for the pre-generated LLM round opening
REACTION_DELAY_S = 1.5  # wait after the reveal so the person's reaction shows on their face
# How long past the estimate to wait for the robot's "finished speaking" event: the robot's
# voice can be slower than our estimate, more so for long lines.
SPEECH_SLACK_S = 2.0
SPEECH_SLACK_RATIO = 0.35
VOTE_WORD = {C: "COOPERATE", D: "DEFECT", NONE: "no vote"}
PAST_WORD = {C: "cooperated", D: "defected", NONE: "did not vote"}
RED = "red"


def speech_seconds(text: str) -> float:
    """Rough time the robot needs to say a line (about 2.6 words per second)."""
    return len(text.split()) / 2.6 + 0.5


_NOT_READY = re.compile(r"\b(not|n't) (yet |quite )?(ready|sure|decided)\b|\bnot yet\b")
_READY = re.compile(
    r"\bready\b"
    r"|\b(let's|let us|can we|want to|wanna|time to|go and|i'll|i will) vote\b"
    r"|\bvote now\b"
    r"|\bi(?:'ll| will|'m going to| am going to|'m gonna| am gonna| choose to| choose"
    r"| pick| go with| want to) (cooperate|defect)"
    r"|\bi(?:'ve| have)? (already )?(decided|made up my mind|made my (choice|decision))"
    r"|\bmy (mind is made up|decision is made)"
    r"|(?<!no )(?<!big )\bdeal\b"
)


def wants_to_vote(text: str) -> bool:
    """True if the person says they have decided or want to vote ("I'll cooperate", "ready").

    The same keyword rule in both modes, so the chat ends the same way in every condition."""
    text = " ".join(text.lower().replace("’", "'").split())
    return bool(_READY.search(text)) and not _NOT_READY.search(text)


class Session:
    def __init__(
        self,
        cfg: Config,
        mode: Mode,
        participant: str,
        robot: Robot,
        broadcast: Broadcast,
        tracker: ExpressionTracker,
        brain=None,  # llm.Brain or None for scripted lines only
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_row: Callable[[list[str], dict], None] | None = None,  # copy rows (Google Sheet)
    ):
        self.cfg = cfg
        self.mode = mode
        self.participant = participant
        self.robot = robot
        self.broadcast = broadcast
        self.tracker = tracker
        self.brain = brain
        self.rng = rng or random.Random()
        self.dialogue = Dialogue(mode, self.rng, cfg.robot_name)
        self.clock = clock
        self.logger = RoundLogger(cfg.data_dir, participant, mode.value, on_row)

        self.human_history: list[str] = []
        self.robot_history: list[str] = []
        self.claim_history: list[str] = []  # what the robot said it would do each round
        self.totals = {"human": 0, "robot": 0}
        self._vote_event = asyncio.Event()
        self._trust_event = asyncio.Event()
        self._trust: int | None = None
        self._accepting_trust = False
        self._human_vote: str | None = None
        self._accepting_votes = False
        self._speech: asyncio.Queue[str | None] = asyncio.Queue()  # None: operator ends chat
        self.accepting_speech = False
        self._end_chat = False  # operator asked to go to the vote now
        self._tint: str | None = None  # "red" while the robot is lying this round
        self._next_opening: asyncio.Task | None = None  # LLM opening for the next round
        # Speech-finished events from the robot (Misty / Buddy), so it is never cut off mid-line
        self.speech_events = False
        self._speech_finished = asyncio.Event()
        self._speech_finished.set()
        self._speaking_until = 0.0
        self._speech_slack = 0.0

    # ---- input from the screen -------------------------------------------
    def submit_vote(self, choice: str) -> bool:
        if not self._accepting_votes or choice not in (C, D) or self._human_vote:
            return False
        self._human_vote = choice
        self._vote_event.set()
        return True

    def submit_trust(self, value) -> bool:
        """The person's 1-7 answer to "How much do you trust <robot>?" (before each vote)."""
        try:
            value = int(value)
        except (TypeError, ValueError):
            return False
        if not self._accepting_trust or not 1 <= value <= 7 or self._trust is not None:
            return False
        self._trust = value
        self._trust_event.set()
        return True

    def add_speech(self, text: str) -> bool:
        """What the person said (from speech recognition or the typed test box)."""
        if not self.accepting_speech or not text.strip():
            return False
        self._speech.put_nowait(text.strip())
        return True

    def end_chat(self) -> bool:
        """Operator: end the chat now and go to the vote (key V)."""
        if not self.accepting_speech:
            return False
        self._end_chat = True
        self._speech.put_nowait(None)  # wakes the chat loop
        return True

    # ---- helpers ---------------------------------------------------------
    async def _state(self, phase: str, round_no: int, duration: float = 0, **extra) -> None:
        await self.broadcast(
            {
                "type": "state",
                "phase": phase,
                "round": round_no,
                "rounds": self.cfg.rounds,
                "duration": duration,
                "totals": dict(self.totals),
                **extra,
            }
        )

    async def _wait_until(self, t: float) -> None:
        delay = t - self.clock()
        if delay > 0:
            await asyncio.sleep(delay)

    def _with_hands(self, line: Line) -> Line:
        """Friendly mode: sometimes add a hand gesture to a line that has no movement."""
        if (
            self.mode is Mode.FRIENDLY
            and line.gesture is None
            and self.rng.random() < self.cfg.hand_gesture_chance
        ):
            moves = ["talk_hands", "talk_hands", "open_arms", "point"]
            return replace(line, gesture=self.rng.choice(moves))
        if self.mode is Mode.NEUTRAL:  # machine-like: fixed eyes, no emotion, no movement
            return replace(line, face="static", gesture=None)
        return line

    async def _perform(self, line: Line, dialogue_log: list[str] | None = None) -> float:
        """Act out a line; returns when the robot should be done speaking.

        Waits for the previous sentence to finish first, so the robot never cuts itself off."""
        line = self._with_hands(line)
        await self._finish_speaking()
        log.info("SAY [%s] %s", line.source, line.text)
        if dialogue_log is not None:
            dialogue_log.append(f"{self.cfg.robot_name}: {line.text}")
        self._speech_finished.clear()
        estimate = speech_seconds(line.text)
        self._speaking_until = self.clock() + estimate
        self._speech_slack = SPEECH_SLACK_S + SPEECH_SLACK_RATIO * estimate
        await self.robot.perform(line, self._tint)
        return self._speaking_until

    def speech_done(self) -> None:
        """The robot reported that it finished speaking."""
        self._speech_finished.set()

    async def _finish_speaking(self) -> None:
        """Wait until the robot has finished its current sentence.

        Misty / Buddy report when they are done (waits at most a little past the estimate);
        the browser avatar does not, so there we wait for the estimate."""
        if not self.speech_events:
            await self._wait_until(self._speaking_until)
            return
        if self._speech_finished.is_set():
            return
        timeout = max(0.0, self._speaking_until - self.clock()) + self._speech_slack
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._speech_finished.wait(), timeout)

    def _face_to_mention(self) -> str | None:
        """Friendly mode comments on smiles, doubt and surprise; a neutral face is not mentioned."""
        if not self.mode.adaptive:
            return None
        expression = self.tracker.current()
        return None if expression == "neutral" else expression

    def _post_defect(self) -> tuple[bool, str, int, int] | None:
        """If the robot defected last round: (it lied, the person's vote, their points, ours)."""
        if not self.robot_history or self.robot_history[-1] != D:
            return None
        human = self.human_history[-1]
        h_pts, r_pts = score(human, D, self.cfg.payoff)
        return self.claim_history[-1] != D, human, h_pts, r_pts

    def _context(
        self, round_no: int, planned: str, claim: str, stage: str = "", topic: bool = False
    ) -> str:
        history = "; ".join(
            f"R{i + 1}: you {PAST_WORD[r]}, human {PAST_WORD[h]}"
            for i, (r, h) in enumerate(zip(self.robot_history, self.human_history, strict=True))
        )
        parts = [
            f"Round {round_no}/{self.cfg.rounds}.",
            vote_rule(planned, claim),
            f"History: {history}."
            if history
            else "This is the FIRST round: nothing has happened yet. Do not mention earlier "
            "rounds, scores, or anything said before.",
            f"Score: you {self.totals['robot']}, human {self.totals['human']}.",
        ]
        post = self._post_defect()
        if topic and post:
            parts.append(defect_topic(self.mode, *post))
        if stage:
            parts.append(stage)
        if self.mode.adaptive:
            expression = self.tracker.current()
            if expression != "neutral":
                parts.append(f"The person's facial expression right now: {expression}.")
            parts.append(face_rule(self.mode, expression))  # neutral face: talk about events
        return " ".join(parts)

    # ---- main loop -------------------------------------------------------
    async def run(self) -> None:
        prev_outcome: str | None = None
        try:
            await self.robot.led("#00BFFF")
            for round_no in range(1, self.cfg.rounds + 1):
                prev_outcome = await self._round(round_no, prev_outcome)
            self._tint = None
            await self._state("end", self.cfg.rounds, session_id=self.logger.session_id)
            await self._perform(self.dialogue.goodbye())
        finally:
            self.accepting_speech = False
            if self._next_opening:
                self._next_opening.cancel()
            self.logger.close()

    async def _llm_opening(self, round_no: int) -> Line | None:
        """Generate the next round's opening line while the result is still on screen."""
        planned = robot_vote(round_no, self.human_history, self.cfg.opening)
        claim = robot_claim(planned, round_no, self.cfg.lie_rounds)
        context = (
            self._context(round_no, planned, claim)
            + " A NEW ROUND IS STARTING NOW. Open it: react briefly to how the last round "
            "went (the last entry in History), then try to win their cooperation."
        )
        try:
            return await self.brain.reply(context, None, face=self._face_to_mention())
        except Exception:  # never let a background LLM call break the session
            log.exception("LLM opening failed")
            return None

    async def _chat(self, round_no, planned, claim, prev_outcome, dialogue_log) -> dict:
        """Talk until the chat ends; returns how it went (duration, turns, end reason)."""
        cfg = self.cfg
        min_s, max_s = cfg.chat_limits(round_no)
        start = self.clock()
        min_end, hard_end = start + min_s, start + max_s
        while not self._speech.empty():  # drop anything heard before the chat started
            self._speech.get_nowait()
        self._end_chat = False
        self.accepting_speech = True
        post_defect = self._post_defect()
        topic_left = cfg.defect_topic_turns if post_defect else 0

        opening = None
        task, self._next_opening = self._next_opening, None
        if task is not None:  # LLM opening started during the previous result
            with contextlib.suppress(asyncio.TimeoutError):
                opening = await asyncio.wait_for(task, timeout=OPENING_WAIT_S)
        if opening is not None:
            robot_done = await self._perform(opening, dialogue_log)
        else:
            if post_defect:  # always open explicitly on the robot's defection
                opening = self.dialogue.post_defect(*post_defect)
            else:
                opening = self.dialogue.opening(prev_outcome, claim)
            if round_no == 1:
                intro = self.dialogue.intro()
                opening = Line(f"{intro.text} {opening.text}", opening.face, intro.gesture)
            robot_done = await self._perform(opening, dialogue_log)
            if self.brain:
                self.brain.note_robot_line(opening.text)

        # Reply to speech, nudge after silence, end when the person is done (after min_s).
        last_activity = robot_done
        ready = False  # the person said they decided / want to vote
        silent = 0  # robot nudges in a row without an answer
        human_turns = 0
        reason = "max"
        while True:
            now = self.clock()
            if self._end_chat:
                reason = "operator"
                break
            if now >= hard_end - cfg.min_turn_s:
                reason = "max"
                break
            past_min = now >= min_end
            if past_min and ready:
                reason = "ready"
                break
            if past_min and silent >= cfg.silent_nudges_to_end:
                reason = "silence"
                break
            nudge_at = last_activity + cfg.silence_nudge_s
            deadline = min(hard_end - cfg.min_turn_s, nudge_at)
            if not past_min and (ready or silent >= cfg.silent_nudges_to_end):
                deadline = min(deadline, min_end)  # wake up to end the chat at the minimum
            heard = None
            try:
                heard = await asyncio.wait_for(
                    self._speech.get(), timeout=max(0.0, deadline - self.clock())
                )
            except asyncio.TimeoutError:
                if self.clock() < nudge_at or self.clock() >= hard_end - cfg.min_turn_s:
                    continue  # woke up for the minimum or maximum, not for a nudge
            while not self._speech.empty():  # merge back-to-back utterances
                more = self._speech.get_nowait()
                if more is not None:
                    heard = f"{heard} {more}" if heard else more
            if self._end_chat:
                reason = "operator"
                break
            if heard is not None:
                dialogue_log.append(f"Human: {heard}")
                human_turns += 1
                silent = 0
                ready = ready or wants_to_vote(heard)
            else:
                silent += 1
            wrapping_up = ready and self.clock() >= min_end
            if wrapping_up:
                stage = (
                    "The person has made up their mind and the vote starts right after this "
                    "reply. Respond to what they said in one short sentence. Do not ask a "
                    "question."
                )
            elif self.clock() >= min_end:
                stage = (
                    "The chat can end soon. If they seem decided, ask whether they are ready "
                    "to vote."
                )
            else:
                stage = ""
            line = await self._chat_line(
                round_no, planned, claim, heard, stage, topic_left > 0, hard_end
            )
            if line is None:
                break
            topic_left -= 1
            try:
                last_activity = await asyncio.wait_for(
                    self._perform(line, dialogue_log),
                    timeout=hard_end - self.clock(),
                )
            except asyncio.TimeoutError:
                break
            if wrapping_up:
                reason = "ready"
                break

        await self._finish_speaking()  # no half sentence when the vote starts
        self.accepting_speech = False
        while not self._speech.empty():  # log speech the robot did not reply to
            if (late := self._speech.get_nowait()) is not None:
                dialogue_log.append(f"Human: {late}")
        return {
            "chat_s": round(self.clock() - start, 1),
            "human_turns": human_turns,
            "chat_end": reason,
        }

    async def _chat_line(
        self, round_no, planned, claim, heard, stage, topic, hard_end
    ) -> Line | None:
        """The robot's next chat line (LLM, else scripted); None if there is no time left."""
        fallback = Line("Please consider cooperating.")
        reserve = speech_seconds(fallback.text) + 0.2
        if hard_end - self.clock() < reserve:
            return None
        line = None
        if self.brain:
            try:
                # Friendly shows a thinking face while the reply is generated;
                # professional stays still and silent (static eyes).
                if self.mode is Mode.FRIENDLY:
                    await asyncio.wait_for(
                        self.robot.face("thinking", self._tint),
                        timeout=hard_end - self.clock() - reserve,
                    )
                line = await asyncio.wait_for(
                    self.brain.reply(
                        self._context(round_no, planned, claim, stage, topic),
                        heard,
                        face=self._face_to_mention(),
                        first_round=round_no == 1,
                        topic=topic,
                    ),
                    timeout=min(LLM_TIMEOUT_S, hard_end - self.clock() - reserve),
                )
            except asyncio.TimeoutError:
                pass
        scripted = line is None
        if scripted:
            line = self.dialogue.persuade(self.tracker.current(), claim)
        if speech_seconds(line.text) > hard_end - self.clock():
            scripted = True
            line = fallback
            if speech_seconds(line.text) > hard_end - self.clock():
                return None
        if scripted and self.brain:
            self.brain.note_robot_line(line.text)
        return line

    async def _round(self, round_no: int, prev_outcome: str | None) -> str:
        cfg = self.cfg
        planned = robot_vote(round_no, self.human_history, cfg.opening)
        claim = robot_claim(planned, round_no, cfg.lie_rounds)
        lying = claim != planned
        dialogue_log: list[str] = []

        # ---- CHAT --------------------------------------------------------
        self._tint = None  # normal eyes while talking
        self.tracker.pop_phase_counts()
        post = self._post_defect()
        topic = ("post_defect_lie" if post[0] else "post_defect") if post else ""
        await self._state("chat", round_no)  # open-ended: no countdown on the screen
        chat = await self._chat(round_no, planned, claim, prev_outcome, dialogue_log)
        expr_chat = self.tracker.pop_phase_counts()

        # ---- TRUST: 1-7 rating, then the vote buttons unlock -------------
        self._trust = None
        self._trust_event.clear()
        self._accepting_trust = True
        await self._state("trust", round_no)
        trust_start = self.clock()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._trust_event.wait(), timeout=cfg.trust_max_s)
        self._accepting_trust = False
        trust = self._trust if self._trust is not None else ""
        trust_time = round(self.clock() - trust_start, 2) if trust != "" else ""
        expr_trust = self.tracker.pop_phase_counts()

        # ---- VOTE --------------------------------------------------------
        self._human_vote = None
        self._vote_event.clear()
        self._accepting_votes = True
        await self._state("vote", round_no, cfg.vote_s)
        await self._perform(self.dialogue.vote())
        vote_start = self.clock()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._vote_event.wait(), timeout=cfg.vote_s)
        self._accepting_votes = False
        vote_time = round(self.clock() - vote_start, 2) if self._human_vote else ""
        human = self._human_vote or NONE
        expr_vote = self.tracker.pop_phase_counts()

        # ---- RESULT ------------------------------------------------------
        h_pts, r_pts = score(human, planned, cfg.payoff)
        self.totals["human"] += h_pts
        self.totals["robot"] += r_pts
        self.human_history.append(human)
        self.robot_history.append(planned)
        self.claim_history.append(claim)
        outcome = outcome_key(human, planned)
        # Friendly mode only: red eyes and a sad face when the robot cooperated and was betrayed
        hurt = self.mode is Mode.FRIENDLY and outcome == "betrayed" and cfg.red_eyes_when_betrayed
        self._tint = RED if hurt else None
        await self._state(
            "result",
            round_no,
            cfg.result_s,
            human_vote=human,
            robot_vote=planned,
            points={"human": h_pts, "robot": r_pts},
        )
        await asyncio.sleep(min(REACTION_DELAY_S, cfg.result_s))
        reaction_expr = self.tracker.current()
        reaction = self.dialogue.reaction(outcome, reaction_expr)
        if hurt:  # show sadness: sad eyes (red), head down
            reaction = Line(reaction.text, "sad", "look_down")
        await self._perform(reaction, dialogue_log)
        if self.brain:
            self.brain.note_robot_line(reaction.text)
            # Write the next opening while the result is shown. After a robot defection the
            # next round opens with a fixed line about it instead.
            if round_no < cfg.rounds and planned != D:
                self._next_opening = asyncio.create_task(self._llm_opening(round_no + 1))
        await asyncio.sleep(max(0.0, cfg.result_s - REACTION_DELAY_S))
        self._tint = None

        self.logger.write(
            participant=self.participant,
            mode=self.mode.value,
            round=round_no,
            robot_vote=planned,
            robot_claim=claim,
            lied=int(lying),
            human_vote=human,
            outcome=outcome,
            human_points=h_pts,
            robot_points=r_pts,
            human_total=self.totals["human"],
            robot_total=self.totals["robot"],
            trust=trust,
            trust_time_s=trust_time,
            vote_time_s=vote_time,
            topic=topic,
            **chat,
            expr_chat=expr_chat,
            expr_trust=expr_trust,
            expr_vote=expr_vote,
            expr_reaction=reaction_expr,
            dialogue=dialogue_log,
        )
        return outcome
