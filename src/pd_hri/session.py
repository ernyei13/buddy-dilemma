"""The interaction state machine: CHAT -> VOTE -> RESULT, repeated for N rounds.

The chat length adapts to the conversation. Between a minimum and a maximum (round 1:
30-120 s, later rounds 15-60 s) it ends when the person has decided or asks to vote. After 10 s
of silence the robot asks a question: before the minimum, what they think of the situation;
after it, "Shall we vote?" (a yes, or no answer, goes to the vote). The operator can also end
it (key V).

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
import difflib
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
from .llm import FACE_RULES, FACE_TALK, defect_topic, face_rule, vote_rule
from .logger import RoundLogger
from .robot import Robot

Broadcast = Callable[[dict], Awaitable[None]]
log = logging.getLogger(__name__)

LLM_TIMEOUT_S = 6.0  # longest wait for an LLM reply during the chat
LISTEN_POLL_S = 0.1  # how often to check whether the person is still talking
PENDING_MAX_S = 8.0  # longest wait for speech recognition of one utterance
VOICE_MAX_S = 20.0  # a "still talking" signal older than this is stale
BARGE_ONSET_S = 1.0  # talking over the first second of a line never stops it (mic settling)
REACTION_DELAY_S = 1.5  # wait after the reveal so the person's reaction shows on their face
# How long past the estimate to wait for the robot's "finished speaking" event: the robot's
# voice can be slower than our estimate, more so for long lines.
# Kept short: if the robot never reports "finished speaking", every line would otherwise end
# in a long silence. (Misty queues lines, so a late finish never cuts a sentence off.)
SPEECH_SLACK_S = 1.5
SPEECH_SLACK_RATIO = 0.1
ECHO_TAIL_S = 2.0  # speech starting this soon after the robot's line may be its own voice
ECHO_MIN_WORDS = 4  # the robot's echoes in the pilot were 4+ words; greetings are shorter
ECHO_OVERLAP = 0.75  # ...and is ignored if this share of its words are the robot's words
VOTE_WORD = {C: "COOPERATE", D: "DEFECT", NONE: "no vote"}
PAST_WORD = {C: "cooperated", D: "defected", NONE: "did not vote"}
RED = "red"
# Friendly mode mirrors the person's expression with its own face (instead of talking about it).
MIRROR = {"happy": "happy", "surprised": "surprised", "doubtful": "thinking"}
# Neutral mode: open, blinking eyes and small calm movements, but no emotions.
NEUTRAL_MOVES = ["nod_small", "nod_small", "tilt_small", "glance", "explain"]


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


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower().replace("\u2019", "'"))


def echo_overlap(heard: str, robot_text: str) -> float:
    """Share of the heard words that are (nearly) words the robot said. The mic picking up the
    robot's own voice gives ~1.0 ("wanting a clear stand snap" for "...wanting a clear stance
    now"); a person answering gives much less."""
    words, robot = _tokens(heard), set(_tokens(robot_text))
    if not words or not robot:
        return 0.0

    def close(w: str) -> bool:
        return w in robot or any(difflib.SequenceMatcher(None, w, r).ratio() >= 0.7 for r in robot)

    return sum(close(w) for w in words) / len(words)


_YES = re.compile(
    r"^\W*(yes|yeah|yep|yup|ya|sure|ok|okay|alright|all right|let's|lets|sounds good|"
    r"why not|go ahead|fine|of course|definitely|absolutely|ready|i'm ready|i am ready)\b"
)
_BUT = re.compile(r"\b(but|wait|first|not|no|don't|before)\b")


def agrees(text: str) -> bool:
    """A yes to the robot's question "Shall we vote?" ("Yes", "Sure, let's go")."""
    text = " ".join(text.lower().replace("\u2019", "'").split())
    return bool(_YES.search(text)) and not _BUT.search(text.replace("why not", ""))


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
        self.dialogue = Dialogue(mode, self.rng, cfg.robot_name, cfg.payoff)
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
        # Is the person talking? From the screen's voice detector: started / stopped talking,
        # and utterances still being transcribed. The robot never talks over them.
        self._voice_on = False
        self._voice_on_since = 0.0
        self._pending = 0
        self._pending_since = 0.0
        self._last_voice = float("-inf")
        self._voice_started = asyncio.Event()
        self._barge_ins = 0
        self._barge_refused = 0
        self._echoes = 0
        self._held_replies = 0
        self._utterance_starts: list[float] = []  # start times of utterances being transcribed
        self._voice_ended_at = float("-inf")  # when the person last stopped talking
        self._latencies: list[float] = []  # this round: person stops -> robot told to speak
        self._line_text = ""  # what the robot is saying now
        self._recent_lines: list[str] = []  # its last few lines (to recognise its own voice)
        self._line_ends_at = float("-inf")  # when its current line ends (estimate or report)
        self._round_log: list[str] | None = None
        self._tint: str | None = None  # "red" while the robot is lying this round
        self._protected = False  # the current line may not be stopped (intro, round opening)
        self._line_started_at = float("-inf")
        # Speech-finished events from the robot (Misty / Buddy), so it is never cut off mid-line
        self.speech_events = False
        self._speech_finished = asyncio.Event()
        self._speech_finished.set()
        self._speaking_until = 0.0
        # Talk about the person's face: at most once per round (friendly mode only)
        self._face_said = False
        self._face_mentions = 0
        self._seen_expr = "neutral"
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

    def voice(self, active: bool, sent: bool = False) -> None:
        """Screen: the person started (active) or stopped talking. sent: that utterance went to
        speech recognition, so its text is still coming."""
        if not self.accepting_speech:
            return
        now = self.clock()
        self._last_voice = now
        if active:
            self._voice_on, self._voice_on_since = True, now
            self._voice_started.set()
        else:
            self._voice_on = False
            self._voice_ended_at = now
            if sent:
                self._pending += 1
                self._pending_since = now
                self._utterance_starts.append(self._voice_on_since)

    def utterance_done(self, text: str) -> bool:
        """Speech recognition finished one utterance (text may be empty). Returns True if it
        counts as the person speaking (not empty, not the robot's own voice)."""
        self._pending = max(0, self._pending - 1)
        started = self._utterance_starts.pop(0) if self._utterance_starts else float("inf")
        if not text.strip():
            return False
        if self._is_echo(text, started):
            self._echoes += 1
            log.info("ignored the robot's own voice picked up by the mic: %r", text)
            if self._round_log is not None:
                self._round_log.append(f"(ignored: {self.cfg.robot_name}'s own voice: {text})")
            return False
        return self.add_speech(text)

    def _is_echo(self, text: str, started: float) -> bool:
        """Speech that began while the robot talked (or just after) and repeats its words.
        Short replies never count: a greeting back ("Hi Misty!") repeats the intro's words."""
        if started > max(self._line_ends_at, self._speaking_until) + ECHO_TAIL_S:
            return False
        if len(_tokens(text)) < ECHO_MIN_WORDS:
            return False
        return echo_overlap(text, " ".join(self._recent_lines[-2:])) >= ECHO_OVERLAP

    @property
    def human_busy(self) -> bool:
        """The person is talking, or what they just said is still being transcribed."""
        now = self.clock()
        if self._voice_on and now - self._voice_on_since > VOICE_MAX_S:
            self._voice_on = False  # stale: the "stopped talking" signal got lost
        if self._pending and now - self._pending_since > PENDING_MAX_S:
            self._pending = 0
        return self._voice_on or self._pending > 0

    def robot_speaking(self) -> bool:
        if self.speech_events:
            return not self._speech_finished.is_set()
        return self.clock() < self._speaking_until

    async def barge_in(self, heard: str | None = None) -> bool:
        """The mic heard someone over the robot; stop its sentence if it really is the person.

        heard: speech recognition of that sound. It must be words (2+) and not the robot's own
        sentence: the mic beside the robot hears its voice and motors too."""
        if not self.cfg.barge_in or not self.accepting_speech or not self.robot_speaking():
            return False
        if heard is not None:
            words = _tokens(heard)
            own = echo_overlap(heard, self._line_text) >= ECHO_OVERLAP - 0.1
            if len(words) < 2 or own:
                self._barge_refused += 1
                why = "its own voice" if own else "no words"
                log.info("barge-in refused (%s): %r", why, heard)
                return False
        if self._protected:  # the intro and round openings always play in full
            log.info("talked over a protected line (intro / round opening): it continues")
            return False
        if self.clock() - self._line_started_at < BARGE_ONSET_S:
            log.info("barge-in ignored: the line just started (likely the robot's own voice)")
            return False
        await self.robot.stop_speaking()
        self._speech_finished.set()
        self._speaking_until = self._line_ends_at = self.clock()
        self._barge_ins += 1
        if self._round_log is not None:
            self._round_log.append(f"({self.cfg.robot_name} stopped: the person talked)")
        log.info("barge-in: the person talked over the robot; it stopped speaking")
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
        """Movement and face per mode. Friendly: big gestures, mirrors the person's face.
        Neutral: Misty's normal eyes (no emotions) and, often, a small calm movement."""
        if (
            self.mode is Mode.FRIENDLY
            and line.gesture is None
            and self.rng.random() < self.cfg.hand_gesture_chance
        ):
            moves = ["talk_hands", "talk_hands", "open_arms", "point"]
            return replace(line, gesture=self.rng.choice(moves))
        if self.mode is Mode.NEUTRAL:
            calm = self.rng.random() < self.cfg.neutral_gesture_chance
            return replace(
                line, face="neutral", gesture=self.rng.choice(NEUTRAL_MOVES) if calm else None
            )
        mirror = MIRROR.get(self.tracker.current())
        if self.mode is Mode.FRIENDLY and line.face == "neutral" and mirror:
            return replace(line, face=mirror)  # show it reads the face, without saying so
        return line

    async def _perform(
        self, line: Line, dialogue_log: list[str] | None = None, protected: bool = False
    ) -> float:
        """Act out a line; returns when the robot should be done speaking.

        Waits for the previous sentence to finish first, so the robot never cuts itself off.
        protected: the person talking over this line does not stop it (intro, round opening)."""
        line = self._with_hands(line)
        await self._finish_speaking()
        log.info("SAY [%s] %s", line.source, line.text)
        if dialogue_log is not None:
            dialogue_log.append(f"{self.cfg.robot_name}: {line.text}")
        if FACE_TALK.search(line.text):
            self._face_said = True
            self._face_mentions += 1
        self._protected = protected
        self._line_text = line.text
        self._recent_lines = (self._recent_lines + [line.text])[-3:]
        self._line_started_at = self.clock()
        self._speech_finished.clear()
        estimate = speech_seconds(line.text)
        self._speaking_until = self.clock() + estimate
        self._speech_slack = SPEECH_SLACK_S + SPEECH_SLACK_RATIO * estimate
        self._line_ends_at = self._speaking_until
        await self.robot.perform(line, self._tint)
        return self._speaking_until

    def speech_done(self) -> None:
        """The robot reported that it finished speaking."""
        self._speech_finished.set()
        self._line_ends_at = self.clock()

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

    def _face_to_mention(self, heard: str | None = None) -> str | None:
        """The expression friendly mode may comment on in words, or None.

        Only when the robot speaks up after a silence (when the person spoke, it answers what
        they said), only if the expression just changed, and at most once per round."""
        expression = self.tracker.current()
        changed = expression != self._seen_expr
        self._seen_expr = expression
        if not self.mode.adaptive or heard or self._face_said or not changed:
            return None
        return expression if expression in FACE_RULES else None

    def _post_defect(self) -> tuple[bool, str, int, int] | None:
        """If the robot defected last round: (it lied, the person's vote, their points, ours)."""
        if not self.robot_history or self.robot_history[-1] != D:
            return None
        human = self.human_history[-1]
        h_pts, r_pts = score(human, D, self.cfg.payoff)
        return self.claim_history[-1] != D, human, h_pts, r_pts

    def _context(
        self,
        round_no: int,
        planned: str,
        claim: str,
        stage: str = "",
        topic: bool = False,
        face: str | None = None,
    ) -> str:
        """The game state for the LLM: true facts only, labelled, complete."""
        rounds = self.cfg.rounds
        past = []
        for r, h in zip(self.robot_history, self.human_history, strict=True):
            h_pts, r_pts = score(h, r, self.cfg.payoff)
            past.append(
                f"you {PAST_WORD[r]}, the human {PAST_WORD[h]} "
                f"(you got {r_pts}, the human got {h_pts})"
            )
        if round_no == 1:
            where = (
                f"ROUND: 1 of {rounds}. This is the FIRST round: the game just started. There "
                "is no last round or last turn yet: no votes, no points, nothing happened "
                "before. Never refer to a previous round, turn or vote."
            )
        else:
            where = (
                f"ROUND: {round_no} of {rounds} ({round_no - 1} played, "
                f"{rounds - round_no} left after this one). LAST ROUND (round {round_no - 1}): "
                f"{past[-1]}."
            )
        parts = [
            where,
            "NOW: you are chatting before this round's vote.",
            f"YOUR PLAN THIS ROUND: {vote_rule(claim)}",  # the claim only, never the real vote
            f"SCORE SO FAR: you {self.totals['robot']}, the human {self.totals['human']}.",
            "ALL PAST ROUNDS: "
            + ("; ".join(f"round {i + 1}: {p}" for i, p in enumerate(past)) or "none")
            + ".",
        ]
        post = self._post_defect()
        if topic and post:
            parts.append(defect_topic(self.mode, *post))
        if stage:
            parts.append(stage)
        if self.mode.adaptive:  # the face only when it may be mentioned (see _face_to_mention)
            parts.append(face_rule(self.mode, face))
        return " ".join(parts)

    # ---- main loop -------------------------------------------------------
    async def run(self) -> None:
        prev_outcome: str | None = None
        priming = None
        if self.brain and hasattr(self.brain, "prime"):  # during the intro: no wait later
            priming = asyncio.create_task(self.brain.prime())
        try:
            await self.robot.led("#00BFFF")
            for round_no in range(1, self.cfg.rounds + 1):
                prev_outcome = await self._round(round_no, prev_outcome)
            self._tint = None
            await self._state("end", self.cfg.rounds, session_id=self.logger.session_id)
            await self._perform(self.dialogue.goodbye())
        finally:
            self.accepting_speech = False
            if priming and not priming.done():
                priming.cancel()
            self.logger.close()

    async def _chat(self, round_no, planned, claim, prev_outcome, dialogue_log) -> dict:
        """Talk until the chat ends; returns how it went (duration, turns, end reason)."""
        cfg = self.cfg
        min_s, max_s = cfg.chat_limits(round_no)
        opening_start = self.clock()
        while not self._speech.empty():  # drop anything heard before the chat started
            self._speech.get_nowait()
        self._end_chat = False
        self._voice_on, self._pending, self._last_voice = False, 0, float("-inf")
        self._round_log = dialogue_log
        self.accepting_speech = True
        post_defect = self._post_defect()
        topic_left = cfg.defect_topic_turns if post_defect else 0

        # The opening is always a fixed line (never the LLM): it states the robot's plan, which
        # must be exactly its claim. It plays in full: talking over it does not stop it.
        if post_defect:  # open explicitly on the robot's defection, then the plan
            opening = self.dialogue.with_plan(self.dialogue.post_defect(*post_defect), claim)
        else:  # recap of last round + plan for this round + an easy question
            last = (
                score(self.human_history[-1], self.robot_history[-1], cfg.payoff)
                if self.human_history
                else (0, 0)
            )
            opening = self.dialogue.opening(prev_outcome, claim, *last)
        if round_no == 1:  # how the game works, first
            intro = self.dialogue.intro()
            opening = Line(f"{intro.text} {opening.text}", opening.face, intro.gesture)
        robot_done = await self._perform(opening, dialogue_log, protected=True)
        if self.brain:
            self.brain.note_robot_line(opening.text)
        # The conversation time starts when the opening (with the intro in round 1) is over:
        # min_s / max_s are all time to talk.
        await self._finish_speaking()
        start = self.clock()
        opening_s = round(start - opening_start, 1)
        min_end, hard_end = start + min_s, start + max_s
        robot_done = max(robot_done, start)

        # Reply to speech, nudge after silence, end when the person is done (after min_s).
        # The robot never starts a line while the person is talking (or still being
        # transcribed): nudges wait, and a reply is dropped if they start talking again.
        last_activity = robot_done
        last_line_at = self.clock()  # when the robot last started a line
        ready = False  # the person said they decided / want to vote
        offered_vote = False  # the robot asked "Shall we vote?" and waits for the answer
        accepted_vote = False  # ...and they said yes
        human_turns = 0
        reason = "max"

        def take(text: str) -> None:
            nonlocal human_turns, ready, offered_vote, accepted_vote
            dialogue_log.append(f"Human: {text}")
            human_turns += 1
            if offered_vote:  # the answer to "Shall we vote?"
                accepted_vote = agrees(text) or wants_to_vote(text)
                offered_vote = False
            ready = ready or wants_to_vote(text)

        def drain() -> str | None:
            """Everything already heard, merged into one turn."""
            heard = None
            while not self._speech.empty():
                more = self._speech.get_nowait()
                if more is not None:
                    heard = f"{heard} {more}" if heard else more
            return heard

        async def listen_more() -> str | None:
            """Wait until the person has finished talking; returns what they said."""
            while self.human_busy and self.clock() < hard_end - cfg.min_turn_s:
                if self._end_chat:
                    return None
                await asyncio.sleep(LISTEN_POLL_S)
            return drain()

        while True:
            now = self.clock()
            if self._end_chat:
                reason = "operator"
                break
            if now >= hard_end - cfg.min_turn_s:
                reason = "max"
                break
            past_min = now >= min_end
            busy = self.human_busy
            if accepted_vote and not busy:
                reason = "vote_offer"  # they said yes to "Shall we vote?"
                break
            if past_min and ready and not busy:
                reason = "ready"
                break
            nudge_at = max(last_activity, self._last_voice) + cfg.silence_nudge_s
            deadline = min(hard_end - cfg.min_turn_s, nudge_at)
            if not past_min and ready:
                deadline = min(deadline, min_end)  # wake up to end the chat at the minimum
            if busy:
                deadline = min(deadline, now + LISTEN_POLL_S)  # check again soon
            heard = None
            try:
                heard = await asyncio.wait_for(
                    self._speech.get(), timeout=max(0.0, deadline - self.clock())
                )
            except asyncio.TimeoutError:
                if (
                    self.human_busy
                    or self.clock() < max(last_activity, self._last_voice) + cfg.silence_nudge_s
                    or self.clock() >= hard_end - cfg.min_turn_s
                ):
                    continue  # woke up to check, or for the minimum or maximum: no nudge
            more = drain()
            if more:
                heard = f"{heard} {more}" if heard else more
            if self._end_chat:
                reason = "operator"
                break
            if heard is not None:
                take(heard)
                if accepted_vote:
                    continue  # straight to the vote (checked at the top)
            elif offered_vote and self._last_voice <= last_line_at:
                reason = "silence"  # no answer to "Shall we vote?": go to the vote
                break
            # Break the silence: past the minimum chat time, offer the vote; before it, ask
            # what they think of the situation (the LLM writes it; see SILENCE_ANGLES).
            offer = heard is None and self.clock() >= min_end

            # Write the reply; if the person starts talking meanwhile, drop it and listen.
            line, wrapping_up = None, False
            while True:
                if self.human_busy:  # still talking: hear them out first
                    more = await listen_more()
                    if more:
                        take(more)
                        heard = f"{heard} {more}" if heard else more
                        offer = False  # they spoke: answer them instead of offering the vote
                    if self._end_chat or accepted_vote or self.clock() >= hard_end - cfg.min_turn_s:
                        break
                wrapping_up = ready and self.clock() >= min_end
                if offer and not wrapping_up:
                    line = self.dialogue.offer_vote()
                    if self.brain:
                        self.brain.note_robot_line(line.text)
                    break
                stage = self._stage(ready, self.clock() >= min_end)
                self._voice_started.clear()
                writing = asyncio.create_task(
                    self._chat_line(
                        round_no, planned, claim, heard, stage, topic_left > 0, hard_end
                    )
                )
                talking = asyncio.create_task(self._voice_started.wait())
                await asyncio.wait({writing, talking}, return_when=asyncio.FIRST_COMPLETED)
                talking.cancel()
                if writing.done() and not self.human_busy:
                    line = writing.result()
                    break
                self._held_replies += 1  # they started talking: drop this reply
                writing.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    dropped = await writing
                    if dropped is not None and self.brain:
                        self.brain.retract(dropped.text)
                log.info("held the reply: the person started talking again")
            if self._end_chat:
                reason = "operator"
                break
            if accepted_vote:
                continue  # they answered "yes" while the reply was being written
            if line is None:
                break
            offered_vote = offer and not wrapping_up
            topic_left -= 1
            try:
                last_line_at = self.clock()
                last_activity = await asyncio.wait_for(
                    self._perform(line, dialogue_log),
                    timeout=hard_end - self.clock(),
                )
            except asyncio.TimeoutError:
                break
            if heard is not None and self.clock() - self._voice_ended_at < 30:
                # How long the person waited for an answer (end of their speech -> robot
                # told to speak): speech recognition + LLM + robot commands.
                waited = self.clock() - self._voice_ended_at
                self._latencies.append(waited)
                llm = getattr(self.brain, "last_reply_s", 0.0) if line.source == "llm" else 0.0
                log.info("reply latency %.1fs (LLM %.1fs) for %r", waited, llm, heard)
            if wrapping_up:
                reason = "ready"
                break

        await self._finish_speaking()  # no half sentence when the vote starts
        self.accepting_speech = False
        while not self._speech.empty():  # log speech the robot did not reply to
            if (late := self._speech.get_nowait()) is not None:
                dialogue_log.append(f"Human: {late}")
        return {
            "opening_s": opening_s,
            "chat_s": round(self.clock() - start, 1),
            "human_turns": human_turns,
            "chat_end": reason,
            "reply_latency_avg_s": round(sum(self._latencies) / len(self._latencies), 1)
            if self._latencies
            else "",
            "reply_latency_max_s": round(max(self._latencies), 1) if self._latencies else "",
            "barge_ins": self._barge_ins,
            "barge_refused": self._barge_refused,
            "echoes": self._echoes,
            "held_replies": self._held_replies,
        }

    @staticmethod
    def _stage(ready: bool, past_min: bool) -> str:
        """Where the chat is, for the LLM."""
        if ready and past_min:
            return (
                "The person has made up their mind and the vote starts right after this "
                "reply. Respond to what they said in one short sentence. Do not ask a question."
            )
        if past_min:
            return (
                "The chat can end soon. If they seem decided, ask whether they are ready to vote."
            )
        return ""

    async def _chat_line(
        self, round_no, planned, claim, heard, stage, topic, hard_end
    ) -> Line | None:
        """The robot's next chat line (LLM, else scripted); None if there is no time left."""
        fallback = Line("Please consider cooperating.")
        reserve = speech_seconds(fallback.text) + 0.2
        if hard_end - self.clock() < reserve:
            return None
        line = None
        face = self._face_to_mention(heard)
        if self.brain:
            try:
                # Friendly shows a thinking face while the reply is generated;
                # neutral keeps its calm face while it thinks.
                if self.mode is Mode.FRIENDLY:
                    await asyncio.wait_for(
                        self.robot.face("thinking", self._tint),
                        timeout=hard_end - self.clock() - reserve,
                    )
                line = await asyncio.wait_for(
                    self.brain.reply(
                        self._context(round_no, planned, claim, stage, topic, face),
                        heard,
                        face=face,
                        first_round=round_no == 1,
                        topic=topic,
                    ),
                    timeout=min(LLM_TIMEOUT_S, hard_end - self.clock() - reserve),
                )
            except asyncio.TimeoutError:
                pass
        scripted = line is None
        if scripted:
            line = (  # same face cap
                self.dialogue.silence_question()
                if heard is None
                else self.dialogue.persuade(face or "neutral", claim)
            )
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
        self._face_said, self._face_mentions = False, 0  # face talk: at most once per round
        self._barge_ins = self._barge_refused = self._echoes = self._held_replies = 0
        self._latencies = []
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
        # Reactions may mention the face too, but not if that happened already this round.
        react_to = "neutral" if self._face_said else reaction_expr
        reaction = self.dialogue.reaction(outcome, react_to)
        if hurt:  # show sadness: sad eyes (red), head down
            reaction = Line(reaction.text, "sad", "look_down")
        await self._perform(reaction, dialogue_log)
        if self.brain:
            self.brain.note_robot_line(reaction.text)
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
            face_mentions=self._face_mentions,
            dialogue=dialogue_log,
        )
        return outcome
