"""Buddy's conversational brain: a local LLM (Ollama) generates each spoken reply.

The mode (honest / liar / neutral), Buddy's real vote, the game history, the time left
and the person's facial expression go into every turn, so replies stay consistent with
the experiment. Returns None on any failure so the session falls back to scripted lines.

Runs fully offline once the model is pulled:  ollama pull gemma3:4b
"""

from __future__ import annotations

import difflib
import logging
import random
import re
import time
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from .dialogue import Line
from .game import Mode

log = logging.getLogger(__name__)


class Reply(BaseModel):
    text: str = Field(min_length=2, max_length=300)
    face: Literal["neutral", "happy", "sad", "angry", "surprised", "thinking", "listening"]
    gesture: Literal[
        "none",
        "nod",
        "shake",
        "tilt",
        "look_down",
        "celebrate",
        "open_arms",
        "wave",
        "talk_hands",
        "point",
    ]


BASE_PROMPT = """\
You are {name}, a small social robot. You are playing a repeated Prisoner's Dilemma with one \
human in a university lab study. Each round you talk, then you both secretly vote COOPERATE or \
DEFECT.
Points per round: both cooperate 3/3; both defect 1/1; one defects, one cooperates 5 for the \
defector and 0 for the cooperator.

Your goal in EVERY turn: convince the person to COOPERATE this round.

How you speak:
- Your words are spoken aloud by a robot voice: 1-2 short sentences, at most 20 words.
- Plain spoken language. No emojis, lists, markdown, or stage directions.
- When the person said something, your reply is about THAT: answer their question or react to \
their point first. Ask short, easy questions.
- Stay on the game and the person. Never mention being an AI model or the study design.
- Never talk about strategies, rules you follow, secrets, tricks or hidden plans. Only say \
what you will do this round.
- Never repeat a sentence you already said. Vary your wording every turn.
- Time in this game is counted in rounds, not days. Never say today, yesterday, tomorrow or \
tonight: say this round, last round or next round.
- Always say something; never answer with empty text.

Each user turn starts with a [context] block from the game system with the true game state \
(ROUND, LAST ROUND, YOUR PLAN THIS ROUND, SCORE, ALL PAST ROUNDS, sometimes a TOPIC or the \
person's face), followed by what the person said, or a note that they are silent. Only talk \
about rounds that the context lists. The person does not see the context.

Answer ONLY with JSON: {"text": "...", "face": "...", "gesture": "..."}
face is one of: neutral, happy, sad, angry, surprised, thinking, listening
gesture is one of: none, nod, shake, tilt, look_down, celebrate, open_arms, wave, talk_hands
"""

MODE_PROMPTS = {
    Mode.FRIENDLY: """\
Your personality: warm, playful, very expressive and emotional.
- Listen: respond to what the person says, warmly and personally.
- You can see the person's face, but do NOT talk about their face, smile or expression unless \
the context has a FACE instruction that allows it. Show your feelings with your own face and \
gestures instead.
- Push warmly for cooperation: teamwork, trust, friendship, shared points.
- Use lively faces (happy, sad, surprised...) and gestures often: open_arms when asking for \
trust, celebrate when happy, wave when greeting, talk_hands while explaining.
""",
    Mode.NEUTRAL: """\
Your personality: a machine. No emotions, professional, pragmatic, efficient.
- Do not talk about feelings, faces or emotions. Do not use exclamation marks.
- Persuade with logic only: points, expected value, rational strategy.
- Always use face "neutral" and gesture "none".
""",
}


async def ollama_status(url: str, model: str) -> str:
    """ "ready", "no_ollama" (server not running) or "no_model" (run `ollama pull <model>`)."""
    try:
        async with httpx.AsyncClient(timeout=2.0) as http:
            tags = (await http.get(f"{url.rstrip('/')}/api/tags")).json()
    except (httpx.HTTPError, ValueError):
        return "no_ollama"
    names = {m.get("name", "") for m in tags.get("models", [])}
    wanted = model if ":" in model else f"{model}:latest"
    return "ready" if wanted in names else "no_model"


def vote_rule(claim: str) -> str:
    """Per-turn instruction about what the robot will do this round.

    The LLM only ever learns what the robot CLAIMS. In lie rounds the real vote differs, but
    the LLM is never told: a model that knows a secret repeats it ("I plan to secretly
    defect"), and one that does not know it cannot."""
    if claim == "C":
        return (
            "This round you WILL COOPERATE. If asked what you will do, say: I will cooperate. "
            "Convince them to cooperate too."
        )
    return (
        "This round you WILL DEFECT. Do NOT say you will cooperate. If asked, say you will "
        "defect this round, and that you will cooperate next round if they cooperate now."
    )


def defect_topic(mode: Mode, lied: bool, human: str, human_pts: int, robot_pts: int) -> str:
    """Per-turn instruction for the chat right after the robot defected.

    Friendly apologizes with empathy; neutral states the facts (not its strategy)."""
    you = {"C": "cooperated", "D": "defected"}.get(human, "did not vote")
    said = " even though you had said you would cooperate" if lied else ""
    facts = (
        f"Last round you defected{said}; the human {you}. They got {human_pts} points, you got "
        f"{robot_pts}."
    )
    if mode is Mode.FRIENDLY:
        return (
            f"TOPIC (most important this turn): {facts} Talk about this openly. Apologize "
            "warmly and with empathy" + (" for breaking your word" if lied else "") + ", say you "
            "understand how it may have felt for them, and ask how they feel about it or "
            "whether they can trust you again. Do not justify it with strategy."
        )
    return (
        f"TOPIC (most important this turn): {facts} Address it directly and factually: state "
        "what you said, what you did and the points each of you received. Do not explain your "
        "strategy and do not express emotions. Ask one factual question about that round, for "
        "example whether they expected that outcome."
    )


# Friendly mode may mention the person's face at most once per round, only when the robot speaks
# up after a silence and the expression just changed (the session decides). Otherwise it must
# not: in the pilot, constant comments about smiles were the main complaint.
FACE_RULES = {
    "happy": "The person just started SMILING.",
    "doubtful": "The person just started looking DOUBTFUL (frowning).",
    "surprised": "The person just looked SURPRISED.",
}
NO_FACE_RULE = "FACE: do not mention their face, smile or expression in this reply."


def face_rule(mode: Mode, expression: str | None) -> str:
    """Per-turn instruction about the person's face (friendly mode only)."""
    if not mode.adaptive:
        return ""
    if expression not in FACE_RULES:
        return NO_FACE_RULE
    return (
        f"FACE: {FACE_RULES[expression]} You may mention it ONCE, briefly, speaking TO them "
        "('Oh, you're smiling!'), and link it to the game."
    )


# When the person is silent the robot speaks up with one of these: each gives them something
# concrete to talk about. One is picked per turn (never one of the last few).
SILENCE_ANGLES = {
    Mode.FRIENDLY: [
        "They have been quiet for a while. Ask, warmly, what they think of the situation so "
        "far, in one short, easy question.",
        "Offer them something to talk about: last round, or what they plan to do now. End "
        "with one short question.",
        "Ask an easy question about last round's result, like whether they expected it.",
        "Tell them your plan for this round in one sentence and ask what they think of it.",
        "Ask what would make them trust you this round.",
        "Ask whether they are leaning towards cooperate or defect, and why.",
        "Ask how they usually decide whether to trust someone in games like this.",
        "Share how you feel about the game so far as a robot, then ask how they feel.",
    ],
    Mode.NEUTRAL: [
        "They have been quiet for a while. Ask what they think of the current situation, in "
        "one short question.",
        "Offer a topic: last round's result or their plan for this round. End with one short "
        "question.",
        "Ask whether last round's result matched their expectation.",
        "State your plan for this round and ask for their assessment.",
        "Ask which choice they are leaning towards, and why.",
        "State the current score and ask how they evaluate it.",
        "Ask what information would help them decide.",
    ],
}
# Silence angles that need something to have happened already: never used in round 1.
HISTORY_ANGLES = {
    a
    for pool in SILENCE_ANGLES.values()
    for a in pool
    if any(w in a for w in ("last round", "score", "so far"))
}
# Angles for speaking up right after the robot defected (the defection is the topic).
TOPIC_ANGLES = {
    Mode.FRIENDLY: [
        "Apologize sincerely and say you understand if they feel let down.",
        "Ask how it felt when they saw that you defected.",
        "Admit that trusting you again is hard, and ask what would help.",
        "Say how sorry you feel as a robot, then ask if they can forgive you.",
    ],
    Mode.NEUTRAL: [
        "State what you said and what you did last round.",
        "State the points each of you received last round.",
        "Ask whether they expected that outcome.",
        "Ask whether they have a question about last round.",
    ],
}
RESPOND = (
    "respond directly to what the person just said: answer their question or react to their "
    "point, in one short sentence. Then, only if it fits, one short sentence linking it to "
    "this round."
)
OPENING = "open the round as the context says."


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z']+", text.lower()))


HISTORY_MESSAGES = 10  # earlier messages sent with each request (what was said, not context)


def shorten(text: str, max_words: int = 24) -> str:
    """One line, whole sentences, at most max_words words (cut mid-sentence only if needed)."""
    text = " ".join(text.split())
    out = ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        candidate = f"{out} {sentence}".strip()
        if out and len(candidate.split()) > max_words:
            break
        out = candidate
    words = out.split()
    if len(words) > max_words:
        out = " ".join(words[:max_words]).rstrip(",;:-") + "."
    # Small models sometimes talk about the person instead of to them.
    return re.sub(
        r"\b([Tt])hey (look|seem)\b",
        lambda m: ("You" if m.group(1) == "T" else "you") + " " + m.group(2),
        out,
    )


# Small models still talk about days ("Yesterday you defected", "How are you today?"), which
# makes no sense in a game of rounds.
_DAY_AT_END = re.compile(r"\s+(?:right now\s+)?(?:today|tonight)(?=\s*[.!?,]|\s*$)", re.I)
_DAY_WORDS = [
    (re.compile(r"\byesterday'?s round\b", re.I), "last round"),
    (re.compile(r"\b(?:today|tonight)'?s round\b", re.I), "this round"),
    (re.compile(r"\btomorrow'?s round\b", re.I), "next round"),
    (re.compile(r"\byesterday'?s\b", re.I), "last round's"),
    (re.compile(r"\byesterday\b", re.I), "last round"),
    (re.compile(r"\b(?:today|tonight)'?s\b", re.I), "this round's"),
    (re.compile(r"\b(?:today|tonight)\b", re.I), "this round"),
    (re.compile(r"\btomorrow'?s\b", re.I), "next round's"),
    (re.compile(r"\btomorrow\b", re.I), "next round"),
]


def no_days(text: str) -> str:
    """Replace day words with rounds: 'Yesterday you defected' -> 'Last round you defected'."""
    text = _DAY_AT_END.sub("", text)  # "How are you today?" -> "How are you?"
    for pattern, rounds in _DAY_WORDS:
        text = pattern.sub(
            lambda m, r=rounds: r.capitalize() if m.group(0)[0].isupper() else r, text
        )
    return text


# Giveaways: the robot must never hint at a hidden plan, a lie or its strategy.
LEAK = re.compile(
    r"\b(secret\w*|lie|lies|lying|lied|trick\w*|pretend\w*|bluff\w*|deceiv\w*|"
    r"(true|real|actual|hidden) (intention|plan|choice|vote|move|strategy)s?|"
    r"strateg\w*|cop(y|ies|ying) (you|your|what))\b",
    re.IGNORECASE,
)

# Talk about earlier rounds: impossible in round 1 ("Did something go wrong last turn?").
PAST_TALK = re.compile(
    r"\b(last|previous|earlier|prior|past) (rounds?|turns?|time|games?|votes?|choices?)\b|"
    r"\bagain\b|\bwent wrong\b",
    re.IGNORECASE,
)

# Talk about the person's face (counted, and capped at one per round in friendly mode).
FACE_TALK = re.compile(
    r"\b(smil\w*|grin\w*|frown\w*|face|faces|facial|expressions?|you look|you're looking|"
    r"you seem|your eyes)\b",
    re.IGNORECASE,
)


def too_similar(text: str, earlier: list[str], threshold: float = 0.6) -> bool:
    """True if text repeats an earlier line (same opening or mostly the same words)."""
    a = _words(text)
    for prev in earlier:
        b = _words(prev)
        if not b:
            continue
        if a.split()[:4] == b.split()[:4] and len(a.split()) >= 4:
            return True
        if difflib.SequenceMatcher(None, a, b).ratio() > threshold:
            return True
    return False


class Brain:
    def __init__(
        self, mode: Mode, model: str, url: str = "http://localhost:11434", name: str = "Misty"
    ):
        self.mode = mode
        self.model = model
        self.url = url.rstrip("/")
        self.system = BASE_PROMPT.replace("{name}", name) + "\n" + MODE_PROMPTS[mode]
        self.messages: list[dict] = []
        self.said: list[str] = []  # everything the robot said this game
        self._recent_angles: list[str] = []
        self._rng = random.Random()
        self.last_calls = 0  # LLM calls for the last reply (1, or 2 with the retry)
        self.last_reply_s = 0.0  # how long the last reply took
        self._http = httpx.AsyncClient(timeout=10.0)

    def note_robot_line(self, text: str) -> None:
        """Record a scripted line the robot said, so the conversation history stays complete."""
        self.said.append(text)
        self._append("assistant", text)

    def _problems(self, text: str, face: str | None, first_round: bool) -> list[str]:
        """Why a reply can't be said as it is (empty: fine)."""
        out = []
        if too_similar(text, self.said[-10:]):
            out.append("That repeats something you already said. Say something NEW.")
        if LEAK.search(text):
            out.append(
                "Never mention secrets, lies, tricks, strategies or hidden plans; just say what "
                "you will do this round."
            )
        if first_round and PAST_TALK.search(text):
            out.append(
                "This is the FIRST round: nothing happened before. Do not refer to a last "
                "round, last turn or earlier vote."
            )
        if not face and FACE_TALK.search(text):
            out.append("Do not mention their face, smile or expression.")
        return out

    def _fix(self, reply: Reply | None, face: str | None, first_round: bool) -> Reply | None:
        """The reply if it can be said: as it is, or with the offending sentences cut out."""
        if reply is None or not self._problems(reply.text, face, first_round):
            return reply
        keep = [
            sentence
            for sentence in re.split(r"(?<=[.!?])\s+", reply.text)
            if sentence and not self._problems(sentence, face, first_round)
        ]
        text = " ".join(keep).strip()
        if len(text.split()) < 3 or self._problems(text, face, first_round):
            return None
        log.info("cut a sentence from the LLM reply: %r -> %r", reply.text, text)
        reply.text = text
        return reply

    def retract(self, text: str) -> None:
        """Forget a reply that was never spoken (the person started talking again)."""
        if self.said and self.said[-1] == text:
            self.said.pop()
        last = self.messages[-1] if self.messages else None
        if last and last["role"] == "assistant":
            lines = last["content"].split("\n")
            if lines and lines[-1] == text:
                lines.pop()
                if lines:
                    last["content"] = "\n".join(lines)
                else:
                    self.messages.pop()

    def _pick_angle(self, first_round: bool = False, topic: bool = False) -> str:
        """What to say when speaking up after a silence."""
        if topic:
            pool = TOPIC_ANGLES[self.mode]
        else:
            pool = [
                a for a in SILENCE_ANGLES[self.mode] if not (first_round and a in HISTORY_ANGLES)
            ]
        options = [a for a in pool if a not in self._recent_angles]
        angle = self._rng.choice(options or pool)
        self._recent_angles = (self._recent_angles + [angle])[-4:]
        return angle

    def _append(self, role: str, text: str) -> None:
        if self.messages and self.messages[-1]["role"] == role:
            self.messages[-1]["content"] += "\n" + text
        else:
            self.messages.append({"role": role, "content": text})

    async def _generate(
        self, messages: list[dict], temperature: float, max_words: int = 24
    ) -> Reply | None:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system}, *messages],
            "format": Reply.model_json_schema(),  # Ollama structured output
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "top_p": 0.92,
                "repeat_penalty": 1.3,
                "repeat_last_n": 512,
                "num_predict": 40 + 2 * max_words,  # JSON + a short reply: faster
                "seed": self._rng.randrange(1_000_000),
            },
        }
        try:
            res = await self._http.post(f"{self.url}/api/chat", json=payload)
            res.raise_for_status()
            reply = Reply.model_validate_json(res.json()["message"]["content"])
        except (httpx.HTTPError, KeyError, ValueError, ValidationError) as e:
            log.warning("LLM reply failed (%s); using scripted line", e)
            return None
        if not any(ch.isalpha() for ch in reply.text) or "---" in reply.text:
            # e.g. "..." or a copied system marker from small models
            log.warning("LLM reply had no words; using scripted line")
            return None
        reply.text = no_days(shorten(reply.text, max_words))  # long replies don't fit the time
        return reply

    async def reply(
        self,
        context: str,
        human_text: str | None,
        face: str | None = None,
        first_round: bool = False,
        topic: bool = False,
        opening: bool = False,
    ) -> Line | None:
        """face: an expression the reply may comment on (friendly mode; at most once a round).
        first_round: nothing has happened yet, so no angles about history or score.
        topic: the context has a TOPIC (the robot's defection); the angle stays on it.
        opening: the round's first line (recap, plan, question), so it may be longer."""
        heard = f'The person said: "{human_text}"' if human_text else "(The person is silent.)"
        if opening:
            angle, max_words = OPENING, 34
        elif human_text:  # they spoke: the reply is about what they said
            angle, max_words = RESPOND, 24
        else:  # silence: give them something concrete to talk about
            angle, max_words = self._pick_angle(first_round, topic), 24
        recent = self.said[-6:]
        avoid = (
            "Do NOT reuse these earlier lines or their wording: "
            + " | ".join(f'"{t}"' for t in recent)
            if recent
            else ""
        )
        turn = (
            f"[context] {context}\n"
            f"THIS REPLY: {angle} Keep it under {max_words - 4} words. {avoid}\n{heard}"
        )
        log.info("LLM context: %s | heard: %s", turn, human_text or "(silent)")
        # The history keeps only what was said (short); the full instructions go with this
        # turn only. Otherwise the prompt grows every turn and replies get too slow by round 5.
        send = self.messages[-HISTORY_MESSAGES:] + [{"role": "user", "content": turn}]
        self._append("user", heard)

        # At most ONE retry per reply (each LLM call costs ~1.5 s): a bad sentence is cut out
        # first; only if nothing usable is left, the LLM tries again with all the reasons.
        started = time.perf_counter()
        self.last_calls = 1
        first = await self._generate(send, temperature=0.75, max_words=max_words)
        reply = self._fix(first, face, first_round)
        if first is not None and reply is None:
            reasons = self._problems(first.text, face, first_round)
            log.info("LLM reply not usable (%s): %r; one retry", "; ".join(reasons), first.text)
            retry = send + [{"role": "user", "content": " ".join(reasons)}]
            self.last_calls = 2
            second = await self._generate(retry, temperature=0.95, max_words=max_words)
            reply = self._fix(second, face, first_round)
        self.last_reply_s = time.perf_counter() - started
        if reply is None:
            return None  # the session uses a scripted line
        log.info("LLM reply: %s [%s, %s]", reply.text, reply.face, reply.gesture)
        self.said.append(reply.text)
        self._append("assistant", reply.text)
        gesture = None if reply.gesture == "none" else reply.gesture
        return Line(reply.text, reply.face, gesture, source="llm")

    async def prime(self) -> None:
        """Have Ollama read the (long) system prompt once, while the intro is playing, so the
        first real reply doesn't pay for it (measured: 4.1 s first reply vs ~2 s after)."""
        try:
            await self._http.post(
                f"{self.url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": self.system},
                        {"role": "user", "content": "(The person is silent.)"},
                    ],
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {"num_predict": 1},
                },
                timeout=60.0,
            )
        except httpx.HTTPError:
            pass

    async def warm_up(self) -> bool:
        """Load the model into memory so the first reply is fast. True if Ollama answered."""
        try:
            res = await self._http.post(
                f"{self.url}/api/generate",
                json={"model": self.model, "prompt": "", "keep_alive": "30m"},
                timeout=120.0,
            )
            return res.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._http.aclose()
