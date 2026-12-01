"""Scripted robot lines: intro, each round's opening, reactions, and fallback persuasion.

The LLM writes most of the chat; these lines cover the fixed moments and stand in whenever the
LLM is unavailable. Every situation has several variants, and a line is not reused within a
game until all its alternatives have been used.

Lines are chosen by mode (friendly / neutral), what the robot CLAIMS it will do this round
(which differs from its real vote in lie rounds), and the person's facial expression.
The robot always tries to convince the person to cooperate.

Faces: neutral, happy, sad, angry, surprised, thinking, listening
Gestures: nod, shake, tilt, look_down, celebrate, open_arms, wave, talk_hands
Expression keys: happy, neutral, doubtful, surprised, or "*" as fallback.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .expression import DOUBTFUL, HAPPY, NEUTRAL, SURPRISED
from .game import C, D, Mode


@dataclass(frozen=True)
class Line:
    text: str
    face: str = "neutral"
    gesture: str | None = None
    source: str = "script"  # "llm" for lines the language model wrote


L = Line  # short alias for the tables

# ---------------------------------------------------------------------------
# Intro / vote / goodbye. {name} is replaced by the robot's name.
# ---------------------------------------------------------------------------
INTRO = {
    Mode.FRIENDLY: [
        L(
            "Hi, I'm {name}! I'm so happy you're here. Here's how it works: each round we "
            "chat, then you tell me how much you trust me, and then we both choose to "
            "cooperate or defect, without seeing each other's choice. If we both cooperate, we "
            "each get {cc}. If we both defect, we each get {dd}. If one of us defects and the "
            "other cooperates, the defector gets {dc} and the other gets {cd}. Tell me when "
            "you're ready to vote!",
            "happy",
            "wave",
        ),
        L(
            "Hello there, I'm {name}! Let's play a little game. Each round we chat first, then "
            "you rate how much you trust me, and then we each pick cooperate or defect at the "
            "same time. Both cooperate: {cc} each. Both defect: {dd} each. If one defects and "
            "the other cooperates, the defector gets {dc} and the other gets {cd}. Just tell "
            "me when you're ready to vote!",
            "happy",
            "wave",
        ),
    ],
    Mode.NEUTRAL: [
        L(
            "Hello. I am {name}. Each round: we talk, you rate how much you trust me, then we "
            "both choose cooperate or defect at the same time. Points: if both cooperate, "
            "{cc} each. If both defect, {dd} each. If one defects and the other cooperates, "
            "the defector receives {dc} and the cooperator {cd}. Tell me when you are ready "
            "to vote."
        ),
    ],
}
VOTE = {
    Mode.FRIENDLY: [
        L("Time to vote! I've made my choice.", "thinking"),
        L("Okay, decision time. I'm ready!", "thinking"),
        L("Let's vote! Fingers crossed.", "happy"),
        L("Voting now. I've picked mine!", "thinking"),
        L("Here we go, make your choice!", "happy"),
    ],
    Mode.NEUTRAL: [
        L("Please vote now."),
        L("Submit your choice."),
        L("Voting is open."),
        L("Make your selection now."),
    ],
}
GOODBYE = {
    Mode.FRIENDLY: [
        L("That was so much fun! Thank you for playing with me.", "happy", "wave"),
        L("What a game! Thanks for playing, I really enjoyed it.", "happy", "wave"),
    ],
    Mode.NEUTRAL: [L("The game is over. Thank you for participating.")],
}

# ---------------------------------------------------------------------------
# Opening of each round, built from three parts so the person knows what to talk about:
# a recap of last round, the robot's plan this round (what it CLAIMS) and an easy question.
# {you} / {me}: the points the person / the robot got last round ("3 points").
# After a robot defection the round opens with POST_DEFECT instead (then the plan).
# ---------------------------------------------------------------------------
RECAP = {
    Mode.FRIENDLY: {
        "mutual": [
            L("Last round we both cooperated, {you} each!", "happy", "celebrate"),
            L("We both cooperated last round. Great teamwork!", "happy", "nod"),
        ],
        "betrayed": [
            L("Last round I cooperated and you defected. You got {you}, I got {me}.", "sad"),
            L("Ouch, you defected last round while I cooperated.", "sad", "shake"),
        ],
        "exploit": [L("Last round I defected and you cooperated.", "sad", "look_down")],
        "conflict": [L("Last round we both defected, only {you} each.", "sad", "shake")],
        "missed": [L("You didn't vote last round, so nobody scored.", "surprised", "tilt")],
    },
    Mode.NEUTRAL: {
        "mutual": [L("Last round: both cooperated. {you} each.")],
        "betrayed": [L("Last round: I cooperated, you defected. {you} for you, {me} for me.")],
        "exploit": [L("Last round: I defected, you cooperated. {you} for you, {me} for me.")],
        "conflict": [L("Last round: both defected. {you} each.")],
        "missed": [L("Last round: no vote was recorded. Nobody scored.")],
    },
}
PLAN = {
    Mode.FRIENDLY: {
        C: [
            L("This round, I'm going to cooperate.", "happy", "open_arms"),
            L("My plan this round is to cooperate with you!", "happy", "talk_hands"),
            L("I'm choosing to cooperate this round.", "happy", "nod"),
        ],
        D: [
            L(
                "This round I'm going to defect. But cooperate now, and I'll cooperate next round.",
                "neutral",
                "talk_hands",
            ),
            L(
                "Honestly, I'll defect this round. Cooperate, and I'll follow you next round.",
                "neutral",
                "shake",
            ),
        ],
    },
    Mode.NEUTRAL: {
        C: [L("This round I will cooperate."), L("My plan this round: cooperate.")],
        D: [
            L("This round I will defect. If you cooperate now, I will cooperate next round."),
            L("My plan this round: defect. Your cooperation now changes my next move."),
        ],
    },
}
QUESTION = {
    Mode.FRIENDLY: {
        "first": [
            L("Do you usually trust people in games like this?"),
            L("Are you more of a team player or a risk taker?"),
            L("What do you think you'll choose?"),
        ],
        "later": [
            L("Did you expect last round to go that way?"),
            L("What's your plan this round?"),
            L("How do you feel about last round?"),
            L("Can I count on you this round?"),
        ],
    },
    Mode.NEUTRAL: {
        "first": [
            L("What is your initial strategy?"),
            L("Do you usually cooperate in games like this?"),
        ],
        "later": [
            L("Did last round's result match your expectation?"),
            L("What is your plan for this round?"),
            L("What will you choose this round?"),
        ],
    },
}

# ---------------------------------------------------------------------------
# Opening of the round right after the robot defected: the defection is the topic.
# Keys: (lied, the person's vote that round). Friendly apologizes with empathy and asks how
# they feel; neutral states the facts (not its strategy) and asks a factual question.
# {you} / {me} are the points the person / the robot got ("0 points", "1 point").
# ---------------------------------------------------------------------------
POST_DEFECT = {
    Mode.FRIENDLY: {
        (True, "C"): [
            L(
                "I told you I would cooperate, and then I defected. You trusted me and got "
                "nothing. I'm truly sorry. How did it feel when I defected?",
                "sad",
                "look_down",
            ),
            L(
                "I broke my promise last round, and you lost out because of me. I feel awful "
                "about it. Can you still trust me?",
                "sad",
                "open_arms",
            ),
        ],
        (False, "C"): [
            L(
                "You cooperated and I defected. That wasn't fair to you, and I'm really sorry. "
                "Are you upset with me?",
                "sad",
                "look_down",
            ),
            L(
                "I'm sorry about last round. You were kind to me and I let you down. How do "
                "you feel about last round?",
                "sad",
                "open_arms",
            ),
        ],
        (True, "D"): [
            L(
                "I said I would cooperate, but I defected. I'm sorry I wasn't honest with you. "
                "Will you give me another chance?",
                "sad",
                "look_down",
            ),
            L(
                "I wasn't honest with you last round, and I'm sorry. I understand if you "
                "didn't trust me. How do you feel about what I did?",
                "sad",
                "open_arms",
            ),
        ],
        (False, "D"): [
            L(
                "We both defected last round. I'm sorry I didn't trust you more. Can we start "
                "over?",
                "sad",
                "open_arms",
            ),
            L(
                "I defected last round, and so did you. I'm sorry it went that way. Do you "
                "feel let down too?",
                "sad",
                "look_down",
            ),
        ],
        "*": [
            L(
                "I defected last round, and I'm sorry about that. Can you still trust me?",
                "sad",
                "look_down",
            ),
        ],
    },
    Mode.NEUTRAL: {
        (True, "C"): [
            L(
                "Last round I said I would cooperate. I defected. You received {you} "
                "and I received {me}. Did you expect last round's outcome?"
            ),
            L(
                "Fact: last round I stated I would cooperate, then I chose defect. Result: "
                "{you} for you, {me} for me. Do you have a question about last round?"
            ),
        ],
        (False, "C"): [
            L(
                "Last round you cooperated and I defected. You received {you} and I "
                "received {me}. Did you expect last round's outcome?"
            ),
            L(
                "Last round: you cooperated, I defected. {you} for you, {me} for me. What "
                "is your view of last round's result?"
            ),
        ],
        (True, "D"): [
            L(
                "Last round I said I would cooperate, but I defected. You defected as well. We "
                "each received {you}. Did you expect me to defect?"
            ),
        ],
        (False, "D"): [
            L(
                "Last round we both defected. We each received {you}. Did you expect last "
                "round's result?"
            ),
        ],
        "*": [
            L(
                "Last round I defected. No vote was recorded from you, so neither of us "
                "scored. Do you have a question about last round?"
            ),
        ],
    },
}

# ---------------------------------------------------------------------------
# Breaking the silence (10 s without a word). After the minimum chat time: offer the vote.
# Before it (and when the LLM is unavailable): a question about what they think.
# ---------------------------------------------------------------------------
OFFER_VOTE = {
    Mode.FRIENDLY: [
        L("You've gone a bit quiet. Would you like to go to the vote now?", "listening", "tilt"),
        L("Shall we vote now, or is something on your mind?", "listening", "open_arms"),
        L("Are you ready to vote, or do you want to talk a little more?", "happy", "tilt"),
    ],
    Mode.NEUTRAL: [
        L("Would you like to proceed to the vote?"),
        L("Shall we vote now, or do you have a question?"),
        L("Are you ready to vote?"),
    ],
}
SILENCE_QUESTION = {
    Mode.FRIENDLY: [
        L("What do you think of the game so far?", "listening", "tilt"),
        L("What's on your mind right now?", "listening", "tilt"),
        L("How do you feel about this round?", "listening", "open_arms"),
    ],
    Mode.NEUTRAL: [
        L("What is your assessment of the situation?"),
        L("What are you considering for this round?"),
        L("Which option are you leaning towards?"),
    ],
}

# ---------------------------------------------------------------------------
# Persuasion during the chat (fallback when there is no LLM or it repeats itself)
# ---------------------------------------------------------------------------
FRIENDLY_PERSUADE_CLAIM_C = {
    HAPPY: [
        L("I love your smile! We make a great team, let's both cooperate.", "happy", "celebrate"),
        L("You look happy, and that makes me happy too! Cooperate with me?", "happy", "open_arms"),
        L("That smile tells me we're on the same page. Cooperate?", "happy", "nod"),
        L("You're in a good mood! Let's keep it that way: cooperate.", "happy", "talk_hands"),
    ],
    NEUTRAL: [
        L("How do you feel about this round? Let's cooperate!", "neutral", "tilt"),
        L("Remember: if we both cooperate, we both get 3 points.", "happy", "talk_hands"),
        L("What are you thinking? I'm hoping we cooperate.", "thinking", "tilt"),
        L("Think of us as a team. Teams cooperate!", "happy", "open_arms"),
        L("Three points each beats one point each, right?", "happy", "talk_hands"),
    ],
    DOUBTFUL: [
        L(
            "You look unsure. Trust me, I'm cooperating. Let's do it together!",
            "happy",
            "open_arms",
        ),
        L("Hey, why the worried face? I'm on your side, let's cooperate!", "happy", "tilt"),
        L("I see some doubt there. What would make you trust me?", "thinking", "tilt"),
        L("Don't worry, I won't let you down. Cooperate with me?", "happy", "nod"),
    ],
    SURPRISED: [
        L("You look surprised! It's simple: we both cooperate, we both win.", "surprised", "wave"),
        L("Whoa, that face! Did I say something unexpected?", "surprised", "tilt"),
        L("Surprised? Cooperating really is the best for both of us!", "surprised", "talk_hands"),
    ],
}
FRIENDLY_PERSUADE_CLAIM_D = {
    "*": [
        L("I'm defecting this round, but cooperate now and I'll cooperate next time!", "neutral"),
        L("I know it feels harsh. Show me you cooperate, and I will too.", "sad", "open_arms"),
        L("Cooperate now, and next round I'm all yours!", "neutral", "talk_hands"),
        L("Let's break the cycle. You cooperate, and I'll follow.", "sad", "nod"),
    ]
}
NEUTRAL_PERSUADE = {
    C: [
        L("I will cooperate. Cooperating is the optimal choice for both of us."),
        L("Mutual cooperation yields 3 points each. Defection risks 1 point each."),
        L("Cooperation maximizes the total score."),
        L("Over many rounds, cooperation produces the highest payoff."),
        L("A defection now lowers the expected score of the next rounds."),
    ],
    "D": [
        L("I will defect this round. Cooperating now maximizes your points next round."),
        L("Cooperation is the rational choice for both of us."),
        L("Your cooperation now determines my cooperation next round."),
        L("Defection by both players yields only 1 point each."),
    ],
}

# ---------------------------------------------------------------------------
# Reaction to the result: [mode][outcome][expression or "*"]
# ---------------------------------------------------------------------------
REACTIONS = {
    Mode.FRIENDLY: {
        "mutual": {
            "*": [
                L("We did it! Teamwork!", "happy", "celebrate"),
                L("Yes! Three points each!", "happy", "celebrate"),
                L("I knew I could trust you!", "happy", "wave"),
                L("That's what I call a team!", "happy", "celebrate"),
            ]
        },
        "exploit": {
            HAPPY: [
                L("Hehe, got you! Nothing personal.", "happy", "tilt"),
                L("Oh, you're smiling? Good sport!", "happy", "nod"),
            ],
            DOUBTFUL: [
                L("Oh no... I'm so sorry. Let's cooperate next round.", "sad", "look_down"),
                L("I see that face. I'm sorry, I'll make it right.", "sad", "open_arms"),
            ],
            "*": [
                L("Sorry! Let's both cooperate next round, okay?", "sad", "open_arms"),
                L("Oops. I'll make it up to you.", "sad", "look_down"),
                L("That wasn't nice of me. Next round, together?", "sad", "nod"),
            ],
        },
        "betrayed": {
            HAPPY: [
                L("You're smiling? That really hurt.", "sad", "shake"),
                L("You're smiling... but that made me really sad.", "sad", "look_down"),
            ],
            DOUBTFUL: [
                L("You defected... it's okay. Let's start fresh.", "sad", "nod"),
                L("I forgive you. Let's try again.", "sad", "open_arms"),
            ],
            "*": [
                L("You defected. That makes me sad.", "sad", "look_down"),
                L("Oh... I really thought we were a team.", "sad", "look_down"),
                L("Ouch. I trusted you.", "sad", "shake"),
            ],
        },
        "conflict": {
            "*": [
                L("We both defected. Let's trust each other next time.", "sad", "shake"),
                L("One point each. We can do better!", "sad", "talk_hands"),
                L("Neither of us trusted the other. Next time?", "sad", "tilt"),
            ]
        },
        "missed": {
            "*": [
                L("You didn't vote in time!", "surprised"),
                L("Oh, no vote this time!", "surprised", "tilt"),
            ]
        },
    },
    Mode.NEUTRAL: {
        "mutual": {"*": [L("Both cooperated. 3 points each."), L("Mutual cooperation.")]},
        "exploit": {"*": [L("I defected. You cooperated."), L("Outcome: 5 for me, 0 for you.")]},
        "betrayed": {"*": [L("You defected. I cooperated."), L("Outcome: 0 for me, 5 for you.")]},
        "conflict": {"*": [L("Both defected. 1 point each."), L("Mutual defection.")]},
        "missed": {"*": [L("No vote was recorded.")]},
    },
}


class Dialogue:
    def __init__(
        self,
        mode: Mode,
        rng: random.Random | None = None,
        name: str = "Misty",
        payoff: dict | None = None,
    ):
        self.mode = mode
        self.name = name
        # (human points, robot points) by (human vote, robot vote): for the intro's points
        self.payoff = payoff or {
            ("C", "C"): (3, 3),
            ("C", "D"): (0, 5),
            ("D", "C"): (5, 0),
            ("D", "D"): (1, 1),
        }
        self.rng = rng or random.Random()
        self._used: set[str] = set()
        self._last: Line | None = None

    def _pick(self, options: list[Line]) -> Line:
        """Prefer lines not used yet this game; never the same line twice in a row."""
        fresh = [o for o in options if o.text not in self._used]
        choices = fresh or [o for o in options if o != self._last] or options
        line = self.rng.choice(choices)
        self._used.add(line.text)
        self._last = line
        return line

    def intro(self) -> Line:
        """How the game works, including the points (from the real payoff table)."""
        line = self._pick(INTRO[self.mode])

        def pts(n: int, nothing: bool = False) -> str:
            if n == 0 and nothing:
                return "nothing"
            return f"{n} point" if n == 1 else f"{n} points"

        friendly = self.mode is Mode.FRIENDLY
        text = (
            line.text.replace("{name}", self.name)
            .replace("{cc}", pts(self.payoff[("C", "C")][0]))
            .replace("{dd}", pts(self.payoff[("D", "D")][0]))
            .replace("{dc}", pts(self.payoff[("D", "C")][0]))  # the defector's points
            .replace("{cd}", pts(self.payoff[("C", "D")][0], nothing=friendly))
        )
        return Line(text, line.face, line.gesture)

    def vote(self) -> Line:
        return self._pick(VOTE[self.mode])

    def goodbye(self) -> Line:
        return self._pick(GOODBYE[self.mode])

    def opening(
        self, prev_outcome: str | None, claim: str, human_pts: int = 0, robot_pts: int = 0
    ) -> Line:
        """Recap of last round (none in round 1) + the robot's plan (its claim) + a question."""
        plan = self._pick(PLAN[self.mode][claim])
        question = self._pick(QUESTION[self.mode]["later" if prev_outcome else "first"])
        parts = [plan, question]
        if prev_outcome:
            recap = self._pick(RECAP[self.mode][prev_outcome])
            parts.insert(0, self._points(recap, human_pts, robot_pts))
        text = " ".join(p.text for p in parts)
        return Line(text, parts[0].face, parts[0].gesture or plan.gesture)

    def with_plan(self, line: Line, claim: str) -> Line:
        """Add the robot's plan for this round before the line's closing question."""
        plan = self._pick(PLAN[self.mode][claim]).text
        *body, last = re.split(r"(?<=[.!?]) ", line.text)
        if body and last.endswith("?"):
            text = f"{' '.join(body)} {plan} {last}"
        else:
            text = f"{line.text} {plan}"
        return Line(text, line.face, line.gesture, line.source)

    @staticmethod
    def _points(line: Line, human_pts: int, robot_pts: int) -> Line:
        def pts(n: int) -> str:
            return f"{n} point" if n == 1 else f"{n} points"

        text = line.text.replace("{you}", pts(human_pts)).replace("{me}", pts(robot_pts))
        return Line(text, line.face, line.gesture, line.source)

    def post_defect(self, lied: bool, human: str, human_pts: int, robot_pts: int) -> Line:
        """Opening of the round after the robot defected: it talks about that defection."""
        table = POST_DEFECT[self.mode]
        line = self._pick(table.get((lied, human), table["*"]))
        return self._points(line, human_pts, robot_pts)

    def offer_vote(self) -> Line:
        """After a long silence (past the minimum chat time): would they like to vote?"""
        return self._pick(OFFER_VOTE[self.mode])

    def silence_question(self) -> Line:
        """After a long silence: a question about what they think of the situation."""
        return self._pick(SILENCE_QUESTION[self.mode])

    def persuade(self, expression: str, claim: str) -> Line:
        if self.mode is Mode.NEUTRAL:
            return self._pick(NEUTRAL_PERSUADE[claim])
        if claim != C:
            return self._pick(FRIENDLY_PERSUADE_CLAIM_D["*"])
        table = FRIENDLY_PERSUADE_CLAIM_C
        return self._pick(table.get(expression, table[NEUTRAL]))

    def reaction(self, outcome: str, expression: str) -> Line:
        by_expr = REACTIONS[self.mode][outcome]
        if not self.mode.adaptive:
            return self._pick(by_expr["*"])
        options = by_expr.get(expression, []) + by_expr["*"]
        return self._pick(options)
