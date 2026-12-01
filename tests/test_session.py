import asyncio
import csv
import random

import pytest

from pd_hri.config import Config
from pd_hri.expression import ExpressionTracker
from pd_hri.game import C, D, Mode
from pd_hri.robot import Robot


class RecordingRobot(Robot):
    def __init__(self):
        self.calls = []

    async def say(self, text):
        self.calls.append(("say", text))

    async def face(self, mood, tint=None):
        self.calls.append(("face", mood, tint))

    async def gesture(self, name):
        self.calls.append(("gesture", name))

    async def led(self, color):
        self.calls.append(("led", color))


@pytest.fixture(autouse=True)
def quick_speech(monkeypatch):
    """Robot lines take 10 ms here (tests can set their own)."""
    monkeypatch.setattr("pd_hri.session.speech_seconds", lambda _: 0.01)


def fast_config(tmp_path, rounds=3, **kw):
    timing = dict(
        first_chat_min_s=0.05,
        first_chat_max_s=0.3,
        chat_min_s=0.05,
        chat_max_s=0.3,
        silence_nudge_s=0.02,
        vote_s=0.2,
        trust_max_s=0.05,  # nobody answers the trust question unless a test does
        result_s=0.01,
        min_turn_s=0.0,
    )
    return Config(rounds=rounds, data_dir=tmp_path, **(timing | kw))


def run_session(tmp_path, mode, human_votes, trust=None, **cfg_kw):
    """Play a game; trust: the 1-7 answers per round (None: no answers)."""
    from pd_hri.session import Session

    cfg = fast_config(tmp_path, rounds=len(human_votes), **cfg_kw)
    if trust:
        cfg.trust_max_s = 2.0
    robot = RecordingRobot()
    states = []
    votes = iter(human_votes)
    answers = iter(trust or [])
    holder = {}

    async def broadcast(msg):
        states.append(msg)
        if msg.get("phase") == "trust" and trust:
            asyncio.get_running_loop().call_later(0.02, holder["s"].submit_trust, next(answers))
        if msg.get("phase") == "vote":
            v = next(votes)
            if v:
                asyncio.get_running_loop().call_soon(holder["s"].submit_vote, v)

    async def main():
        tracker = ExpressionTracker()
        tracker.add("doubtful")
        s = Session(cfg, mode, "P01", robot, broadcast, tracker, rng=random.Random(0))
        holder["s"] = s
        await s.run()
        return s

    session = asyncio.run(main())
    rows = list(csv.DictReader(session.logger.path.open()))
    return session, robot, states, rows


def test_full_game_strategy_lies_and_log(tmp_path):
    human = [C, C, D, C, C, D, C, None]
    session, robot, states, rows = run_session(tmp_path, Mode.FRIENDLY, human)
    assert len(rows) == 8
    # C D C C, then copycat of the human's previous vote
    assert [r["robot_vote"] for r in rows] == [C, D, C, C, C, C, D, C]
    # lie rounds 2, 5, 7: in each, a defection is announced as cooperation
    # lies only where it defects in a lie round: round 2 (D) and 7 (D); round 5 cooperates
    assert [r["lied"] for r in rows] == ["0", "1", "0", "0", "0", "0", "1", "0"]
    assert rows[6]["robot_claim"] == C and rows[6]["robot_vote"] == D
    assert rows[1]["robot_claim"] == C and rows[1]["robot_vote"] == D
    assert states[-1]["phase"] == "end"


def test_red_eyes_and_sadness_only_when_betrayed_in_friendly_mode(tmp_path):
    # round 1: robot C, person D -> betrayed: red eyes + sad at the reveal
    _, robot, _, _ = run_session(tmp_path, Mode.FRIENDLY, [D])
    faces = [c for c in robot.calls if c[0] == "face"]
    assert ("face", "sad", "red") in faces
    assert ("gesture", "look_down") in robot.calls
    assert faces[0][2] is None  # normal eyes while talking


def test_no_red_eyes_when_lying_or_defecting(tmp_path):
    # round 2 is a lie round where the robot defects on a cooperating person: no red
    _, robot, _, _ = run_session(tmp_path / "f", Mode.FRIENDLY, [C, C])
    assert not [c for c in robot.calls if c[0] == "face" and c[2] == "red"]
    # neutral mode never shows red, even when betrayed
    _, robot, _, _ = run_session(tmp_path / "n", Mode.NEUTRAL, [D])
    assert not [c for c in robot.calls if c[0] == "face" and c[2] == "red"]


def test_first_round_has_its_own_chat_limits(tmp_path):
    # nobody answers: each chat ends on silence, but not before its minimum
    _, _, states, rows = run_session(
        tmp_path, Mode.NEUTRAL, [C, C], first_chat_min_s=0.4, first_chat_max_s=2.0
    )
    assert [r["chat_end"] for r in rows] == ["silence", "silence"]
    assert 0.4 <= float(rows[0]["chat_s"]) < 1.0
    assert float(rows[1]["chat_s"]) < 0.3
    chat = next(m for m in states if m.get("phase") == "chat")
    assert chat["duration"] == 0  # open-ended: no countdown on the screen


def test_neutral_mode_has_open_eyes_and_calm_moves_but_no_emotions(tmp_path):
    from pd_hri.session import NEUTRAL_MOVES

    _, robot, _, _ = run_session(tmp_path, Mode.NEUTRAL, [C, D, D, C], neutral_gesture_chance=1.0)
    assert {c[1] for c in robot.calls if c[0] == "face"} == {"neutral"}  # normal, blinking eyes
    moves = {c[1] for c in robot.calls if c[0] == "gesture"}
    assert moves and moves <= set(NEUTRAL_MOVES)  # small movements only
    assert ("say", "One moment.") not in robot.calls
    _, robot, _, _ = run_session(tmp_path / "f", Mode.FRIENDLY, [C, D, D, C])
    assert not {c[1] for c in robot.calls if c[0] == "gesture"} & set(NEUTRAL_MOVES)


class FakeBrain:
    def __init__(self):
        self.contexts, self.heard, self.noted, self.topics = [], [], [], []

    def note_robot_line(self, text):
        self.noted.append(text)

    async def reply(self, context, human_text, face=None, topic=False, **kw):
        from pd_hri.dialogue import Line

        self.contexts.append(context)
        self.heard.append(human_text)
        self.topics.append(topic)
        return Line(f"reply to {human_text}", "happy", "nod")


def test_wants_to_vote():
    from pd_hri.session import wants_to_vote

    for text in [
        "I'll cooperate.",
        "Okay, I will defect this time",
        "I'm ready",
        "Let's vote!",
        "I've decided.",
        "Fine, deal.",
        "I’m gonna cooperate",
    ]:
        assert wants_to_vote(text), text
    for text in [
        "Will you cooperate?",
        "I'm not ready yet",
        "Why should I trust you?",
        "No deal.",
        "I don't know what to do",
        "Not yet, I'm thinking",
    ]:
        assert not wants_to_vote(text), text


def run_chat(tmp_path, say_at=(), end_chat_at=None, brain=None, **cfg_kw):
    """One round; the person says each (seconds, text) in say_at. Returns (rows, brain)."""
    from pd_hri.session import Session

    timing = dict(first_chat_min_s=0.3, first_chat_max_s=2.0, silence_nudge_s=10.0)
    cfg = fast_config(tmp_path, rounds=1, **(timing | cfg_kw))
    brain = brain or FakeBrain()
    holder = {}

    async def broadcast(msg):
        if msg.get("phase") == "chat":
            loop = asyncio.get_running_loop()
            for t, text in say_at:
                loop.call_later(t, holder["s"].add_speech, text)
            if end_chat_at is not None:
                loop.call_later(end_chat_at, holder["s"].end_chat)

    async def main():
        s = Session(
            cfg, Mode.FRIENDLY, "P", RecordingRobot(), broadcast, ExpressionTracker(), brain
        )
        holder["s"] = s
        await asyncio.wait_for(s.run(), timeout=5)
        return s

    s = asyncio.run(main())
    return list(csv.DictReader(s.logger.path.open())), brain


def test_chat_ends_at_the_minimum_when_the_person_decided_early(tmp_path):
    rows, brain = run_chat(tmp_path, say_at=[(0.05, "I'll cooperate")])
    assert rows[0]["chat_end"] == "ready"
    assert 0.3 <= float(rows[0]["chat_s"]) < 0.6  # waited for the minimum, then voted
    assert brain.heard == ["I'll cooperate"]


def test_chat_ends_right_after_the_reply_when_decided_past_the_minimum(tmp_path):
    rows, brain = run_chat(
        tmp_path, say_at=[(0.25, "hmm, why?"), (0.4, "ok let's vote")], first_chat_min_s=0.2
    )
    assert rows[0]["chat_end"] == "ready" and float(rows[0]["chat_s"]) < 0.7
    assert "chat can end soon" in brain.contexts[-2]
    assert "vote starts right after this reply" in brain.contexts[-1]
    assert brain.heard[-1] == "ok let's vote"  # its reply was the last chat line


def test_chat_ends_on_silence_after_the_nudges(tmp_path):
    rows, brain = run_chat(tmp_path, silence_nudge_s=0.05)
    assert rows[0]["chat_end"] == "silence" and float(rows[0]["chat_s"]) < 1.0
    assert brain.heard[-2:] == [None, None]  # two unanswered nudges


def test_chat_ends_at_the_maximum_and_on_operator_request(tmp_path):
    rows, _ = run_chat(tmp_path / "max", say_at=[(0.05, "tell me more")], first_chat_max_s=0.5)
    assert rows[0]["chat_end"] == "max" and 0.4 <= float(rows[0]["chat_s"]) < 0.8
    rows, _ = run_chat(tmp_path / "op", end_chat_at=0.1)
    assert rows[0]["chat_end"] == "operator" and float(rows[0]["chat_s"]) < 0.3


@pytest.mark.parametrize("mode", list(Mode))
def test_round_after_a_robot_defection_opens_on_that_defection(tmp_path, mode):
    # round 2: the robot says it cooperates but defects (lie) while the person cooperates
    _, robot, _, rows = run_session(tmp_path, mode, [C, C, C])
    assert [r["topic"] for r in rows] == ["", "", "post_defect_lie"]
    opening = rows[2]["dialogue"].split(" | ")[0].lower()
    if mode is Mode.FRIENDLY:
        assert "sorry" in opening or "awful" in opening
    else:
        assert "defect" in opening and "0 points" in opening and "5 points" in opening


def test_llm_stays_on_the_defection_topic_for_a_few_replies(tmp_path):
    from pd_hri.session import Session

    cfg = fast_config(tmp_path, rounds=3, robot="misty", chat_min_s=0.2, chat_max_s=1.0)
    brain = FakeBrain()
    votes = iter([C, C, C])
    holder = {}

    async def broadcast(msg):
        if msg.get("phase") == "vote":
            asyncio.get_running_loop().call_soon(holder["s"].submit_vote, next(votes))

    async def main():
        s = Session(cfg, Mode.NEUTRAL, "P", RecordingRobot(), broadcast, ExpressionTracker(), brain)
        holder["s"] = s
        await s.run()
        return s

    s = asyncio.run(main())
    rows = list(csv.DictReader(s.logger.path.open()))
    # no pre-generated LLM opening for round 3: it opens with the fixed defection line
    assert not any("ROUND: 3 of 3" in c and "NEW ROUND" in c for c in brain.contexts)
    assert rows[2]["dialogue"].startswith("Misty: Last round") or rows[2]["dialogue"].startswith(
        "Misty: Fact"
    )
    round3 = [
        (c, t) for c, t in zip(brain.contexts, brain.topics, strict=True) if "ROUND: 3 of 3" in c
    ]
    assert [t for _, t in round3[:3]] == [True, True, False]
    assert "TOPIC" in round3[0][0]
    assert "even though you had said you would cooperate" in round3[0][0]
    assert "TOPIC" not in round3[2][0]


def test_interactive_chat_replies_to_speech(tmp_path):
    from pd_hri.session import Session

    cfg = Config(
        rounds=1,
        first_chat_min_s=0.1,
        first_chat_max_s=0.6,
        vote_s=0.05,
        trust_max_s=0.05,
        result_s=0.01,
        silence_nudge_s=10.0,
        min_turn_s=0.1,
        data_dir=tmp_path,
        robot="misty",
    )
    brain = FakeBrain()
    holder = {}

    async def broadcast(msg):
        if msg.get("phase") == "chat":
            loop = asyncio.get_running_loop()
            loop.call_later(0.05, holder["s"].add_speech, "will you cooperate?")

    async def main():
        tracker = ExpressionTracker()
        tracker.add("doubtful")
        s = Session(cfg, Mode.FRIENDLY, "P", RecordingRobot(), broadcast, tracker, brain)
        holder["s"] = s
        await s.run()
        return s

    s = asyncio.run(main())
    rows = list(csv.DictReader(s.logger.path.open()))
    assert brain.heard == ["will you cooperate?"]
    assert "This round you WILL COOPERATE" in brain.contexts[0]
    # they spoke: the reply is about what they said, not their (doubtful) face
    assert "do not mention their face" in brain.contexts[0]
    assert "Human: will you cooperate?" in rows[0]["dialogue"]
    assert "Misty: reply to will you cooperate?" in rows[0]["dialogue"]
    assert "ready to vote" in rows[0]["dialogue"]  # the intro explains how the chat ends
    assert rows[0]["chat_end"] == "max" and rows[0]["human_turns"] == "1"
    assert s.add_speech("too late") is False  # speech is ignored outside the chat


def test_openings_are_fixed_lines_and_the_llm_never_learns_the_real_vote(tmp_path):
    from pd_hri.session import Session

    # rounds 1-3: robot C, D (lie round: claims C), C; the person cooperates
    cfg = fast_config(tmp_path, rounds=3, robot="misty")
    brain = FakeBrain()
    votes = iter([C, C, C])
    holder = {}

    async def broadcast(msg):
        if msg.get("phase") == "vote":
            asyncio.get_running_loop().call_soon(holder["s"].submit_vote, next(votes))

    async def main():
        s = Session(
            cfg, Mode.FRIENDLY, "P", RecordingRobot(), broadcast, ExpressionTracker(), brain
        )
        holder["s"] = s
        await s.run()
        return s

    s = asyncio.run(main())
    rows = list(csv.DictReader(s.logger.path.open()))
    openings = [r["dialogue"].split(" | ")[0] for r in rows]
    assert "how much you trust me" in openings[0]  # the intro explains the steps
    assert "last round" in openings[1].lower() and "cooperate" in openings[1]  # recap + plan
    assert not any(o.startswith("Misty: reply to") for o in openings)  # never the LLM
    round2 = [c for c in brain.contexts if "ROUND: 2 of 3" in c]
    assert round2 and all("WILL COOPERATE" in c for c in round2)  # only what it claims
    assert not any("DEFECT" in c or "SECRET" in c for c in round2)


def test_vote_waits_until_the_robot_finished_its_sentence(tmp_path, monkeypatch):
    monkeypatch.setattr("pd_hri.session.speech_seconds", lambda _: 0.3)
    from pd_hri.session import Session

    cfg = fast_config(tmp_path, rounds=1)
    events = []
    holder = {}

    async def broadcast(msg):
        if msg.get("phase"):
            events.append(msg["phase"])

    class SlowRobot(RecordingRobot):
        async def say(self, text):
            await super().say(text)
            events.append("say")
            loop = asyncio.get_running_loop()
            loop.call_later(0.25, lambda: (events.append("done"), holder["s"].speech_done()))

    async def main():
        s = Session(cfg, Mode.NEUTRAL, "P", SlowRobot(), broadcast, ExpressionTracker())
        s.speech_events = True
        holder["s"] = s
        await s.run()

    asyncio.run(main())
    # the robot's last chat line finishes ("done") before the vote phase starts
    assert events.index("vote") > max(
        i for i, e in enumerate(events[: events.index("vote")]) if e == "done"
    )
    last_say = max(i for i, e in enumerate(events[: events.index("vote")]) if e == "say")
    assert "done" in events[last_say : events.index("vote")]


def test_votes_rejected_outside_vote_phase(tmp_path):
    from pd_hri.session import Session

    async def noop(_):
        pass

    async def main():
        s = Session(
            fast_config(tmp_path), Mode.FRIENDLY, "P", RecordingRobot(), noop, ExpressionTracker()
        )
        ok = s.submit_vote(C)
        s.logger.close()
        return ok

    assert asyncio.run(main()) is False


def test_stalled_reply_is_cancelled_before_vote(tmp_path, monkeypatch):
    from pd_hri.session import Session

    monkeypatch.setattr("pd_hri.session.speech_seconds", lambda _: 0.025)
    for mode in (Mode.NEUTRAL, Mode.FRIENDLY):

        class StalledBrain(FakeBrain):
            cancelled = False

            async def reply(self, context, human_text, face=None, **kw):
                try:
                    await asyncio.Event().wait()
                finally:
                    self.cancelled = True

        async def main(mode=mode):
            cfg = fast_config(tmp_path, rounds=1)
            cfg.first_chat_max_s = 0.45
            cfg.silence_nudge_s = 0
            cfg.min_turn_s = 0.05
            brain, robot = StalledBrain(), RecordingRobot()
            phases = {}

            async def broadcast(msg):
                phases[msg["phase"]] = asyncio.get_running_loop().time()

            s = Session(cfg, mode, "P", robot, broadcast, ExpressionTracker(), brain)
            await asyncio.wait_for(s.run(), timeout=2)
            assert brain.cancelled and brain.noted
            assert phases["vote"] - phases["chat"] < 0.8
            if mode is Mode.NEUTRAL:  # stays silent and still while thinking
                assert ("say", "One moment.") not in robot.calls
                assert ("face", "thinking", None) not in robot.calls
            else:
                assert ("face", "thinking", None) in robot.calls

        asyncio.run(main())


def test_trust_question_comes_before_the_vote_and_is_logged(tmp_path):
    session, _, states, rows = run_session(tmp_path, Mode.FRIENDLY, [C, D], trust=[6, 2])
    phases = [m["phase"] for m in states if m.get("type") == "state"]
    assert phases[:4] == ["chat", "trust", "vote", "result"]
    assert [r["trust"] for r in rows] == ["6", "2"]
    assert all(0 < float(r["trust_time_s"]) < 1 for r in rows)
    assert session.submit_trust(4) is False  # only during the trust question


def test_trust_answers_are_validated_and_missing_answers_logged_empty(tmp_path):
    from pd_hri.session import Session

    async def noop(_):
        pass

    async def main():
        s = Session(
            fast_config(tmp_path), Mode.NEUTRAL, "P", RecordingRobot(), noop, ExpressionTracker()
        )
        s._accepting_trust = True
        bad = [s.submit_trust(v) for v in (0, 8, "x", None)]
        ok, again = s.submit_trust("5"), s.submit_trust(3)
        s.logger.close()
        return bad, ok, again, s._trust

    bad, ok, again, value = asyncio.run(main())
    assert bad == [False] * 4 and ok and not again and value == 5
    _, _, _, rows = run_session(tmp_path / "none", Mode.NEUTRAL, [C])
    assert rows[0]["trust"] == "" and rows[0]["trust_time_s"] == ""


def test_robot_finishes_its_sentence_before_the_next_one(tmp_path, monkeypatch):
    monkeypatch.setattr("pd_hri.session.speech_seconds", lambda _: 0.2)
    from pd_hri.dialogue import Line
    from pd_hri.session import Session

    events = []
    holder = {}

    class TimedRobot(RecordingRobot):
        async def say(self, text):
            events.append(("say", text))
            loop = asyncio.get_running_loop()
            loop.call_later(0.1, lambda: (events.append(("done", text)), holder["s"].speech_done()))

    async def noop(_):
        pass

    async def main():
        s = Session(
            fast_config(tmp_path), Mode.NEUTRAL, "P", TimedRobot(), noop, ExpressionTracker()
        )
        s.speech_events = True
        holder["s"] = s
        await s._perform(Line("first line"))
        await s._perform(Line("second line"))  # right away, e.g. two quick messages
        await s._finish_speaking()
        s.logger.close()

    asyncio.run(main())
    assert events == [
        ("say", "first line"),
        ("done", "first line"),
        ("say", "second line"),
        ("done", "second line"),
    ]


class FaceBrain(FakeBrain):
    """Mentions the face whenever it is allowed to, otherwise a plain reply."""

    def __init__(self):
        super().__init__()
        self.faces = []

    async def reply(self, context, human_text, face=None, **kw):
        from pd_hri.dialogue import Line

        self.faces.append(face)
        self.contexts.append(context)
        self.heard.append(human_text)
        self.topics.append(kw.get("topic", False))
        text = "Oh, you're smiling!" if face else f"reply to {human_text}"
        return Line(text, "neutral")


def chat_round(tmp_path, brain, script, **cfg_kw):
    """One friendly round; script: [(seconds, fn(session))]. Returns (session, rows, robot)."""
    from pd_hri.session import Session

    cfg = fast_config(tmp_path, rounds=1, robot="misty", **cfg_kw)
    robot = RecordingRobot()
    holder = {}

    async def broadcast(msg):
        if msg.get("phase") == "chat":
            loop = asyncio.get_running_loop()
            for t, action in script:
                loop.call_later(t, action, holder["s"])

    async def main():
        tracker = ExpressionTracker()
        s = Session(cfg, Mode.FRIENDLY, "P", robot, broadcast, tracker, brain)
        holder["s"] = s
        await asyncio.wait_for(s.run(), timeout=6)
        return s

    s = asyncio.run(main())
    return s, list(csv.DictReader(s.logger.path.open())), robot


def test_face_is_mentioned_at_most_once_per_round_and_only_after_silence(tmp_path):
    brain = FaceBrain()

    def look(label):
        return lambda s: s.tracker.add(label) or [s.tracker.add(label) for _ in range(30)]

    _, rows, robot = chat_round(
        tmp_path,
        brain,
        [(0.02, look("happy")), (0.15, lambda s: s.add_speech("hmm")), (0.3, look("doubtful"))],
        first_chat_min_s=0.6,
        first_chat_max_s=0.8,
        silence_nudge_s=0.05,
    )
    assert [f for f in brain.faces if f] == ["happy"]  # once, on a silence turn
    spoken = brain.heard.index("hmm")
    assert brain.faces[spoken] is None  # when they spoke, the reply is about what they said
    assert rows[0]["face_mentions"] == "1"
    # friendly mode shows it reads the face with its own expression instead
    assert ("face", "thinking", None) in robot.calls or ("face", "happy", None) in robot.calls


def test_no_nudges_while_the_person_is_talking(tmp_path):
    brain = FakeBrain()
    _, rows, _ = chat_round(
        tmp_path,
        brain,
        [
            (0.05, lambda s: s.voice(True)),
            (0.6, lambda s: s.voice(False, sent=True)),
            (0.65, lambda s: s.utterance_done("I think I will cooperate")),
        ],
        first_chat_min_s=0.1,
        first_chat_max_s=2.0,
        silence_nudge_s=0.1,
    )
    # nothing was said while they talked (0.05-0.65 s): the first reply is to their words
    assert brain.heard[0] == "I think I will cooperate"
    assert rows[0]["chat_end"] == "ready"


def test_reply_is_dropped_when_the_person_starts_talking_again(tmp_path):
    class SlowBrain(FakeBrain):
        async def reply(self, context, human_text, face=None, **kw):
            await asyncio.sleep(0.15)
            return await super().reply(context, human_text, face, **kw)

    brain = SlowBrain()
    _, rows, _ = chat_round(
        tmp_path,
        brain,
        [
            (0.05, lambda s: s.add_speech("well")),
            (0.1, lambda s: s.voice(True)),  # ...they go on while the reply is being written
            (0.3, lambda s: s.voice(False, sent=True)),
            (0.35, lambda s: s.utterance_done("I need to think")),
        ],
        first_chat_min_s=0.1,
        first_chat_max_s=1.0,
        silence_nudge_s=5.0,
    )
    assert rows[0]["held_replies"] == "1"
    assert "Misty: reply to well I need to think" in rows[0]["dialogue"]
    assert "Misty: reply to well |" not in rows[0]["dialogue"] + "|"  # never spoken


def test_robot_stops_when_talked_over(tmp_path, monkeypatch):
    monkeypatch.setattr("pd_hri.session.speech_seconds", lambda _: 0.4)
    monkeypatch.setattr("pd_hri.session.BARGE_ONSET_S", 0.1)

    class StoppableRobot(RecordingRobot):
        async def stop_speaking(self):
            self.calls.append(("stop",))

    from pd_hri.session import Session

    cfg = fast_config(tmp_path, rounds=1, first_chat_min_s=0.05, first_chat_max_s=2.0)
    robot = StoppableRobot()
    results = []

    async def broadcast(msg):
        if msg.get("phase") == "chat":
            loop = asyncio.get_running_loop()
            for t in (0.1, 0.6):  # during the intro (protected), then during a chat line
                loop.call_later(
                    t, lambda: results.append(asyncio.ensure_future(holder["s"].barge_in()))
                )

    holder = {}

    async def main():
        s = Session(cfg, Mode.NEUTRAL, "P", robot, broadcast, ExpressionTracker())
        holder["s"] = s
        await s.run()
        return s

    s = asyncio.run(main())
    rows = list(csv.DictReader(s.logger.path.open()))
    assert results[0].result() is False  # the intro always plays in full
    assert results[1].result() is True and robot.calls.count(("stop",)) == 1
    assert rows[0]["barge_ins"] == "1" and "stopped: the person talked" in rows[0]["dialogue"]


def test_barge_in_can_be_switched_off(tmp_path):
    from pd_hri.session import Session

    async def noop(_):
        pass

    async def main():
        cfg = fast_config(tmp_path, barge_in=False)
        s = Session(cfg, Mode.NEUTRAL, "P", RecordingRobot(), noop, ExpressionTracker())
        s.accepting_speech = True
        s._speaking_until = s.clock() + 5
        ok = await s.barge_in()
        s.logger.close()
        return ok

    assert asyncio.run(main()) is False


def test_llm_context_states_the_round_and_complete_history(tmp_path):
    brain = FakeBrain()
    from pd_hri.session import Session

    cfg = fast_config(tmp_path, rounds=3, robot="misty")
    votes = iter([D, C, C])  # round 1: robot C, person D
    holder = {}

    async def broadcast(msg):
        if msg.get("phase") == "vote":
            asyncio.get_running_loop().call_soon(holder["s"].submit_vote, next(votes))

    async def main():
        s = Session(cfg, Mode.NEUTRAL, "P", RecordingRobot(), broadcast, ExpressionTracker(), brain)
        holder["s"] = s
        await s.run()

    asyncio.run(main())
    first = next(c for c in brain.contexts if "ROUND: 1 of 3" in c)
    assert "FIRST round" in first and "no last round or last turn" in first
    assert "ALL PAST ROUNDS: none." in first and "SCORE SO FAR: you 0, the human 0." in first
    third = next(c for c in brain.contexts if "ROUND: 3 of 3" in c)
    assert "(2 played, 0 left after this one)" in third
    assert "round 1: you cooperated, the human defected (you got 0, the human got 5)" in third
    assert "LAST ROUND (round 2): you defected" in third


def test_intro_does_not_use_up_the_conversation_time(tmp_path, monkeypatch):
    monkeypatch.setattr("pd_hri.session.speech_seconds", lambda _: 0.3)  # a long intro
    rows, _ = run_chat(
        tmp_path,
        say_at=[(0.35, "I'll cooperate")],  # decided right after the intro
        first_chat_min_s=0.25,
        first_chat_max_s=3.0,
    )
    assert rows[0]["chat_end"] == "ready"
    assert float(rows[0]["opening_s"]) >= 0.3  # the intro and opening...
    assert float(rows[0]["chat_s"]) >= 0.25  # ...then the full minimum to talk


def test_talking_over_the_first_second_of_a_line_does_not_stop_it(tmp_path):
    from pd_hri.session import Session

    async def noop(_):
        pass

    async def main():
        s = Session(
            fast_config(tmp_path), Mode.NEUTRAL, "P", RecordingRobot(), noop, ExpressionTracker()
        )
        s.accepting_speech = True
        s._speaking_until = s.clock() + 5
        s._line_started_at = s.clock() - 0.3  # the line started 0.3 s ago
        early = await s.barge_in()
        s._line_started_at = s.clock() - 2.0  # ...and 2 s ago
        later = await s.barge_in()
        s.logger.close()
        return early, later

    assert asyncio.run(main()) == (False, True)


def test_echo_overlap_spots_the_robots_own_voice():
    from pd_hri.session import echo_overlap

    # from the pilot: what the mic "heard" right after Misty spoke
    assert (
        echo_overlap("wanting a clear stand snap.", "Understand wanting a clear stance now.")
        >= 0.75
    )
    assert (
        echo_overlap("play fairly by cooperating.", "I'll still play fairly by cooperating again.")
        == 1
    )
    # the person answering
    assert echo_overlap("Can you give your reasons?", "Can I count on you this round?") < 0.7
    assert echo_overlap("I feel frustrated", "How do you feel about last round?") < 0.7


def quiet_session(tmp_path, **cfg_kw):
    from pd_hri.session import Session

    async def noop(_):
        pass

    s = Session(
        fast_config(tmp_path, **cfg_kw),
        Mode.NEUTRAL,
        "P",
        RecordingRobot(),
        noop,
        ExpressionTracker(),
    )
    s.accepting_speech = True
    s._round_log = []
    return s


def test_the_robots_own_voice_is_not_taken_as_the_person(tmp_path):
    async def main():
        s = quiet_session(tmp_path)
        s._recent_lines = ["I'll still play fairly by cooperating again."]
        s._line_ends_at = s._speaking_until = s.clock()
        s.voice(True)  # starts right as the robot finishes...
        s.voice(False, sent=True)
        echo = s.utterance_done("play fairly by cooperating.")  # ...and repeats its words
        s.voice(True)
        s.voice(False, sent=True)
        answer = s.utterance_done("Yes, I will cooperate too")  # a real answer
        s._line_ends_at = s._speaking_until = s.clock() - 10  # long after the robot spoke,
        s.voice(True)
        s.voice(False, sent=True)
        late = s.utterance_done("play fairly by cooperating")  # repeating it is the person
        s._recent_lines = ["Hi, I'm Misty! I'm so happy you're here."]
        s._line_ends_at = s._speaking_until = s.clock()
        s.voice(True)
        s.voice(False, sent=True)
        greeting = s.utterance_done("Hi Misty!")  # a short greeting back is the person
        s.logger.close()
        return echo, answer, late, greeting, s._echoes, s._round_log

    echo, answer, late, greeting, echoes, log = asyncio.run(main())
    assert (echo, answer, late, greeting) == (False, True, True, True) and echoes == 1
    assert any("own voice" in line for line in log)


def test_barge_in_needs_words_that_are_not_the_robots_sentence(tmp_path):
    class StoppableRobot(RecordingRobot):
        async def stop_speaking(self):
            self.calls.append(("stop",))

    async def main():
        s = quiet_session(tmp_path)
        s.robot = StoppableRobot()
        s._speaking_until = s.clock() + 5
        s._line_started_at = s.clock() - 3
        s._line_text = "Fairness means we both get more points when we work well together."
        results = [
            await s.barge_in(""),  # motor noise: no words
            await s.barge_in("hmm"),  # one word
            await s.barge_in("more points when we work well"),  # its own voice
            await s.barge_in("wait, I have a question"),  # the person
        ]
        s.logger.close()
        return results, s._barge_refused, s.robot.calls

    results, refused, calls = asyncio.run(main())
    assert results == [False, False, False, True] and refused == 3
    assert calls.count(("stop",)) == 1


def test_reply_latency_is_logged(tmp_path):
    _, rows, _ = chat_round(
        tmp_path,
        FakeBrain(),
        [
            (0.05, lambda s: s.voice(True)),
            (0.1, lambda s: s.voice(False, sent=True)),
            (0.2, lambda s: s.utterance_done("hello there Misty")),  # recognition took 0.1 s
        ],
        first_chat_min_s=0.05,
        first_chat_max_s=0.6,
        silence_nudge_s=5.0,
    )
    assert 0.05 <= float(rows[0]["reply_latency_avg_s"]) < 0.5
    assert rows[0]["reply_latency_max_s"] != ""


def test_agrees():
    from pd_hri.session import agrees

    for text in ["Yes", "Yeah, sure.", "Okay let's go", "Sure", "I'm ready", "Why not"]:
        assert agrees(text), text
    for text in [
        "No",
        "Yes but wait",
        "Not yet",
        "Why should I?",
        "I'm not sure",
        "Okay, first tell me",
    ]:
        assert not agrees(text), text


def offers_in(dialogue: str) -> int:
    from pd_hri.dialogue import OFFER_VOTE

    return sum(line.text in dialogue for pool in OFFER_VOTE.values() for line in pool)


def test_break_the_silence_asks_first_then_offers_the_vote(tmp_path):
    rows, brain = run_chat(
        tmp_path, first_chat_min_s=0.25, first_chat_max_s=3.0, silence_nudge_s=0.1
    )
    assert brain.heard[:2] == [None, None]  # before the minimum: questions about the situation
    assert offers_in(rows[0]["dialogue"]) == 1  # after it: "Shall we vote?"...
    assert rows[0]["chat_end"] == "silence"  # ...and no answer: to the vote
    assert float(rows[0]["chat_s"]) < 1.0


def test_yes_to_the_vote_offer_goes_to_the_vote(tmp_path):
    rows, _ = run_chat(
        tmp_path,
        say_at=[(0.3, "Yeah, sure")],
        first_chat_min_s=0.05,
        first_chat_max_s=3.0,
        silence_nudge_s=0.15,
    )
    assert offers_in(rows[0]["dialogue"]) == 1
    assert rows[0]["chat_end"] == "vote_offer" and float(rows[0]["chat_s"]) < 1.0


def test_another_answer_to_the_vote_offer_keeps_talking(tmp_path):
    rows, brain = run_chat(
        tmp_path,
        say_at=[(0.3, "Why should I trust you?")],
        first_chat_min_s=0.05,
        first_chat_max_s=0.8,
        silence_nudge_s=0.15,
    )
    assert "Why should I trust you?" in brain.heard  # Misty answers it
    assert rows[0]["chat_end"] != "vote_offer"


def test_scripted_silence_question_without_llm(tmp_path):
    from pd_hri.dialogue import SILENCE_QUESTION

    _, _, _, rows = run_session(
        tmp_path, Mode.NEUTRAL, [C], first_chat_min_s=0.3, first_chat_max_s=1.0, silence_nudge_s=0.1
    )
    assert any(q.text in rows[0]["dialogue"] for q in SILENCE_QUESTION[Mode.NEUTRAL])
