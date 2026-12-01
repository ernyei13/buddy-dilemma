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
    # exactly 3 lies, in rounds 2, 5, 7: the claim is the opposite of the real vote
    assert [r["lied"] for r in rows] == ["0", "1", "0", "0", "1", "0", "1", "0"]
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


def test_neutral_mode_has_no_emotions_or_gestures(tmp_path):
    _, robot, _, _ = run_session(tmp_path, Mode.NEUTRAL, [C, D])
    assert all(c[1] == "static" for c in robot.calls if c[0] == "face")  # fixed machine eyes
    assert not [c for c in robot.calls if c[0] == "gesture"]
    assert ("say", "One moment.") not in robot.calls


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
        assert "defected" in opening and "0 points" in opening and "5 points" in opening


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
    assert not any("Round 3/3" in c and "NEW ROUND" in c for c in brain.contexts)
    assert rows[2]["dialogue"].startswith("Misty: Last round") or rows[2]["dialogue"].startswith(
        "Misty: Fact"
    )
    round3 = [(c, t) for c, t in zip(brain.contexts, brain.topics, strict=True) if "Round 3/3" in c]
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
    assert "Truth: you WILL COOPERATE" in brain.contexts[0]
    assert "facial expression right now: doubtful" in brain.contexts[0]
    assert "Human: will you cooperate?" in rows[0]["dialogue"]
    assert "Misty: reply to will you cooperate?" in rows[0]["dialogue"]
    assert "ready to vote" in rows[0]["dialogue"]  # the intro explains how the chat ends
    assert rows[0]["chat_end"] == "max" and rows[0]["human_turns"] == "1"
    assert s.add_speech("too late") is False  # speech is ignored outside the chat


def test_later_rounds_open_with_a_pregenerated_llm_line(tmp_path):
    from pd_hri.session import Session

    cfg = fast_config(tmp_path, rounds=2, robot="misty")
    brain = FakeBrain()

    async def noop(_):
        pass

    async def main():
        s = Session(cfg, Mode.FRIENDLY, "P", RecordingRobot(), noop, ExpressionTracker(), brain)
        await s.run()
        return s

    s = asyncio.run(main())
    rows = list(csv.DictReader(s.logger.path.open()))
    opening = next(c for c in brain.contexts if "A NEW ROUND IS STARTING" in c)
    assert "Round 2/2" in opening
    assert rows[1]["dialogue"].startswith("Misty: reply to None")  # LLM line opens round 2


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
