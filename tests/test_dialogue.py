import random
import re

import pytest

from pd_hri.dialogue import Dialogue, Line
from pd_hri.expression import LABELS
from pd_hri.game import C, D, Mode
from pd_hri.robot import FACES, GESTURES

OUTCOMES = ("mutual", "betrayed", "exploit", "conflict", "missed")


@pytest.mark.parametrize("mode", list(Mode))
def test_every_situation_has_a_valid_line(mode):
    dlg = Dialogue(mode, random.Random(0), name="Misty")
    lines = [dlg.intro(), dlg.vote(), dlg.goodbye()]
    for claim in (C, D):
        for prev in (None, *OUTCOMES):
            lines.append(dlg.opening(prev, claim))
        for expr in LABELS:
            lines.append(dlg.persuade(expr, claim))
    for outcome in OUTCOMES:
        for expr in LABELS:
            lines.append(dlg.reaction(outcome, expr))
    for lied in (True, False):
        for human in (C, D, "none"):
            lines.append(dlg.post_defect(lied, human, 0, 5))
    for line in lines:
        assert isinstance(line, Line) and line.text
        assert "{" not in line.text  # every placeholder filled in
        assert line.face in FACES
        assert line.gesture is None or line.gesture in GESTURES
    assert "Misty" in lines[0].text


def test_post_defect_opening_is_explicit_and_fits_the_mode():
    for _ in range(3):
        friendly = Dialogue(Mode.FRIENDLY, random.Random(_)).post_defect(True, C, 0, 5)
        assert "sorry" in friendly.text.lower() or "awful" in friendly.text.lower()
        assert friendly.text.endswith("?") and friendly.face == "sad"
        neutral = Dialogue(Mode.NEUTRAL, random.Random(_)).post_defect(True, C, 0, 5)
        assert "defect" in neutral.text.lower() and "0 points" in neutral.text
        assert "5 points" in neutral.text and neutral.text.endswith("?")
        assert "sorry" not in neutral.text.lower()
    both_defected = Dialogue(Mode.NEUTRAL, random.Random(0)).post_defect(False, D, 1, 1)
    assert "1 point." in both_defected.text  # singular


def test_opening_follows_the_claim():
    friendly = Dialogue(Mode.FRIENDLY, random.Random(0))
    for _ in range(5):
        assert "defect" in friendly.opening("betrayed", D).text.lower()
        assert "defect" not in friendly.opening("mutual", C).text.lower()


def test_lines_are_not_reused_until_all_alternatives_are_used():
    dlg = Dialogue(Mode.FRIENDLY, random.Random(3))
    texts = [dlg.vote().text for _ in range(5)]  # 5 vote lines in friendly mode
    assert len(set(texts)) == 5


def test_neutral_mode_is_flat_and_ignores_expression():
    a = Dialogue(Mode.NEUTRAL, random.Random(1)).reaction("betrayed", "happy")
    b = Dialogue(Mode.NEUTRAL, random.Random(1)).reaction("betrayed", "doubtful")
    assert a == b and a.face == "neutral" and a.gesture is None


@pytest.mark.parametrize("mode", list(Mode))
def test_round_opening_is_recap_plan_question(mode):
    dlg = Dialogue(mode, random.Random(0))
    first = dlg.opening(None, C)
    assert "last round" not in first.text.lower() and first.text.endswith("?")
    later = dlg.opening("mutual", C, 3, 3)
    assert "last round" in later.text.lower() and "cooperate" in later.text
    assert later.text.endswith("?")
    assert "3 points" in Dialogue(mode, random.Random(1)).opening("mutual", C, 3, 3).text or (
        mode is Mode.FRIENDLY
    )
    defect_plan = dlg.opening("betrayed", D, 5, 0)
    assert "defect" in defect_plan.text.split("?")[0].lower()


def test_plan_goes_before_the_closing_question():
    dlg = Dialogue(Mode.FRIENDLY, random.Random(0))
    for _ in range(3):
        line = dlg.with_plan(dlg.post_defect(True, C, 0, 5), C)
        *body, question = re.split(r"(?<=[.!?]) ", line.text)
        assert question.endswith("?") and "cooperate" in body[-1]  # plan, then the question


@pytest.mark.parametrize("mode", list(Mode))
def test_intro_explains_the_points(mode):
    for seed in range(3):
        text = Dialogue(mode, random.Random(seed)).intro().text
        assert "3 points" in text and "1 point" in text and "5 points" in text
        assert "trust" in text and "ready to vote" in text
    custom = {("C", "C"): (4, 4), ("C", "D"): (0, 6), ("D", "C"): (6, 0), ("D", "D"): (2, 2)}
    text = Dialogue(mode, random.Random(0), payoff=custom).intro().text
    assert "4 points" in text and "2 points" in text and "6 points" in text  # from the settings
