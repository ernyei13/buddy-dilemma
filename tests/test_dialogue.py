import random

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
    assert "Misty" in lines[0].text and "24 points" in lines[0].text  # the person's goal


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
