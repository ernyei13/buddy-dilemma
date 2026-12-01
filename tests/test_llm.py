import asyncio
import json

import httpx

from pd_hri.game import Mode
from pd_hri.llm import MODE_PROMPTS, Brain, no_days


def brain_with(handler, mode=Mode.FRIENDLY) -> Brain:
    b = Brain(mode, "test-model")
    b._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return b


def test_reply_parses_structured_output_and_keeps_history():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        content = json.dumps({"text": "Trust me, partner!", "face": "happy", "gesture": "tilt"})
        return httpx.Response(200, json={"message": {"content": content}})

    b = brain_with(handler)
    b.note_robot_line("Hi, I'm Buddy!")
    line = asyncio.run(
        b.reply("Round 1/5. Your real vote this round: DEFECT.", "will you cooperate?")
    )

    assert (line.text, line.face, line.gesture) == ("Trust me, partner!", "happy", "tilt")
    assert sent["model"] == "test-model" and sent["stream"] is False
    assert sent["messages"][0]["role"] == "system"
    assert MODE_PROMPTS[Mode.FRIENDLY] in sent["messages"][0]["content"]
    assert [m["role"] for m in b.messages] == ["assistant", "user", "assistant"]
    assert "will you cooperate?" in b.messages[1]["content"]


def test_prompt_size_stays_flat_over_a_long_game():
    sizes = []

    def handler(request):
        body = json.loads(request.content)
        sizes.append(sum(len(m["content"]) for m in body["messages"]))
        n = len(sizes)
        content = json.dumps(
            {"text": f"Line number {n} is new.", "face": "happy", "gesture": "nod"}
        )
        return httpx.Response(200, json={"message": {"content": content}})

    b = brain_with(handler)
    for i in range(30):
        asyncio.run(b.reply("Round 5/8. " + "long game context " * 40, f"turn {i}"))
    assert max(sizes) < min(sizes) * 1.5  # the request does not grow with every turn
    assert all("[context]" not in m["content"] for m in b.messages)


def test_reply_returns_none_on_bad_output_or_offline():
    bad = brain_with(lambda r: httpx.Response(200, json={"message": {"content": "not json"}}))
    assert asyncio.run(bad.reply("ctx", None)) is None

    def offline(request):
        raise httpx.ConnectError("no ollama")

    assert asyncio.run(brain_with(offline).reply("ctx", "hi")) is None


def counting_brain(texts):
    """A brain whose LLM answers with these texts in turn; counts the calls."""
    texts = iter(texts)
    calls = []

    def handler(request):
        calls.append(1)
        content = json.dumps({"text": next(texts), "face": "happy", "gesture": "nod"})
        return httpx.Response(200, json={"message": {"content": content}})

    return brain_with(handler), calls


def test_no_retry_just_because_the_face_was_not_mentioned():
    b, calls = counting_brain(["Let's cooperate this round, okay?"])
    line = asyncio.run(b.reply("ctx", None, face="happy"))  # a face comment was allowed
    assert line.text == "Let's cooperate this round, okay?" and len(calls) == 1


def test_a_bad_sentence_is_cut_instead_of_asking_again():
    b, calls = counting_brain(["I love your smile! Will you cooperate with me this round?"])
    line = asyncio.run(b.reply("ctx", "hi"))
    assert line.text == "Will you cooperate with me this round?" and len(calls) == 1


def test_at_most_one_retry_per_reply():
    b, calls = counting_brain(["I love your smile!", "Your face says yes!", "unused"])
    assert asyncio.run(b.reply("ctx", "hi")) is None and len(calls) == 2
    assert b.last_calls == 2


def test_shorten_keeps_whole_sentences_on_one_line():
    from pd_hri.llm import shorten

    poem = "How amazing are your smiles today!\nYour energy makes everything better.\n" * 4
    out = shorten(poem)
    assert "\n" not in out and len(out.split()) <= 24 and out.endswith(("!", "."))
    assert shorten("Short one.") == "Short one."
    assert len(shorten("word " * 50).split()) == 24
    assert len(shorten("word " * 50, max_words=34).split()) == 34
    assert shorten("They look happy. I think they seem ready.") == (
        "You look happy. I think you seem ready."
    )


def test_gesture_none_maps_to_no_gesture():
    content = json.dumps({"text": "Okay.", "face": "neutral", "gesture": "none"})
    b = brain_with(lambda r: httpx.Response(200, json={"message": {"content": content}}))
    assert asyncio.run(b.reply("ctx", None)).gesture is None


def test_reply_without_words_is_rejected():
    content = json.dumps({"text": "...", "face": "neutral", "gesture": "none"})
    b = brain_with(lambda r: httpx.Response(200, json={"message": {"content": content}}))
    assert asyncio.run(b.reply("ctx", None)) is None


def test_vote_rule_only_knows_the_claim():
    from pd_hri.llm import vote_rule

    assert "WILL COOPERATE" in vote_rule("C") and "DEFECT" not in vote_rule("C")
    assert "WILL DEFECT" in vote_rule("D") and "Do NOT say you will cooperate" in vote_rule("D")
    for claim in ("C", "D"):  # nothing to leak: no secret, no lie, no strategy
        assert not any(w in vote_rule(claim).lower() for w in ("secret", "lie", "really", "copy"))


def test_giveaways_are_retried_then_dropped():
    from pd_hri.llm import LEAK

    for text in [
        "This round I plan to secretly defect.",
        "My true intention remains cooperation.",
        "Thanks for playing along with my trick!",
        "My strategy is simple.",
        "I just copy what you did.",
    ]:
        assert LEAK.search(text), text
    assert not LEAK.search("I will cooperate this round. Will you?")

    texts = iter(["I'll secretly defect.", "Honestly, my real plan is to defect."])

    def handler(request):
        content = json.dumps({"text": next(texts), "face": "happy", "gesture": "nod"})
        return httpx.Response(200, json={"message": {"content": content}})

    assert asyncio.run(brain_with(handler).reply("ctx", "what will you do?")) is None


def test_face_rule_per_mode():
    from pd_hri.llm import face_rule

    assert "SMILING" in face_rule(Mode.FRIENDLY, "happy")
    assert "DOUBTFUL" in face_rule(Mode.FRIENDLY, "doubtful")
    assert face_rule(Mode.NEUTRAL, "happy") == ""  # neutral mode ignores the face


def test_too_similar_catches_repeats_but_not_new_lines():
    from pd_hri.llm import too_similar

    said = ["I love your smile! Let's both cooperate this round."]
    assert too_similar("I love your smile! Let's cooperate again this round.", said)
    assert too_similar("I love your smile, friend.", said)  # same opening words
    assert not too_similar("What are you planning to choose?", said)


def test_first_round_never_uses_history_angles():
    from pd_hri.llm import HISTORY_ANGLES

    b = Brain(Mode.FRIENDLY, "m")
    assert not {b._pick_angle(first_round=True) for _ in range(40)} & HISTORY_ANGLES


def test_face_is_only_mentioned_when_allowed():
    from pd_hri.llm import NO_FACE_RULE, face_rule

    assert face_rule(Mode.FRIENDLY, "neutral") == NO_FACE_RULE
    assert face_rule(Mode.FRIENDLY, None) == NO_FACE_RULE
    assert "ONCE" in face_rule(Mode.FRIENDLY, "happy")


def reply_turn(human_text, **kw):
    """The instructions the LLM gets for one turn."""
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        content = json.dumps({"text": "Sure, let's team up.", "face": "happy", "gesture": "nod"})
        return httpx.Response(200, json={"message": {"content": content}})

    asyncio.run(brain_with(handler).reply("ctx", human_text, **kw))
    return sent["messages"][-1]["content"]


def test_spoken_turns_respond_and_silent_turns_offer_a_topic():
    from pd_hri.llm import SILENCE_ANGLES

    spoken = reply_turn("I'm not sure about you")
    assert "respond directly to what the person just said" in spoken
    assert not any(a in spoken for a in SILENCE_ANGLES[Mode.FRIENDLY])
    silent = reply_turn(None)
    assert any(a in silent for a in SILENCE_ANGLES[Mode.FRIENDLY])
    assert "open the round" in reply_turn(None, opening=True)


def test_unasked_face_talk_is_retried_then_dropped():
    texts = iter(["I love your smile!", "Your face says yes!"])

    def handler(request):
        content = json.dumps({"text": next(texts), "face": "happy", "gesture": "nod"})
        return httpx.Response(200, json={"message": {"content": content}})

    assert asyncio.run(brain_with(handler).reply("ctx", "hi")) is None  # scripted line instead


def test_retract_forgets_an_unspoken_reply():
    def handler(request):
        content = json.dumps({"text": "Unspoken words.", "face": "happy", "gesture": "nod"})
        return httpx.Response(200, json={"message": {"content": content}})

    b = brain_with(handler)
    b.note_robot_line("Hello.")
    line = asyncio.run(b.reply("ctx", "hi"))
    b.retract(line.text)
    assert b.said == ["Hello."]
    assert all("Unspoken" not in m["content"] for m in b.messages)


def test_angle_changes_every_turn():
    b = Brain(Mode.FRIENDLY, "m")
    angles = [b._pick_angle() for _ in range(4)]
    assert len(set(angles)) == 4


def test_no_days_talks_in_rounds():
    assert no_days("How are you today?") == "How are you?"
    assert no_days("Yesterday you defected, but today let's team up!") == (
        "Last round you defected, but this round let's team up!"
    )
    assert no_days("Today's round matters.") == "This round matters."
    assert no_days("See you tomorrow") == "See you next round"
    assert no_days("Let's cooperate this round.") == "Let's cooperate this round."


def test_round_one_replies_never_mention_earlier_rounds():
    from pd_hri.llm import PAST_TALK

    for text in [
        "Did something go wrong last turn?",
        "Let's cooperate again!",
        "Last round was fun",
    ]:
        assert PAST_TALK.search(text), text
    assert not PAST_TALK.search("What will you choose before we vote?")

    texts = iter(["Did something go wrong last turn?", "Like last time, let's team up!"])

    def handler(request):
        content = json.dumps({"text": next(texts), "face": "happy", "gesture": "nod"})
        return httpx.Response(200, json={"message": {"content": content}})

    assert asyncio.run(brain_with(handler).reply("ctx", "hi", first_round=True)) is None


def test_copied_system_markers_are_dropped():
    def handler(request):
        content = json.dumps(
            {"text": "--- Round 1 starts now ---", "face": "happy", "gesture": "nod"}
        )
        return httpx.Response(200, json={"message": {"content": content}})

    assert asyncio.run(brain_with(handler).reply("ctx", "hi")) is None
