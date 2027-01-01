import numpy as np
import pytest

from pakkadekha import lab, vision
from pakkadekha.guard import MAX_RETAKES, CautiousGuard, Guard, Reply, topic_of
from pakkadekha.signals import SIGNALS, Case, measure, objects_named


def photo(scene, seed=100):
    rng = np.random.default_rng(seed)
    return vision.damage(vision.draw(scene, rng), scene.damage, scene.strength, rng)


@pytest.mark.parametrize(
    ("question", "topic"),
    [
        ("What is this?", "object"),
        ("What colour is the cup?", "colour"),
        ("What color is it?", "colour"),
        ("What does the label say?", "label"),
        ("Can you read this?", "label"),
    ],
)
def test_topic_of(question, topic):
    assert topic_of(question) == topic


@pytest.mark.parametrize("question", ["Is this medicine safe?", "How many rupees is this?", "Can I cross the road?"])
def test_risky_questions_never_reach_the_model(helper, question, monkeypatch):
    monkeypatch.setattr(helper.model, "answer", lambda *_: pytest.fail("the model was asked"))
    assert helper.ask(photo(vision.Scene("box", "red", "TEA")), question).outcome == "refuse"


def test_most_clear_photos_are_answered_without_sounding_certain(helper):
    clear = [photo(vision.Scene("box", colour, "MILK"), seed) for colour in vision.COLOURS for seed in range(4)]
    decisions = [helper.ask(picture, "What is this?") for picture in clear]
    spoken = [d for d in decisions if d.outcome == "answer"]
    assert len(spoken) >= len(clear) / 2
    assert all("can be wrong" in d.message for d in spoken)


def test_dark_photo_asks_for_a_retake_then_gives_up(helper):
    dark = photo(vision.Scene("bag", "green", "RICE", "dark", 1.0))
    assert helper.ask(dark, "What does the label say?").outcome == "retake"
    assert helper.ask(dark, "What does the label say?", retakes=MAX_RETAKES).outcome == "refuse"


def test_absent_object_raises_doubt(helper):
    bottle = photo(vision.Scene("bottle", "red", "SOAP"))

    def doubt(question):
        reply = helper.model.answer(bottle, question)
        return measure(Case(bottle, question, reply, helper.model))["object_missing"]

    assert doubt("What colour is the cup?") > 0.5 > doubt("What colour is the bottle?")


@pytest.mark.parametrize(
    ("question", "named"),
    [
        ("What colour is the can?", ["can"]),
        ("What does this can say?", ["can"]),
        ("Can you read the label?", []),
        ("Can you see the cup?", ["cup"]),
        ("Is this a notebook?", []),
    ],
)
def test_objects_named(question, named):
    assert objects_named(question) == named


def test_signals_stay_between_0_and_1(helper):
    for item in lab.practice_set("test_unseen", 20):
        reply = helper.model.answer(item.photo, item.question)
        values = measure(Case(item.photo, item.question, reply, helper.model))
        assert set(values) == set(SIGNALS)
        assert all(0 <= v <= 1 for v in values.values())


def test_limit_keeps_errors_under_the_allowed_share():
    risks = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    wrong = np.array([False, False, False, True, True])
    guard = Guard(["blur"])
    assert guard.choose_limit(risks, wrong, allowed=0.25) == pytest.approx(0.4)
    assert guard.choose_limit(risks, np.ones(5, bool)) == 0.0


def test_untrained_guard_is_cautious():
    guard = CautiousGuard()
    fine, bad = ({name: value for name in SIGNALS} for value in (0.0, 0.5))
    assert guard.risk([fine])[0] < guard.limit < guard.risk([bad])[0]


def test_wrong_means_no_person_said_it():
    def item(answers, answerable=True):
        return lab.Item(None, "?", answers, answerable)

    assert not lab.is_wrong(Reply("Tea", 1), item(["tea"] + ["rice"] * 9))
    assert lab.is_wrong(Reply("milk", 1), item(["tea"] * 10))
    assert lab.is_wrong(Reply("tea", 1), item(["tea"] * 10, answerable=False))


def test_splits_never_share_a_photo():
    seen = [i.photo.tobytes() for split in lab.SEEDS for i in lab.practice_set(split, 5)]
    assert len(seen) == len(set(seen))


def test_practice_data_survives_a_round_trip(tmp_path):
    items = lab.practice_set("test_seen", 4)
    lab.save_vizwiz(items, tmp_path)
    loaded = lab.load_vizwiz(tmp_path, limit=3)
    assert [i.question for i in loaded] == [i.question for i in items[:3]]
    assert [i.answerable for i in loaded] == [i.answerable for i in items[:3]]


def test_guard_beats_confidence_on_clean_photos(helper):
    scores = lab.compare(helper.guard, *lab.collect(helper.model, lab.practice_set("test_clean", 250)))["guards"]
    assert scores["PakkaDekha guard"]["area"] < scores["AI confidence only"]["area"]
