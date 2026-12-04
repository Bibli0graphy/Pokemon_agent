import pytest

from agent.pokemon import draft
from altruagent.models import LegalAction


CARD = {"card_id": "vgc-sableye", "species": "Sableye", "moves": ["Foul Play"], "item": "Mental Herb"}


@pytest.mark.parametrize("size", [5, 6, 7])
def test_denial_ends_when_opponent_fills_their_roster(size):
    species = ("Tornadus", "Rillaboom", "Iron Hands", "Dondozo", "Incineroar", "Pelipper", "Kingambit")
    roster = [{"species": name} for name in species[:size]]
    ours = draft.marginal_value(CARD, [])
    theirs = draft.marginal_value(CARD, roster)
    assert theirs != 0
    actual = draft.score_card(CARD, our_roster=[], their_roster=roster, denial=0.8)
    assert actual == (ours + 0.8 * theirs if size == 5 else ours)


@pytest.mark.parametrize(("offered", "held", "conflict"), [
    ("Mental Herb", "mentalherb", True),
    ("MENTAL-HERB", "Mental Herb", True),
    ("Mental Herb", "Sitrus Berry", False),
    ("Mental Herb", None, False),
    (None, None, False),
    ("", "", False),
    ("unknown_item", "Unknown Item", False),
    ("No Item", "No Item", False),
])
def test_only_known_matching_items_lose_denial(offered, held, conflict):
    candidate = {**CARD, "item": offered}
    roster = [{"species": "Tornadus", "item": held}]
    ours = draft.marginal_value(candidate, [])
    theirs = draft.marginal_value(candidate, roster)
    assert theirs != 0
    actual = draft.score_card(candidate, our_roster=[], their_roster=roster)
    assert actual == (ours if conflict else ours + 0.4 * theirs)


def test_roster_stubs_resolve_the_picked_set_and_preserve_public_items():
    first = {"card_id": "first", "species": "Tornadus", "item": "Life Orb", "moves": ["Protect"]}
    second = {**first, "card_id": "second", "item": "Mental Herb"}
    only = {"card_id": "only", "species": "Iron Hands", "item": "Assault Vest"}
    entries = [
        {"species": "Tornadus", "card_id": "second"}, {"species": "Iron Hands"},
        {"species": "Tornadus"}, {"species": "Tornadus", "card_id": "missing"},
        {"card_id": "second", "item": "unknown_item"}, {"card_id": "second", "item": ""},
        {"card_id": "second", "item": "Sitrus Berry", "moves": []},
    ]
    resolved = draft.with_card_sets(entries, [first, second, only])
    assert [card.get("item") for card in resolved] == [
        "Mental Herb", "Assault Vest", None, None, "Mental Herb", "", "Sitrus Berry",
    ]
    assert resolved[-1]["moves"] == ["Protect"]


def test_last_pick_has_no_future_opportunity_even_when_rosters_are_missing():
    assert draft.denial_weight({"pick_number": 12}, None) == 0
    assert draft.denial_weight({"pick_number": 1, "first_drafter": "us"}, "us") == 0.8
    assert draft.denial_weight({"pick_number": 4, "first_drafter": "us"}, "us") == 0.4


@pytest.mark.parametrize(("rival_item", "winner"), [
    ("Booster Energy", "incineroar"),
    ("Choice Scarf", "flutter-mane"),
])
def test_second_pick_changes_when_the_rival_has_flutter_manes_item(rival_item, winner):
    cards = [
        {"card_id": "great-tusk", "species": "Great Tusk", "item": rival_item,
         "moves": ["Headlong Rush", "Close Combat", "Rock Slide", "Protect"]},
        {"card_id": "flutter-mane", "species": "Flutter Mane", "item": "Booster Energy",
         "moves": ["Moonblast", "Shadow Ball", "Icy Wind", "Protect"]},
        {"card_id": "incineroar", "species": "Incineroar", "item": "Safety Goggles",
         "moves": ["Fake Out", "Knock Off", "Parting Shot", "Flare Blitz"]},
    ]
    obs = {"pick_number": 2, "first_drafter": "them", "current_seat": "us",
           "available_card_ids": ["flutter-mane", "incineroar"],
           "rosters": {"us": [], "them": [{"card_id": "great-tusk", "species": "Great Tusk"}]}}
    legal = [LegalAction("draft_pick:" + card_id, None, {}) for card_id in obs["available_card_ids"]]
    pick = draft.choose_from_actions(obs, agent_id=None, legal_actions=legal, pool_cards=cards)
    assert pick.action_id == "draft_pick:" + winner


def test_duplicate_card_remains_legal_and_can_win_on_our_own_value():
    rival = {"card_id": "opponent", "species": "Tornadus", "item": "Mental Herb"}
    weaker = {"card_id": "weak", "species": "Caterpie", "moves": ["Tackle"], "item": "Focus Sash"}
    legal = [LegalAction("draft_pick:" + card["card_id"], None, {}) for card in (CARD, weaker)]
    obs = {"current_seat": "us", "available_cards": [CARD, weaker],
           "rosters": {"us": [], "them": [{"card_id": "opponent", "species": "Tornadus"}]}}
    assert draft.choose_from_actions(obs, agent_id=None, legal_actions=legal, pool_cards=[rival]) == legal[0]
