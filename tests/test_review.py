import pytest

from agentcore.review import merge, omitted_arguments, tightened

PLAYER = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "starting_level": {"type": "integer"},
        "mode": {"type": "string", "enum": ["solo", "team"], "default": "solo"},
        "guild": {"type": "string"},
        "hardcore": {"type": "boolean"},
    },
    "required": ["name"],
}


@pytest.mark.parametrize(
    ("request_", "args", "found"),
    [
        ("Create player Ada and set the starting level to 5", {"name": "Ada"}, {"starting_level": "5"}),
        ("Create player Ada at 5", {"name": "Ada"}, {"starting_level": "5"}),  # the only number nobody used
        ("Create player Ada in Team mode", {"name": "Ada"}, {"mode": "'team'"}),
        ("Create player Ada in solo mode", {"name": "Ada"}, {}),  # the default anyway
        ("Create player Ada in guild Owls", {"name": "Ada"}, {"guild": "'guild'"}),
        ("Create a hardcore player Ada", {"name": "Ada"}, {}),  # flags cannot be checked against the text
        ("Create player Ada", {"name": "Ada"}, {}),
        ("Create player Ada, level 5", {"name": "Ada", "starting_level": 5}, {}),
    ],
)
def test_omitted_arguments(request_, args, found):
    assert omitted_arguments(request_, [(PLAYER, args)]) == [found]


def test_merge_adds_only_what_the_request_supports():
    asked = {"starting_level": "5", "guild": "'guild'"}
    text = "Create player Ada with starting level 5"
    answer = {"name": "Eve", "starting_level": 5, "guild": "Owls", "mode": "team"}
    assert merge(text, {"name": "Ada"}, [answer], asked, True) == {"name": "Ada", "starting_level": 5}
    assert merge(text, {"name": "Ada"}, [answer], asked, False) == {"name": "Ada"}  # which call is it for?
    assert merge(text, {"name": "Ada"}, [], asked, True) == {"name": "Ada"}
    assert merge("at 5%", {}, [{"rate": 0.05}], {"rate": "5"}, True) == {"rate": 0.05}


def test_tightened_does_not_change_the_original():
    spec = {"type": "function", "function": {"name": "f", "parameters": PLAYER}}
    out = tightened([spec], {"f": {"mode"}})
    assert out[0]["function"]["parameters"]["required"] == ["name", "mode"]
    assert PLAYER["required"] == ["name"]
