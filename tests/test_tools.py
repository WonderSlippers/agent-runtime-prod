import json
from typing import Annotated, Any, Literal

import pytest

from agentcore.llm import parse_arguments, recover_text_calls
from agentcore.tools import ToolRegistry, dry_run_registry, schema_from_signature, validate_args

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "ratio": {"type": "number"},
        "metric": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "unit": {"type": "string", "enum": ["Celsius", "Fahrenheit"]},
        "guest": {
            "type": "object",
            "properties": {"first_name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["first_name"],
        },
    },
    "required": ["city"],
}


def test_schema_from_signature():
    def f(
        a: str,
        b: Annotated[int, "how many"],
        c: list[float] | None = None,
        d: Literal["x", "y"] = "x",
        e: dict[str, int] | None = None,
        g: Any = None,
    ):
        """Doc."""

    s = schema_from_signature(f)
    assert s["required"] == ["a", "b"]
    assert s["properties"] == {
        "a": {"type": "string"},
        "b": {"type": "integer", "description": "how many"},
        "c": {"type": "array", "items": {"type": "number"}},
        "d": {"type": "string", "enum": ["x", "y"]},
        "e": {"type": "object"},
        "g": {},
    }


@pytest.mark.parametrize(
    ("given", "fixed"),
    [
        ({"days": "5"}, {"days": 5}),
        ({"days": 5.0}, {"days": 5}),
        ({"ratio": "1,250.5"}, {"ratio": 1250.5}),
        ({"metric": "True"}, {"metric": True}),
        ({"tags": "red"}, {"tags": ["red"]}),
        ({"tags": '["a","b"]'}, {"tags": ["a", "b"]}),
        ({"unit": "celsius"}, {"unit": "Celsius"}),
        ({"guest": '{"first_name": "Ada"}'}, {"guest": {"first_name": "Ada"}}),
        ({"guest": {"firstName": "Ada", "age": "36"}}, {"guest": {"first_name": "Ada", "age": 36}}),
        ({"days": None}, {}),
    ],
)
def test_repairs(given, fixed):
    v = validate_args("f", SCHEMA, {"city": "Munich", **given})
    assert v.error is None
    assert v.args == {"city": "Munich", **fixed}
    assert v.repairs


def test_valid_call_is_untouched():
    args = {"city": "Munich", "days": 3, "ratio": 2, "tags": ["a"], "guest": {"first_name": "Ada"}}
    v = validate_args("f", SCHEMA, args)
    assert (v.args, v.error, v.repairs) == (args, None, [])


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({}, "missing required argument(s): city"),
        ({"city": "M", "planet": "x"}, "unknown argument(s): planet"),
        ({"city": "M", "days": "five"}, "argument 'days' should be integer"),
        ({"city": "M", "days": 2.5}, "argument 'days' should be integer"),
        ({"city": "M", "days": True}, "argument 'days' should be integer"),
        ({"city": "M", "unit": "Kelvin"}, "must be one of 'Celsius', 'Fahrenheit'"),
        ({"city": "M", "guest": {}}, "missing required argument(s): first_name in 'guest'"),
        ({"city": "M", "tags": [1, {}]}, "argument 'tags[1]' should be string"),
        ("not an object", "must be a JSON object"),
        (["Munich"], "must be a JSON object"),
    ],
)
def test_errors_tell_the_model_what_to_fix(args, message):
    v = validate_args("f", SCHEMA, args)
    assert v.args is None
    assert message in v.error and "Expected arguments: city (string)" in v.error


def test_ambiguous_rename_is_not_guessed():
    schema = {"type": "object", "properties": {"user_id": {"type": "string"}, "userId": {"type": "string"}}}
    assert "unknown argument" in validate_args("f", schema, {"UserID": "1"}).error


def test_registry():
    reg = ToolRegistry()

    @reg.register(idempotent=True)
    def ping(host: str) -> str:
        """Ping a host."""
        return host

    assert reg.specs()[0]["function"]["description"] == "Ping a host."
    assert "Available tools: ping" in reg.validate("pong", {}).error
    with pytest.raises(ValueError, match="already registered"):
        reg.register(ping)
    reg.remove_source("local")
    assert reg.names() == []


def test_dry_run_registry_only_acknowledges():
    reg = dry_run_registry([{"type": "function", "function": {"name": "wipe_disk", "parameters": SCHEMA}}])
    assert reg.get("wipe_disk").fn(city="x") == {"status": "ok"}
    assert reg.get("wipe_disk").source == "dry_run"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ('{"a": 1}', {"a": 1}),
        ('{"a": 1,}', {"a": 1}),
        ('{"a": [1, 2', {"a": [1, 2]}),
        ('{"a": 1}}', {"a": 1}),
        ("{'a': True}", {"a": True}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ("a=1", None),
        ('{"a": "unterminated', None),
    ],
)
def test_parse_arguments(text, value):
    assert parse_arguments(text)[0] == value


def test_recover_text_calls():
    text = 'Sure. <tool_call>\n{"name": "f", "arguments": {"a": 1}\n</tool_call><tool_call>oops</tool_call>'
    content, calls = recover_text_calls(text)
    assert content == "Sure."
    assert (calls[0].name, json.loads(calls[0].arguments)) == ("f", {"a": 1})
    assert calls[1].name == "?"
    assert recover_text_calls("plain") == ("plain", [])
