"""Exercise the tool adapter without loading the model."""

import json
import unittest
from wire import prepare, decode

SCHEMA = {
    "read": {
        "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["path"],
    }
}


def call(body, name="read"):
    return (
        f'<|start|>assistant to={name}<|message|><atem:function_calls><atem:invoke name="{name}">'
        + body
        + "</atem:invoke></atem:function_calls><|eom|>"
    )


PATH = '<atem:parameter name="path">sample.txt</atem:parameter>'


class Tools(unittest.TestCase):
    def test_private_and_visible(self):
        raw = " to=self<|message|>hidden<|eom|><|start|>assistant to=user<|message|>ok<|eot|>"
        self.assertEqual(decode(raw, {}), ("ok", []))

    def test_multiple(self):
        raw = call(PATH + '<atem:parameter name="limit">4</atem:parameter>') + call(
            PATH
        )
        answer, calls = decode(raw, SCHEMA)
        self.assertEqual(answer, "")
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"path": "sample.txt", "limit": 4},
        )

    def test_invalid(self):
        cases = [
            call(""),
            call(PATH * 2),
            call(PATH, "write"),
            call(PATH + "bad"),
            call(PATH.replace("path", "other")),
            call(PATH).replace("</atem:invoke>", ""),
        ]
        for item in cases:
            with self.subTest(item=item), self.assertRaises(ValueError):
                decode(item, SCHEMA)

    def test_disabled(self):
        prompt = {
            "messages": [{"role": "user", "content": "ok"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "read", "parameters": SCHEMA["read"]},
                }
            ],
            "tool_choice": "none",
        }
        self.assertEqual(prepare(prompt)[2], {})
        with self.assertRaises(ValueError):
            decode(call(PATH), {})

    def test_text_only(self):
        with self.assertRaises(ValueError):
            prepare(
                {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}
            )


if __name__ == "__main__":
    unittest.main()
