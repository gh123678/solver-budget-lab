"""A fake HTTP client captures requests without opening sockets."""

import http.client
import json
from unittest import TestCase
from unittest.mock import patch

from optiagent.advisor import LocalAdvisor


def completion(content='{"choice":1}', tokens=20):
    data = {"choices": [{"message": {"role": "assistant", "content": content}}]}
    if tokens is not None:
        data["usage"] = {"total_tokens": tokens}
    return json.dumps(data).encode("utf-8")


class AdvisorTests(TestCase):
    def setUp(self):
        mock = patch("http.client.HTTPConnection")
        self.http = mock.start()
        self.addCleanup(mock.stop)
        self.conn = self.http.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = completion()
        self.context = {
            "family": "schedule",
            "features": {"size": 0.2},
            "incumbent": 21,
            "bound": 19,
            "history": [{"method": "slack", "objective": 21}],
            "options": [{"method": "longest"}, {"edit": "swap"}],
        }

    def test_explicit_loopback_endpoint_only(self):
        advisor = LocalAdvisor(8123, timeout=0.25, model="chosen")
        self.http.assert_not_called()
        self.assertEqual(advisor.choose(self.context), 1)
        self.http.assert_called_once_with("127.0.0.1", 8123, timeout=0.25)
        call = self.conn.request.call_args
        self.assertEqual(call.args, ("POST", "/v1/chat/completions"))
        self.assertEqual(set(call.kwargs["headers"]), {"Accept", "Content-Type"})
        request = json.loads(call.kwargs["body"])
        self.assertEqual(request["model"], "chosen")
        self.assertFalse(request["stream"])
        self.assertEqual(json.loads(request["messages"][-1]["content"]), self.context)
        self.assertEqual((advisor.calls, advisor.failures, advisor.tokens), (1, 0, 20))
        self.conn.close.assert_called_once()

    def test_usage_includes_rejected_outputs_and_remains_unknown_after_missing_data(self):
        advisor = LocalAdvisor(1234)
        self.response.read.side_effect = [
            completion('{"choice":0}', 9),
            completion('{"choice":-1}', 5),
            completion(tokens=None),
            completion(tokens=12),
        ]
        self.assertEqual(advisor.choose(self.context), 0)
        with self.assertRaises(ValueError):
            advisor.choose(self.context)
        self.assertEqual(advisor.tokens, 14)
        self.assertEqual(advisor.choose(self.context), 1)
        self.assertIsNone(advisor.tokens)
        advisor.choose(self.context)
        self.assertEqual((advisor.calls, advisor.failures, advisor.tokens), (4, 1, None))

    def test_response_is_strictly_an_offered_integer(self):
        advisor = LocalAdvisor(1234)
        invalid = [
            "1",
            "[]",
            "null",
            "{}",
            '{"choice":true}',
            '{"choice":1.0}',
            '{"choice":"1"}',
            '{"choice":2}',
            '{"choice":-1}',
            '{"choice":1,"choice":0}',
            '{"choice":0,"code":"1+1"}',
            'markdown {"choice":1}',
            '{"choice":1} more',
            None,
            ["choice"],
        ]
        for content in invalid:
            with self.subTest(content=content):
                self.response.read.return_value = completion(content)
                with self.assertRaises(ValueError):
                    advisor.choose(self.context)
        self.assertEqual(advisor.calls, len(invalid))
        self.assertEqual(advisor.failures, len(invalid))

    def test_invalid_transport_or_envelope_is_safe_to_fall_back_from(self):
        for raw in (
            b"not json",
            b"null",
            b"[]",
            b"{}",
            b'{"choices":[]}',
            b'{"choices":[3]}',
            b'{"choices":[{"message":null}]}',
            b"\xff",
            completion() + b" " * 65536,
        ):
            advisor = LocalAdvisor(1234)
            self.response.read.return_value = raw
            with self.assertRaises(ValueError):
                advisor.choose(self.context)
            self.assertEqual((advisor.calls, advisor.failures, advisor.tokens), (1, 1, None))
        for error in (TimeoutError(), ConnectionRefusedError(), http.client.HTTPException()):
            advisor = LocalAdvisor(1234)
            self.conn.getresponse.side_effect = error
            with self.assertRaises(ValueError):
                advisor.choose(self.context)
            self.assertEqual((advisor.calls, advisor.failures, advisor.tokens), (1, 1, None))
        self.assertEqual(self.conn.close.call_count, self.http.call_count)

    def test_redirects_are_never_followed(self):
        advisor = LocalAdvisor(1234)
        self.response.status = 307
        with self.assertRaises(ValueError):
            advisor.choose(self.context)
        self.assertEqual(self.http.call_count, 1)
        self.assertEqual(self.conn.request.call_count, 1)
        self.response.read.assert_not_called()
        self.conn.close.assert_called_once()

    def test_invalid_configuration_and_context_never_connect(self):
        for port in (0, 65536, True, 3.2, "localhost:8080"):
            with self.assertRaises(ValueError):
                LocalAdvisor(port)
        for timeout in (None, True, -1, 0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                LocalAdvisor(8123, timeout)
        advisor = LocalAdvisor(1234)
        for change in ({"options": []}, {"name": "unrelated"}, {"bound": float("nan")}):
            with self.assertRaises(ValueError):
                advisor.choose({**self.context, **change})
        self.assertEqual(advisor.calls, 0)
        self.http.assert_not_called()
