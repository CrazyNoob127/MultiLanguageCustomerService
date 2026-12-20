import json
import unittest
from unittest.mock import patch

import requests

from app.main import stream_events


def packet(text="", **metadata):
    return json.dumps({"message": {"content": text}, **metadata}).encode()


def parse(event):
    name, data = event.rstrip("\n").split("\n")
    return name.removeprefix("event: "), json.loads(data.removeprefix("data: "))


class StreamTests(unittest.TestCase):
    def read(self, lines):
        with patch("app.main.requests.post") as post:
            post.return_value.__enter__.return_value.iter_lines.return_value = lines
            result = [parse(frame) for frame in stream_events({})]
            post.return_value.__exit__.assert_called_once()
            return result

    def test_split_unicode_escapes(self):
        answer = '请查看 "订单"\n日本語 🎧 \\ 3 < 4'
        content = json.dumps({"answer": answer}, ensure_ascii=True)
        events = self.read([packet(c) for c in content] + [packet(done=True)])
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1]["message"], answer)
        self.assertEqual("".join(data["text"] for _, data in events[:-1]), answer)

    def test_upstream_eof_after_delta(self):
        events = self.read([packet('{"answer":"未完成')])
        self.assertEqual([name for name, _ in events], ["delta", "error"])
        self.assertEqual(events[-1][1]["code"], 502)

    def test_reject_truncation_and_invalid_data(self):
        for line in (packet(done_reason="length", done=True), b'bad data',
                     packet('{"answer":""}', done=True), b'{"error":"failed"}'):
            with self.subTest(line=line):
                self.assertEqual(self.read([line])[0][0], "error")

    def test_split_think_tag_never_exposed(self):
        events = self.read([packet('{"answer":"<thi'), packet('nk>hidden</think>"}'), packet(done=True)])
        self.assertEqual([name for name, _ in events], ["error"])

    def test_connection_failure_and_timeout(self):
        for error, code in [(requests.ConnectionError(), 503), (requests.Timeout(), 504)]:
            with patch("app.main.requests.post", side_effect=error):
                event, = stream_events({})
                name, data = parse(event)
                self.assertEqual((name, data["code"]), ("error", code))

    def test_client_close_releases_upstream(self):
        with patch("app.main.requests.post") as post:
            post.return_value.__enter__.return_value.iter_lines.return_value = [packet('{"answer":"第一段')]
            stream = stream_events({})
            self.assertEqual(parse(next(stream))[0], "delta")
            stream.close()
            post.return_value.__exit__.assert_called_once()
