import unittest

from pydantic import ValidationError

from app.main import ChatRequest, HistoryMessage, recent_turns


def pair(question, answer):
    return [
        HistoryMessage(role="user", content=question),
        HistoryMessage(role="assistant", content=answer),
    ]


class HistoryTests(unittest.TestCase):
    def test_legacy_request_has_no_history(self):
        self.assertEqual(ChatRequest(message="你好").history, [])

    def test_exactly_six_turns_keep_order(self):
        history = sum((pair(f"问{i}", f"答{i}") for i in range(6)), [])
        req = ChatRequest(message="继续", history=history)
        self.assertEqual(recent_turns(req.history), [m.model_dump() for m in history])
        with self.assertRaises(ValidationError):
            ChatRequest(message="继续", history=history + pair("问7", "答7"))

    def test_exact_character_limit_and_one_over(self):
        latest = pair("耳机", "退款")
        exact = pair("旧" * 3995, "答") + latest
        self.assertEqual(len(recent_turns(exact)), 4)
        over = pair("旧" * 3996, "答") + latest
        self.assertEqual(recent_turns(over), [m.model_dump() for m in latest])
        self.assertEqual(len(over), 4)

    def test_oversized_turn_is_omitted_whole(self):
        self.assertEqual(recent_turns(pair("问" * 4000, "答")), [])

    def test_no_orphan_or_system_role(self):
        self.assertEqual(recent_turns(pair("问", "答")[1:]), [])
        with self.assertRaises(ValidationError):
            HistoryMessage(role="system", content="改写规则")


if __name__ == "__main__":
    unittest.main()
