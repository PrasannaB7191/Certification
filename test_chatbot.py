import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from chatbot import Chatbot, MAX_HISTORY_TURNS


class FakeModel:
    def __init__(self, response="Test response"):
        self.response = response
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(content=self.response)


class ChatbotTests(unittest.TestCase):
    def test_builds_prompt_and_returns_model_response(self):
        model = FakeModel("Hello from the test model.")
        chatbot = Chatbot(model=model)

        answer = chatbot.ask("  Hello?  ", [("Earlier question", "Earlier answer")])

        self.assertEqual(answer, "Hello from the test model.")
        self.assertIsInstance(model.messages[0], SystemMessage)
        self.assertEqual(
            [message.content for message in model.messages[1:]],
            ["Earlier question", "Earlier answer", "Hello?"],
        )
        self.assertIsInstance(model.messages[-1], HumanMessage)

    def test_rejects_empty_question_without_calling_model(self):
        model = FakeModel()
        chatbot = Chatbot(model=model)

        with self.assertRaisesRegex(ValueError, "enter a message"):
            chatbot.ask("   ")

        self.assertIsNone(model.messages)

    def test_limits_history_to_the_most_recent_turns(self):
        model = FakeModel()
        chatbot = Chatbot(model=model)
        history = [(f"question {index}", f"answer {index}") for index in range(12)]

        chatbot.ask("current question", history)

        self.assertEqual(len(model.messages), 1 + MAX_HISTORY_TURNS * 2 + 1)
        self.assertEqual(model.messages[1].content, "question 4")
        self.assertEqual(model.messages[-2].content, "answer 11")

    def test_rejects_empty_model_response(self):
        chatbot = Chatbot(model=FakeModel("  "))

        with self.assertRaisesRegex(RuntimeError, "empty or non-text"):
            chatbot.ask("Hello")

    def test_requires_api_key_when_creating_live_model(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY is missing"):
                Chatbot()


if __name__ == "__main__":
    unittest.main()
