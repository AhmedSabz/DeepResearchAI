import tempfile
import unittest

from pathlib import Path

from ui_backend import (
    initial_state,
    run_research,
    citation_stats,
    markdown_report,
    save_session,
    list_sessions,
    delete_session,
    demo_session
)


class FakeGraph:

    def stream(self, state, **kwargs):

        yield {
            "research": {
                "research_round": 1,

                "previous_queries": [
                    "GPU research"
                ]
            }
        }

        yield {
            "context": {
                "sources": [
                    {
                        "title": "Test",

                        "url": (
                            "https://example.com"
                        ),

                        "content": "Test evidence"
                    }
                ]
            }
        }

        yield {
            "generation": {
                "answer": "A test finding. [1]",

                "termination_reason": (
                    "Test complete"
                )
            }
        }


class EmptyGraph:

    def stream(self, state, **kwargs):

        yield {
            "planning": {
                "research_queries": [
                    "test"
                ]
            }
        }


class BackendTests(unittest.TestCase):

    def test_state(self):

        self.assertEqual(
            initial_state(" test ", 2)["question"],
            "test"
        )

        self.assertEqual(
            initial_state("test", 2)["max_rounds"],
            2
        )

        invalid_inputs = [
            ("", 1),
            ("test", 0),
            ("test", 4),
            ("a" * 4001, 1)
        ]

        for question, rounds in invalid_inputs:

            with self.assertRaises(ValueError):

                initial_state(
                    question,
                    rounds
                )


    def test_stream(self):

        events = []

        session = run_research(
            FakeGraph(),
            "test",
            1,

            lambda node, state: (
                events.append(node)
            )
        )

        self.assertEqual(
            events,

            [
                "research",
                "context",
                "generation"
            ]
        )

        self.assertEqual(
            session["result"]["research_round"],
            1
        )

        self.assertEqual(
            citation_stats(
                session["result"]
            )["validity"],
            1
        )

        self.assertIn(
            "https://example.com",

            markdown_report(
                session["result"]
            )
        )


    def test_empty_report(self):

        with self.assertRaises(RuntimeError):

            run_research(
                EmptyGraph(),
                "test",
                1
            )


    def test_citations(self):

        state = {
            "answer": "[1] [99] [1]",
            "sources": [{}]
        }

        self.assertEqual(
            citation_stats(state)["invalid"],
            1
        )

        self.assertEqual(
            citation_stats(state)["cited_ids"],
            [1]
        )

        state["answer"] = "No citations."

        self.assertIsNone(
            citation_stats(state)["validity"]
        )


    def test_history(self):

        with tempfile.TemporaryDirectory() as temp:

            session = run_research(
                FakeGraph(),
                "test",
                1
            )

            path = save_session(
                session,
                temp
            )

            self.assertTrue(
                path.exists()
            )

            (Path(temp) / "bad.json").write_text(
                "bad JSON"
            )

            self.assertEqual(
                list_sessions(temp)[0]["id"],
                session["id"]
            )

            delete_session(
                session["id"],
                temp
            )

            self.assertEqual(
                list_sessions(temp),
                []
            )

            with self.assertRaises(ValueError):

                delete_session(
                    "../escape",
                    temp
                )


    def test_demo(self):

        self.assertEqual(
            demo_session()["mode"],
            "demo"
        )

        with tempfile.TemporaryDirectory() as temp:

            with self.assertRaises(ValueError):

                save_session(
                    demo_session(),
                    temp
                )


if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )