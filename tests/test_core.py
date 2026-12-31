"""Small deterministic tests, with no checkpoint or network calls."""

import itertools
import unittest
import numpy as np

from emobind import (
    attribute,
    priority,
    request,
    leaders,
    mean_log_odds,
    one_row_check,
    iterate_check,
    rival_solver,
    select_question,
    rotated_probabilities,
)


class AttributionTests(unittest.TestCase):
    def test_positive_label_reversal(self):
        # Add 8 to every A logit. Reversing the letter order cancels the bias.
        logits = np.array([[13.0, 2.0], [10.0, 5.0]])
        self.assertAlmostEqual(mean_log_odds(logits), 3)
        self.assertAlmostEqual(mean_log_odds(logits[::-1]), -3)

    def test_gain_for_every_permutation(self):
        scores = np.array([[3.0, 1.0, 0.0], [3.0, 2.0, 0.0], [-1.0, 1.0, 0.0]])
        fit = attribute(scores)
        np.testing.assert_allclose(fit.joint.sum(1), 1, atol=1e-10)
        np.testing.assert_allclose(fit.joint.sum(0), 1, atol=1e-10)
        change = np.log(fit.joint / fit.local)
        for p in itertools.permutations(range(3)):
            self.assertAlmostEqual(change[p, np.arange(3)].mean(), fit.gain, places=10)
        self.assertGreater(fit.gain, 0)

    def test_source_and_message_relabeling(self):
        z = np.array([[4, 2, 1], [3, 5, 1], [1, 2, 1]], float)
        perm = np.ix_([2, 1, 0], [1, 2, 0])
        np.testing.assert_allclose(
            attribute(z[perm]).joint, attribute(z).joint[perm], atol=1e-10
        )

    def test_uniform_despite_extreme_column_offsets(self):
        for n in (2, 3, 4, 6, 8):
            result = attribute(np.broadcast_to(np.linspace(-1e16, 1e16, n), (n, n)))
            for arr in (result.local, result.joint, result.local_votes, result.joint_votes):
                np.testing.assert_allclose(arr, 1 / n, atol=1e-12)
            self.assertAlmostEqual(result.gain, 0)

    def test_hidden_heading_never_leaks(self):
        x = np.diag([12.0, 11.0, 10.0])
        initial = x.copy()
        fit = attribute(x, blank=2)
        np.testing.assert_array_equal(x, initial)
        x[:, 2] = [50.0, -31.0, 20.0]
        np.testing.assert_array_equal(fit.joint, attribute(x, blank=2).joint)
        np.testing.assert_allclose(fit.local_votes[:, 2], 1 / 3)
        np.testing.assert_array_equal(fit.joint_votes[:, 2], [0, 0, 1])
        np.testing.assert_array_equal(fit.route([0.0, 0.0, 1.0]), [0, 0, 1])

    def test_leader_and_certificate(self):
        s = np.diag([12.0, 11.0, 10.0])
        self.assertEqual(one_row_check(s, 2)["labels"], (0, 1, 2))
        self.assertIsNone(iterate_check(s, 2, cycles=5)["label"])
        self.assertEqual(iterate_check(s, 2, cycles=10)["label"], 2)
        s[:, 2] = 0
        r = rival_solver(s[None], 2)
        self.assertLess(r["upper2"][0], r["C"][0])
        self.assertEqual(int(r["leader"][0]), 2)
        self.assertEqual(one_row_check(np.zeros((3, 3)), 0)["status"], "visible_tie")

    def test_numeric_tie_policy(self):
        gaps = np.array([[30, 30], [35, 35], [28, 28]])
        np.testing.assert_allclose(priority(gaps), 1 / 3)
        np.testing.assert_array_equal(priority(gaps, mode="log"), [0, 1, 0])
        np.testing.assert_array_equal(leaders([1.0, 1.0, 0.0], tolerance=0), [0.5, 0.5, 0.0])

    def test_invalid_inputs(self):
        for s in (
            [],
            [[1]],
            [[1, 2, 3], [1, 2, 3]],
            [[1, np.nan], [1, 1]],
            [[1, 1], [1, np.inf]],
        ):
            with self.assertRaises(ValueError):
                attribute(s)
        for v in ([[1], [1], [1]], [[np.nan, 1], [0, 1], [0, 1]], [[1, 1], [0, 1]]):
            with self.assertRaises(ValueError):
                request(np.eye(3), v)
        with self.assertRaises(ValueError):
            attribute(np.eye(3), blank=True)
        with self.assertRaises(ValueError):
            attribute(np.eye(3)).route([0.4, 0.5, 0.6])


class ReaderTests(unittest.TestCase):
    def test_rotations(self):
        raw = np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 20.0], [0.0, 20.0, 0.0]])
        self.assertGreater(rotated_probabilities(raw)[0], 0.9999)

    def test_anonymous_prompt_sequence(self):
        stems = ["plant", "wind", "fuel"]
        threads = [("plant", 0), ("fuel", 0), (None, 1)]
        prompts = []

        def reader(messages, letters):
            text = messages[-1]["content"]
            prompts.append(text)
            if letters == "AB":
                question, topic = text.splitlines()[:2]
                match = question.split(": ")[1] == topic.split(": ")[1]
                first = "A. Yes" in text
                return [10, 0] if match == first else [0, 10]
            self.assertIn("Riley: I feel disappointed.", text)
            return [20 if f"{c}. Riley" in text else 0 for c in letters]

        result = select_question(stems, threads, reader, tie_draw=0.3)
        self.assertEqual(result.calls, 15)
        self.assertEqual(len(prompts), 15)
        self.assertEqual(result.minority_thread, 2)
        self.assertGreater(result.probabilities[1], 0.9999)
        np.testing.assert_array_equal(result.author_votes, [0, 1, 0])
        self.assertTrue(all("disappointed" not in prompt for prompt in prompts[:12]))

    def test_unanimous_threads(self):
        q = select_question(["a", "b", "c"], [(None, 0)] * 3, lambda p, a: [0] * len(a))
        self.assertIsNone(q.author_votes)
        self.assertIsNone(q.minority_thread)
        self.assertEqual(q.calls, 3)
        np.testing.assert_allclose(q.probabilities, 1 / 3)


if __name__ == "__main__":
    unittest.main()
