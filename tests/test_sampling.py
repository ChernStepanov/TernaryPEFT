# SPDX-License-Identifier: Apache-2.0
import unittest

from ternarypeft.sampling import iter_cycled_indices


class CycledIndexTests(unittest.TestCase):
    def test_complete_epochs_cover_each_example_once(self):
        samples = list(iter_cycled_indices(length=5, steps=10, seed=13))
        for epoch in (0, 1):
            indices = [index for row_epoch, _, index in samples if row_epoch == epoch]
            self.assertCountEqual(indices, range(5))

    def test_partial_epoch_has_no_duplicate_examples(self):
        samples = list(iter_cycled_indices(length=5, steps=8, seed=13))
        first_epoch = [index for epoch, _, index in samples if epoch == 0]
        second_epoch = [index for epoch, _, index in samples if epoch == 1]
        self.assertEqual(len(set(first_epoch)), 5)
        self.assertEqual(len(second_epoch), 3)
        self.assertEqual(len(set(second_epoch)), 3)

    def test_replay_is_deterministic_and_skippable_for_resume(self):
        full = list(iter_cycled_indices(length=7, steps=19, seed=42))
        resume_stream = iter_cycled_indices(length=7, steps=19, seed=42)
        for _ in range(11):
            next(resume_stream)
        resumed = list(resume_stream)
        self.assertEqual(full[11:], resumed)
        self.assertEqual(full, list(iter_cycled_indices(length=7, steps=19, seed=42)))
        self.assertNotEqual(full, list(iter_cycled_indices(length=7, steps=19, seed=43)))

    def test_rejects_empty_data_and_negative_steps(self):
        with self.assertRaises(ValueError):
            list(iter_cycled_indices(length=0, steps=1, seed=1))
        with self.assertRaises(ValueError):
            list(iter_cycled_indices(length=3, steps=-1, seed=1))


if __name__ == "__main__":
    unittest.main()
