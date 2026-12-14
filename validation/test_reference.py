import unittest

import torch

from reference import BF16, Reference, compact_attention, rotate


class AttentionTest(unittest.TestCase):
    def test_selection_excludes_the_future_and_keeps_incomplete_groups(self) -> None:
        model = Reference(
            {
                "test.indexer.index_qk_proj.weight": torch.eye(640, dtype=BF16),
                "test.indexer.q_layernorm.weight": torch.zeros(128, dtype=BF16),
                "test.indexer.k_layernorm.weight": torch.zeros(128, dtype=BF16),
            }
        )
        values = torch.zeros(2, 2057, 640, dtype=BF16)
        values[:, :, 127:512:128] = 1
        values[:, :, -1] = 1
        values[1, 9:12, -1] = -1
        values[1, 20:24, -1] = -1
        visible = ~model.attention_mask("test", values)[:, 0]
        self.assertFalse(visible.triu(diagonal=1).any())
        for size in range(2048, 2058):
            groups, tail = divmod(size, 4)
            for batch in (0, 1):
                complete = list(range(groups))
                if batch == 1:
                    complete.sort(key=lambda group: group in (2, 5))
                expected = [
                    group * 4 + offset
                    for group in sorted(complete[:512])
                    for offset in range(4)
                ]
                expected.extend(range(size - tail, size))
                actual = torch.nonzero(visible[batch, size - 1]).flatten()
                self.assertEqual(actual.tolist(), expected)

    def test_pooled_rotary_positions_start_at_the_first_token(self) -> None:
        values = torch.ones(1, 2064, 1, 128, dtype=BF16)
        expected = rotate(values)[:, ::4]
        self.assertTrue(torch.equal(rotate(values[:, ::4], stride=4), expected))

    def test_compaction_preserves_masked_values_across_the_last_tile(self) -> None:
        for length in (7, 95, 96, 97, 104):
            hidden = torch.arange(length).remainder(8).to(BF16)
            values = torch.stack((hidden, -hidden), dim=1)[None, :, :, None]
            scores = torch.zeros(1, 16, length, length)
            mask = torch.ones(length, length, dtype=torch.bool).triu(diagonal=1)
            mask[:, 1::3] = True
            scores.masked_fill_(mask, 1000)
            actual = compact_attention(scores, mask, values)
            weights = scores.masked_fill(mask, -torch.inf).softmax(-1).to(BF16)
            expected = torch.einsum(
                "bhts,bshd->bthd", weights, values.repeat_interleave(8, dim=2)
            )
            self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
