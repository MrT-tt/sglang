import unittest

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=4, suite="extra-a-test-npu")


def _npu_available() -> bool:
    npu = getattr(torch, "npu", None)
    return bool(npu is not None and npu.is_available())


@unittest.skipUnless(_npu_available(), "requires an Ascend NPU device")
class TestDSV41IndexLens(unittest.TestCase):
    """The fused indexer length tables must match their torch expressions."""

    def test_ratio_lens_match_torch(self):
        from sglang.srt.hardware_backend.npu.attention.dsv41_index_lens import (
            fill_ratio_lens,
        )

        torch.manual_seed(0)
        for n in (1, 7, 64):
            kv = torch.randint(0, 500, (n,), dtype=torch.int64, device="npu")
            for ratios in ((1,), (1, 2), (1, 2, 4)):
                variants = torch.tensor(list(ratios), dtype=torch.int32, device="npu")
                with_residual = any(r != 1 for r in ratios)
                seqused = torch.empty(
                    (len(ratios), n), dtype=torch.int32, device="npu"
                )
                residual = (
                    torch.empty((len(ratios), n), dtype=torch.int32, device="npu")
                    if with_residual
                    else None
                )
                fill_ratio_lens(kv, variants, seqused, residual)
                for index, ratio in enumerate(ratios):
                    self.assertTrue(
                        torch.equal(seqused[index], (kv // ratio).to(torch.int32)),
                        f"seqused n={n} ratio={ratio}",
                    )
                    if ratio == 1:
                        continue
                    self.assertTrue(
                        torch.equal(residual[index], (kv % ratio).to(torch.int32)),
                        f"residual n={n} ratio={ratio}",
                    )

    def test_visible_blocks_match_torch(self):
        from sglang.srt.hardware_backend.npu.attention.dsv41_index_lens import (
            fill_visible_blocks,
        )

        torch.manual_seed(0)
        for n in (1, 33, 256):
            pos = torch.randint(0, 4096, (n,), dtype=torch.int64, device="npu")
            for ratio, block, topk_blocks in ((2, 64, 8), (1, 128, 4), (4, 32, 16)):
                width = ratio * block
                out = torch.empty((n, 1), dtype=torch.int32, device="npu")
                fill_visible_blocks(
                    pos, out, block_width=width, topk_blocks=topk_blocks
                )
                want = (
                    torch.div(pos + width, width, rounding_mode="floor")
                    .clamp_min(1)
                    .clamp_max(topk_blocks)
                    .to(torch.int32)
                    .view(-1, 1)
                )
                self.assertTrue(torch.equal(out, want), f"n={n} width={width}")

    def test_strided_inputs_match_torch(self):
        """Padded views are addressed by stride, not by assuming contiguity."""
        from sglang.srt.hardware_backend.npu.attention.dsv41_index_lens import (
            fill_ratio_lens,
            fill_visible_blocks,
        )

        torch.manual_seed(0)
        n = 33
        ratios = (2, 4)
        # Every other element of a longer buffer: stride(0) == 2.
        kv_backing = torch.randint(0, 500, (2 * n,), dtype=torch.int64, device="npu")
        kv = kv_backing[::2]
        self.assertEqual(kv.stride(0), 2)

        variants = torch.tensor(list(ratios), dtype=torch.int32, device="npu")
        seqused = torch.empty((len(ratios), n), dtype=torch.int32, device="npu")
        residual = torch.empty((len(ratios), n), dtype=torch.int32, device="npu")
        fill_ratio_lens(kv, variants, seqused, residual)
        for index, ratio in enumerate(ratios):
            self.assertTrue(torch.equal(seqused[index], (kv // ratio).to(torch.int32)))
            self.assertTrue(torch.equal(residual[index], (kv % ratio).to(torch.int32)))

        pos_backing = torch.randint(0, 4096, (2 * n,), dtype=torch.int64, device="npu")
        pos = pos_backing[::2]
        out = torch.empty((n, 1), dtype=torch.int32, device="npu")
        fill_visible_blocks(pos, out, block_width=256, topk_blocks=8)
        want = (
            torch.div(pos + 256, 256, rounding_mode="floor")
            .clamp_min(1)
            .clamp_max(8)
            .to(torch.int32)
            .view(-1, 1)
        )
        self.assertTrue(torch.equal(out, want))

    def test_empty_batch_is_a_noop(self):
        """An idle rank has no rows; triton-ascend aborts on a zero-sized grid."""
        from sglang.srt.hardware_backend.npu.attention.dsv41_index_lens import (
            fill_ratio_lens,
            fill_visible_blocks,
        )

        kv = torch.empty(0, dtype=torch.int64, device="npu")
        variants = torch.tensor([1, 2], dtype=torch.int32, device="npu")
        seqused = torch.empty((2, 0), dtype=torch.int32, device="npu")
        fill_ratio_lens(kv, variants, seqused, None)
        self.assertEqual(seqused.numel(), 0)

        pos = torch.empty(0, dtype=torch.int64, device="npu")
        out = torch.empty((0, 1), dtype=torch.int32, device="npu")
        fill_visible_blocks(pos, out, block_width=128, topk_blocks=4)
        self.assertEqual(out.numel(), 0)


if __name__ == "__main__":
    unittest.main()
