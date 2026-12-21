"""Focused tests for the Mistral 5 Nano torch grouping aligner
(``_m5_align_block_size``).

Grouped expert execution uses this aligner during eager prefill and can also
run during decode graph capture on SM120.
Assigning a Python scalar to ``real_block_counts[sentinel]`` triggered a
CPU-to-GPU copy that broke capture. These tests pin the exact alignment contract — invalid
routes, -1 and out-of-range ids, all-empty input, stable pair order, output
dtypes/shapes — against an independent bucket-loop oracle on plain CPU, and
replay the real capture on a CUDA device with changed routes in the same
input buffer.
"""

import unittest

import torch

from sglang.srt.layers.quantization.mistral5_quant import _m5_align_block_size
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _reference_align(topk_ids, block_size, num_experts):
    """Naive contract oracle (plain Python loops, no shared code path).

    Buckets run 0..num_experts with invalid/out-of-range ids in the trailing
    sentinel bucket; each bucket occupies ``ceil(count/block)*block`` slots in
    bucket order, tokens appear in first-seen order, padding slots hold
    ``numel``; the block table mirrors the real buckets and leaves the
    sentinel bucket's blocks and any unused tail at -1.
    """
    flat = topk_ids.reshape(-1).tolist()
    n = len(flat)
    buckets = [[] for _ in range(num_experts + 1)]
    for idx, eid in enumerate(flat):
        buckets[eid if 0 <= eid < num_experts else num_experts].append(idx)
    padded = [(len(b) + block_size - 1) // block_size * block_size for b in buckets]
    npad = sum(padded)
    cap = (
        (n + (num_experts + 1) * (block_size - 1) + block_size - 1) // block_size
    ) * block_size
    offsets = [sum(padded[:i]) for i in range(num_experts + 1)]
    sorted_ids = [n] * cap
    for i, bucket in enumerate(buckets):
        sorted_ids[offsets[i] : offsets[i] + len(bucket)] = bucket
    expert_ids = [-1] * (cap // block_size)
    bi = 0
    for eid in range(num_experts):  # the sentinel bucket contributes no blocks
        for _ in range(padded[eid] // block_size):
            expert_ids[bi] = eid
            bi += 1
    return sorted_ids, expert_ids, npad


def _check_against_oracle(tc, ids, block_size, num_experts):
    sorted_ids, expert_ids, npad = _m5_align_block_size(ids, block_size, num_experts)
    ref_sorted, ref_experts, ref_np = _reference_align(ids, block_size, num_experts)
    tc.assertEqual(sorted_ids.dtype, torch.int32)
    tc.assertEqual(expert_ids.dtype, torch.int32)
    tc.assertEqual(npad.dtype, torch.int32)
    tc.assertEqual(sorted_ids.shape, (len(ref_sorted),))
    tc.assertEqual(expert_ids.shape, (len(ref_experts),))
    tc.assertEqual(npad.numel(), 1)
    tc.assertEqual(sorted_ids.tolist(), ref_sorted, "sorted_token_ids mismatch")
    tc.assertEqual(expert_ids.tolist(), ref_experts, "expert_ids mismatch")
    tc.assertEqual(npad.tolist(), [ref_np], "num_tokens_post_padded mismatch")


class TestMistral5AlignerOracle(CustomTestCase):
    """CPU contract checks: invalid routes, -1 and out-of-range ids, skew at
    tile edges, the all-empty input, and stable first-seen pair order."""

    def test_mixed_valid_invalid_and_out_of_range(self):
        ids = torch.tensor(
            [[0, -1], [7, 8], [3, -1], [-1, 12345], [4, 5]], dtype=torch.int32
        )
        _check_against_oracle(self, ids, 4, 8)

    def test_all_invalid(self):
        ids = torch.tensor([[-1, 8], [99, -1], [512, 3000]], dtype=torch.int32)
        for bm in (4, 32):
            with self.subTest(bm=bm):
                _check_against_oracle(self, ids, bm, 8)
        _, expert_ids, npad = _m5_align_block_size(ids, 4, 8)
        self.assertTrue((expert_ids == -1).all(), "all-invalid blocks must be -1")
        self.assertEqual(npad.item(), (6 + 3) // 4 * 4)  # sentinel bucket only

    def test_skew_at_tile_edges(self):
        # bucket counts land exactly on, one past, and one short of block
        # boundaries, with invalid routes mixed in
        ids = torch.tensor(
            [0] * 8 + [1] * 9 + [2] * 15 + [3] * 1 + [-1] * 3, dtype=torch.int32
        )
        _check_against_oracle(self, ids, 8, 4)

    def test_empty(self):
        ids = torch.zeros((0, 4), dtype=torch.int32)
        _check_against_oracle(self, ids, 32, 8)
        sorted_ids, expert_ids, npad = _m5_align_block_size(ids, 32, 8)
        self.assertEqual(npad.item(), 0)
        self.assertTrue((sorted_ids == 0).all())
        self.assertTrue((expert_ids == -1).all())

    def test_stable_pair_order(self):
        ids = torch.tensor([[2, 0, 2], [-1, 2, 0]], dtype=torch.int32)
        _check_against_oracle(self, ids, 4, 4)
        # first-seen order explicitly: bucket 0 = [1, 5], bucket 2 = [0, 2, 4],
        # sentinel (the -1) = [3]
        sorted_ids, _, _ = _m5_align_block_size(ids, 4, 4)
        self.assertEqual([p for p in sorted_ids.tolist() if p != 6], [1, 5, 0, 2, 4, 3])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for graph capture")
class TestMistral5AlignerGraphCapture(CustomTestCase):
    """Grouped graph capture must keep the sentinel update on the device."""

    def test_capture_replay_with_changed_routes(self):
        bm, e = 32, 8
        ids = torch.tensor(
            [[0, -1, 7], [8, 3, 3], [5, -1, 0], [1, 2, 99]],
            dtype=torch.int32,
            device="cuda",
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):  # allocator warmup
            _m5_align_block_size(ids, bm, e)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):  # raised on the CPU-scalar setitem
            sorted_ids, expert_ids, npad = _m5_align_block_size(ids, bm, e)

        # same input buffer, different routes, replay must match eager
        new_ids = torch.tensor(
            [[7, 7, 7], [0, -1, 0], [5, 5, 3], [4, -1, 4]],
            dtype=torch.int32,
            device="cuda",
        )
        ids.copy_(new_ids)
        graph.replay()
        torch.cuda.synchronize()
        ref = _m5_align_block_size(new_ids, bm, e)
        self.assertTrue(torch.equal(sorted_ids, ref[0]), "replay sorted mismatch")
        self.assertTrue(torch.equal(expert_ids, ref[1]), "replay experts mismatch")
        self.assertTrue(torch.equal(npad, ref[2]), "replay npad mismatch")


if __name__ == "__main__":
    unittest.main()
