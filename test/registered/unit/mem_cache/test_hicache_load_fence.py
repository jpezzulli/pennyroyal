"""CPU contract test for ordering HiCache load-back after model forwards."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.managers.cache_controller import CacheOperation, HiCacheController
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestHiCacheLoadFence(CustomTestCase):
    def test_start_loading_fences_transfer_stream_before_submission(self):
        controller = object.__new__(HiCacheController)
        op = CacheOperation(
            host_indices=torch.tensor([0], dtype=torch.int64),
            device_indices=torch.tensor([1], dtype=torch.int64),
            node_id=7,
        )
        controller.load_queue = [op]
        controller.ack_load_queue = []
        controller.layer_num = 1
        start_event = MagicMock()
        controller.layer_done_counter = SimpleNamespace(
            update_producer=MagicMock(return_value=0),
            events=[SimpleNamespace(start_event=start_event, complete=MagicMock())],
        )
        controller._move_op_indices = MagicMock(
            return_value=(op.host_indices, op.device_indices, None)
        )
        controller._l2_load_transfers = MagicMock(return_value=[])
        controller._num_tokens_by_pool = MagicMock(return_value={"kv": 1})
        controller._transfer_num_bytes = MagicMock(return_value=1)

        call_order = []
        transfer_stream = MagicMock()
        transfer_stream.wait_stream.side_effect = lambda stream: call_order.append(
            ("fence", stream)
        )
        completion = SimpleNamespace(
            start_event=MagicMock(),
            finish_event=MagicMock(),
            timing_enabled=False,
        )
        submit = MagicMock(
            side_effect=lambda *args, **kwargs: (
                call_order.append(("submit", None)) or completion
            )
        )
        controller.l2_transfer_engine = SimpleNamespace(
            host_to_device_stream=transfer_stream,
            submit_host_to_device=submit,
        )
        controller.load_fence_stream = object()

        producer_id = controller.start_loading()

        self.assertEqual(producer_id, 0)
        self.assertEqual(
            call_order,
            [("fence", controller.load_fence_stream), ("submit", None)],
        )
        transfer_stream.wait_stream.assert_called_once_with(
            controller.load_fence_stream
        )
        submit.assert_called_once()

    def _shared_restore_req(self, input_ids, output_ids=()):
        req = Req(
            rid="shared-restore",
            origin_input_text="",
            origin_input_ids=array("q", input_ids),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.output_ids = array("q", output_ids)
        req._refresh_fill_ids()
        return req

    def test_shared_load_back_compares_current_matched_tokens(self):
        fresh = self._shared_restore_req([11, 12, 13, 14, 15, 16])
        fresh.prefix_indices = torch.tensor([101, 102])
        fresh.host_hit_length = 3

        continuation = self._shared_restore_req([21, 22, 23], [24])
        continuation.set_extend_range(1, 3)
        continuation.output_ids.extend([25, 26])
        continuation._refresh_fill_ids()
        continuation.prefix_indices = torch.tensor([201, 202])
        continuation.host_hit_length = 3

        auxiliary = self._shared_restore_req([31, 32, 33, 34, 35, 36])
        auxiliary.prefix_indices = torch.tensor([301, 302])
        auxiliary.mamba_pool_idx = torch.tensor([401])
        auxiliary.mamba_host_hit_length = 1
        auxiliary.last_node = 99

        self.assertIsNone(fresh.extend_range)
        self.assertEqual(
            (continuation.extend_range.start, continuation.extend_range.end), (1, 3)
        )
        cases = [
            ("fresh", fresh, [11, 12, 13, 14, 15], 3, {}),
            ("stale_continuation", continuation, [21, 22, 23, 24, 25], 3, {}),
            (
                "auxiliary_resident_suffix",
                auxiliary,
                [31, 32, 33, 34],
                0,
                {
                    ComponentType.MAMBA: [
                        SimpleNamespace(host_indices=torch.tensor([401]))
                    ]
                },
            ),
        ]
        for name, req, expected_tokens, physical_span, comp_xfers in cases:
            with self.subTest(name=name):
                cache = object.__new__(UnifiedRadixCache)
                cache._shared_host_pool_enabled = MagicMock(return_value=True)
                cache._shared_prefix_identity = MagicMock(return_value=(3, 4))
                cache.tree_core = MagicMock()
                cache.tree_core.build_load_back_spec.return_value = (
                    SimpleNamespace(host_indices=torch.arange(physical_span)),
                    comp_xfers,
                )
                cache.tree_core.is_eagle = False
                cache.tree_core.is_full_device_evicted.return_value = False
                cache.tree_core.collect_full_device_indices.return_value = torch.tensor(
                    [303, 304]
                )
                cache.sidecar_pool_specs = []
                cache.load_back_threshold = 1
                cache.page_size = 1
                cache.cache_controller = MagicMock()
                cache._component_available_size = MagicMock()
                cache._shared_intent_agree = MagicMock(return_value=False)

                self.assertFalse(
                    cache._load_back_transfers(
                        node_id=7,
                        mem_quota=None,
                        req=req,
                        result=SimpleNamespace(delta=0),
                        ancestor_lock_params=object(),
                        host_anchor_params=object(),
                        reservation_id=17,
                    )
                )
                cache._shared_intent_agree.assert_called_once()
                kwargs = cache._shared_intent_agree.call_args.kwargs
                self.assertEqual(list(kwargs["token_sequence"]), expected_tokens)
                self.assertEqual(kwargs["span"], physical_span)
                cache.cache_controller.load.assert_not_called()
                cache._component_available_size.assert_not_called()
                cache.tree_core.commit_load_back.assert_not_called()


if __name__ == "__main__":
    unittest.main()
