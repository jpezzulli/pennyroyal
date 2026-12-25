"""Tekken v15 native image selection and the Rust-to-Python drain contract."""

import json
import os
import unittest
from multiprocessing import shared_memory
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from transformers.tokenization_mistral_common import MistralCommonTokenizer

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.mistral5 import VLM_ARCH, Mistral5Config  # noqa: E402
from sglang.srt.managers import rust_server  # noqa: E402
from sglang.srt.managers.mm_utils import (  # noqa: E402
    MultiModalityDataPaddingPatternMultimodalTokens,
    ShmPointerMMData,
)
from sglang.srt.managers.schedule_batch import MultimodalInputs  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestMistral5NativeSpec(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.tokenizer_dir = Path(directory.name)
        fixture = (
            Path(__file__).resolve().parents[6]
            / "rust/sglang-server/src/tokenizer_manager/tekken_fixture.json"
        )
        config = json.loads(fixture.read_text())
        config["image"] = dict(
            image_patch_size=14, spatial_merge_size=2, max_image_size=1540
        )
        tokenizer_file = cls.tokenizer_dir / "tekken.json"
        tokenizer_file.write_text(json.dumps(config))
        cls.processor = MistralCommonTokenizer(tokenizer_file)

    def setUp(self):
        self.model = SimpleNamespace(load_format="mistral")
        self.mm = SimpleNamespace(mm_process_config={})
        self.serving = SimpleNamespace(tokenizer_path=str(self.tokenizer_dir))
        host = rust_server.NativeMmHost.__new__(rust_server.NativeMmHost)
        host.model_config = SimpleNamespace(
            model_config_parser="mistral",
            hf_config=Mistral5Config(
                architectures=[VLM_ARCH],
                vision_config=dict(
                    patch_size=14,
                    spatial_merge_size=2,
                    image_size=1540,
                    num_channels=3,
                    mm_projector_id="patch_merge",
                ),
            ),
        )
        host.server_args = SimpleNamespace(
            model_impl="sglang", skip_tokenizer_init=False, chat_template=None
        )
        host._processor = self.processor
        host._use_feature_shm = Mock(return_value=False)
        self.host = host
        context = patch.multiple(
            rust_server,
            get_model=Mock(return_value=self.model),
            get_mm=Mock(return_value=self.mm),
            get_serving=Mock(return_value=self.serving),
        )
        context.start()
        self.addCleanup(context.stop)

    def test_resolves_vision_spec_and_typed_constructor(self):
        spec = self.host.resolve_native_spec()
        expected = dict(
            feature_shm=False,
            image_token_id=10,
            image_break_token_id=12,
            image_end_token_id=13,
            patch_size=14,
            merge_size=2,
            max_image_size=1540,
        )
        self.assertEqual(spec, rust_server.NativeMistral5MmSpec(**expected))
        with patch("sglang.srt.rust_extensions.load_rust_extension") as load:
            constructor = load.return_value.MmSpec.mistral5
            self.assertIs(
                rust_server.RustServer._build_mm_spec(spec), constructor.return_value
            )
            constructor.assert_called_once_with(**expected)

    def test_rejects_non_native_or_overridden_processor_settings(self):
        hf_config = self.host.model_config.hf_config
        for target, name, value in (
            (self.model, "load_format", "safetensors"),
            (self.host.model_config, "model_config_parser", "hf"),
            (self.mm, "mm_process_config", {"image": {"max_pixels": 100}}),
            (self.host.server_args, "chat_template", "custom"),
            (self.host.server_args, "skip_tokenizer_init", True),
            (hf_config, "language_model_only", True),
            (hf_config, "image_break_token_id", 99),
            (hf_config.vision_config, "image_size", 1536),
            (hf_config.vision_config, "mm_projector_id", "mlp"),
            (
                self.host,
                "_processor",
                SimpleNamespace(tokenizer=self.processor.tokenizer),
            ),
        ):
            with self.subTest(name=name), patch.object(
                target, name, value, create=True
            ):
                self.assertIsNone(self.host.resolve_native_spec())

    def test_rejects_converted_tekken_and_external_python_processor(self):
        converted = self.tokenizer_dir / "tokenizer.json"
        converted.write_text("{}")
        self.addCleanup(converted.unlink, missing_ok=True)
        self.assertIsNone(self.host.resolve_native_spec())
        converted.unlink()

        with patch(
            "sglang.srt.managers.multimodal_processor.get_mm_processor_cls",
            return_value=object,
        ):
            self.assertIsNone(self.host.resolve_native_spec())

    def test_rejects_non_v15_or_missing_image_encoder(self):
        instruct = self.processor.tokenizer.instruct_tokenizer
        with patch.object(instruct.tokenizer, "_version", "v13"):
            self.assertIsNone(self.host.resolve_native_spec())
        with patch.object(instruct, "image_encoder", None):
            self.assertIsNone(self.host.resolve_native_spec())


class TestMistral5NativeDrain(CustomTestCase):
    def setUp(self):
        self.spec = rust_server.NativeMistral5MmSpec(
            feature_shm=False,
            image_token_id=10,
            image_break_token_id=12,
            image_end_token_id=13,
            patch_size=14,
            merge_size=2,
            max_image_size=1540,
        )
        self.pixels = [
            np.full((3, 56, 84), 1.5, dtype=np.float32),
            np.full((3, 28, 56), -2.5, dtype=np.float32),
        ]
        self.entry = SimpleNamespace(
            grids=[image.shape for image in self.pixels],
            features=np.concatenate([image.reshape(-1) for image in self.pixels]),
            shm_names=None,
            image_sizes=[(31, 65), (17, 51)],
            hashes=[101, 202],
            row_offsets=[[(1, 3), (5, 7)], [(10, 11)]],
        )

    def test_inline_uses_chw_views_and_pads_only_image_rows(self):
        with (
            patch.dict(os.environ, {"SGLANG_MM_PRECOMPUTE_HASH": "1"}),
            patch(
                "sglang.srt.managers.mm_utils.hash_feature",
                side_effect=AssertionError("scheduler loop must not hash features"),
            ),
        ):
            output = rust_server.NativeMmHost.build_native_mm(self.spec, self.entry)

        self.assertEqual(output.im_token_id, 10)
        self.assertIsNone(output.mrope_positions)
        self.assertIsNone(output.mrope_position_delta)
        self.assertEqual(len(output.mm_items), len(self.pixels))
        for index, item in enumerate(output.mm_items):
            self.assertEqual(item.feature.dtype, torch.float32)
            np.testing.assert_array_equal(item.feature.numpy(), self.pixels[index])
            self.assertEqual(
                item.image_sizes.tolist(), [list(self.entry.image_sizes[index])]
            )
            self.assertEqual(item.offsets, self.entry.row_offsets[index])
            self.assertEqual(item.hash, self.entry.hashes[index])

        self.entry.features[self.pixels[0].size] = 42
        self.assertEqual(output.mm_items[1].feature[0, 0, 0].item(), 42)
        ids = [3, 10, 10, 10, 12, 10, 10, 10, 13, 123, 10, 10, 13, 4]
        mm_inputs = MultimodalInputs(mm_items=output.mm_items, im_token_id=10)
        pad_a, pad_b = 1_000_101, 1_000_202
        self.assertEqual(
            MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(
                ids, mm_inputs
            ),
            [
                3,
                pad_a,
                pad_a,
                pad_a,
                12,
                pad_a,
                pad_a,
                pad_a,
                13,
                123,
                pad_b,
                pad_b,
                13,
                4,
            ],
        )

    def test_shared_memory_uses_one_chw_segment_per_image(self):
        segments = []
        try:
            for image in self.pixels:
                segment = shared_memory.SharedMemory(create=True, size=image.nbytes)
                segments.append(segment)
                segment.buf[:] = image.tobytes()
            self.entry.features = None
            self.entry.shm_names = [segment.name for segment in segments]
            output = rust_server.NativeMmHost.build_native_mm(self.spec, self.entry)
            for item, expected in zip(output.mm_items, self.pixels, strict=True):
                self.assertIsInstance(item.feature, ShmPointerMMData)
                self.assertEqual(item.feature.precomputed_hash, item.hash)
                np.testing.assert_array_equal(
                    item.feature.materialize().numpy(), expected
                )
                with self.assertRaises(FileNotFoundError):
                    shared_memory.SharedMemory(name=item.feature.shm_name)
        finally:
            for segment in segments:
                segment.close()
                try:
                    segment.unlink()
                except FileNotFoundError:
                    pass


if __name__ == "__main__":
    unittest.main()
