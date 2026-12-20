from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest

from sglang.srt.distributed.parallel_state_wrapper import ParallelState
from sglang.srt.managers import tp_worker
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def make_worker(monkeypatch):
    def create_worker(
        profile,
        *,
        rust=True,
        device="cuda",
        parallel=None,
        config_overrides=None,
        spec_overrides=None,
        model_overrides=None,
        disaggregation_mode="null",
        dllm=False,
        skip_tokenizer_init=False,
        is_draft_worker=False,
    ):
        flash_next = profile == "flash-next"
        architecture = (
            "Qwen4ExpForConditionalGeneration"
            if flash_next
            else "Mistral5ForConditionalGeneration"
        )
        model_config = dict(
            hf_config=SimpleNamespace(architectures=[architecture]),
            is_generation=True,
            is_multimodal=flash_next,
            is_lm_only=not flash_next,
            is_multi_layer_eagle=False,
            quantization="modelopt_fp4" if flash_next else "mistral5_mxfp4",
            model_config_parser="auto" if flash_next else "mistral",
        )
        spec = dict(
            speculative_algorithm="EAGLE" if flash_next else None,
            speculative_draft_model_path="target" if flash_next else None,
            speculative_draft_model_revision="revision" if flash_next else None,
            speculative_eagle_topk=1 if flash_next else None,
            speculative_token_map="vocab.pt" if flash_next else None,
        )
        model = dict(
            model_path="target",
            revision="revision",
            trust_remote_code=False,
            load_format="fastsafetensors" if flash_next else "mistral",
        )
        model_config.update(config_overrides or {})
        spec.update(spec_overrides or {})
        model.update(model_overrides or {})

        loaders = SimpleNamespace(
            processor=Mock(return_value=sentinel.processor),
            processor_tokenizer=Mock(return_value=sentinel.tokenizer),
            tokenizer=Mock(return_value=sentinel.tokenizer),
        )
        monkeypatch.setenv("SGLANG_RUST_SERVER", str(int(rust)))
        monkeypatch.setattr(tp_worker, "get_processor", loaders.processor)
        monkeypatch.setattr(
            tp_worker, "get_tokenizer_from_processor", loaders.processor_tokenizer
        )
        monkeypatch.setattr(tp_worker, "get_tokenizer", loaders.tokenizer)
        monkeypatch.setattr(
            tp_worker,
            "get_device",
            lambda: SimpleNamespace(device=device, random_seed=0),
        )
        monkeypatch.setattr(tp_worker, "get_model", lambda: SimpleNamespace(**model))
        monkeypatch.setattr(tp_worker, "get_spec", lambda: SimpleNamespace(**spec))
        monkeypatch.setattr(
            tp_worker,
            "get_disagg",
            lambda: SimpleNamespace(disaggregation_mode=disaggregation_mode),
        )
        monkeypatch.setattr(
            tp_worker,
            "get_serving",
            lambda: SimpleNamespace(
                skip_tokenizer_init=skip_tokenizer_init,
                tokenizer_path="target",
                tokenizer_mode="auto",
                tokenizer_backend="huggingface",
            ),
        )
        monkeypatch.setattr(
            tp_worker,
            "get_schedule",
            lambda: SimpleNamespace(disable_overlap_schedule=False),
        )
        monkeypatch.setattr(tp_worker, "get_pp_group", Mock())
        monkeypatch.setattr(
            tp_worker,
            "get_world_group",
            lambda: SimpleNamespace(cpu_group=None, ranks=[0]),
        )
        monkeypatch.setattr(
            tp_worker, "broadcast_pyobj", lambda values, *args, **kwargs: values
        )
        monkeypatch.setattr(tp_worker, "set_random_seed", Mock())
        monkeypatch.setattr(
            tp_worker.TpModelWorker,
            "_init_model_config",
            lambda self: setattr(self, "model_config", SimpleNamespace(**model_config)),
        )
        monkeypatch.setattr(
            tp_worker.TpModelWorker,
            "_init_model_runner",
            lambda self: setattr(self, "_model_runner", SimpleNamespace(device=device)),
        )
        monkeypatch.setattr(
            tp_worker.TpModelWorker,
            "_init_dllm_algorithm",
            lambda self: setattr(
                self, "dllm_algorithm", sentinel.dllm if dllm else None
            ),
        )
        worker = tp_worker.TpModelWorker(
            server_args=SimpleNamespace(is_ep_joiner=False),
            gpu_id=0,
            ps=ParallelState.trivial(**(parallel or {})),
            nccl_port=0,
            is_draft_worker=is_draft_worker,
        )
        return worker, loaders

    return create_worker


@pytest.mark.parametrize("profile", ["flash-next", "lechonk"])
def test_single_gpu_rust_target_uses_scheduler_tokenizer(profile, make_worker):
    worker, loaders = make_worker(profile)

    loaders.processor.assert_not_called()
    loaders.processor_tokenizer.assert_not_called()
    loaders.tokenizer.assert_not_called()
    assert worker.tokenizer is None
    assert worker.processor is None


@pytest.mark.parametrize("skip_option", ["is_draft_worker", "skip_tokenizer_init"])
def test_existing_skip_paths(skip_option, make_worker):
    worker, loaders = make_worker("flash-next", rust=False, **{skip_option: True})

    loaders.processor.assert_not_called()
    loaders.processor_tokenizer.assert_not_called()
    loaders.tokenizer.assert_not_called()
    assert worker.tokenizer is None
    assert worker.processor is None


@pytest.mark.parametrize(
    "profile, overrides",
    [
        pytest.param("flash-next", {"rust": False}, id="python-mm"),
        pytest.param("lechonk", {"rust": False}, id="python-text"),
        pytest.param("flash-next", {"device": "cpu"}, id="cpu"),
        pytest.param("flash-next", {"parallel": {"tp_size": 2}}, id="tp2"),
        pytest.param("lechonk", {"parallel": {"pp_size": 2}}, id="pp2"),
        pytest.param("lechonk", {"parallel": {"dp_size": 2}}, id="dp2"),
        pytest.param("flash-next", {"disaggregation_mode": "decode"}, id="pd"),
        pytest.param("flash-next", {"dllm": True}, id="dllm"),
        pytest.param(
            "flash-next", {"config_overrides": {"is_generation": False}}, id="embedding"
        ),
        pytest.param(
            "flash-next",
            {
                "config_overrides": {
                    "hf_config": SimpleNamespace(architectures=["Other"])
                }
            },
            id="other-architecture",
        ),
        pytest.param(
            "flash-next",
            {"spec_overrides": {"speculative_token_map": None}},
            id="no-map",
        ),
        pytest.param(
            "flash-next", {"config_overrides": {"is_multimodal": False}}, id="text-qwen"
        ),
        pytest.param(
            "flash-next",
            {"config_overrides": {"quantization": None}},
            id="unquantized-qwen",
        ),
        pytest.param(
            "flash-next",
            {"spec_overrides": {"speculative_draft_model_path": "draft"}},
            id="external-draft",
        ),
        pytest.param(
            "flash-next",
            {"spec_overrides": {"speculative_draft_model_revision": "different"}},
            id="different-draft-revision",
        ),
        pytest.param(
            "flash-next",
            {"config_overrides": {"is_multi_layer_eagle": True}},
            id="multi-layer-eagle",
        ),
        pytest.param(
            "flash-next",
            {"spec_overrides": {"speculative_eagle_topk": 2}},
            id="eagle-topk2",
        ),
        pytest.param(
            "lechonk", {"config_overrides": {"is_lm_only": False}}, id="non-lm-only"
        ),
        pytest.param(
            "lechonk",
            {"config_overrides": {"is_multimodal": True}},
            id="multimodal-mistral",
        ),
        pytest.param(
            "lechonk",
            {"config_overrides": {"model_config_parser": "auto"}},
            id="auto-parser",
        ),
        pytest.param(
            "lechonk",
            {"model_overrides": {"load_format": "safetensors"}},
            id="hf-weights",
        ),
        pytest.param(
            "lechonk",
            {"config_overrides": {"quantization": None}},
            id="unquantized-mistral",
        ),
        *[
            pytest.param(
                "flash-next",
                {"spec_overrides": {"speculative_algorithm": algo}},
                id=algo,
            )
            for algo in (
                None,
                "DFLASH",
                "DSPARK",
                "NGRAM",
                "STANDALONE",
                "EAGLE3",
                "FROZEN_KV_MTP",
                "PLUGIN",
            )
        ],
        pytest.param(
            "lechonk",
            {"spec_overrides": {"speculative_algorithm": "NGRAM"}},
            id="mistral-ngram",
        ),
    ],
)
def test_worker_retains_tokenizer_on_other_routes(profile, overrides, make_worker):
    worker, loaders = make_worker(profile, **overrides)

    assert worker.tokenizer is sentinel.tokenizer
    if worker.model_config.is_multimodal:
        assert worker.processor is sentinel.processor
        loaders.processor.assert_called_once()
        loaders.processor_tokenizer.assert_called_once_with(sentinel.processor)
        loaders.tokenizer.assert_not_called()
    else:
        loaders.tokenizer.assert_called_once()
        loaders.processor.assert_not_called()
        loaders.processor_tokenizer.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
