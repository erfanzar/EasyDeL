"""Host-only snapshot and mask-routing regressions; no JAX dispatch."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from easydel.modules._base import BaseCausalLMModule
from easydel.modules._base._features import RouterAuxLossFeature
from easydel.modules.cohere.modeling_cohere import CohereForCausalLM

pytestmark = pytest.mark.cpu_ok


@pytest.mark.parametrize("override_kind", ["helper", "closure", "super"])
def test_composed_family_cap_snapshots_settings_and_releases_backbone(override_kind):
    class Backbone:
        pass

    class HostTask(BaseCausalLMModule):
        _auto_register = False
        get_lm_logit_postprocess = CohereForCausalLM.get_lm_logit_postprocess

        def __init__(self):
            self._logit_cap_feature = None
            self.config = SimpleNamespace(offset=0.5)
            self.logit_scale = 2.0
            self.backbone = Backbone()

        def transform(self, logits):
            return logits + self.config.offset

        def apply_logit_cap(self, logits):
            if override_kind == "super":
                logits = super().apply_logit_cap(logits)
            return self.transform(logits)

    def make_cap(owner):
        return lambda logits: owner.transform(logits)

    model = HostTask()
    if override_kind == "closure":
        model.apply_logit_cap = make_cap(model)
    callback = model.get_lm_logit_postprocess()
    model_ref, backbone_ref = weakref.ref(model), weakref.ref(model.backbone)
    model.config.offset = 100.0
    model.logit_scale = 99.0
    del model
    gc.collect()
    assert model_ref() is None
    assert backbone_ref() is None
    np.testing.assert_array_equal(callback(np.array([-1.0, 0.0, 1.0])), np.array([-1.0, 1.0, 3.0]))


@pytest.mark.parametrize("setting_access", ["property", "getattr", "computed_getattr"])
def test_scalar_cap_snapshots_support_descriptors_and_dynamic_attribute_names(setting_access):
    class Backbone:
        pass

    class HostTask(BaseCausalLMModule):
        _auto_register = False

        def __init__(self):
            self._logit_cap_feature = None
            self._offset = 0.5
            self.offset_name = "_offset"
            self.backbone = Backbone()

        @property
        def offset(self):
            return self._offset

        def apply_logit_cap(self, logits):
            if setting_access == "property":
                return logits + self.offset
            if setting_access == "getattr":
                return logits + getattr(self, "_offset", 0.0)
            return logits + getattr(self, self.offset_name, 0.0)

    model = HostTask()
    callback = model.get_base_lm_logit_postprocess()
    expected = np.array([0.5, 1.5])
    np.testing.assert_array_equal(callback(np.array([0.0, 1.0])), expected)
    model_ref, backbone_ref = weakref.ref(model), weakref.ref(model.backbone)
    model._offset = 99.0
    del model
    gc.collect()
    assert model_ref() is None
    assert backbone_ref() is None
    np.testing.assert_array_equal(callback(np.array([0.0, 1.0])), expected)


@pytest.mark.parametrize("entrypoint", ["forward", "forward_moe"])
def test_public_moe_aux_loss_excludes_padding(entrypoint, monkeypatch):
    from easydel.modules._base import _base_task_module

    # Substitute only the numerical primitive with a NumPy independent
    # reference. The public forward and raw-logit fallback remain real; this
    # checks their observable mask routing without dispatching JAX operations.
    def host_load_balance(*, gate_logits, num_experts, top_k, attention_mask):
        logits = np.concatenate(gate_logits, axis=0)
        probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        selected = np.argsort(logits, axis=-1)[:, -top_k:]
        assignments = np.eye(num_experts)[selected].mean(axis=1)
        mask = np.ones(logits.shape[0]) if attention_mask is None else np.asarray(attention_mask).reshape(-1)
        load = (assignments * mask[:, None]).sum(axis=0) / mask.sum()
        probability = (probabilities * mask[:, None]).sum(axis=0) / mask.sum()
        return num_experts * (load * probability).sum()

    monkeypatch.setattr(_base_task_module, "auxiliary_load_balancing_loss_func", host_load_balance)

    class HostTask(BaseCausalLMModule):
        _auto_register = False

        def __init__(self, logits):
            self.config = SimpleNamespace(num_experts_per_tok=1, output_router_logits=True)
            self._router_aux_loss_feature = RouterAuxLossFeature(0.25)
            self.logits = logits
            self._base_model_name = "backbone"
            self.backbone = self.run_backbone

        def run_backbone(self, **kwargs):
            return SimpleNamespace(
                last_hidden_state=None,
                hidden_states=None,
                attentions=None,
                past_key_values=None,
                router_logits=(self.logits,),
            )

    real_logits = np.array([[3.0, 0.0], [2.0, 0.0]])
    padded_logits = np.concatenate((real_logits, [[-100.0, 100.0], [-100.0, 100.0]]))
    unpadded, padded = HostTask(real_logits), HostTask(padded_logits)
    expected = getattr(unpadded, entrypoint)(attention_mask=np.array([[1, 1]]), apply_lm_head=False).aux_loss
    actual = getattr(padded, entrypoint)(attention_mask=np.array([[1, 1, 0, 0]]), apply_lm_head=False).aux_loss
    unmasked = getattr(padded, entrypoint)(attention_mask=None, apply_lm_head=False).aux_loss
    np.testing.assert_allclose(actual, expected)
    assert not np.isclose(unmasked, expected)


def test_base_task_make_lm_head_fn_delegates_postprocess_without_double_applying():
    """Inherited make_lm_head_fn applies get_lm_logit_postprocess; overrides never double-apply."""
    from easydel.infra.base_module import EasyDeLBaseModule

    def fake_base_make_lm_head_fn(self, vocab_shard_stage=None):
        del vocab_shard_stage
        return lambda hidden: hidden * 1.0

    class PostprocessOnlyTask(BaseCausalLMModule):
        _auto_register = False

        def __init__(self):
            self._logit_cap_feature = None

        def get_lm_logit_postprocess(self):
            return lambda logits: logits * 3.0 + 1.0

    class OverridingTask(CohereForCausalLM):
        _auto_register = False

        def __init__(self):
            self._logit_cap_feature = None
            self.logit_scale = 2.0

    original = EasyDeLBaseModule.make_lm_head_fn
    try:
        EasyDeLBaseModule.make_lm_head_fn = fake_base_make_lm_head_fn
        post_only = PostprocessOnlyTask()
        overriding = OverridingTask()
        x = np.array([1.0, -2.0])
        np.testing.assert_array_equal(post_only.make_lm_head_fn()(x), np.array([4.0, -5.0]))
        # Cohere-style override must apply logit_scale ONCE (2x), not twice (4x).
        np.testing.assert_array_equal(overriding.make_lm_head_fn()(x), np.array([2.0, -4.0]))
    finally:
        EasyDeLBaseModule.make_lm_head_fn = original


def test_resolve_module_vocab_size_honors_unpadded_vocab_size():
    from easydel.infra.loss_utils import _resolve_module_vocab_size

    inkling_like = SimpleNamespace(config=SimpleNamespace(vocab_size=201_024, unpadded_vocab_size=200_058))
    assert _resolve_module_vocab_size(inkling_like) == 200_058

    vlm_inkling_like = SimpleNamespace(
        config=SimpleNamespace(
            vocab_size=201_024,
            text_config=SimpleNamespace(vocab_size=201_024, unpadded_vocab_size=200_058),
            get_text_config=lambda: SimpleNamespace(vocab_size=201_024, unpadded_vocab_size=200_058),
        )
    )
    assert _resolve_module_vocab_size(vlm_inkling_like) == 200_058

    joint_vocab = SimpleNamespace(
        config=SimpleNamespace(total_vocab_size=250_000, unpadded_vocab_size=200_058, vocab_size=201_024)
    )
    assert _resolve_module_vocab_size(joint_vocab) == 250_000


def test_chunked_causal_lm_forward_contracts_and_output_fields():
    from easydel.infra.loss_utils import _supports_chunked_causal_lm_forward
    from easydel.infra.modeling_outputs import CausalLMOutputWithCrossAttentions, Seq2SeqLMOutput
    from easydel.modules._base import BaseConditionalGenerationModule
    from easydel.modules.roberta.modeling_roberta import RobertaForCausalLM
    from easydel.modules.rwkv.modeling_rwkv import RwkvCausalLMOutput, RwkvForCausalLM
    from easydel.modules.whisper.modeling_whisper import WhisperForConditionalGeneration

    for cls in (
        BaseConditionalGenerationModule,
        WhisperForConditionalGeneration,
        RobertaForCausalLM,
        RwkvForCausalLM,
    ):
        stub = object.__new__(cls)
        assert _supports_chunked_causal_lm_forward(stub), f"{cls.__name__} must support chunked causal-LM forward"

    hidden = np.zeros((1, 2, 4), dtype=np.float32)
    assert Seq2SeqLMOutput(logits=None, last_hidden_state=hidden).last_hidden_state is hidden
    assert CausalLMOutputWithCrossAttentions(logits=None, last_hidden_state=hidden).last_hidden_state is hidden
    assert RwkvCausalLMOutput(logits=None, last_hidden_state=hidden).last_hidden_state is hidden


def test_use_loss_config_context_and_gpt_oss_scaling_contract(monkeypatch):
    from easydel.infra.loss_utils import LossConfig, get_active_loss_config, use_loss_config
    from easydel.modules._base import _base_task_module
    from easydel.modules.gpt_oss.modeling_gpt_oss import GptOssForCausalLM
    from easydel.modules.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration

    assert get_active_loss_config() is None
    cfg = LossConfig(compute_dtype="fp32")
    with use_loss_config(cfg):
        assert get_active_loss_config() is cfg
    assert get_active_loss_config() is None

    # Verify EasyDeLBaseModule.compute_loss scopes use_loss_config around self(**forward_batch).
    from easydel.infra.base_module import EasyDeLBaseModule

    observed_in_forward = []

    class _HostComputeLossModel(EasyDeLBaseModule):
        _auto_register = False

        def __init__(self):
            self.config = SimpleNamespace(
                sharding_axis_names=(),
                sharding_axis_dims=(),
                partition_axis=None,
                lmhead_chunksize=None,
            )

        def forward(self, input_ids=None, apply_lm_head=True):
            del input_ids, apply_lm_head
            observed_in_forward.append(get_active_loss_config())
            return SimpleNamespace(
                mtp_loss=0.5,
                aux_loss=None,
                replace=lambda **kw: SimpleNamespace(**kw),
            )

    host_model = _HostComputeLossModel()
    mtp_cfg = LossConfig(compute_dtype="fp32", mtp_only=True)
    monkeypatch.setattr("easydel.infra.base_module.jnp.zeros_like", lambda x: 0.0)
    host_model.compute_loss(input_ids=np.array([[1, 2]]), labels=np.array([[1, 2]]), loss_config=mtp_cfg)
    assert observed_in_forward == [mtp_cfg]
    assert get_active_loss_config() is None

    # Verify GptOssForCausalLM scales router aux loss by router_aux_loss_coef.
    monkeypatch.setattr(_base_task_module, "auxiliary_load_balancing_loss_func", lambda **kwargs: 2.0)

    class _HostGptOss(GptOssForCausalLM):
        _auto_register = False

        def __init__(self, coef: float):
            self.config = SimpleNamespace(
                num_local_experts=4,
                num_experts_per_tok=2,
                router_aux_loss_coef=coef,
                output_router_logits=True,
            )
            self._router_aux_loss_feature = RouterAuxLossFeature(coef)
            self._base_model_name = "model"
            self.model = lambda **kwargs: SimpleNamespace(
                last_hidden_state=None,
                hidden_states=None,
                attentions=None,
                past_key_values=None,
                router_logits=(np.zeros((4, 4), dtype=np.float32),),
            )

    assert np.isclose(_HostGptOss(0.9).forward(apply_lm_head=False).aux_loss, 1.8)
    assert np.isclose(_HostGptOss(0.0).forward(apply_lm_head=False).aux_loss, 0.0)

    # Verify Qwen3VLMoeForConditionalGeneration passes attention_mask to compute_router_aux_loss.
    seen_masks = []

    class _HostQwen3VLMoe(Qwen3VLMoeForConditionalGeneration):
        _auto_register = False

        def __init__(self):
            self.config = SimpleNamespace(
                output_attentions=False,
                output_hidden_states=False,
                get_text_config=lambda: SimpleNamespace(output_router_logits=True),
                runtime_sharding_resolver=None,
            )
            self.model = lambda **kwargs: SimpleNamespace(
                last_hidden_state=np.zeros((1, 3, 4), dtype=np.float32),
                past_key_values=None,
                hidden_states=None,
                attentions=None,
                router_logits=(np.zeros((3, 4), dtype=np.float32),),
            )

        def compute_router_aux_loss(self, outputs, attention_mask=None):
            seen_masks.append(attention_mask)
            return 0.0

    qwen_vl = _HostQwen3VLMoe()
    monkeypatch.setattr(
        "easydel.modules.qwen3_vl_moe.modeling_qwen3_vl_moe.apply_logical_sharding",
        lambda x, **kwargs: x,
    )
    mask = np.array([[1, 1, 0]], dtype=np.int32)
    qwen_vl.forward(input_ids=np.array([[1, 2, 0]]), attention_mask=mask, apply_lm_head=False)
    assert len(seen_masks) == 1
    assert seen_masks[0] is mask
