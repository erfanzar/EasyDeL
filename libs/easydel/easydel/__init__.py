# Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyright:reportUnusedImport=none
# pyright:reportImportCycles=none

"""EasyDeL: JAX/spectrax library for training and serving large language models.

Provides lazy-loaded access to EasyDeL models, trainers, inference engines,
layers, operations, data pipelines, and utilities. Package exports for
``modules.*``, ``trainers``, and ``environments`` are discovered dynamically
from their subpackage ``__all__`` declarations (static PEP 561 types live in
``__init__.pyi``).
"""

__version__ = "0.4.0"

import sys as _sys

# Apply environment linkup (XLA_FLAGS, LIBTPU_INIT_ARGS, NCCL_*, etc.) BEFORE
# importing `eformer.loggings` or `.utils`, both of which import `jax`/`jaxlib`.
from ._linkup import _validate_dependency_versions
from ._linkup import apply_linkup as _apply_linkup
from ._linkup import initialize_distributed as _initialize_distributed

_apply_linkup()

try:
    from eformer.loggings import get_logger as _get_logger
except ModuleNotFoundError:  # pragma: no cover
    from logging import getLogger as _getlogger

    def _get_logger(name: str | None = None):
        return _getlogger(name or __name__)


from .utils import LazyModule as _LazyModule
from .utils import is_package_available as _is_package_available

_logger = _get_logger("EasyDeL")

# If distributed initialization is explicitly enabled, do it before any
# compatibility/version imports can pull JAX-heavy modules into the process.
_distributed_init_enabled = _initialize_distributed(_logger)

_CORE_IMPORT_STRUCTURE: dict[str, list[str]] = {
    "data": [],
    "utils": [
        "ModelConverter",
        "Registry",
        "StateDictConverter",
        "TensorConverter",
        "ejit",
        "ePath",
        "ePathLike",
        "is_inference_mode",
        "set_inference_mode",
        "traversals",
    ],
    "inference": [
        "EngineRequest",
        "EngineRequestStatus",
        "InferenceApiRouter",
        "JitableSamplingParams",
        "SamplingParams",
        "ToolParser",
        "ToolParserManager",
        "eSurge",
        "eSurgeApiServer",
        "eSurgeCacheRuntimeConfig",
        "eSurgeContextConfig",
        "eSurgeDistributedConfig",
        "eSurgeParsingConfig",
        "eSurgeRunner",
        "eSurgeRuntimeConfig",
        "eSurgeVisionConfig",
        "eSurgeWorkerConfig",
        "vWhisperInference",
        "vWhisperInferenceConfig",
    ],
    "inference.evaluations": ["eSurgeLMEvalAdapter"],
    "infra": [
        "EasyDeLBaseConfig",
        "EasyDeLBaseConfigDict",
        "EasyDeLBaseModule",
        "EasyDeLState",
        "LossConfig",
        "PartitionAxis",
        "PyTree",
        "Rngs",
        "auto_pytree",
        "eLargeModel",
        "BenchmarkConfig",
        "init_cluster",
        "sharding",
    ],
    "infra.errors": [
        "EasyDeLRuntimeError",
        "EasyDeLSyntaxRuntimeError",
        "EasyDeLTimerError",
    ],
    "infra.etils": [
        "EasyDeLBackends",
        "EasyDeLGradientCheckPointers",
        "EasyDeLOptimizers",
        "EasyDeLPlatforms",
        "EasyDeLSchedulers",
    ],
    "infra.factory": [
        "ConfigType",
        "TaskType",
        "register_config",
        "register_module",
    ],
    "layers": [],
    "layers.attention": [
        "AttentionMechanisms",
        "AttentionModule",
        "FlexibleAttentionModule",
    ],
    "layers.moe": ["MoEMethods"],
    "layers.quantization": [
        "EasyDeLQuantizationConfig",
        "EasyQuantizer",
        "QuantizationConfig",
        "QuantizationType",
        "TurboQuantConfig",
        "apply_quantization_rules",
        "build_quantization_provider",
    ],
    "modules": [],
    "operations": [
        "AttentionConfig",
        "AttentionOutput",
        "AutoRegressiveDecodeAttn",
        "BaseOperationConfig",
        "BlockSparseAttn",
        "BlockSparseAttentionConfig",
        "FlashAttn",
        "FlashAttentionConfig",
        "OperationImpl",
        "OperationMetadata",
        "OperationRegistry",
        "PagedFlashAttn",
        "RaggedPageAttentionv2Config",
        "RaggedPageAttentionv3Config",
        "RaggedPageAttnV2",
        "RaggedPageAttnV3",
        "RingAttn",
        "RingAttentionConfig",
        "ScaledDotProductAttn",
        "ScaledDotProductAttentionConfig",
        "VanillaAttn",
    ],
}


def _build_import_structure(core_structure: dict[str, list[str]]) -> dict[str, list[str]]:
    """Combine core exports with dynamically discovered subpackage ``__all__`` lists."""
    import ast
    from pathlib import Path

    def _read_literal_all(init_path: Path) -> list[str]:
        tree = ast.parse(init_path.read_text(encoding="utf-8"))
        for node in tree.body:
            target: ast.expr | None = None
            value: ast.expr | None = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign):
                target, value = node.target, node.value
            if isinstance(target, ast.Name) and target.id == "__all__" and value is not None:
                raw = ast.literal_eval(value)
                if isinstance(raw, (list, tuple)):
                    return [str(name) for name in raw]
        return []

    package_dir = Path(__file__).resolve().parent
    structure: dict[str, list[str]] = {k: list(v) for k, v in core_structure.items()}
    modules_dir = package_dir / "modules"
    if modules_dir.is_dir():
        for subdir in sorted(modules_dir.iterdir()):
            if subdir.is_dir() and not subdir.name.startswith("_"):
                init_file = subdir / "__init__.py"
                if init_file.is_file():
                    structure[f"modules.{subdir.name}"] = _read_literal_all(init_file)
    for pkg in ("trainers", "environments"):
        init_file = package_dir / pkg / "__init__.py"
        if init_file.is_file():
            structure[pkg] = _read_literal_all(init_file)
    return structure


_import_structure = _build_import_structure(_CORE_IMPORT_STRUCTURE)

_sys.modules[__name__] = _LazyModule(
    __name__,
    globals()["__file__"],
    _import_structure,
    module_spec=__spec__,
    extra_objects={"__version__": __version__},
)

_validate_dependency_versions()

if not _is_package_available("torch"):
    _logger.warning("please install `torch` (cpu) if you want to use `AutoEasyDeLModel*.from_torch_pretrained`")

del _build_import_structure
del _CORE_IMPORT_STRUCTURE
del _validate_dependency_versions
del _logger
del _LazyModule
del _is_package_available
del _apply_linkup
del _initialize_distributed
del _distributed_init_enabled
