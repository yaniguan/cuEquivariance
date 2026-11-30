# SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""cuEquivariance PyTorch - PyTorch backend for cuEquivariance equivariant operations.

For AI coding assistants: run `python -m cuequivariance_torch skill` for detailed usage guidance.
"""

import importlib.resources

__version__ = (
    importlib.resources.files(__package__).joinpath("VERSION").read_text().strip()
)

from cuequivariance_torch import layers, operations

from .layers.equivariant_norm import EquivariantLayerNorm, EquivariantRMSNorm
from .operations.gate import Gate
from .operations.linear import Linear
from .operations.rotation import (
    Inversion,
    Rotation,
    EdgeRotation,
    encode_rotation_angle,
    encode_rotation_trig,
    encode_edge_rotations,
    vector_to_euler_angles,
)
from .operations.spherical_harmonics import SphericalHarmonics
from .operations.symmetric_contraction import SymmetricContraction
from .operations.tp_channel_wise import ChannelWiseTensorProduct
from .operations.tp_fully_connected import FullyConnectedTensorProduct
from .primitives.deprecated import (
    EquivariantTensorProduct,
    IWeightedSymmetricTensorProduct,
    SymmetricTensorProduct,
    TensorProduct,
)
from .primitives.segmented_polynomial import SegmentedPolynomial
from .primitives.transpose import TransposeIrrepsLayout, TransposeSegments
from .primitives.triangle import (
    TriMulPrecision,
    attention_pair_bias,
    mask_to_kv_lengths,
    triangle_attention,
    triangle_multiplicative_update,
)
from .operations.fp8_equivariant import (
    EquivariantFP8Linear,
    irrep_fp8_dequantize,
    irrep_fp8_quantize,
    irrep_fp8_ste,
)
from .operations.virial import (
    ConservativeVirialStress,
    apply_cell_strain,
    compute_forces_and_virial,
    decompose_stress_irreps,
)
from .graph_locality import (
    GraphLocalityPermutation,
    estimate_edge_bandwidth_metrics,
    morton_code_3d,
    reorder_graph_for_locality,
    restore_edge_order,
    restore_node_order,
)
from .profiling import (
    BenchmarkRooflineResult,
    GPUSpec,
    GPU_SPECS,
    RooflineReport,
    analyze_roofline,
    benchmark_roofline,
)
from cuequivariance_torch import (
    graph_locality,
    profiling,
)
from .operations.electrostatics import (
    COULOMB_KCAL_MOL_A_PER_E2,
    ChargeEquilibrationElectrostatics,
    DEBYE_IN_E_ANGSTROM,
    compute_conservative_edge_forces_and_virial,
    constrain_total_charge,
    damped_coulomb_pair_energy,
)
from .operations.cartesian_tensor import (
    CartesianToIrreps,
    IrrepsToCartesian,
)


def onnx_custom_translation_table():
    r"""
    Returns ONNX translation table for custom operations from cuequivariance_ops_torch
    to be passed to torch.onnx.export as 'custom_translation_table' argument.

    Example:
    >>> import cuequivariance_torch
    >>> # cueq_custon_onnx_table = cuequivariance_torch.onnx_custom_translation_table()
    >>> # onnx_program = torch.onnx.export(module, inputs, custom_translation_table=cueq_custom_onnx_table)
    """
    from cuequivariance_ops_torch.onnx import op_table

    return op_table


def register_tensorrt_plugins():
    r"""
    Registers TensorRT plugins for custom operations from cuequivariance_ops_torch

    Example:
    >>> import cuequivariance_torch
    >>> # cuequivariance_torch.register_plugins()
    """
    from cuequivariance_ops_torch.tensorrt import register_plugins

    register_plugins()


__all__ = [
    "TransposeSegments",
    "TransposeIrrepsLayout",
    "SegmentedPolynomial",
    "TensorProduct",
    "EquivariantTensorProduct",
    "SymmetricTensorProduct",
    "IWeightedSymmetricTensorProduct",
    "ChannelWiseTensorProduct",
    "FullyConnectedTensorProduct",
    "Linear",
    "SymmetricContraction",
    "Rotation",
    "EdgeRotation",
    "encode_rotation_angle",
    "encode_rotation_trig",
    "encode_edge_rotations",
    "vector_to_euler_angles",
    "Inversion",
    "SphericalHarmonics",
    "Gate",
    "EquivariantRMSNorm",
    "EquivariantLayerNorm",
    "mask_to_kv_lengths",
    "triangle_attention",
    "triangle_multiplicative_update",
    "attention_pair_bias",
    "TriMulPrecision",
    "layers",
    "operations",
    "onnx_custom_translation_table",
    "register_tensorrt_plugins",
    "irrep_fp8_quantize",
    "irrep_fp8_dequantize",
    "irrep_fp8_ste",
    "EquivariantFP8Linear",
    "apply_cell_strain",
    "compute_forces_and_virial",
    "decompose_stress_irreps",
    "ConservativeVirialStress",
    "profiling",
    "graph_locality",
    "GPUSpec",
    "GPU_SPECS",
    "RooflineReport",
    "BenchmarkRooflineResult",
    "analyze_roofline",
    "benchmark_roofline",
    "GraphLocalityPermutation",
    "morton_code_3d",
    "reorder_graph_for_locality",
    "restore_node_order",
    "restore_edge_order",
    "estimate_edge_bandwidth_metrics",
    "COULOMB_KCAL_MOL_A_PER_E2",
    "DEBYE_IN_E_ANGSTROM",
    "constrain_total_charge",
    "damped_coulomb_pair_energy",
    "compute_conservative_edge_forces_and_virial",
    "ChargeEquilibrationElectrostatics",
    "CartesianToIrreps",
    "IrrepsToCartesian",
]
