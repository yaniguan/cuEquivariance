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
from .gate import Gate
from .linear import Linear
from .rotation import (
    EdgeRotation,
    Inversion,
    Rotation,
    encode_edge_rotations,
    encode_rotation_angle,
    encode_rotation_trig,
    vector_to_euler_angles,
)
from .spherical_harmonics import SphericalHarmonics
from .symmetric_contraction import SymmetricContraction
from .tp_channel_wise import ChannelWiseTensorProduct
from .tp_fully_connected import FullyConnectedTensorProduct
from .fp8_equivariant import (
    EquivariantFP8Linear,
    irrep_fp8_dequantize,
    irrep_fp8_quantize,
    irrep_fp8_ste,
)
from .virial import (
    ConservativeVirialStress,
    apply_cell_strain,
    compute_forces_and_virial,
    decompose_stress_irreps,
)
from .cartesian_tensor import (
    CartesianToIrreps,
    IrrepsToCartesian,
)
from .electrostatics import (
    COULOMB_KCAL_MOL_A_PER_E2,
    ChargeEquilibrationElectrostatics,
    DEBYE_IN_E_ANGSTROM,
    compute_conservative_edge_forces_and_virial,
    constrain_total_charge,
    damped_coulomb_pair_energy,
)

__all__ = [
    "Gate",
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
    "irrep_fp8_quantize",
    "irrep_fp8_dequantize",
    "irrep_fp8_ste",
    "EquivariantFP8Linear",
    "apply_cell_strain",
    "compute_forces_and_virial",
    "decompose_stress_irreps",
    "ConservativeVirialStress",
    "CartesianToIrreps",
    "IrrepsToCartesian",
    "COULOMB_KCAL_MOL_A_PER_E2",
    "DEBYE_IN_E_ANGSTROM",
    "constrain_total_charge",
    "damped_coulomb_pair_energy",
    "compute_conservative_edge_forces_and_virial",
    "ChargeEquilibrationElectrostatics",
]
