# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Equivariant charge equilibration (QEq), polarizable dipoles, damped/DSF Coulomb
electrostatics, and strictly conservative multi-cutoff force/virial operations for
charged molecular clusters and periodic liquid electrolytes.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
from cuequivariance.group_theory.irreps_array.misc_ui import default_layout
from cuequivariance_torch.operations.linear import Linear

import cuequivariance as cue

# Standard physical constants matching CODATA / BAMBOO / LAMMPS real units:
# Coulomb constant k_e in (kcal/mol) * Angstrom / e^2
COULOMB_KCAL_MOL_A_PER_E2: float = 332.06349451357806
# 1 Debye in (e * Angstrom)
DEBYE_IN_E_ANGSTROM: float = 0.20819427381112157


def constrain_total_charge(
    raw_charges: torch.Tensor,
    batch: torch.Tensor,
    total_charge: torch.Tensor,
    num_graphs: Optional[int] = None,
    *,
    charge_bound: Optional[float] = 2.0,
) -> torch.Tensor:
    r"""Project per-atom raw charges onto the exact total-charge hyperplane per graph.

    Applies optional smooth saturation :math:`\tilde{q}_i = q_{\max}\tanh(q^{\text{raw}}_i / q_{\max})`
    followed by uniform chemical-potential equalization per molecule/cell :math:`m`:

    .. math::

        q_i = \tilde{q}_i + \frac{Q_{\text{tot}, m(i)} - \sum_{j \in m(i)} \tilde{q}_j}{N_{m(i)}}

    guaranteeing :math:`\sum_{i \in m} q_i = Q_{\text{tot}, m}` to machine precision without
    host-device synchronization.
    """
    if raw_charges.ndim != 1:
        raise ValueError(
            f"Expected 1D raw_charges of shape (N,), got {tuple(raw_charges.shape)}."
        )
    if batch.ndim != 1 or batch.shape[0] != raw_charges.shape[0]:
        raise ValueError(
            f"Expected batch of shape ({raw_charges.shape[0]},), got {tuple(batch.shape)}."
        )

    n_graphs = int(total_charge.shape[0]) if num_graphs is None else int(num_graphs)
    if total_charge.shape != (n_graphs,):
        raise ValueError(
            f"Expected total_charge of shape ({n_graphs},), got {tuple(total_charge.shape)}."
        )
    if raw_charges.numel() == 0:
        return raw_charges.clone()

    work_dtype = torch.float64 if raw_charges.dtype == torch.float64 else torch.float32
    q_work = raw_charges.to(work_dtype)
    if charge_bound is not None:
        if charge_bound <= 0.0:
            raise ValueError(f"charge_bound must be positive, got {charge_bound}.")
        q_work = charge_bound * torch.tanh(q_work / charge_bound)

    sum_q = torch.zeros(n_graphs, dtype=work_dtype, device=raw_charges.device)
    counts = torch.zeros(n_graphs, dtype=work_dtype, device=raw_charges.device)
    ones = torch.ones_like(q_work)
    sum_q.index_add_(0, batch, q_work)
    counts.index_add_(0, batch, ones)

    safe_counts = counts.clamp_min(1.0)
    delta_per_graph = (total_charge.to(work_dtype) - sum_q) / safe_counts
    q_constrained = q_work + delta_per_graph[batch]
    return q_constrained.to(raw_charges.dtype)


def _softplus_core_kernel(
    r: torch.Tensor, r0: float, beta: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return smooth core-damped 1/r kernel u(r) and derivative du/dr."""
    scaled = (r - r0) / r0
    sp = torch.nn.functional.softplus(scaled, beta=beta)
    denom = r0 * (1.0 + sp)
    u = 1.0 / denom
    sig = torch.sigmoid((beta / r0) * (r - r0))
    du = -sig / (denom * denom)
    return u, du


def damped_coulomb_pair_energy(
    edge_vec: torch.Tensor,
    charges: torch.Tensor,
    edge_index: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    coulomb_prefactor: float = COULOMB_KCAL_MOL_A_PER_E2,
    r0: float = 2.2,
    beta: float = 18.7,
    mode: str = "damped",
    cutoff: Optional[float] = None,
    dsf_alpha: float = 0.20,
    directed_edges: bool = True,
) -> torch.Tensor:
    r"""Compute short-range core-damped or Damped-Shifted-Force (DSF) pairwise Coulomb energies.

    Args:
        edge_vec: Pairwise displacement vectors of shape ``(E, 3)``.
        charges: Atomic partial charges of shape ``(N,)``.
        edge_index: Edge index tensor of shape ``(2, E)`` (``[row, col]``).
        mask: Optional boolean mask of shape ``(E,)`` for padded edges (supports ``-1`` sentinels).
        coulomb_prefactor: Electrostatic constant :math:`k_e` (default ``332.0635`` for ``kcal/mol``).
        r0: Short-range polarization damping radius in Angstrom (default ``2.2``).
        beta: Softplus sharpness parameter (default ``18.7``).
        mode: ``"damped"`` for unshifted cluster/all-pairs damped Coulomb, or ``"dsf"`` for
            Fennell-Gezelter Damped-Shifted-Force :math:`C^1`-continuous periodic cutoff.
        cutoff: Cutoff radius :math:`r_c` in Angstrom (required when ``mode="dsf"``).
        dsf_alpha: Ewald screening parameter :math:`\alpha` in :math:`\text{\AA}^{-1}` for ``mode="dsf"``.
        directed_edges: If ``True`` (default), scales each directed pair by ``0.5`` to account for
            both ``(i, j)`` and ``(j, i)`` appearing in the neighbor list.

    Returns:
        Per-edge electrostatic energy tensor of shape ``(E,)``.
    """
    if edge_vec.ndim != 2 or edge_vec.shape[-1] != 3:
        raise ValueError(
            f"Expected edge_vec of shape (E, 3), got {tuple(edge_vec.shape)}."
        )
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(
            f"Expected edge_index of shape (2, E), got {tuple(edge_index.shape)}."
        )
    num_edges = edge_vec.shape[0]
    if edge_index.shape[1] != num_edges:
        raise ValueError("Mismatched edge count between edge_vec and edge_index.")
    if num_edges == 0:
        return edge_vec.new_zeros((0,))

    work_dtype = torch.float64 if edge_vec.dtype == torch.float64 else torch.float32
    d_vec = edge_vec.to(work_dtype)
    q = charges.to(work_dtype)

    sq = (d_vec * d_vec).sum(dim=-1)
    valid = sq > 0.0
    if mask is not None:
        valid = valid & mask.to(torch.bool)

    # Double-where norm prevents 0/0 NaNs in 1st & 2nd backward on zero/padded edges
    safe_sq = torch.where(valid, sq, torch.ones_like(sq))
    r = torch.where(valid, torch.sqrt(safe_sq), torch.ones_like(sq))

    row = edge_index[0].clamp_min(0)
    col = edge_index[1].clamp_min(0)
    qq = q[row] * q[col]

    u_r, _ = _softplus_core_kernel(r, r0=r0, beta=beta)

    if mode == "damped":
        kernel = u_r
        if cutoff is not None:
            valid = valid & (r < cutoff)
    elif mode == "dsf":
        if cutoff is None or cutoff <= 0.0:
            raise ValueError("Positive cutoff is required when mode='dsf'.")
        rc_t = torch.tensor(cutoff, dtype=work_dtype, device=edge_vec.device)
        u_rc, du_rc = _softplus_core_kernel(rc_t, r0=r0, beta=beta)
        erfc_rc = torch.erfc(dsf_alpha * rc_t)
        phi_rc = erfc_rc * u_rc
        d_erfc_rc = -(2.0 * dsf_alpha / math.sqrt(math.pi)) * torch.exp(
            -((dsf_alpha * rc_t) ** 2)
        )
        dphi_rc = d_erfc_rc * u_rc + erfc_rc * du_rc

        phi_r = torch.erfc(dsf_alpha * r) * u_r
        kernel = phi_r - phi_rc - dphi_rc * (r - rc_t)
        valid = valid & (r < cutoff)
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'damped' or 'dsf'.")

    scale = 0.5 * coulomb_prefactor if directed_edges else coulomb_prefactor
    e_pair = scale * qq * kernel
    e_pair = torch.where(valid, e_pair, torch.zeros_like(e_pair))
    return e_pair.to(edge_vec.dtype)


def compute_conservative_edge_forces_and_virial(
    total_energy_per_graph: torch.Tensor,
    edge_vecs: Sequence[torch.Tensor],
    edge_indices: Sequence[torch.Tensor],
    *,
    num_atoms: int,
    batch: torch.Tensor,
    num_graphs: Optional[int] = None,
    edge_convention: str = "row_minus_col",
    virial_convention: str = "mechanical",
    create_graph: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Differentiate total graph energies wrt one or more edge displacement sets to obtain
    strictly conservative atomic forces and molecular/cell virial tensors.

    Supports multi-cutoff electrolyte potentials :math:`E_{\text{tot}}(\mathbf{d}_{\text{SR}}, \mathbf{d}_{\text{LR}})`
    where partial charges :math:`\mathbf{q}(\mathbf{d}_{\text{SR}})` enter long-range Coulomb
    interactions, automatically including the exact chain-rule charge-response force
    :math:`-\sum_i (\partial E / \partial q_i) \nabla_{\mathbf{r}} q_i` with zero residual.

    Args:
        total_energy_per_graph: Per-graph energies of shape ``(B,)``.
        edge_vecs: Sequence of displacement tensors ``d_e`` of shape ``(E_k, 3)`` with ``requires_grad=True``.
        edge_indices: Sequence of edge index tensors ``[row, col]`` of shape ``(2, E_k)``.
        num_atoms: Total number of atoms ``N``.
        batch: Atom-to-graph index tensor of shape ``(N,)``.
        num_graphs: Number of graphs ``B`` (defaults to ``total_energy_per_graph.shape[0]``).
        edge_convention: ``"row_minus_col"`` (:math:`\mathbf{d}_e = \mathbf{r}_{\text{row}} - \mathbf{r}_{\text{col}}`,
            BAMBOO convention) or ``"col_minus_row"`` (:math:`\mathbf{d}_e = \mathbf{r}_{\text{col}} - \mathbf{r}_{\text{row}}`,
            standard ``dst - src``).
        virial_convention: ``"mechanical"`` (:math:`+\sum \mathbf{r}_i \otimes \mathbf{F}_i = -\partial E / \partial \boldsymbol{\varepsilon}`,
            LAMMPS / BAMBOO convention) or ``"stress"`` (:math:`+\partial E / \partial \boldsymbol{\varepsilon}`,
            Cauchy stress numerator convention).
        create_graph: Retain autograd graph for Force/Virial training backward pass.

    Returns:
        Tuple ``(forces, virial)`` of shapes ``(N, 3)`` and ``(B, 3, 3)``.
    """
    if len(edge_vecs) != len(edge_indices) or len(edge_vecs) == 0:
        raise ValueError(
            "edge_vecs and edge_indices must be non-empty sequences of equal length."
        )
    if edge_convention not in ("row_minus_col", "col_minus_row"):
        raise ValueError(f"Unsupported edge_convention '{edge_convention}'.")
    if virial_convention not in ("mechanical", "stress"):
        raise ValueError(f"Unsupported virial_convention '{virial_convention}'.")

    n_graphs = (
        int(total_energy_per_graph.shape[0]) if num_graphs is None else int(num_graphs)
    )
    dtype = edge_vecs[0].dtype
    device = edge_vecs[0].device

    grads = torch.autograd.grad(
        total_energy_per_graph.sum(),
        list(edge_vecs),
        create_graph=create_graph,
        allow_unused=True,
    )

    forces = torch.zeros((num_atoms, 3), dtype=dtype, device=device)
    atom_virial = torch.zeros((num_atoms, 3, 3), dtype=dtype, device=device)

    for d_e, idx_e, g_e in zip(edge_vecs, edge_indices, grads):
        if g_e is None or d_e.numel() == 0:
            continue
        row = idx_e[0].clamp_min(0)
        col = idx_e[1].clamp_min(0)
        # f_e = -dE / d(d_e)
        f_e = -g_e
        if edge_convention == "row_minus_col":
            forces = forces.index_add(0, row, f_e)
            forces = forces.index_add(0, col, -f_e)
        else:
            forces = forces.index_add(0, col, f_e)
            forces = forces.index_add(0, row, -f_e)

        # Pairwise virial tensor: d_alpha * f_beta = -dE / d(eps_{beta, alpha})
        # Symmetric sum over edges gives mechanical virial +sum r_i (x) F_i
        w_e = f_e.unsqueeze(-2) * d_e.unsqueeze(-1)
        if virial_convention == "stress":
            w_e = -w_e
        atom_virial = atom_virial.index_add(0, row, w_e)

    virial = torch.zeros((n_graphs, 3, 3), dtype=dtype, device=device)
    if num_atoms > 0:
        virial = virial.index_add(0, batch, atom_virial)
    return forces, virial


class ChargeEquilibrationElectrostatics(nn.Module):
    r"""Equivariant charge equilibration (QEq), optional :math:`1o` induced atomic dipoles,
    and damped/DSF long-range Coulomb interaction head.

    Maps equivariant node features ``h`` of arbitrary :class:`cue.Irreps` to:
    - Charge-conserving atomic partial charges :math:`q_i` (:math:`0e`),
    - Electronegativity/hardness quadratic QEq energy :math:`E_{\text{QEq}} = \sum_i (\chi_i^2 q_i + J_i^2 q_i^2)`,
    - Pairwise damped or DSF Coulomb energy :math:`E_{\text{Coul}}`,
    - :math:`O(3)`-equivariant molecular dipole moment :math:`\boldsymbol{\mu}_m = \frac{1}{c_{\text{D}}} \sum_{i \in m} (q_i \mathbf{r}_i + \boldsymbol{\mu}^{\text{ind}}_i)`.
    """

    def __init__(
        self,
        irreps_in: cue.Irreps | str,
        *,
        layout: Optional[cue.IrrepsLayout] = None,
        include_induced_dipole: bool = True,
        charge_bound: Optional[float] = 2.0,
        coulomb_prefactor: float = COULOMB_KCAL_MOL_A_PER_E2,
        dipole_unit_scale: float = DEBYE_IN_E_ANGSTROM,
        r0: float = 2.2,
        beta: float = 18.7,
        coulomb_mode: str = "damped",
        coulomb_cutoff: Optional[float] = None,
        dsf_alpha: float = 0.20,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.irreps_in = (
            irreps_in
            if isinstance(irreps_in, cue.Irreps)
            else cue.Irreps("O3", irreps_in)
        )
        self.layout = default_layout(layout)
        self.charge_bound = charge_bound
        self.coulomb_prefactor = coulomb_prefactor
        self.dipole_unit_scale = dipole_unit_scale
        self.r0 = r0
        self.beta = beta
        self.coulomb_mode = coulomb_mode
        self.coulomb_cutoff = coulomb_cutoff
        self.dsf_alpha = dsf_alpha

        has_1o = any(mul > 0 and ir == cue.O3(1, -1) for mul, ir in self.irreps_in)
        self.include_induced_dipole = bool(include_induced_dipole and has_1o)

        # Extract 3 O(3)-invariant scalars: [raw_charge, electronegativity_sqrt, hardness_sqrt]
        self.scalar_head = Linear(
            self.irreps_in,
            cue.Irreps("O3", "3x0e"),
            layout=self.layout,
            internal_weights=True,
            shared_weights=True,
            device=device,
            dtype=dtype,
        )
        if self.include_induced_dipole:
            # In cuEquivariance O3, 1x1o basis is orthonormal Cartesian (x, y, z)!
            self.dipole_head: Optional[Linear] = Linear(
                self.irreps_in,
                cue.Irreps("O3", "1x1o"),
                layout=self.layout,
                internal_weights=True,
                shared_weights=True,
                device=device,
                dtype=dtype,
            )
            self.induced_dipole_scale = nn.Parameter(
                torch.tensor(
                    0.1, device=device, dtype=dtype or torch.get_default_dtype()
                )
            )
        else:
            self.dipole_head = None
            self.register_parameter("induced_dipole_scale", None)

    def forward(
        self,
        node_features: torch.Tensor,
        positions: torch.Tensor,
        batch: torch.Tensor,
        total_charge: torch.Tensor,
        coulomb_edge_index: torch.Tensor,
        coulomb_edge_vec: torch.Tensor,
        *,
        coulomb_edge_mask: Optional[torch.Tensor] = None,
        num_graphs: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        n_graphs = int(total_charge.shape[0]) if num_graphs is None else int(num_graphs)
        scalars = self.scalar_head(node_features)  # (N, 3)
        q_raw = scalars[:, 0]
        chi = scalars[:, 1]
        hardness = scalars[:, 2]

        charges = constrain_total_charge(
            q_raw,
            batch,
            total_charge,
            num_graphs=n_graphs,
            charge_bound=self.charge_bound,
        )

        # Quadratic QEq atomic self-energy: chi^2 * q + J^2 * q^2
        atom_qeq = (chi * chi) * charges + (hardness * hardness) * (charges * charges)
        e_qeq = torch.zeros(
            n_graphs, dtype=node_features.dtype, device=node_features.device
        )
        e_qeq = e_qeq.index_add(0, batch, atom_qeq)

        # Pairwise damped or DSF Coulomb energy aggregated to molecules/cells
        e_pair = damped_coulomb_pair_energy(
            coulomb_edge_vec,
            charges,
            coulomb_edge_index,
            mask=coulomb_edge_mask,
            coulomb_prefactor=self.coulomb_prefactor,
            r0=self.r0,
            beta=self.beta,
            mode=self.coulomb_mode,
            cutoff=self.coulomb_cutoff,
            dsf_alpha=self.dsf_alpha,
            directed_edges=True,
        )
        atom_coul = torch.zeros(
            node_features.shape[0],
            dtype=node_features.dtype,
            device=node_features.device,
        )
        if coulomb_edge_vec.numel() > 0:
            row = coulomb_edge_index[0].clamp_min(0)
            atom_coul = atom_coul.index_add(0, row, e_pair)
        e_coul = torch.zeros(
            n_graphs, dtype=node_features.dtype, device=node_features.device
        )
        e_coul = e_coul.index_add(0, batch, atom_coul)

        # Molecular dipole: sum_{i in m} (q_i r_i + mu_ind_i) / dipole_unit_scale
        atom_dip = positions * charges.unsqueeze(-1)
        if self.dipole_head is not None:
            ind_dip = self.dipole_head(node_features) * self.induced_dipole_scale
            atom_dip = atom_dip + ind_dip
        mol_dipole = torch.zeros(
            (n_graphs, 3), dtype=node_features.dtype, device=node_features.device
        )
        mol_dipole = mol_dipole.index_add(0, batch, atom_dip) / self.dipole_unit_scale

        return {
            "charges": charges,
            "qeq_energy": e_qeq,
            "coulomb_energy": e_coul,
            "electrostatic_energy": e_qeq + e_coul,
            "dipole": mol_dipole,
        }


__all__ = [
    "COULOMB_KCAL_MOL_A_PER_E2",
    "DEBYE_IN_E_ANGSTROM",
    "constrain_total_charge",
    "damped_coulomb_pair_energy",
    "compute_conservative_edge_forces_and_virial",
    "ChargeEquilibrationElectrostatics",
]
