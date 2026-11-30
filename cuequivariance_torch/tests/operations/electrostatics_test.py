# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for O(3)-equivariant electrolyte charge equilibration, polarizable dipoles,
damped/DSF Coulomb electrostatics, and conservative multi-cutoff forces & virials.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import cuequivariance as cue
import cuequivariance_torch as cuet


def _wigner_matrix(
    irreps: cue.Irreps,
    axis: np.ndarray,
    angle: float,
    invert: bool,
    layout: cue.IrrepsLayout,
) -> torch.Tensor:
    blocks = []
    for mul, ir in irreps:
        d = torch.from_numpy(ir.rotation(axis, angle)).to(torch.float64)
        if invert and ir.p == -1:
            d = -d
        eye = torch.eye(mul, dtype=torch.float64)
        blocks.append(
            torch.kron(eye, d) if layout == cue.mul_ir else torch.kron(d, eye)
        )
    return torch.block_diag(*blocks)


def test_constrain_total_charge_exact_across_ions_and_empty() -> None:
    torch.manual_seed(0)
    raw = torch.randn(15, dtype=torch.float64) * 5.0
    batch = torch.tensor([0] * 4 + [1] * 6 + [2] * 5, dtype=torch.long)
    q_tot = torch.tensor(
        [1.0, -1.0, 0.0], dtype=torch.float64
    )  # Li(EC)+, PF6-, neutral

    q = cuet.constrain_total_charge(raw, batch, q_tot, charge_bound=2.0)
    for g in range(3):
        assert abs(float(q[batch == g].sum().item() - q_tot[g].item())) < 1e-13

    # Empty graph safety
    q_empty = cuet.constrain_total_charge(
        torch.empty(0, dtype=torch.float64),
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.float64),
    )
    assert q_empty.shape == (0,)


def test_dsf_cutoff_c1_continuity_and_zero_sentinel_double_backward() -> None:
    rc = 9.0
    q = torch.tensor([0.85, -0.85], dtype=torch.float64)
    idx = torch.tensor([[0, 1, -1], [1, 0, -1]], dtype=torch.long)
    mask = torch.tensor([True, True, False])

    # Approach cutoff rc from below: both energy and radial force must vanish smoothly
    eps_r = 1e-6
    d_near = torch.tensor(
        [[rc - eps_r, 0.0, 0.0], [-(rc - eps_r), 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    e_near = cuet.damped_coulomb_pair_energy(
        d_near, q, idx, mask=mask, mode="dsf", cutoff=rc, dsf_alpha=0.22
    )
    assert float(e_near.abs().max().item()) < 1e-9
    (g1,) = torch.autograd.grad(e_near.sum(), d_near, create_graph=True)
    assert torch.isfinite(g1).all()
    assert float(g1[:2].abs().max().item()) < 1e-5
    assert float(g1[2].abs().max().item()) == 0.0

    (g2,) = torch.autograd.grad((g1 * torch.randn_like(g1)).sum(), d_near)
    assert torch.isfinite(g2).all()
    assert float(g2[2].abs().max().item()) == 0.0


@pytest.mark.parametrize("layout", [cue.ir_mul, cue.mul_ir])
@pytest.mark.parametrize("invert", [False, True])
def test_qeq_electrostatics_o3_equivariance_and_charged_translation_law(
    layout: cue.IrrepsLayout, invert: bool
) -> None:
    torch.manual_seed(7)
    irreps = cue.Irreps("O3", "8x0e + 6x1o + 4x2e")
    head = cuet.ChargeEquilibrationElectrostatics(
        irreps,
        layout=layout,
        include_induced_dipole=True,
        dtype=torch.float64,
    )

    pos = torch.randn(9, 3, dtype=torch.float64) * 2.0
    feat = torch.randn(9, irreps.dim, dtype=torch.float64)
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.long)
    q_tot = torch.tensor(
        [1.0, 0.0], dtype=torch.float64
    )  # Graph 0 charged (+1), Graph 1 neutral (0)

    # All-pairs intra-graph edges
    same = batch.unsqueeze(0) == batch.unsqueeze(1)
    non_self = ~torch.eye(9, dtype=torch.bool)
    row, col = (same & non_self).nonzero(as_tuple=True)
    edge_idx = torch.stack([row, col], dim=0)
    d_vec = pos[row] - pos[col]

    out_orig = head(feat, pos, batch, q_tot, edge_idx, d_vec)

    # 1. O(3) proper/improper rotation equivariance
    axis = np.array([0.3, -0.7, 0.64])
    axis = axis / np.linalg.norm(axis)
    angle = 1.23
    r_3d = torch.from_numpy(cue.O3(1, -1).rotation(axis, angle)).to(torch.float64)
    if invert:
        r_3d = -r_3d
    d_ir = _wigner_matrix(irreps, axis, angle, invert, layout)

    pos_rot = pos @ r_3d.T
    feat_rot = feat @ d_ir.T
    out_rot = head(
        feat_rot, pos_rot, batch, q_tot, edge_idx, pos_rot[row] - pos_rot[col]
    )

    torch.testing.assert_close(
        out_rot["charges"], out_orig["charges"], atol=1e-12, rtol=1e-12
    )
    torch.testing.assert_close(
        out_rot["electrostatic_energy"],
        out_orig["electrostatic_energy"],
        atol=1e-12,
        rtol=1e-12,
    )
    torch.testing.assert_close(
        out_rot["dipole"], out_orig["dipole"] @ r_3d.T, atol=1e-12, rtol=1e-12
    )

    # 2. Exact physical dipole shift under rigid translation r -> r + t:
    # Neutral molecule (Q=0): dipole is strictly translation-invariant!
    # Charged ion (Q=+1): dipole shifts by +Q * t / DEBYE_IN_E_ANGSTROM!
    shift = torch.tensor([[3.5, -2.1, 4.8]], dtype=torch.float64)
    pos_shifted = pos + shift
    out_shifted = head(feat, pos_shifted, batch, q_tot, edge_idx, d_vec)
    expected_dip = out_orig["dipole"] + (
        q_tot.unsqueeze(-1) * shift / cuet.DEBYE_IN_E_ANGSTROM
    )
    torch.testing.assert_close(
        out_shifted["dipole"], expected_dip, atol=1e-12, rtol=1e-12
    )


def test_multi_cutoff_conservative_forces_and_virial_match_finite_difference() -> None:
    """Verify zero non-conservative QEq force leak when charges depend on short-range
    geometry (r_cut=3.2 A) and enter long-range Coulomb (all-pairs / r_cut=8.0 A).
    """
    torch.manual_seed(21)
    irreps_h = cue.Irreps("O3", "8x0e + 4x1o")
    sh = cuet.SphericalHarmonics(ls=[0, 1], normalize=True)
    tp = cuet.ChannelWiseTensorProduct(
        cue.Irreps("O3", "8x0e"),
        cue.Irreps("O3", "1x0e + 1x1o"),
        ["0e", "1o"],
        layout=cue.ir_mul,
        shared_weights=True,
        internal_weights=True,
        dtype=torch.float64,
        math_dtype=torch.float64,
        method="naive",
    )
    lin = cuet.Linear(
        tp.irreps_out,
        irreps_h,
        layout=cue.ir_mul,
        internal_weights=True,
        shared_weights=True,
        dtype=torch.float64,
        method="naive",
    )
    sr_readout = cuet.Linear(
        irreps_h,
        cue.Irreps("O3", "1x0e"),
        layout=cue.ir_mul,
        internal_weights=True,
        shared_weights=True,
        dtype=torch.float64,
        method="naive",
    )
    elec = cuet.ChargeEquilibrationElectrostatics(
        irreps_h,
        layout=cue.ir_mul,
        dtype=torch.float64,
        coulomb_mode="dsf",
        coulomb_cutoff=8.0,
    )

    pos0 = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.45, 0.2, -0.1],
            [-0.8, 1.35, 0.3],
            [3.8, -0.4, 0.5],
            [4.7, 0.6, -0.2],
        ],
        dtype=torch.float64,
    )
    h0 = torch.randn(5, 8, dtype=torch.float64)
    batch = torch.zeros(5, dtype=torch.long)
    q_tot = torch.tensor([1.0], dtype=torch.float64)

    dist0 = torch.cdist(pos0, pos0)
    sr_r, sr_c = ((dist0 > 1e-8) & (dist0 < 3.2)).nonzero(as_tuple=True)
    lr_r, lr_c = ((dist0 > 1e-8) & (dist0 < 8.0)).nonzero(as_tuple=True)
    sr_idx = torch.stack([sr_r, sr_c], dim=0)
    lr_idx = torch.stack([lr_r, lr_c], dim=0)

    def eval_total_energy(p: torch.Tensor):
        d_sr = (p[sr_idx[0]] - p[sr_idx[1]]).requires_grad_(True)
        d_lr = (p[lr_idx[0]] - p[lr_idx[1]]).requires_grad_(True)
        m = tp(h0, sh(d_sr), indices_1=sr_idx[1], indices_out=sr_idx[0], size_out=5)
        h = lin(m)
        e_sr = sr_readout(h).squeeze(-1).sum().unsqueeze(0)
        e_out = elec(h, p, batch, q_tot, lr_idx, d_lr)
        e_tot = e_sr + e_out["electrostatic_energy"]
        return e_tot, d_sr, d_lr

    e_tot, d_sr, d_lr = eval_total_energy(pos0)
    forces, virial_mech = cuet.compute_conservative_edge_forces_and_virial(
        e_tot,
        [d_sr, d_lr],
        [sr_idx, lr_idx],
        num_atoms=5,
        batch=batch,
        edge_convention="row_minus_col",
        virial_convention="mechanical",
    )

    # 1. Finite-difference atomic forces check (< 1e-7 in FP64!)
    eps = 1e-6
    fd_forces = torch.zeros_like(pos0)
    with torch.no_grad():
        for i in range(5):
            for a in range(3):
                pp = pos0.clone()
                pm = pos0.clone()
                pp[i, a] += eps
                pm[i, a] -= eps
                ep, _, _ = eval_total_energy(pp)
                em, _, _ = eval_total_energy(pm)
                fd_forces[i, a] = -(ep.item() - em.item()) / (2.0 * eps)
    torch.testing.assert_close(forces, fd_forces, atol=1e-7, rtol=1e-7)

    # 2. Finite-difference affine strain check: virial_mech == -dE / d(strain)^T == sum r_i (x) F_i
    fd_virial = torch.zeros((3, 3), dtype=torch.float64)
    with torch.no_grad():
        for a in range(3):
            for b in range(3):
                eps_mat = torch.zeros((3, 3), dtype=torch.float64)
                eps_mat[a, b] = eps
                pp = pos0 @ (torch.eye(3, dtype=torch.float64) + eps_mat).T
                pm = pos0 @ (torch.eye(3, dtype=torch.float64) - eps_mat).T
                ep, _, _ = eval_total_energy(pp)
                em, _, _ = eval_total_energy(pm)
                fd_virial[b, a] = -(ep.item() - em.item()) / (2.0 * eps)
    torch.testing.assert_close(virial_mech[0], fd_virial, atol=1e-7, rtol=1e-7)
