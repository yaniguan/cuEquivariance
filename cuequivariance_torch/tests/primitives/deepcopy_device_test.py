# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests ensuring copy.deepcopy / pickle preserves non-CPU buffer devices
on SegmentedPolynomial modules (discovered during MACE EMA training on CUDA where
copy.deepcopy(model) reset FusedTensorProductOp3 CSR buffers to CPU DLPack device type 1).
"""

from __future__ import annotations

import copy
import pickle

import pytest
import torch

import cuequivariance as cue
import cuequivariance_torch as cuet


@pytest.mark.parametrize(
    "op_kind", ["linear", "channelwise_tp", "symmetric_contraction"]
)
def test_deepcopy_and_pickle_preserve_non_cpu_device_meta(op_kind: str) -> None:
    ir = cue.Irreps("O3", "8x0e + 8x1o")
    if op_kind == "linear":
        mod = cuet.Linear(
            ir,
            ir,
            layout=cue.ir_mul,
            internal_weights=True,
            shared_weights=True,
            method="naive",
        )
    elif op_kind == "channelwise_tp":
        mod = cuet.ChannelWiseTensorProduct(
            ir,
            cue.Irreps("O3", "0e + 1o"),
            ir,
            layout=cue.ir_mul,
            shared_weights=True,
            internal_weights=True,
            method="naive",
        )
    else:
        mod = cuet.SymmetricContraction(
            ir,
            ir,
            contraction_degree=2,
            num_elements=3,
            layout=cue.ir_mul,
            method="naive",
        )

    mod = mod.to(device="meta")
    assert all(p.device.type == "meta" for p in mod.parameters())
    assert all(b.device.type == "meta" for b in mod.buffers())

    ema_mod = copy.deepcopy(mod)
    assert all(p.device.type == "meta" for p in ema_mod.parameters())
    assert all(b.device.type == "meta" for b in ema_mod.buffers())

    unpickled = pickle.loads(pickle.dumps(mod))
    assert all(p.device.type == "meta" for p in unpickled.parameters())
    assert all(b.device.type == "meta" for b in unpickled.buffers())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_deepcopy_ema_forward_on_cuda() -> None:
    ir = cue.Irreps("O3", "16x0e + 16x1o")
    lin = cuet.Linear(
        ir, ir, layout=cue.ir_mul, internal_weights=True, shared_weights=True
    ).to("cuda")
    ema_lin = copy.deepcopy(lin)

    x = torch.randn(8, ir.dim, device="cuda")
    y_orig = lin(x)
    y_ema = ema_lin(x)
    torch.testing.assert_close(y_ema, y_orig)
