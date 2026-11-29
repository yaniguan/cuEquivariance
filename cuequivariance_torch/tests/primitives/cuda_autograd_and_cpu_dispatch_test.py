# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for real-CUDA hardware bugs discovered on Hoffman2 GPUs:
1. Uninitialized GPU memory (`torch.empty`) returned by `cuequivariance::uniform_1d`'s
   backward for input operands with zero higher-order operations (e.g. d^2(Ax)/dx^2 on
   linear polynomials like Inversion or Cartesian<->Irreps).
2. Runtime CPU fallback when modules (`TransposeSegments` / `SegmentedPolynomial`) are
   instantiated on a CUDA-capable host with `cuequivariance_ops_torch` installed and
   subsequently called with CPU tensors.
"""

from __future__ import annotations

import importlib
import sys
import types

import torch

import cuequivariance as cue
import cuequivariance_torch as cuet


def test_transpose_segments_cpu_input_when_cuda_wrapped(monkeypatch) -> None:
    """Simulate a CUDA host where _transpose wraps segmented_transpose, then pass CPU input."""
    import cuequivariance_torch.primitives.transpose as tr_mod

    called_cuda = {"count": 0}

    def fake_segmented_transpose(x, info, fwd):
        called_cuda["count"] += 1
        raise RuntimeError(
            "segmented_transpose CUDA op must not be called on CPU tensors!"
        )

    monkeypatch.setattr(
        tr_mod, "segmented_transpose", fake_segmented_transpose, raising=False
    )
    segments = [(3, 4), (5, 4)]
    info = tr_mod._transpose_info(segments, device=None)
    fallback = tr_mod._transpose_segments_fx(segments)
    wrapped = tr_mod._transpose(info, fallback)

    x_cpu = torch.randn(6, 3 * 4 + 5 * 4, dtype=torch.float64)
    out_cpu = wrapped(x_cpu)
    expected = fallback(x_cpu)
    assert called_cuda["count"] == 0
    torch.testing.assert_close(out_cpu, expected, atol=0.0, rtol=0.0)


def test_safe_uniform_1d_linear_and_nonlinear_higher_order_autograd(
    monkeypatch,
) -> None:
    """Verify 1st, 2nd, and 3rd-order autograd on both linear (Inversion) and multilinear
    (ChannelWiseTensorProduct) polynomials when unreferenced outputs would contain NaNs.
    """
    import cuequivariance_torch.primitives.segmented_polynomial_uniform_1d as u1d_mod

    def mock_handle_batch_dim_auto(batch_size, batch_dim, tensors, index_tensors):
        bs = batch_size
        bd = list(batch_dim)
        for i, t in enumerate(tensors):
            if bd[i] == -2:
                if t.shape[0] == 1:
                    bd[i] = 0
                else:
                    bs = t.shape[0] if bs == -2 else bs
                    bd[i] = 1
        for i in range(len(tensors), len(bd)):
            if bd[i] == -2:
                bd[i] = 1
        if bs == -2:
            bs = 1
        if bs == 1:
            bd = [1 if b == 0 else b for b in bd]
        return bs, bd

    def mock_raw_uniform_1d(
        name,
        math_dtype,
        operand_extent,
        num_inputs,
        num_outputs,
        num_index,
        buffer_dim,
        buffer_num_segments,
        batch_dim,
        index_buffer,
        dtypes,
        num_operations,
        num_operands,
        operations,
        num_paths,
        path_indices_start,
        path_coefficients_start,
        path_indices,
        path_coefficients,
        batch_size,
        tensors,
    ):
        bs, bd = mock_handle_batch_dim_auto(
            batch_size, batch_dim, tensors[:num_inputs], tensors[num_inputs:]
        )
        outs = []
        for i in range(num_inputs, num_inputs + num_outputs):
            s0 = 1 if bd[i] == 0 else bs
            s1 = (
                buffer_num_segments[i]
                if buffer_dim[i] == 0
                else operand_extent * buffer_num_segments[i]
            )
            dt = math_dtype if dtypes[i] == -1 else tensors[dtypes[i]].dtype
            # Poison uninitialized buffer with NaNs just like dirty GPU torch.empty()!
            outs.append(
                torch.full((s0, s1), float("nan"), dtype=dt, device=tensors[0].device)
            )

        all_bufs = list(tensors[:num_inputs]) + outs
        # Zero only output buffers that are actually targeted by >= 1 operation
        zeroed_out_bufs = set()
        op_off = 0
        for op_i in range(num_operations):
            n_op = num_operands[op_i]
            buf_ids = operations[op_off : op_off + n_op]
            op_off += n_op
            out_slots = [
                pos
                for pos, b_id in enumerate(buf_ids)
                if num_inputs <= b_id < num_inputs + num_outputs
            ]
            assert len(out_slots) == 1
            out_pos = out_slots[0]
            out_buf_id = buf_ids[out_pos]
            out_t = all_bufs[out_buf_id]
            if out_buf_id not in zeroed_out_bufs:
                out_t.zero_()
                zeroed_out_bufs.add(out_buf_id)

            p_start = path_indices_start[op_i]
            c_start = path_coefficients_start[op_i]
            for p_k in range(num_paths[op_i]):
                segs = path_indices[p_start + p_k * n_op : p_start + (p_k + 1) * n_op]
                coeff = path_coefficients[c_start + p_k]
                prod = None
                for pos in range(n_op):
                    if pos == out_pos:
                        continue
                    b_id = buf_ids[pos]
                    seg_i = segs[pos]
                    t_in = all_bufs[b_id]
                    sl = (
                        t_in[:, seg_i : seg_i + 1]
                        if buffer_dim[b_id] == 0
                        else t_in[
                            :, seg_i * operand_extent : (seg_i + 1) * operand_extent
                        ]
                    )
                    prod = sl if prod is None else prod * sl
                out_seg = segs[out_pos]
                term = coeff * prod
                if bd[out_buf_id] == 0 and term.shape[0] > 1:
                    term = term.sum(dim=0, keepdim=True)
                if buffer_dim[out_buf_id] == 0:
                    if term.shape[1] > 1:
                        term = term.sum(dim=-1, keepdim=True)
                    out_t[:, out_seg : out_seg + 1] += term
                else:
                    out_t[
                        :, out_seg * operand_extent : (out_seg + 1) * operand_extent
                    ] += term
        return outs

    fake_ops_ns = types.SimpleNamespace(uniform_1d=mock_raw_uniform_1d)
    monkeypatch.setattr(torch.ops, "cuequivariance", fake_ops_ns, raising=False)

    fake_u1d_pkg = types.ModuleType("cuequivariance_ops_torch.uniform_1d")
    fake_u1d_pkg.BATCH_DIM_SHARED = 0
    fake_u1d_pkg.BATCH_DIM_BATCHED = 1
    fake_u1d_pkg.BATCH_DIM_INDEXED = -1
    fake_u1d_pkg.BATCH_DIM_AUTO = -2
    fake_u1d_pkg._handle_batch_dim_auto = mock_handle_batch_dim_auto
    monkeypatch.setitem(
        sys.modules, "cuequivariance_ops_torch.uniform_1d", fake_u1d_pkg
    )

    importlib.reload(u1d_mod)
    try:
        # 1. Linear polynomial (Inversion): d^2(Ax)/dx^2 is unused -> None (not NaN!)
        desc = cue.descriptors.inversion(cue.Irreps("O3", "4x0e + 4x1o"))
        sp_u1d = u1d_mod.SegmentedPolynomialFromUniform1dJit(
            desc.polynomial, math_dtype=torch.float64
        )
        sp_ref = cuet.primitives.segmented_polynomial_naive.SegmentedPolynomialNaive(
            desc.polynomial, math_dtype=torch.float64
        )

        x = torch.randn(5, desc.inputs[0].dim, dtype=torch.float64, requires_grad=True)
        cot = torch.randn(
            5, desc.outputs[0].dim, dtype=torch.float64, requires_grad=True
        )
        v = torch.randn_like(x)

        [y_u1d] = sp_u1d([x], {}, {}, {})
        [y_ref] = sp_ref([x], {}, {}, {})
        torch.testing.assert_close(y_u1d, y_ref)

        (gx_u1d,) = torch.autograd.grad((y_u1d * cot).sum(), [x], create_graph=True)
        (gx_ref,) = torch.autograd.grad((y_ref * cot).sum(), [x], create_graph=True)
        torch.testing.assert_close(gx_u1d, gx_ref)

        ggx_u1d, ggcot_u1d = torch.autograd.grad(
            (gx_u1d * v).sum(), [x, cot], allow_unused=True
        )
        ggx_ref, ggcot_ref = torch.autograd.grad(
            (gx_ref * v).sum(), [x, cot], allow_unused=True
        )
        assert ggx_u1d is None and ggx_ref is None
        torch.testing.assert_close(ggcot_u1d, ggcot_ref)

        # 2. Trilinear polynomial (ChannelWiseTP): verify exact 1st + 2nd backward on shared w & batched x1, x2
        tp_desc = cue.descriptors.channelwise_tensor_product(
            cue.Irreps("O3", "4x0e + 4x1o"),
            cue.Irreps("O3", "0e + 1o"),
            cue.Irreps("O3", "4x0e + 4x1o"),
        )
        tp_u1d = u1d_mod.SegmentedPolynomialFromUniform1dJit(
            tp_desc.polynomial, math_dtype=torch.float64
        )
        tp_ref = cuet.primitives.segmented_polynomial_naive.SegmentedPolynomialNaive(
            tp_desc.polynomial, math_dtype=torch.float64
        )
        w = torch.randn(
            1, tp_desc.inputs[0].dim, dtype=torch.float64, requires_grad=True
        )
        x1 = torch.randn(
            4, tp_desc.inputs[1].dim, dtype=torch.float64, requires_grad=True
        )
        x2 = torch.randn(
            4, tp_desc.inputs[2].dim, dtype=torch.float64, requires_grad=True
        )
        dy = torch.randn(
            4, tp_desc.outputs[0].dim, dtype=torch.float64, requires_grad=True
        )

        [out_u] = tp_u1d([w, x1, x2], {}, {}, {})
        [out_r] = tp_ref([w, x1, x2], {}, {}, {})
        torch.testing.assert_close(out_u, out_r)

        gw_u, gx1_u, gx2_u = torch.autograd.grad(
            (out_u * dy).sum(), [w, x1, x2], create_graph=True
        )
        gw_r, gx1_r, gx2_r = torch.autograd.grad(
            (out_r * dy).sum(), [w, x1, x2], create_graph=True
        )
        torch.testing.assert_close(gw_u, gw_r)
        torch.testing.assert_close(gx1_u, gx1_r)
        torch.testing.assert_close(gx2_u, gx2_r)

        # Force-QAT style 2nd derivative: differentiate gx1 (which depends on w, x2, dy — NOT x1!) wrt [w, x1, x2, dy]
        v1 = torch.randn_like(gx1_u)
        g2_u = torch.autograd.grad(
            (gx1_u * v1).sum(), [w, x1, x2, dy], allow_unused=True
        )
        g2_r = torch.autograd.grad(
            (gx1_r * v1).sum(), [w, x1, x2, dy], allow_unused=True
        )
        assert g2_u[1] is None and g2_r[1] is None
        for idx in (0, 2, 3):
            torch.testing.assert_close(g2_u[idx], g2_r[idx])

        # 3. Linear polynomial preceded by a torch.library.custom_op with register_autograd
        # (materializes None->zeros if unused input tensor was attached to 1st-backward graph,
        # reproducing Inversion(layout=cue.mul_ir) with cuequivariance::segmented_transpose!)
        if not hasattr(torch.ops, "_cueq_test") or not hasattr(
            torch.ops._cueq_test, "perm_op"
        ):

            @torch.library.custom_op("_cueq_test::perm_op", mutates_args=())
            def _perm_op(t: torch.Tensor) -> torch.Tensor:
                return t.flip(-1)

            @_perm_op.register_fake
            def _(t: torch.Tensor) -> torch.Tensor:
                return torch.empty_like(t)

            def _perm_bwd(ctx, grad_out):
                return torch.ops._cueq_test.perm_op(grad_out)

            torch.library.register_autograd("_cueq_test::perm_op", _perm_bwd)

        x_mul = torch.randn(
            5, desc.inputs[0].dim, dtype=torch.float64, requires_grad=True
        )
        cot_mul = torch.randn(
            5, desc.outputs[0].dim, dtype=torch.float64, requires_grad=True
        )
        y_mul_u = torch.ops._cueq_test.perm_op(
            sp_u1d([torch.ops._cueq_test.perm_op(x_mul)], {}, {}, {})[0]
        )
        y_mul_r = torch.ops._cueq_test.perm_op(
            sp_ref([torch.ops._cueq_test.perm_op(x_mul)], {}, {}, {})[0]
        )
        (gx_mul_u,) = torch.autograd.grad(
            (y_mul_u * cot_mul).sum(), [x_mul], create_graph=True
        )
        (gx_mul_r,) = torch.autograd.grad(
            (y_mul_r * cot_mul).sum(), [x_mul], create_graph=True
        )
        torch.testing.assert_close(gx_mul_u, gx_mul_r)
        ggx_mul_u, ggcot_mul_u = torch.autograd.grad(
            (gx_mul_u * v).sum(), [x_mul, cot_mul], allow_unused=True
        )
        ggx_mul_r, ggcot_mul_r = torch.autograd.grad(
            (gx_mul_r * v).sum(), [x_mul, cot_mul], allow_unused=True
        )
        assert ggx_mul_u is None and ggx_mul_r is None
        torch.testing.assert_close(ggcot_mul_u, ggcot_mul_r)

        # 4. torch.compiler.is_compiling() bypasses Python autograd.Function for torch.export
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        [y_comp] = sp_u1d([x.detach()], {}, {}, {})
        torch.testing.assert_close(y_comp, y_ref.detach())
    finally:
        monkeypatch.undo()
        importlib.reload(u1d_mod)
