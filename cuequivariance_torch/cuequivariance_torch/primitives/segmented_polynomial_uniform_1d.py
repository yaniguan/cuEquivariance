# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from itertools import accumulate
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

import cuequivariance as cue

try:
    from cuequivariance_ops_torch.uniform_1d import (
        BATCH_DIM_AUTO,
        BATCH_DIM_BATCHED,
        BATCH_DIM_INDEXED,
        BATCH_DIM_SHARED,
        _handle_batch_dim_auto,
    )

    class _SafeUniform1dAutograd(torch.autograd.Function):
        """Arbitrary-order differentiable wrapper around cuequivariance::uniform_1d.

        Fixes an upstream bug in cuequivariance_ops_torch's _do_bwd_jit where input
        operands that do not appear in higher-order backward operations (e.g. d^2(Ax)/dx^2
        for linear polynomials such as Inversion or Cartesian<->Irreps) allocate outputs
        via torch.empty() without zeroing or returning None, leaking uninitialized GPU memory.
        """

        @staticmethod
        def forward(ctx: Any, meta: tuple, *tensors: torch.Tensor):
            (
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
            ) = meta
            ctx.set_materialize_grads(False)
            ctx.meta = meta
            ctx.save_for_backward(*tensors)

            written_outputs = set()
            op_offset = 0
            for op_i in range(num_operations):
                n_op = num_operands[op_i]
                if num_paths[op_i] > 0:
                    for buf_id in operations[op_offset : op_offset + n_op]:
                        if num_inputs <= buf_id < num_inputs + num_outputs:
                            written_outputs.add(buf_id)
                op_offset += n_op

            if len(written_outputs) == 0:
                resolved_bs, resolved_bd = _handle_batch_dim_auto(
                    batch_size,
                    batch_dim,
                    list(tensors[:num_inputs]),
                    list(tensors[num_inputs:]),
                )
                zero_outs: List[torch.Tensor] = []
                for i in range(num_inputs, num_inputs + num_outputs):
                    if resolved_bd[i] == BATCH_DIM_SHARED:
                        s0 = 1
                    elif resolved_bd[i] == BATCH_DIM_BATCHED:
                        s0 = resolved_bs
                    else:
                        s0 = index_buffer[index_buffer[i] + num_inputs + num_outputs]
                    s1 = (
                        buffer_num_segments[i]
                        if buffer_dim[i] == 0
                        else operand_extent * buffer_num_segments[i]
                    )
                    dt = math_dtype if dtypes[i] == -1 else tensors[dtypes[i]].dtype
                    zero_outs.append(
                        torch.zeros((s0, s1), dtype=dt, device=tensors[0].device)
                    )
                return tuple(zero_outs)

            with torch.no_grad():
                outputs = torch.ops.cuequivariance.uniform_1d(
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
                    list(tensors),
                )
                for out_k in range(num_outputs):
                    if (num_inputs + out_k) not in written_outputs:
                        outputs[out_k].zero_()
            return tuple(outputs)

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Optional[torch.Tensor]):
            (
                orig_name,
                orig_math_dtype,
                orig_operand_extent,
                orig_num_inputs,
                orig_num_outputs,
                orig_num_index,
                orig_buffer_dim,
                orig_buffer_num_segments,
                orig_batch_dim,
                orig_index_buffer,
                orig_dtypes,
                orig_num_operations,
                orig_num_operands,
                orig_operations,
                orig_num_paths,
                orig_path_indices_start,
                orig_path_coefficients_start,
                orig_path_indices,
                orig_path_coefficients,
                orig_batch_size,
            ) = ctx.meta
            orig_tensors = ctx.saved_tensors

            orig_batch_size, orig_batch_dim = _handle_batch_dim_auto(
                orig_batch_size,
                orig_batch_dim,
                list(orig_tensors[:orig_num_inputs]),
                list(orig_tensors[orig_num_inputs:]),
            )

            orig_ops: List[List[int]] = []
            op_offset = 0
            for i in range(orig_num_operations):
                orig_ops.append(
                    orig_operations[op_offset : op_offset + orig_num_operands[i]]
                )
                op_offset += orig_num_operands[i]

            bwd_num_inputs = orig_num_inputs + orig_num_outputs
            active_ng_indices: List[int] = []
            bwd_ops: List[List[int]] = []
            bwd_num_paths: List[int] = []
            bwd_path_indices_start: List[int] = []
            bwd_path_coefficients_start: List[int] = []

            output_idx = bwd_num_inputs
            for ng_idx in range(orig_num_inputs):
                if not ctx.needs_input_grad[1 + ng_idx]:
                    continue
                matched_for_input = False
                for ops_idx, op in enumerate(orig_ops):
                    if orig_num_paths[ops_idx] <= 0:
                        continue
                    op_out_bufs = [
                        b
                        for b in op
                        if orig_num_inputs <= b < orig_num_inputs + orig_num_outputs
                    ]
                    if (
                        op_out_bufs
                        and grad_outputs[op_out_bufs[0] - orig_num_inputs] is None
                    ):
                        continue
                    for op_idx, k in enumerate(op):
                        if k == ng_idx:
                            bwd_op = list(op)
                            bwd_op[op_idx] = output_idx
                            bwd_ops.append(bwd_op)
                            bwd_num_paths.append(orig_num_paths[ops_idx])
                            bwd_path_indices_start.append(
                                orig_path_indices_start[ops_idx]
                            )
                            bwd_path_coefficients_start.append(
                                orig_path_coefficients_start[ops_idx]
                            )
                            matched_for_input = True
                if matched_for_input:
                    active_ng_indices.append(ng_idx)
                    output_idx += 1

            grad_tensors: List[Optional[torch.Tensor]] = [None] * len(orig_tensors)
            if len(active_ng_indices) == 0:
                return (None, *grad_tensors)

            if "_fwd" in orig_name:
                bwd_name = orig_name.replace("_fwd", "_bwd", 1)
            elif "_bwd" in orig_name:
                bwd_name = orig_name.replace("_bwd", "_bwd_bwd", 1)
            else:
                bwd_name = orig_name + "_bwd"

            bwd_num_outputs = len(active_ng_indices)
            bwd_buffer_dim = orig_buffer_dim + [
                orig_buffer_dim[idx] for idx in active_ng_indices
            ]
            bwd_buffer_num_segments = orig_buffer_num_segments + [
                orig_buffer_num_segments[idx] for idx in active_ng_indices
            ]
            bwd_batch_dim = orig_batch_dim + [
                orig_batch_dim[idx] for idx in active_ng_indices
            ]
            bwd_index_buffer = (
                orig_index_buffer[: orig_num_inputs + orig_num_outputs]
                + [orig_index_buffer[idx] for idx in active_ng_indices]
                + orig_index_buffer[orig_num_inputs + orig_num_outputs :]
            )
            bwd_dtypes = orig_dtypes + [orig_dtypes[idx] for idx in active_ng_indices]

            grad_list_clean: List[torch.Tensor] = []
            for out_k, g in enumerate(grad_outputs):
                if g is not None:
                    grad_list_clean.append(g)
                else:
                    buf_i = orig_num_inputs + out_k
                    if orig_batch_dim[buf_i] == BATCH_DIM_SHARED:
                        s0 = 1
                    elif orig_batch_dim[buf_i] == BATCH_DIM_BATCHED:
                        s0 = orig_batch_size
                    else:
                        s0 = orig_index_buffer[
                            orig_index_buffer[buf_i]
                            + orig_num_inputs
                            + orig_num_outputs
                        ]
                    s1 = (
                        orig_buffer_num_segments[buf_i]
                        if orig_buffer_dim[buf_i] == 0
                        else orig_operand_extent * orig_buffer_num_segments[buf_i]
                    )
                    dt = (
                        orig_math_dtype
                        if orig_dtypes[buf_i] == -1
                        else orig_tensors[orig_dtypes[buf_i]].dtype
                    )
                    grad_list_clean.append(
                        torch.zeros((s0, s1), dtype=dt, device=orig_tensors[0].device)
                    )

            used_orig_inputs = {
                b for op in bwd_ops for b in op if 0 <= b < orig_num_inputs
            }
            used_grad_outputs = {
                b - orig_num_inputs
                for op in bwd_ops
                for b in op
                if orig_num_inputs <= b < orig_num_inputs + orig_num_outputs
            }
            bwd_tensors = (
                [
                    t if idx in used_orig_inputs else t.detach()
                    for idx, t in enumerate(orig_tensors[:orig_num_inputs])
                ]
                + [
                    g if out_k in used_grad_outputs else g.detach()
                    for out_k, g in enumerate(grad_list_clean)
                ]
                + list(orig_tensors[orig_num_inputs:])
            )
            bwd_meta = (
                bwd_name,
                orig_math_dtype,
                orig_operand_extent,
                bwd_num_inputs,
                bwd_num_outputs,
                orig_num_index,
                bwd_buffer_dim,
                bwd_buffer_num_segments,
                bwd_batch_dim,
                bwd_index_buffer,
                bwd_dtypes,
                len(bwd_ops),
                [len(o) for o in bwd_ops],
                [e for o in bwd_ops for e in o],
                bwd_num_paths,
                bwd_path_indices_start,
                bwd_path_coefficients_start,
                orig_path_indices,
                orig_path_coefficients,
                orig_batch_size,
            )
            bwd_out = _SafeUniform1dAutograd.apply(bwd_meta, *bwd_tensors)
            for pos, ng_idx in enumerate(active_ng_indices):
                grad_tensors[ng_idx] = bwd_out[pos]
            return (None, *grad_tensors)

    @torch.jit.unused
    def _uniform_1d_eager(
        name: str,
        math_dtype: torch.dtype,
        operand_extent: int,
        num_inputs: int,
        num_outputs: int,
        num_index: int,
        buffer_dim: List[int],
        buffer_num_segments: List[int],
        batch_dim: List[int],
        index_buffer: List[int],
        dtypes: List[int],
        num_operations: int,
        num_operands: List[int],
        operations: List[int],
        num_paths: List[int],
        path_indices_start: List[int],
        path_coefficients_start: List[int],
        path_indices: List[int],
        path_coefficients: List[float],
        batch_size: int,
        tensors: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        if (
            torch.jit.is_tracing()
            or torch.onnx.is_in_onnx_export()
            or torch.compiler.is_compiling()
        ):
            return torch.ops.cuequivariance.uniform_1d(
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
            )
        meta = (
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
        )
        return list(_SafeUniform1dAutograd.apply(meta, *tensors))

    def uniform_1d(
        name: str,
        math_dtype: torch.dtype,
        operand_extent: int,
        num_inputs: int,
        num_outputs: int,
        num_index: int,
        buffer_dim: List[int],
        buffer_num_segments: List[int],
        batch_dim: List[int],
        index_buffer: List[int],
        dtypes: List[int],
        num_operations: int,
        num_operands: List[int],
        operations: List[int],
        num_paths: List[int],
        path_indices_start: List[int],
        path_coefficients_start: List[int],
        path_indices: List[int],
        path_coefficients: List[float],
        batch_size: int,
        tensors: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        if not torch.jit.is_scripting():
            return _uniform_1d_eager(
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
            )
        return torch.ops.cuequivariance.uniform_1d(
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
        )
except ImportError:
    uniform_1d = None


class SegmentedPolynomialFromUniform1dJit(nn.Module):
    def __init__(
        self,
        polynomial: cue.SegmentedPolynomial,
        math_dtype: Optional[str | torch.dtype] = None,
        output_dtype_map: List[int] = None,
        name: str = "segmented_polynomial",
        options: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()

        self._polynomial_orig = polynomial
        self._output_dtype_map_orig = output_dtype_map
        self._options_orig = options

        if uniform_1d is None:
            raise ImportError(
                "Failed to construct SegmentedPolynomialFromUniform1dJit: "
                "the 'cuequivariance_ops_torch.uniform_1d' extension "
                "is not available. Please install 'cuequivariance_ops_torch' "
                "for method 'uniform_1d'."
            )

        if not torch.jit.is_scripting():
            if options is not None and options.get("auto_uniform_segments", False):
                min_extent = options.get("uniform_min_extent", 16)
                max_path_factor = options.get("uniform_max_path_factor", 8.0)
                polynomial = polynomial.uniformize_segments(
                    min_extent=min_extent,
                    max_path_factor=max_path_factor,
                )
            try:
                polynomial = polynomial.flatten_coefficient_modes()
            except ValueError as e:
                raise ValueError(
                    "Failed to prepare polynomial for method 'uniform_1d': this method "
                    "does not support coefficient modes and automatic flattening with "
                    "'flatten_coefficient_modes()' failed.\n"
                    f"Original error:\n{e}\n"
                    f"Problematic polynomial:\n{polynomial}"
                ) from e
        else:
            polynomial = polynomial.flatten_coefficient_modes()

        polynomial = polynomial.squeeze_modes()

        operand_extent = None
        for o in polynomial.operands:
            torch._assert(
                o.ndim in [0, 1],
                "For method 'uniform_1d', only 0D (scalar) or 1D operands are supported.",
            )
            torch._assert(
                all(len(s) == o.ndim for s in o.segments),
                "For method 'uniform_1d', all segments of an operand must have the same "
                "number of dimensions as the operand.",
            )
            torch._assert(
                o.all_same_segment_shape(),
                "For method 'uniform_1d', all segments of a given operand must have the "
                "same shape. If segment extents differ but share a non-trivial greatest "
                "common divisor, you may preprocess the polynomial with 'split_mode()' "
                "on the corresponding mode to factor out this divisor and obtain "
                "uniform segment extents. Using 'split_mode()' in this way increases "
                "the number of segments and tensor-product paths, which can degrade "
                "performance. In particular, choosing a very small common divisor "
                "relative to the largest extent (for example, extents [64, 128, 2] "
                "with gcd=2) creates many short segments, and segment extents smaller "
                "than 32 or not divisible by 32 are generally inefficient on the GPU.",
            )
            if o.ndim == 1 and len(o.segments) > 0:
                if operand_extent is None:
                    (operand_extent,) = o.segment_shape
                else:
                    torch._assert(
                        (operand_extent,) == o.segment_shape,
                        "For method 'uniform_1d', all 1D operands must share the same "
                        "segment extent (a single uniform mode across operands).",
                    )
        if operand_extent is None:
            operand_extent = 1

        for o, stp in polynomial.operations:
            torch._assert(
                stp.num_operands == len(o.buffers),
                "In method 'uniform_1d', the number of STP operands must match the "
                "number of buffers referenced by each operation.",
            )
            torch._assert(
                stp.coefficient_subscripts == "",
                "In method 'uniform_1d', coefficients must be scalar "
                "(coefficient_subscripts must be empty).",
            )

        self.num_inputs = polynomial.num_inputs
        self.num_outputs = polynomial.num_outputs
        self.name = name
        if isinstance(math_dtype, str):
            try:
                # Accept string names like "float32" or "float64"
                math_dtype = getattr(torch, math_dtype)
            except AttributeError:
                raise ValueError(
                    f"Invalid math_dtype '{math_dtype}' for method 'uniform_1d'. "
                    "Expected 'float32', 'float64', or None."
                )
        if math_dtype not in [None, torch.float32, torch.float64]:
            raise ValueError(
                "For method 'uniform_1d', math_dtype must be 'float32', "
                "'float64', or None; got "
                f"{math_dtype}"
            )
        self.math_dtype = math_dtype
        self.operand_extent = operand_extent
        self.buffer_dim = [o.ndim for o in polynomial.operands]
        torch._assert(
            all(buffer_dim in [0, 1] for buffer_dim in self.buffer_dim),
            "For method 'uniform_1d', buffer dimensions must be 0 or 1.",
        )
        self.buffer_num_segments = [len(o.segments) for o in polynomial.operands]
        default_dtype_map = [
            0 if polynomial.num_inputs >= 1 else -1
        ] * polynomial.num_outputs
        self.dtypes = list(range(self.num_inputs)) + (
            default_dtype_map if output_dtype_map is None else output_dtype_map
        )
        self.num_operations = len(polynomial.operations)
        self.num_operands = [len(o.buffers) for o, stp in polynomial.operations]
        self.operations = [b for o, stp in polynomial.operations for b in o.buffers]
        self.num_paths = [stp.num_paths for o, stp in polynomial.operations]
        self.path_indices_start = [0] + list(
            accumulate(
                [stp.num_paths * stp.num_operands for o, stp in polynomial.operations]
            )
        )[:-1]
        self.path_coefficients_start = [0] + list(
            accumulate([stp.num_paths for o, stp in polynomial.operations])
        )[:-1]
        self.path_indices = [
            i for o, stp in polynomial.operations for p in stp.paths for i in p.indices
        ]
        self.path_coefficients = [
            float(p.coefficients) for o, stp in polynomial.operations for p in stp.paths
        ]

        self.BATCH_DIM_AUTO = BATCH_DIM_AUTO
        self.BATCH_DIM_SHARED = BATCH_DIM_SHARED
        self.BATCH_DIM_BATCHED = BATCH_DIM_BATCHED
        self.BATCH_DIM_INDEXED = BATCH_DIM_INDEXED

    def __reduce__(self):
        from cuequivariance_torch.primitives.segmented_polynomial import (
            _reconstruct_segmented_polynomial,
        )

        dev = next((b.device for b in self.buffers()), None)
        return (
            _reconstruct_segmented_polynomial,
            (
                self._polynomial_orig,
                "uniform_1d",
                self.math_dtype,
                self._output_dtype_map_orig,
                self.name,
                self._options_orig,
                dev,
            ),
        )

    def forward(
        self,
        inputs: List[torch.Tensor],
        input_indices: Dict[int, torch.Tensor],
        output_shapes: Dict[int, torch.Tensor],
        output_indices: Dict[int, torch.Tensor],
    ):
        num_index = 0
        batch_dim = [self.BATCH_DIM_AUTO] * (self.num_inputs + self.num_outputs)
        index_buffer = [-1] * (self.num_inputs + self.num_outputs)
        tensors = list(inputs)

        if self.math_dtype is None:
            if inputs[0].dtype in [torch.float32, torch.float64]:
                math_dtype = inputs[0].dtype
            else:
                math_dtype = torch.float32
        else:
            math_dtype = self.math_dtype

        for idx_pos, idx_tensor in input_indices.items():
            batch_dim[idx_pos] = self.BATCH_DIM_INDEXED
            tensors.append(idx_tensor)
            index_buffer[idx_pos] = num_index
            num_index += 1
            index_buffer.append(inputs[idx_pos].shape[0])

        for idx_pos, idx_tensor in output_indices.items():
            batch_dim[idx_pos + self.num_inputs] = self.BATCH_DIM_INDEXED
            tensors.append(idx_tensor)
            index_buffer[idx_pos + self.num_inputs] = num_index
            num_index += 1
            torch._assert(
                idx_pos in output_shapes,
                "output shapes must be provided for output indices",
            )
            index_buffer.append(output_shapes[idx_pos].size(0))

        batch_size = self.BATCH_DIM_AUTO
        for idx_pos, idx_shape in output_shapes.items():
            if batch_dim[idx_pos + self.num_inputs] == self.BATCH_DIM_AUTO:
                if idx_shape.size(0) == 1:
                    batch_dim[idx_pos + self.num_inputs] = self.BATCH_DIM_SHARED
                else:
                    torch._assert(
                        batch_size == self.BATCH_DIM_AUTO
                        or batch_size == idx_shape.size(0),
                        "batch size must be auto or the output shape",
                    )
                    batch_dim[idx_pos + self.num_inputs] = self.BATCH_DIM_BATCHED
                    batch_size = idx_shape.size(0)

        return uniform_1d(
            self.name,
            math_dtype,
            self.operand_extent,
            self.num_inputs,
            self.num_outputs,
            num_index,
            self.buffer_dim,
            self.buffer_num_segments,
            batch_dim,
            index_buffer,
            self.dtypes,
            self.num_operations,
            self.num_operands,
            self.operations,
            self.num_paths,
            self.path_indices_start,
            self.path_coefficients_start,
            self.path_indices,
            self.path_coefficients,
            batch_size,
            tensors,
        )
