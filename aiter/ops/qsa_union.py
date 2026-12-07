# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx908 QSA union sparse attention (see csrc/kernels/qsa_union_gfx908.cu)."""

from torch import Tensor

from ..jit.core import compile_ops

QSA_UNION_CAP = 4096


@compile_ops("module_qsa_union", develop=True)
def qsa_union_plan(
    indices: Tensor,
    pages: Tensor,
    masks: Tensor,
    counts: Tensor,
    token_to_req: Tensor,
    block_table: Tensor,
    page_tokens: int,
    num_pages: int,
) -> None: ...


@compile_ops("module_qsa_union", develop=True)
def qsa_union_attn(
    q: Tensor,
    cache: Tensor,
    pages: Tensor,
    masks: Tensor,
    counts: Tensor,
    out: Tensor,
    scale_log2: float,
) -> None: ...
