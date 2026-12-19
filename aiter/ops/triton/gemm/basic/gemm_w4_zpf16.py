# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Packed low-bit weight x BF16 activation GEMMs with FP16 group metadata.

All three entry points rebuild each weight in FP32 and round it once to the
activation dtype before an FP32-accumulated dot, so the matmul sees exactly the
BF16 weight the checkpoint defines:

* :func:`gemm_w4_zpf16`: ``fractional_q4`` codes with an FP16 fractional
  zero point: ``bf16((q + offset) * scale)``.
* :func:`gemm_w4_affine`: ``Q4_1`` layout with an FP16 minimum:
  ``bf16(q * scale + min)``, a multiply followed by an add.
* :func:`gemm_w8_sym`: ``Q8_0`` layout: ``bf16(q * scale)``.

K is accumulated in order; there is no split-K. Tuned tile configs are read
from ``GEMM-W4ZPF16`` (``<arch>-GEMM-W4ZPF16[-N=<N>-K=<K>].json``) and a
shape-aware default is used where none is recorded.
"""

import torch
import triton
from triton.runtime.errors import OutOfResources

from aiter.ops.triton._triton_kernels.gemm.basic.gemm_w4_zpf16 import (
    _gemm_w4_zpf16_kernel,
)
from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

CONFIG_NAME = "GEMM-W4ZPF16"

# ZERO_MODE values of the kernel.
_ZP_OFFSET = 0  # (q + zp) * scale
_ZP_MIN = 1  # q * scale + zp
_ZP_NONE = 2  # q * scale

_TILE_KEYS = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M")
_LAUNCH_KEYS = ("num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim", "kpack")


def _block_k_is_valid(block_k: int, K: int, group: int, k_offset: int = 0) -> bool:
    """A K tile must divide K and hold whole groups, or sit inside one.

    A shard that starts inside a group (``k_offset % group != 0``) can only use
    tiles that sit inside one group, because the tile boundary is then the only
    thing that keeps a group whole.
    """
    return (
        block_k >= 16
        and block_k % 16 == 0
        and K % block_k == 0
        and k_offset % block_k == 0
        and (
            group % block_k == 0
            or (block_k % group == 0 and k_offset % group == 0)
        )
    )


def _default_block_k(K: int, group: int, k_offset: int = 0) -> int:
    block_k = 256
    while not _block_k_is_valid(block_k, K, group, k_offset):
        block_k //= 2
        if block_k < 16:
            raise ValueError(
                f"No K tile fits K={K} with group={group}: K must be a multiple "
                "of the group size and at least 16."
            )
    return block_k


def _pow2_at_most(value: int, cap: int) -> int:
    out = 1
    while out * 2 <= value and out < cap:
        out *= 2
    return out


def _default_config(M: int, N: int, K: int, group: int, k_offset: int = 0) -> dict:
    """Shape-aware defaults for gfx908.

    Decode rows (M up to 128) take one M tile so each weight is read once, and
    the N tile shrinks with N to put enough blocks in flight to load the
    weights at line rate. Larger M tiles trade weight re-reads for compute
    density, which prefill can afford.
    """
    if M <= 128:
        block_m = _pow2_at_most(M, 128)
        # Aim for about 128 blocks along N, within [16, 128].
        block_n = min(128, max(16, _pow2_at_most(max(N // 128, 1), 128)))
        block_k = _default_block_k(K, group, k_offset)
        num_warps = 4
        num_stages = 4
    else:
        block_m = 64 if M <= 512 else 128
        block_n = 128
        block_k = min(64, _default_block_k(K, group, k_offset))
        while not _block_k_is_valid(block_k, K, group, k_offset):
            block_k *= 2
        num_warps = 4 if block_m <= 64 else 8
        num_stages = 4 if block_m <= 64 else 3
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": 1,
        "num_warps": num_warps,
        "num_stages": num_stages,
        "waves_per_eu": 0,
        "matrix_instr_nonkdim": 16,
        "kpack": 1,
    }


# Shared memory on a gfx908 CU is 64 KiB. The dot's first operand (the
# dequantized BF16 weight tile, BLOCK_N x BLOCK_K) is resident in LDS for the
# whole kernel, each pipeline stage holds the activation tile and the packed
# weight tile, and layout conversions need scratch on top. The real total is
# only known after compilation, so a launch that still overflows is retried
# with a smaller tile (_shrink below).
_LDS_LIMIT_BYTES = 64 * 1024
_LDS_BUDGET_BYTES = 52 * 1024


def _stage_bytes(config: dict, block_k: int, code_bits: int) -> int:
    return config["BLOCK_SIZE_M"] * block_k * 2 + (
        config["BLOCK_SIZE_N"] * block_k * code_bits
    ) // 8


def _fit_stages(
    config: dict, K: int, group: int, code_bits: int, k_offset: int = 0
) -> None:
    """Clamp the pipeline depth to the LDS budget, halving the K tile when
    fewer than two stages fit."""
    block_k = config["BLOCK_SIZE_K"]
    while True:
        weight_tile = config["BLOCK_SIZE_N"] * block_k * 2
        room = _LDS_BUDGET_BYTES - weight_tile - _stage_bytes(config, block_k, code_bits)
        stages = max(1, min(config["num_stages"], max(1, room // max(1, _stage_bytes(config, block_k, code_bits)))))
        if stages >= 2 or block_k // 2 < 16:
            break
        if not _block_k_is_valid(block_k // 2, K, group, k_offset):
            break
        block_k //= 2
    config["BLOCK_SIZE_K"] = block_k
    config["num_stages"] = stages


def _shrink(config: dict, K: int, group: int, k_offset: int) -> bool:
    """Reduce a tile that overflowed shared memory. Returns False when nothing
    is left to shrink."""
    if config["num_stages"] > 1:
        config["num_stages"] = 1
        return True
    for key in ("BLOCK_SIZE_K", "BLOCK_SIZE_N", "BLOCK_SIZE_M"):
        if config[key] // 2 >= 16 and (
            key != "BLOCK_SIZE_K" or _block_k_is_valid(config[key] // 2, K, group, k_offset)
        ):
            config[key] //= 2
            return True
    return False


# Launch configurations known to compile, keyed by every value the compiled
# kernel depends on. A first launch that overflows shared memory is retried
# with a smaller tile; the shape then keeps the working configuration.
_RESOLVED: dict[tuple, dict] = {}


def _config_key(config: dict, code_bits: int, zero_mode: int, K: int, k_offset: int):
    return (
        code_bits,
        zero_mode,
        K,
        k_offset,
        config["BLOCK_SIZE_M"],
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
        config["num_stages"],
        config["num_warps"],
        config["GROUP_SIZE_M"],
        config.get("waves_per_eu"),
        config.get("matrix_instr_nonkdim"),
        config.get("kpack"),
    )


def _get_config(
    M: int, N: int, K: int, group: int, code_bits: int, k_offset: int = 0
) -> tuple[dict, bool]:
    tuned = False
    try:
        config, tuned = get_gemm_config(CONFIG_NAME, M, N, K)
    # KeyError: no bucket matches; AssertionError: no config file recorded yet.
    except (KeyError, AssertionError):
        config = _default_config(M, N, K, group, k_offset)
    # Only the tile and the launch options reach the kernel; a recorded split-K
    # is ignored because it would change the accumulation order.
    out = {key: config[key] for key in _TILE_KEYS if key in config}
    out.update({key: config[key] for key in _LAUNCH_KEYS if key in config})
    defaults = _default_config(M, N, K, group, k_offset)
    out.setdefault("GROUP_SIZE_M", defaults["GROUP_SIZE_M"])
    for key in ("BLOCK_SIZE_M", "BLOCK_SIZE_N"):
        out.setdefault(key, defaults[key])
    out.setdefault("BLOCK_SIZE_K", defaults["BLOCK_SIZE_K"])
    if not _block_k_is_valid(out["BLOCK_SIZE_K"], K, group, k_offset):
        out["BLOCK_SIZE_K"] = defaults["BLOCK_SIZE_K"]
    out["BLOCK_SIZE_M"] = max(16, out["BLOCK_SIZE_M"])
    out["BLOCK_SIZE_N"] = max(16, out["BLOCK_SIZE_N"])
    out.setdefault("num_warps", defaults["num_warps"])
    out.setdefault("num_stages", defaults["num_stages"])
    out.setdefault("matrix_instr_nonkdim", defaults["matrix_instr_nonkdim"])
    out.setdefault("kpack", 1)
    if "waves_per_eu" in out:
        out["waves_per_eu"] = int(out["waves_per_eu"])
    _fit_stages(out, K, group, code_bits, k_offset)
    return out, tuned


def _run(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    w_zp: torch.Tensor | None,
    *,
    code_bits: int,
    zero_mode: int,
    y: torch.Tensor | None,
    config: dict | None,
    k_offset: int,
    bias: torch.Tensor | None,
    group_size: int | None,
) -> torch.Tensor:
    M, K = x.shape
    N = w.shape[0]
    assert x.dtype == torch.bfloat16, "x must be BF16"
    assert w_scale.dtype == torch.float16, "w_scale must be FP16"
    assert w_scale.ndim == 2 and w_scale.shape[0] == N, (
        "w_scale must be [N, K // group_size]"
    )
    num_groups = w_scale.shape[1]
    assert num_groups >= 1, "w_scale must hold at least one group"
    assert K % 8 == 0, "K must be a multiple of 8"
    # A shard that starts inside a group holds a partial group at each end, so
    # its group count does not divide K: the group size is then given.
    if group_size is None:
        assert k_offset == 0 and K % num_groups == 0, (
            f"K={K} must be a multiple of the group count {num_groups}; "
            "pass group_size for a shard that starts inside a group"
        )
        group = K // num_groups
    else:
        group = group_size
        assert k_offset % 16 == 0, "k_offset must be a multiple of 16"
    assert group >= 16 and group & (group - 1) == 0, (
        f"group_size must be a power of two, 16 or more; got {group}"
    )
    assert num_groups == (k_offset % group + K + group - 1) // group, (
        f"the shard that starts at column {k_offset} with K={K} touches "
        f"{(k_offset % group + K + group - 1) // group} groups of {group}, "
        f"but w_scale has {num_groups}"
    )
    if bias is not None:
        assert bias.shape == (N,) and bias.dtype == x.dtype, (
            "bias must be [N] in the activation dtype"
        )
        bias = bias.contiguous()

    if code_bits == 4:
        assert w.dtype == torch.uint8, "w must be uint8 with two uint4 values per byte"
        assert w.shape[1] * 2 == K, "w must have shape (N, K // 2)"
        # Eight uint4 values of K in each int32 word.
        w = w.view(torch.int32)
    else:
        assert w.dtype == torch.int8, "w must be int8"
        assert w.shape[1] == K, "w must have shape (N, K)"

    if zero_mode == _ZP_NONE:
        zp = w_scale  # unused pointer
    else:
        assert w_zp is not None and w_zp.dtype == torch.float16, (
            "the zero point must be FP16"
        )
        assert w_zp.shape == w_scale.shape, "the zero point must match w_scale"
        zp = w_zp

    x = x.contiguous()
    w = w.contiguous()
    w_scale = w_scale.contiguous()
    zp = zp.contiguous()

    if config is None:
        config, _ = _get_config(M, N, K, group, code_bits, k_offset)
    else:
        # A caller-supplied tile still has to fit the LDS budget.
        config = dict(config)
        config.setdefault("BLOCK_SIZE_K", _default_block_k(K, group, k_offset))
        _fit_stages(config, K, group, code_bits, k_offset)
    if y is None:
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    if M == 0:
        return y

    while True:
        key = _config_key(config, code_bits, zero_mode, K, k_offset)
        config = _RESOLVED.get(key, config)
        grid = lambda META: (  # noqa: E731
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )
        try:
            _gemm_w4_zpf16_kernel[grid](
                x,
                w,
                y,
                w_scale,
                zp,
                x if bias is None else bias,
                M,
                N,
                K,
                k_offset,
                x.stride(0),
                x.stride(1),
                w.stride(0),
                w.stride(1),
                y.stride(0),
                y.stride(1),
                w_scale.stride(0),
                w_scale.stride(1),
                0 if zero_mode == _ZP_NONE else zp.stride(0),
                0 if zero_mode == _ZP_NONE else zp.stride(1),
                GROUP_K=group,
                CODE_BITS=code_bits,
                ZERO_MODE=zero_mode,
                ADD_BIAS=bias is not None,
                # Keep "q * scale + min" a multiply then an add: no FMA
                # contraction.
                enable_fp_fusion=False,
                **config,
            )
        except OutOfResources as exc:
            if exc.name != "shared memory" or not _shrink(config, K, group, k_offset):
                raise
            _LOGGER.warning(
                "GEMM-W4ZPF16 M=%d N=%d K=%d overflowed shared memory; retrying with %s",
                M, N, K, {k: config[k] for k in _TILE_KEYS} | {"num_stages": config["num_stages"]},
            )
            continue
        _RESOLVED.setdefault(key, dict(config))
        return y


def gemm_w4_zpf16(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    w_offset: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    k_offset: int = 0,
    group_size: int | None = None,
    y: torch.Tensor | None = None,
    config: dict | None = None,
) -> torch.Tensor:
    """Y = X @ dequant(W)^T (+ bias) for ``fractional_q4`` weights.

    x: BF16 [M, K]. w: uint8 [N, K // 2], low nibble = even column.
    w_scale, w_offset: FP16 [N, K // group_size]. The weight the matmul sees
    is BF16((q + offset) * scale), computed in FP32.

    k_offset: the column of the unsharded matrix this shard starts at, for a
    tensor-parallel K slice. w_scale and w_offset then hold the groups the
    shard touches. group_size is required for such a shard, because its group
    count does not divide K. bias is added to the FP32 accumulator before its
    single rounding, as ``F.linear`` does.
    """
    return _run(
        x,
        w,
        w_scale,
        w_offset,
        code_bits=4,
        zero_mode=_ZP_OFFSET,
        y=y,
        config=config,
        k_offset=k_offset,
        bias=bias,
        group_size=group_size,
    )


def gemm_w4_affine(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    w_min: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    k_offset: int = 0,
    group_size: int | None = None,
    y: torch.Tensor | None = None,
    config: dict | None = None,
) -> torch.Tensor:
    """Y = X @ dequant(W)^T for ``Q4_1`` affine int4 weights.

    x: BF16 [M, K]. w: uint8 [N, K // 2], low nibble = even column.
    w_scale, w_min: FP16 [N, K // group_size]. The weight the matmul sees is
    BF16(q * scale + min): an FP32 multiply, then an FP32 add.
    """
    return _run(
        x,
        w,
        w_scale,
        w_min,
        code_bits=4,
        zero_mode=_ZP_MIN,
        y=y,
        config=config,
        k_offset=k_offset,
        bias=bias,
        group_size=group_size,
    )


def gemm_w8_sym(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    k_offset: int = 0,
    group_size: int | None = None,
    y: torch.Tensor | None = None,
    config: dict | None = None,
) -> torch.Tensor:
    """Y = X @ dequant(W)^T for ``Q8_0`` symmetric int8 weights.

    x: BF16 [M, K]. w: int8 [N, K]. w_scale: FP16 [N, K // group_size]. The
    weight the matmul sees is BF16(q * scale).
    """
    return _run(
        x,
        w,
        w_scale,
        None,
        code_bits=8,
        zero_mode=_ZP_NONE,
        y=y,
        config=config,
        k_offset=k_offset,
        bias=bias,
        group_size=group_size,
    )
