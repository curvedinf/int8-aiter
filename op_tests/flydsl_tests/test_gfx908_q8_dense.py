# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the gfx908 dense Q8_0 projection kernel."""

from __future__ import annotations

import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - torch is required by the kernel
    torch = None


def _available():
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        import flydsl  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipUnless(_available(), "requires ROCm, torch and FlyDSL")
class Gfx908Q8DenseTest(unittest.TestCase):
    def setUp(self):
        from aiter.ops.flydsl.kernels.gfx908_q8_dense import (
            launch_q8_gemm,
            launch_q8_reduce,
        )

        self.gemm = launch_q8_gemm
        self.reduce = launch_q8_reduce

    def _make(self, M, K, N, X, *, seed=0):
        rng = np.random.default_rng(seed)
        blocks = K // 32
        stride = blocks * 34
        x = rng.standard_normal((M, K)).astype(np.float32) * 0.2
        weights = np.zeros((N, stride), dtype=np.uint8)
        scales = rng.uniform(0.01, 0.05, size=(N, blocks)).astype(np.float16)
        codes = rng.integers(-127, 128, size=(N, K)).astype(np.int8)
        for b in range(blocks):
            weights[:, b * 34 : b * 34 + 2] = (
                np.ascontiguousarray(scales[:, b]).view(np.uint8).reshape(N, 2)
            )
            payload = codes[:, b * 32 : (b + 1) * 32]
            weights[:, b * 34 + 2 : b * 34 + 34] = np.ascontiguousarray(payload).view(
                np.uint8
            )
        xh = x[:X].astype(np.float16).astype(np.float32)
        ref = np.zeros((X, N), dtype=np.float32)
        for b in range(blocks):
            cb = codes[:, b * 32 : (b + 1) * 32].astype(np.float16)
            wb = (cb * scales[:, b, None]).astype(np.float16).astype(np.float32)
            ref += xh[:, b * 32 : (b + 1) * 32] @ wb.T
        return x, weights, stride, ref

    def _launch(self, M, K, N, X, splits, x, weights, stride):
        device = torch.device("cuda")
        count = torch.tensor([X], dtype=torch.int32, device=device)
        xt = torch.from_numpy(x.astype(np.float16)).to(device)
        wt = torch.from_numpy(weights.reshape(-1)).to(device)
        rows = (M + 127) // 128
        columns = (N + 127) // 128
        if splits == 1:
            out = torch.full((M, N), -99.0, dtype=torch.float32, device=device)
            self.gemm(
                count,
                xt,
                wt,
                out,
                M=M,
                K=K,
                N=N,
                stride=stride,
                splits=1,
                columns=columns,
                rows=rows,
            )
            torch.cuda.synchronize()
            return out.cpu().numpy()
        padded_m = rows * 128
        padded_n = columns * 128
        partial = torch.full(
            (splits * padded_m * padded_n,),
            -77.0,
            dtype=torch.float32,
            device=device,
        )
        out = torch.full((M, N), -99.0, dtype=torch.float32, device=device)
        self.gemm(
            count,
            xt,
            wt,
            partial,
            M=M,
            K=K,
            N=N,
            stride=stride,
            splits=splits,
            columns=columns,
            rows=rows,
        )
        self.reduce(count, partial, out, M=M, N=N, splits=splits)
        torch.cuda.synchronize()
        return out.cpu().numpy()

    def _check(self, M, K, N, X, splits, *, seed=0):
        x, weights, stride, ref = self._make(M, K, N, X, seed=seed)
        got = self._launch(M, K, N, X, splits, x, weights, stride)
        again = self._launch(M, K, N, X, splits, x, weights, stride)
        np.testing.assert_array_equal(got, again)
        np.testing.assert_array_equal(got[X:], np.full_like(got[X:], -99.0))
        diff = np.abs(got[:X] - ref)
        self.assertLessEqual(diff.max(), 5e-5, f"maxdiff={diff.max()}")

    def test_direct_tile_with_live_row_mask(self):
        self._check(64, 64, 160, 17, 1)

    def test_split_k_contiguous_partial_slab(self):
        self._check(64, 128, 320, 64, 2)

    def test_split_k_clipped_chunk_and_empty_split(self):
        self._check(64, 128, 384, 33, 3, seed=3)

    def test_odd_panel_chunk(self):
        self._check(64, 160, 384, 64, 3, seed=5)


if __name__ == "__main__":
    unittest.main()
