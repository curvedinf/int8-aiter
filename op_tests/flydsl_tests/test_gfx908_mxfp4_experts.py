# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the gfx908 grouped MXFP4 expert kernel."""

from __future__ import annotations

import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - torch is required by the kernel
    torch = None

# The reference family's E2M1 codebook (2x nominal magnitudes).
TABLE = np.array(
    [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        6.0,
        8.0,
        12.0,
        0.0,
        -1.0,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
        -8.0,
        -12.0,
    ],
    dtype=np.float32,
)


def _available():
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        import flydsl  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipUnless(_available(), "requires ROCm, torch and FlyDSL")
class Gfx908Mxfp4ExpertsTest(unittest.TestCase):
    def setUp(self):
        from aiter.ops.flydsl.kernels.gfx908_mxfp4_experts import (
            launch_grouped_mxfp4,
        )

        self.launch = launch_grouped_mxfp4

    def _make(
        self,
        G,
        M,
        K,
        N,
        X,
        T,
        kind,
        *,
        seed=0,
        outliers=False,
        many_outliers=False,
        clip_occ=None,
        invalid_expert=False,
    ):
        rng = np.random.default_rng(seed)
        blocks = K // 32
        raw = np.zeros((X, N, blocks, 17), dtype=np.uint8)
        dec = np.zeros((X, N, K), dtype=np.float32)
        for e in range(X):
            for n in range(N):
                for b in range(blocks):
                    ex = int(rng.integers(120, 127))
                    if outliers and e == 0 and n == 0 and b == 0:
                        ex = 141
                    if (
                        outliers
                        and e == 1 % X
                        and n == min(3, N - 1)
                        and b == blocks - 1
                    ):
                        ex = 103
                    if (
                        many_outliers
                        and n % 3 == 0
                        and b in (0, blocks // 2, blocks - 1)
                    ):
                        ex = 141 if (n + b) % 2 else 103
                    payload = rng.integers(0, 256, size=16, dtype=np.uint8)
                    raw[e, n, b, 0] = ex
                    raw[e, n, b, 1:] = payload
                    lo = payload & 15
                    hi = (payload >> 4) & 15
                    vals = np.concatenate((TABLE[lo], TABLE[hi]))
                    if 114 <= ex <= 140:
                        dec[e, n, b * 32 : (b + 1) * 32] = (
                            vals * np.float16(2.0 ** (ex - 128))
                        ).astype(np.float16)
                    else:
                        dec[e, n, b * 32 : (b + 1) * 32] = vals * np.float32(
                            2.0 ** (ex - 128)
                        )
        source_rows = M if kind == 5 else G
        x = (rng.standard_normal((source_rows, K)) * 0.5).astype(np.float16)
        factors = np.ones((source_rows, 2), dtype=np.float32)
        factors[:, 1] = (1 + rng.integers(0, 4, size=source_rows) / 8).astype(
            np.float32
        )
        limit = M * T
        if kind == 5:
            mapping = (np.arange(G, dtype=np.int32) * 13 + 5) % limit
        else:
            mapping = np.full(G, -1, dtype=np.int32)
            mapping[: min(G, limit)] = np.arange(min(G, limit), dtype=np.int32)
        mapping[0] = -1
        if G >= 128:
            mapping[64] = -1
        occupied = G if clip_occ is None else clip_occ
        tiles = np.array([g % X for g in range((G + 63) // 64)], dtype=np.int32)
        if invalid_expert and tiles.size > 1:
            tiles[1] = X
        out = np.full((G, N), -71.0, dtype=np.float32)
        return raw.reshape(-1), dec, x, factors, mapping, occupied, tiles, out

    def _run(self, data, G, M, K, N, X, T, kind, *, minimum=16, clip=1):
        raw, _dec, x, factors, mapping, occupied, tiles, out = data
        device = torch.device("cuda")
        count = torch.tensor([M, 0, 0], dtype=torch.int32, device=device)
        occ = torch.tensor([occupied], dtype=torch.int32, device=device)
        t_raw = torch.from_numpy(raw).to(device)
        t_x = torch.from_numpy(x).to(device)
        t_fac = torch.from_numpy(factors).to(device)
        t_map = torch.from_numpy(mapping).to(device)
        t_tiles = torch.from_numpy(tiles).to(device)
        t_out = torch.from_numpy(out).to(device)
        active = int(count[0].item())
        selected = 1 if minimum == 0 else int(0 <= active <= M and active >= minimum)
        read_occ = clip != 0 and selected != 0
        used = int(occ[0].item()) if read_occ else -1
        dispatch_rows = used if 0 <= used <= G else G
        columns = (N + 63) // 64 if selected else 0
        rows = dispatch_rows // 64
        if columns and rows:
            self.launch(
                count,
                occ,
                t_tiles,
                t_map,
                t_x,
                t_fac,
                t_raw,
                t_out,
                kind=kind,
                G=G,
                M=M,
                K=K,
                N=N,
                X=X,
                T=T,
                minimum=minimum,
                clip=clip,
                columns=columns,
                rows=rows,
            )
        torch.cuda.synchronize()
        return t_out.cpu().numpy()

    def _reference(self, data, G, M, K, N, X, T, kind, *, clip=1):
        _raw, dec, x, factors, mapping, occupied, tiles, _out = data
        used = occupied if clip and 0 <= occupied <= G else G
        grid_rows = used // 64
        limit = M * T
        out = np.full((G, N), -71.0, dtype=np.float32)
        for gy in range(grid_rows):
            expert = int(tiles[gy])
            if expert < 0 or expert >= X:
                continue
            bucket = gy * 64
            for slice_index in range(4):
                start = bucket + slice_index * 16
                if start >= used or int(mapping[start]) < 0:
                    continue
                for row in range(start, start + 16):
                    gid = int(mapping[row])
                    if gid < 0 or gid >= limit:
                        continue
                    src = gid // T if kind == 5 else row
                    out[row] = (
                        x[src].astype(np.float32) @ dec[expert].astype(np.float32).T
                    ) * factors[src, 1]
        return out

    def _check(self, data, G, M, K, N, X, T, kind, **kwargs):
        got = self._run(data, G, M, K, N, X, T, kind, **kwargs)
        again = self._run(data, G, M, K, N, X, T, kind, **kwargs)
        np.testing.assert_array_equal(got, again)
        ref = self._reference(data, G, M, K, N, X, T, kind, clip=kwargs.get("clip", 1))
        active = ref != -71.0
        np.testing.assert_array_equal(got[~active], ref[~active])
        diff = np.abs(got[active] - ref[active])
        tol = 0.5 + 2e-3 * np.abs(ref[active])
        maxrel = (diff / np.maximum(np.abs(ref[active]), 1e-6)).max()
        self.assertTrue(
            np.all(diff <= tol),
            f"maxabs={diff.max()} maxrel={maxrel}",
        )

    def test_kind0_and_kind5_normal_and_outliers(self):
        for kind in (0, 5):
            for outliers in (False, True):
                with self.subTest(kind=kind, outliers=outliers):
                    data = self._make(
                        64,
                        16,
                        128,
                        64,
                        2,
                        2,
                        kind,
                        seed=kind + int(outliers),
                        outliers=outliers,
                    )
                    self._check(data, 64, 16, 128, 64, 2, 2, kind)

    def test_tail_clip_and_invalid_expert(self):
        data = self._make(
            128,
            64,
            384,
            70,
            2,
            10,
            5,
            seed=7,
            outliers=True,
            clip_occ=65,
            invalid_expert=True,
        )
        self._check(data, 128, 64, 384, 70, 2, 10, 5)

    def test_multi_wave_outlier_compaction(self):
        for kind in (0, 5):
            with self.subTest(kind=kind):
                data = self._make(
                    128,
                    64,
                    384,
                    128,
                    1,
                    10,
                    kind,
                    seed=11,
                    many_outliers=True,
                )
                self._check(data, 128, 64, 384, 128, 1, 10, kind)

    def test_long_k_and_outlier_stages(self):
        data = self._make(
            128,
            64,
            4096,
            64,
            1,
            10,
            0,
            seed=19,
            many_outliers=True,
        )
        self._check(data, 128, 64, 4096, 64, 1, 10, 0)

    def test_below_minimum_dispatches_empty_grid(self):
        data = self._make(64, 16, 128, 64, 1, 2, 5, seed=3)
        got = self._run(data, 64, 16, 128, 64, 1, 2, 5, minimum=17)
        np.testing.assert_array_equal(got, data[-1])


if __name__ == "__main__":
    unittest.main()
