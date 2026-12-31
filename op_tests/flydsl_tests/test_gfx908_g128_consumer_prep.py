# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the gfx908 Q8->GS128 scale and scale-cast helpers."""

from __future__ import annotations

import unittest

import torch

from aiter.ops.flydsl.kernels.gfx908_g128_consumer_prep import (
    g128_scale_cast,
    q8_g128_scales,
)

HAS_GFX908 = (
    torch.cuda.is_available()
    and "gfx908" in torch.cuda.get_device_properties(0).gcnArchName
)


@unittest.skipUnless(HAS_GFX908, "gfx908 GPU required")
class G128ConsumerPrepTest(unittest.TestCase):
    def test_weight_group_scales_match_reference(self) -> None:
        torch.manual_seed(41)
        rows, k = 7, 256
        blocks, groups = k // 32, k // 128
        scales = (torch.rand((rows, blocks), dtype=torch.float32) * 1.5 + 0.01).to(
            torch.float16
        )
        codes = torch.randint(-127, 128, (rows, blocks, 32), dtype=torch.int8)
        raw = torch.zeros((rows, blocks, 34), dtype=torch.uint8)
        raw[:, :, :2] = scales.view(torch.uint8).reshape(rows, blocks, 2)
        raw[:, :, 2:] = codes.view(torch.uint8)
        weight = raw.reshape(rows, blocks * 34).cuda()
        got = q8_g128_scales(weight, rows, k)
        decoded = codes.float() * scales.float().unsqueeze(-1)
        decoded = decoded.reshape(rows, groups, 4, 32)
        peak = decoded.abs().amax(dim=(2, 3))
        ref = torch.clamp(peak / 127.0, min=1e-30).cuda()
        self.assertTrue(torch.equal(got.view(torch.int32), ref.view(torch.int32)))

    def test_activation_scale_cast_matches_float32(self) -> None:
        torch.manual_seed(53)
        source = (torch.randn(37, 3) * 0.25).to(torch.float16).cuda()
        target = torch.empty(source.shape, dtype=torch.float32, device="cuda")
        g128_scale_cast(source, target)
        self.assertTrue(
            torch.equal(target.view(torch.int32), source.float().view(torch.int32))
        )


if __name__ == "__main__":
    unittest.main()
