# SPDX-License-Identifier: Apache-2.0
"""Differential test for the gfx908 int8 G128 paged KV-cache writer."""

from __future__ import annotations

import pytest
import torch

from aiter.ops.flydsl.kernels.gfx908_kv_cache_g128 import kv_cache_write_g128

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx908" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="gfx908 GPU required",
)


def _reference(k, v, cache, slots, block_size, head_dim):
    groups = head_dim // 128
    half = ((head_dim + groups * 2 + 15) // 16) * 16
    expected = cache.clone()
    for tok, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        blk, off = slot // block_size, slot % block_size
        for head in range(k.shape[1]):
            for side, src in enumerate((k[tok, head], v[tok, head])):
                data = src.float().reshape(groups, 128)
                peak = data.abs().amax(-1)
                scale = torch.clamp(peak / 127.0, min=1e-6).to(torch.float16)
                inv = 1.0 / scale.float().unsqueeze(-1)
                q = data * inv
                q = torch.where(q >= 0, q + 0.5, q - 0.5).clamp(-128, 127)
                row = expected[blk, head, off]
                base = side * half
                row[base : base + head_dim] = q.to(torch.int8).flatten()
                for g in range(groups):
                    bits = scale[g].reshape(1).view(torch.uint8).tolist()
                    b = [x if x < 128 else x - 256 for x in bits]
                    row[base + head_dim + 2 * g : base + head_dim + 2 * g + 2] = (
                        torch.tensor(b, dtype=torch.int8, device=row.device)
                    )
    return expected


@pytest.mark.parametrize("rows,head_dim", [(1, 256), (17, 256)])
def test_write_matches_reference(rows, head_dim):
    torch.manual_seed(17 + rows)
    device = "cuda"
    heads, block_size, blocks = 2, 16, 6
    groups = head_dim // 128
    half = ((head_dim + groups * 2 + 15) // 16) * 16
    cache = torch.full(
        (blocks, heads, block_size, 2 * half),
        -7,
        dtype=torch.int8,
        device=device,
    )
    key = torch.randn(rows, heads, head_dim, dtype=torch.float16, device=device)
    value = torch.randn(rows, heads, head_dim, dtype=torch.float16, device=device)
    key[..., head_dim // 2 :] *= 4
    value[..., : head_dim // 2] *= 0.25
    slots = torch.randperm(blocks * block_size, device=device)[:rows].to(torch.int64)
    if rows > 1:
        slots[-1] = -1
    expected = _reference(key, value, cache, slots, block_size, head_dim)
    kv_cache_write_g128(key, value, cache, slots, block_size=block_size)
    torch.cuda.synchronize()
    actual = cache
    # Compare only written cells and unwritten guard cells bitwise.
    for i in range(len(slots)):
        if slots[i] < 0:
            for h in range(heads):
                cell = (int(slots[i]) // block_size, h, int(slots[i]) % block_size)
                assert torch.equal(actual[cell], expected[cell])
    # Data/scales agree bitwise for every nonnegative slot.
    valid = slots >= 0
    for i in torch.nonzero(valid).flatten().tolist():
        slot = int(slots[i])
        for h in range(heads):
            cell = (slot // block_size, h, slot % block_size)
            assert torch.equal(actual[cell], expected[cell])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
