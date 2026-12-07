// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include "aiter_tensor.h"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace aiter {

// gfx908 QSA union sparse attention over int8 G128 paged K/V; see
// csrc/kernels/qsa_union_gfx908.cu for the contract.
//
// indices: (rows, width) int32 logical token positions per query row (-1 pads).
// token_to_req: (rows,) int32 request id per row (-1 pads). A group of sixteen
// rows may straddle requests. block_table: (requests, table_width) int32
// physical page per logical page of page_tokens tokens; num_pages = physical
// pages in the cache. Selections that resolve outside the table or the cache
// are dropped (their mask bits stay zero).
// pages: (groups, 4096) int32, written: resolved cache slots = physical page *
// page_tokens + first token of each four-token block in the group's union.
// masks: (groups, 2, 4096) int32, written: bit query*4 + token_in_block, word
// 0 for queries 0-7 and word 1 for queries 8-15.
// counts: (groups,) int32, written: number of union blocks; bit 31 set means
// the table overflowed and the caller must take a fallback path.
void qsa_union_plan(aiter_tensor_t& indices,
                    aiter_tensor_t& pages,
                    aiter_tensor_t& masks,
                    aiter_tensor_t& counts,
                    aiter_tensor_t& token_to_req,
                    aiter_tensor_t& block_table,
                    int64_t page_tokens,
                    int64_t num_pages);

// q: (rows, 4, 256) fp16; out same shape. cache: (pages, 1, page_tokens, width)
// int8 with one G128 slot per token: K | K scales | V | V scales (width =
// 2 * half, half a multiple of 16; page_tokens a multiple of four).
// scale_log2 = head_dim**-0.5 * log2(e).
void qsa_union_attn(aiter_tensor_t& q,
                    aiter_tensor_t& cache,
                    aiter_tensor_t& pages,
                    aiter_tensor_t& masks,
                    aiter_tensor_t& counts,
                    aiter_tensor_t& out,
                    double scale_log2);

}  // namespace aiter

#define QSA_UNION_PYBIND                                                                        \
    AITER_SET_STREAM_PYBIND;                                                                    \
    m.def("qsa_union_plan",                                                                     \
          &aiter::qsa_union_plan,                                                                \
          "qsa_union_plan",                                                                      \
          py::arg("indices"),                                                                     \
          py::arg("pages"),                                                                       \
          py::arg("masks"),                                                                       \
          py::arg("counts"),                                                                      \
          py::arg("token_to_req"),                                                                 \
          py::arg("block_table"),                                                                   \
          py::arg("page_tokens"),                                                                   \
          py::arg("num_pages"));                                                                    \
    m.def("qsa_union_attn",                                                                      \
          &aiter::qsa_union_attn,                                                                 \
          "qsa_union_attn",                                                                       \
          py::arg("q"),                                                                           \
          py::arg("cache"),                                                                       \
          py::arg("pages"),                                                                       \
          py::arg("masks"),                                                                       \
          py::arg("counts"),                                                                       \
          py::arg("out"),                                                                         \
          py::arg("scale_log2"));
