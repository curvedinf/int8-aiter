// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

#include "rocm_ops.hpp"
#include "aiter_stream.h"
#include "qsa_union.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    QSA_UNION_PYBIND;
}
