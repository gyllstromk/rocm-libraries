# CK Builder Grouped Conv Fwd Instance Conversion Plan

## Context

The MIOpen CK Builder system modernizes kernel instance definitions from ComposableKernel's legacy tuple-of-template-specializations format to constexpr functions returning `std::array` of structs. This enables better compile-time validation using C++20 concepts and improves maintainability.

This plan converts 24 grouped convolution forward kernel instance files from CK to the new MIOpen format.

## Documentation References

- [CK Builder MIOpen Integration README](src/kernels/ck_builder/README.md) - Overview of the migration approach and CK Builder concepts
- [CK Builder Kernel Instance Data README](src/kernels/ck_builder/include/miopen/ck_builder/instance_data/README.md) - Documentation for the instance data structs

### Helper Function Source Files

These files contain the `constexpr` helper functions that map CK template parameters to CK Builder struct fields:

- [xdl.hpp](src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl.hpp) - `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle` helper
- [xdl_v3.hpp](src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_v3.hpp) - `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle_V3` helper
- [xdl_large_tensor.hpp](src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_large_tensor.hpp) - `DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor` helper
- [wmma.hpp](src/kernels/ck_builder/include/miopen/ck_builder/instance_data/wmma.hpp) - `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle` helper
- [dl.hpp](src/kernels/ck_builder/include/miopen/ck_builder/instance_data/dl.hpp) - `DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK` helper
- [wmma_v3.hpp](src/kernels/ck_builder/include/miopen/ck_builder/instance_data/wmma_v3.hpp) - `DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3` **stub (unsupported)**
- [wmma_v3_large_tensor.hpp](src/kernels/ck_builder/include/miopen/ck_builder/instance_data/wmma_v3_large_tensor.hpp) - `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor` **stub (unsupported)**

### Static Tests

Static compile-time validation tests are located in:
- `src/kernels/ck_builder/include/miopen/ck_builder/static_tests/`

## Source and Target Locations

**Source:** `composablekernel/library/include/ck/library/tensor_operation_instance/gpu/grouped_conv_fwd/`

**Target:** `src/kernels/ck_builder/include/miopen/ck_builder/factories/grouped_conv_fwd/`

**Helper Functions:** `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/`

## Helper Function Mapping

| Source Template Class | Helper Function | Returns |
| --------------------- | --------------- | ------- |
| `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle` | `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle` (xdl.hpp) | `XdlInstance` |
| `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle` | `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle` (wmma.hpp) | `WmmaInstance` |
| `DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK` | `DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK` (dl.hpp) | `DlInstance` |
| `DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor` | `DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor` (xdl_large_tensor.hpp) | `XdlLargeTensorInstance` |
| `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle_V3` | `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle_V3` (xdl_v3.hpp) | `XdlV3Instance` |
| `DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3` | stub (wmma_v3.hpp) | **Unsupported** |
| `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor` | stub (wmma_v3_large_tensor.hpp) | **Unsupported** |

## Unsupported Helper Function Stubs

The following CK device template classes are used in the source files but are **not supported** by the CK Builder. Stub helper functions must be created with a dependent `static_assert` (e.g., `static_assert(NumDTensor != NumDTensor, ...)`) to produce a compile-time error if accidentally instantiated. Using a dependent expression ensures the assertion only triggers on template instantiation, not during parsing.

### Unsupported Template Classes

| Source Template Class | Stub File | Used By |
| --------------------- | --------- | ------- |
| `DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3` | wmma_v3.hpp | 9 WMMA cshufflev3 files |
| `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor` | wmma_v3_large_tensor.hpp | device_grouped_conv_fwd_wmma_cshufflev3_large_tensor_instance.hpp |

### Stub Implementation Template

Create stub files in `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/`:

**wmma_v3.hpp:**

```cpp
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <miopen/ck_builder/shared.hpp>

namespace miopen {
namespace conv {
namespace ck_builder {
namespace instance {
namespace ckb = ck_tile::builder;

// Stub for unsupported DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3
// This template class is not supported by CK Builder.
template <std::size_t NumDTensor>
constexpr int DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3(
    // 1. NDimSpatial
    std::size_t spatial_dim,
    // 2-5. Layouts
    ckb::TensorLayout input_layout,
    ckb::TensorLayout weight_layout,
    const std::array<ckb::TensorLayout, NumDTensor>& ds_layouts,
    ckb::TensorLayout output_layout,
    // 6-11. Data types
    ckb::DataType input_data_type,
    ckb::DataType weight_data_type,
    ckb::DataType acc_data_type,
    ckb::DataType cshuffle_data_type,
    const std::array<ckb::DataType, NumDTensor>& ds_data_types,
    ckb::DataType output_data_type,
    // 12-14. Elementwise operations
    ckb::ElementwiseOperation input_elementwise_op,
    ckb::ElementwiseOperation weight_elementwise_op,
    ckb::ElementwiseOperation output_elementwise_op,
    // 15-16. Specializations
    ckb::ConvSpecialization conv_fwd_specialization,
    ckb::GemmSpecialization gemm_specialization,
    // 17-20. Block dimensions
    std::size_t block_size,
    std::size_t m_per_block,
    std::size_t n_per_block,
    std::size_t k_per_block,
    // 21-22. AK1/BK1
    std::size_t ak1,
    std::size_t bk1,
    // 23-26. WMMA parameters
    std::size_t m_per_wmma,
    std::size_t n_per_wmma,
    std::size_t m_wmma_per_wave,
    std::size_t n_wmma_per_wave,
    // 27-33. A block transfer parameters
    std::array<std::size_t, 3> a_thread_cluster_lengths,
    std::array<std::size_t, 3> a_thread_cluster_arrange_order,
    std::array<std::size_t, 3> a_block_transfer_src_access_order,
    std::size_t a_block_transfer_src_vector_dim,
    std::size_t a_block_transfer_src_scalar_per_vector,
    std::size_t a_block_transfer_dst_scalar_per_vector_k1,
    bool a_block_lds_extra_m,
    // 34-40. B block transfer parameters
    std::array<std::size_t, 3> b_thread_cluster_lengths,
    std::array<std::size_t, 3> b_thread_cluster_arrange_order,
    std::array<std::size_t, 3> b_block_transfer_src_access_order,
    std::size_t b_block_transfer_src_vector_dim,
    std::size_t b_block_transfer_src_scalar_per_vector,
    std::size_t b_block_transfer_dst_scalar_per_vector_k1,
    bool b_block_lds_extra_n,
    // 41-44. C shuffle parameters
    std::size_t c_shuffle_m_xdl_per_wave_per_shuffle,
    std::size_t c_shuffle_n_xdl_per_wave_per_shuffle,
    std::array<std::size_t, 4> c_thread_cluster_lengths,
    std::size_t c_block_transfer_scalar_per_vector,
    // 45-46. Pipeline parameters
    ckb::PipelineScheduler loop_scheduler,
    ckb::PipelineVersion pipeline_version)
{
    // Use dependent false to ensure error only triggers on instantiation
    static_assert(NumDTensor != NumDTensor,
                  "DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3 is not supported by CK Builder");
    return 0;
}

} // namespace instance
} // namespace ck_builder
} // namespace conv
} // namespace miopen
```

**wmma_v3_large_tensor.hpp:**

```cpp
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <miopen/ck_builder/shared.hpp>

namespace miopen {
namespace conv {
namespace ck_builder {
namespace instance {
namespace ckb = ck_tile::builder;

// Stub for unsupported DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor
// This template class is not supported by CK Builder.
template <std::size_t NumDTensor>
constexpr int DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor(
    // 1. NDimSpatial
    std::size_t spatial_dim,
    // 2-5. Layouts
    ckb::TensorLayout input_layout,
    ckb::TensorLayout weight_layout,
    const std::array<ckb::TensorLayout, NumDTensor>& ds_layouts,
    ckb::TensorLayout output_layout,
    // 6-11. Data types
    ckb::DataType input_data_type,
    ckb::DataType weight_data_type,
    ckb::DataType acc_data_type,
    ckb::DataType cshuffle_data_type,
    const std::array<ckb::DataType, NumDTensor>& ds_data_types,
    ckb::DataType output_data_type,
    // 12-14. Elementwise operations
    ckb::ElementwiseOperation input_elementwise_op,
    ckb::ElementwiseOperation weight_elementwise_op,
    ckb::ElementwiseOperation output_elementwise_op,
    // 15-16. Specializations
    ckb::ConvSpecialization conv_fwd_specialization,
    ckb::GemmSpecialization gemm_specialization,
    // 17-20. Block dimensions
    std::size_t block_size,
    std::size_t m_per_block,
    std::size_t n_per_block,
    std::size_t k_per_block,
    // 21. K1
    std::size_t k1,
    // 22-25. WMMA parameters
    std::size_t m_per_wmma,
    std::size_t n_per_wmma,
    std::size_t m_wmma_per_wave,
    std::size_t n_wmma_per_wave,
    // 26-32. A block transfer parameters
    std::array<std::size_t, 3> a_thread_cluster_lengths,
    std::array<std::size_t, 3> a_thread_cluster_arrange_order,
    std::array<std::size_t, 3> a_block_transfer_src_access_order,
    std::size_t a_block_transfer_src_vector_dim,
    std::size_t a_block_transfer_src_scalar_per_vector,
    std::size_t a_block_transfer_dst_scalar_per_vector_k1,
    bool a_block_lds_extra_m,
    // 33-39. B block transfer parameters
    std::array<std::size_t, 3> b_thread_cluster_lengths,
    std::array<std::size_t, 3> b_thread_cluster_arrange_order,
    std::array<std::size_t, 3> b_block_transfer_src_access_order,
    std::size_t b_block_transfer_src_vector_dim,
    std::size_t b_block_transfer_src_scalar_per_vector,
    std::size_t b_block_transfer_dst_scalar_per_vector_k1,
    bool b_block_lds_extra_n,
    // 40-43. C shuffle parameters
    std::size_t c_shuffle_m_xdl_per_wave_per_shuffle,
    std::size_t c_shuffle_n_xdl_per_wave_per_shuffle,
    std::array<std::size_t, 4> c_thread_cluster_lengths,
    std::size_t c_block_transfer_scalar_per_vector)
{
    // Use dependent false to ensure error only triggers on instantiation
    static_assert(NumDTensor != NumDTensor,
                  "DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor is not supported by CK Builder");
    return 0;
}

} // namespace instance
} // namespace ck_builder
} // namespace conv
} // namespace miopen
```

### Files Requiring Unsupported Stubs

The following source files use unsupported template classes and will require the stub headers:

**Using `DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3` (9 files):**

1. device_grouped_conv_fwd_wmma_cshufflev3_instance.hpp
2. device_grouped_conv_fwd_wmma_cshufflev3_bilinear_instance.hpp
3. device_grouped_conv_fwd_wmma_cshufflev3_binary_outelementop_instance.hpp
4. device_grouped_conv_fwd_wmma_cshufflev3_dynamic_op_instance.hpp
5. device_grouped_conv_fwd_wmma_cshufflev3_outelementop_instance.hpp
6. device_grouped_conv_fwd_wmma_cshufflev3_scale_instance.hpp
7. device_grouped_conv_fwd_wmma_cshufflev3_scaleadd_ab_instance.hpp
8. device_grouped_conv_fwd_wmma_cshufflev3_scaleadd_scaleadd_relu_instance.hpp
9. device_grouped_conv_fwd_wmma_cshufflev3_wave_transfer_instance.hpp

**Using `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor` (1 file):**

1. device_grouped_conv_fwd_wmma_cshufflev3_large_tensor_instance.hpp

## Files to Convert (24 Total)

### XDL Files (12 files)

1. device_grouped_conv_fwd_xdl_instance.hpp
2. device_grouped_conv_fwd_xdl_bilinear_instance.hpp
3. device_grouped_conv_fwd_xdl_binary_outelementop_instance.hpp
4. device_grouped_conv_fwd_xdl_comp_instance.hpp
5. device_grouped_conv_fwd_xdl_dynamic_op_instance.hpp
6. device_grouped_conv_fwd_xdl_large_tensor_instance.hpp
7. device_grouped_conv_fwd_xdl_mem_instance.hpp
8. device_grouped_conv_fwd_xdl_merged_groups_instance.hpp
9. device_grouped_conv_fwd_xdl_outelementop_instance.hpp
10. device_grouped_conv_fwd_xdl_scale_instance.hpp
11. device_grouped_conv_fwd_xdl_scaleadd_ab_instance.hpp
12. device_grouped_conv_fwd_xdl_scaleadd_scaleadd_relu_instance.hpp

### WMMA Files (11 files)

1. device_grouped_conv_fwd_wmma_instance.hpp
2. device_grouped_conv_fwd_wmma_cshufflev3_instance.hpp
3. device_grouped_conv_fwd_wmma_cshufflev3_bilinear_instance.hpp
4. device_grouped_conv_fwd_wmma_cshufflev3_binary_outelementop_instance.hpp
5. device_grouped_conv_fwd_wmma_cshufflev3_dynamic_op_instance.hpp
6. device_grouped_conv_fwd_wmma_cshufflev3_large_tensor_instance.hpp
7. device_grouped_conv_fwd_wmma_cshufflev3_outelementop_instance.hpp
8. device_grouped_conv_fwd_wmma_cshufflev3_scale_instance.hpp
9. device_grouped_conv_fwd_wmma_cshufflev3_scaleadd_ab_instance.hpp
10. device_grouped_conv_fwd_wmma_cshufflev3_scaleadd_scaleadd_relu_instance.hpp
11. device_grouped_conv_fwd_wmma_cshufflev3_wave_transfer_instance.hpp

### DL Files (1 file)

1. device_grouped_conv_fwd_dl_instance.hpp

## Conversion Pattern

### Original Format (CK)

```cpp
template <index_t NDimSpatial, typename ALayout, ...>
using device_grouped_conv_fwd_xdl_bf16_instances = std::tuple<
    // clang-format off
    DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle<NDimSpatial,ALayout,BLayout,DsLayout,ELayout,BF16,BF16,F32,BF16,DsDataTypes,BF16,PassThrough,PassThrough,OutElementOp,ConvSpec,GemmMNKPadding,1,64,64,64,32,8,8,32,32,2,2,S<4,16,1>,S<1,0,2>,S<1,0,2>,2,1,8,1,S<4,16,1>,S<1,0,2>,S<1,0,2>,2,1,8,1,1,1,S<1,16,1,4>,1>,
    DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle<NDimSpatial,ALayout,BLayout,DsLayout,ELayout,BF16,BF16,F32,BF16,DsDataTypes,BF16,PassThrough,PassThrough,OutElementOp,ConvSpec,GemmMNKPadding,1,64,64,32,32,8,8,32,32,2,1,S<4,16,1>,S<1,0,2>,S<1,0,2>,2,8,8,1,S<4,16,1>,S<1,0,2>,S<1,0,2>,2,8,8,1,1,1,S<1,16,1,4>,1>
    // clang-format on
>;
```

### Converted Format (CK Builder) - ONE LINE PER INSTANCE

Use `using` statements or `constexpr` constants to reduce boilerplate in each function call:

```cpp
// SPDX-License-Identifier: MIT
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.

#pragma once

#include <miopen/ck_builder/instance_data/xdl.hpp>
#include <array>

namespace miopen {
namespace conv {
namespace ck_builder {
namespace factories {
namespace grouped_conv_fwd {

using namespace instance;

// Type aliases to match original CK naming
using BF16 = ckb::DataType::BF16;
using F16  = ckb::DataType::F16;
using F32  = ckb::DataType::F32;

// Layout aliases
using GNHWC = ckb::TensorLayout::GNHWC;
using GKYXC = ckb::TensorLayout::GKYXC;
using GNHWK = ckb::TensorLayout::GNHWK;
// ... more layouts as needed

// Operation aliases
constexpr auto PassThrough = ckb::ElementwiseOperation::PASS_THROUGH;
constexpr auto Scale       = ckb::ElementwiseOperation::SCALE;

// Specialization aliases
constexpr auto ConvFwdDefault = ckb::ConvSpecialization::DEFAULT;
constexpr auto ConvFwd1x1P0   = ckb::ConvSpecialization::FILTER_1X1_PAD_0;
constexpr auto GemmMNKPadding = ckb::GemmSpecialization::MNK_PADDING;

template <std::size_t NumDTensor = 0>
constexpr auto device_grouped_conv_fwd_xdl_bf16_instances(std::size_t spatial_dim) {
    constexpr auto DsLayouts = std::array<ckb::TensorLayout, NumDTensor>{};
    constexpr auto DsTypes   = std::array<ckb::DataType, NumDTensor>{};
    return std::array{
        // clang-format off
        DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle<NumDTensor>(spatial_dim,GNHWC,GKYXC,DsLayouts,GNHWK,BF16,BF16,F32,BF16,DsTypes,BF16,PassThrough,PassThrough,PassThrough,ConvFwdDefault,GemmMNKPadding,1,64,64,64,32,8,8,32,32,2,2,{4,16,1},{1,0,2},{1,0,2},2,1,8,true,{4,16,1},{1,0,2},{1,0,2},2,1,8,true,1,1,{1,16,1,4},1,BF16,BF16),
        DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle<NumDTensor>(spatial_dim,GNHWC,GKYXC,DsLayouts,GNHWK,BF16,BF16,F32,BF16,DsTypes,BF16,PassThrough,PassThrough,PassThrough,ConvFwdDefault,GemmMNKPadding,1,64,64,32,32,8,8,32,32,2,1,{4,16,1},{1,0,2},{1,0,2},2,8,8,true,{4,16,1},{1,0,2},{1,0,2},2,8,8,true,1,1,{1,16,1,4},1,BF16,BF16)
        // clang-format on
    };
}

} // namespace grouped_conv_fwd
} // namespace factories
} // namespace ck_builder
} // namespace conv
} // namespace miopen
```

**Key formatting requirements:**

1. Each function call must be on a single line with `// clang-format off/on` guards
2. Use `using` statements for data types and layouts to match original CK naming
3. Use `constexpr` constants for operations and specializations
4. Use inline array initializers for sequences (e.g., `{4,16,1}` instead of named constants)

## Type Aliases

Define these at the top of each file to reduce boilerplate:

### Data Types

```cpp
using BF16 = ckb::DataType::BF16;
using F16  = ckb::DataType::F16;
using F32  = ckb::DataType::F32;
using TF32 = ckb::DataType::TF32;
using F8   = ckb::DataType::F8;
using BF8  = ckb::DataType::BF8;
```

### Layouts

```cpp
using GNHWC = ckb::TensorLayout::GNHWC;
using GKYXC = ckb::TensorLayout::GKYXC;
using GNHWK = ckb::TensorLayout::GNHWK;
// ... add others as needed per file
```

### Operations

```cpp
constexpr auto PassThrough = ckb::ElementwiseOperation::PASS_THROUGH;
constexpr auto Scale       = ckb::ElementwiseOperation::SCALE;
constexpr auto AddClamp    = ckb::ElementwiseOperation::ADD_CLAMP;
// ... add others as needed per file
```

### Specializations

```cpp
constexpr auto ConvFwdDefault  = ckb::ConvSpecialization::DEFAULT;
constexpr auto ConvFwd1x1P0    = ckb::ConvSpecialization::FILTER_1X1_PAD_0;
constexpr auto ConvFwd1x1S1P0  = ckb::ConvSpecialization::FILTER_1X1_STRIDE_1_PAD_0;
constexpr auto GemmMNKPadding  = ckb::GemmSpecialization::MNK_PADDING;
```

## Implementation Steps

1. **Create target directory**

   ```bash
   mkdir -p src/kernels/ck_builder/include/miopen/ck_builder/factories/grouped_conv_fwd
   ```

2. **For each source file:**
   - Read the source file
   - Collect all unique data types, layouts, operations, and specializations used
   - Create corresponding `using` statements and `constexpr` constants at file top
   - Use inline array initializers for sequences (e.g., `{4,16,1}`)
   - Identify helper function to use (xdl, wmma, dl, xdl_v3, xdl_large_tensor)
   - Convert each `using` statement to a constexpr function with same name
   - Map all template parameters to function parameters using the short aliases
   - Keep each instance call on ONE LINE with clang-format guards
   - Write to target location with same filename

3. **Handle special cases:**
   - `#ifdef CK_ENABLE_FP8` / `#ifdef CK_ENABLE_BF8` guards preserved
   - NumDTensor template parameter for D-tensor arrays
   - V3 variants need pipeline_version and direct_load parameters

## Verification

1. All converted files compile without errors
2. Function names match original `using` statement names exactly
3. Parameter counts match helper function signatures
4. All aliases are correctly defined and used
5. One-line format with clang-format guards is maintained

## Conversion Checklist

### XDL Files

| File | Audited | Templates Used | Converted | Tested |
|------|---------|----------------|-----------|--------|
| device_grouped_conv_fwd_xdl_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_bilinear_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_binary_outelementop_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_comp_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_dynamic_op_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_large_tensor_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_mem_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_merged_groups_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_outelementop_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_scale_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_scaleadd_ab_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_xdl_scaleadd_scaleadd_relu_instance.hpp | [ ] | | [ ] | [ ] |

### WMMA Files

| File | Audited | Templates Used | Converted | Tested |
|------|---------|----------------|-----------|--------|
| device_grouped_conv_fwd_wmma_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_bilinear_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_binary_outelementop_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_dynamic_op_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_large_tensor_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_outelementop_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_scale_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_scaleadd_ab_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_scaleadd_scaleadd_relu_instance.hpp | [ ] | | [ ] | [ ] |
| device_grouped_conv_fwd_wmma_cshufflev3_wave_transfer_instance.hpp | [ ] | | [ ] | [ ] |

### DL Files

| File | Audited | Templates Used | Converted | Tested |
|------|---------|----------------|-----------|--------|
| device_grouped_conv_fwd_dl_instance.hpp | [ ] | | [ ] | [ ] |

### Checklist Legend

- **Audited**: Source file reviewed to identify all template classes used
- **Templates Used**: List template classes found (e.g., `Xdl`, `XdlV3`, `Wmma`, `WmmaV3`, `XdlLargeTensor`, `Dl`)
- **Converted**: Factory file created in target directory
- **Tested**: Static tests added and compilation verified

### Per-File Conversion Steps

For each file:

1. [ ] Read source file and count all template instantiations
2. [ ] Identify all template classes used (may be multiple per file)
3. [ ] List unique data types, layouts, operations, specializations
4. [ ] Create factory file with appropriate includes
5. [ ] Define type/layout/operation aliases at file top
6. [ ] Create separate factory function for each template class used
7. [ ] Convert each `using` statement to constexpr function call
8. [ ] Verify parameter count matches helper signature
9. [ ] Add static test for new factory
10. [ ] Compile and verify no errors
