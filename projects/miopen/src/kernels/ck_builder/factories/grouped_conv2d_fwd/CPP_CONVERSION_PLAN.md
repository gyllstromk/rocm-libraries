# CK to MIOpen CK Builder: .cpp File Conversion Plan

## Overview

This plan converts 96 `.cpp` files from ComposableKernel's grouped_conv2d_fwd tensor operation instances to use MIOpen's CK Builder framework. These files call `add_device_operation_instances` with tuples of template specializations that have been converted to constexpr factory functions (as documented in `GROUPED_CONV_FWD_CONVERSION_PLAN.md`).

## Background

### Original Pattern (ComposableKernel .cpp files)

Each `.cpp` file contains one or more functions that populate a vector with kernel instances:

```cpp
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck/library/tensor_operation_instance/add_device_operation_instance.hpp"
#include "ck/library/tensor_operation_instance/gpu/grouped_conv_fwd/device_grouped_conv_fwd_xdl_instance.hpp"

namespace ck {
namespace tensor_operation {
namespace device {
namespace instance {

void add_device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_instances(
    std::vector<std::unique_ptr<DeviceGroupedConvFwdMultipleABD<2,
                                                                NHWGC,
                                                                GKYXC,
                                                                Empty_Tuple,
                                                                NHWGK,
                                                                F16,
                                                                F16,
                                                                Empty_Tuple,
                                                                F16,
                                                                PassThrough,
                                                                PassThrough,
                                                                PassThrough>>>& instances)
{
    // Each call passes a tuple template alias (device_grouped_conv_fwd_xdl_f16_instances)
    // with template parameters that specify the kernel configuration
    add_device_operation_instances(instances,
                                   device_grouped_conv_fwd_xdl_f16_instances<2,
                                                                             NHWGC,
                                                                             GKYXC,
                                                                             Empty_Tuple,
                                                                             NHWGK,
                                                                             ConvFwdDefault>{});

    add_device_operation_instances(instances,
                                   device_grouped_conv_fwd_xdl_f16_instances<2,
                                                                             NHWGC,
                                                                             GKYXC,
                                                                             Empty_Tuple,
                                                                             NHWGK,
                                                                             ConvFwd1x1P0>{});
}

} // namespace instance
} // namespace device
} // namespace tensor_operation
} // namespace ck
```

### Converted Pattern (MIOpen .cpp files)

The converted files use the new `add_device_operation_instances` function that takes a constexpr array:

```cpp
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/ck_builder/kernel_instantiation.hpp>
#include <miopen/ck_builder/factories/grouped_conv_fwd/device_grouped_conv_fwd_xdl_instance.hpp>

namespace miopen {
namespace conv {
namespace ck_builder {
namespace instance {

void add_device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_instances(
    std::vector<std::unique_ptr<DeviceGroupedConvFwdMultipleABD>>& instances)
{
    namespace ckb = ck_tile::builder;
    using namespace factories::grouped_conv_fwd;

    // Layout aliases
    constexpr auto NHWGC = ckb::TensorLayout::NHWGC;
    constexpr auto GKYXC = ckb::TensorLayout::GKYXC;
    constexpr auto NHWGK = ckb::TensorLayout::NHWGK;

    // Specialization aliases
    constexpr auto ConvFwdDefault = ckb::ConvSpecialization::DEFAULT;
    constexpr auto ConvFwd1x1P0   = ckb::ConvSpecialization::FILTER_1X1_PAD_0;

    // Each call passes the result of a constexpr factory function as a template parameter
    // The factory function returns std::array of kernel descriptors
    add_device_operation_instances<
        device_grouped_conv_fwd_xdl_f16_instances<0>(
            2,              // spatial_dim
            NHWGC,          // input_layout
            GKYXC,          // weight_layout
            {},             // ds_layouts (empty for NumDTensor=0)
            NHWGK,          // output_layout
            ConvFwdDefault) // conv_spec
    >(instances);

    add_device_operation_instances<
        device_grouped_conv_fwd_xdl_f16_instances<0>(
            2,
            NHWGC,
            GKYXC,
            {},
            NHWGK,
            ConvFwd1x1P0)
    >(instances);
}

} // namespace instance
} // namespace ck_builder
} // namespace conv
} // namespace miopen
```

## Source and Target Locations

**Source Directory:** `/home/AMD/dahawkin/work/ck_study/rocm-libraries/projects/composablekernel/library/src/tensor_operation_instance/gpu/grouped_conv2d_fwd/`

**Target Directory:** `/home/AMD/dahawkin/work/ck_study/rocm-libraries/projects/miopen/src/kernels/ck_builder/factories/grouped_conv2d_fwd/`

**Directory Structure:** The subdirectory structure must be preserved during conversion:
- `dl/` → `dl/`
- `wmma/` → `wmma/`
- `wmma/large_tensor/` → `wmma/large_tensor/`
- `xdl/` → `xdl/`
- `xdl/comp/` → `xdl/comp/`
- `xdl/large_tensor/` → `xdl/large_tensor/`
- `xdl/mem/` → `xdl/mem/`
- `xdl/merged_groups/` → `xdl/merged_groups/`

## Factory Function Mapping

The tuple template aliases in the original .cpp files map to constexpr factory functions that have already been converted (see `GROUPED_CONV_FWD_CONVERSION_PLAN.md`):

| Original Include | New Include |
|------------------|-------------|
| `device_grouped_conv_fwd_xdl_instance.hpp` | `device_grouped_conv_fwd_xdl_instance.hpp` |
| `device_grouped_conv_fwd_wmma_instance.hpp` | `device_grouped_conv_fwd_wmma_instance.hpp` |
| `device_grouped_conv_fwd_dl_instance.hpp` | `device_grouped_conv_fwd_dl_instance.hpp` |
| `device_grouped_conv_fwd_xdl_large_tensor_instance.hpp` | `device_grouped_conv_fwd_xdl_large_tensor_instance.hpp` |
| `device_grouped_conv_fwd_wmma_cshufflev3_instance.hpp` | `device_grouped_conv_fwd_wmma_cshufflev3_instance.hpp` |
| And others... | Corresponding factory files |

The factory functions in these headers have the same names as the tuple template aliases but are now `constexpr` functions that return `std::array` of kernel descriptors.

## Template Parameter Conversion

### Original CK Pattern

```cpp
add_device_operation_instances(instances,
                               device_grouped_conv_fwd_xdl_f16_instances<
                                   2,              // NDimSpatial
                                   NHWGC,          // ALayout
                                   GKYXC,          // BLayout
                                   Empty_Tuple,    // DsLayout
                                   NHWGK,          // ELayout
                                   ConvFwdDefault  // ConvSpec
                               >{});
```

### Converted MIOpen Pattern

```cpp
add_device_operation_instances<
    device_grouped_conv_fwd_xdl_f16_instances<0>(  // NumDTensor template param
        2,                                         // spatial_dim
        ckb::TensorLayout::NHWGC,                 // input_layout
        ckb::TensorLayout::GKYXC,                 // weight_layout
        {},                                        // ds_layouts (empty array for NumDTensor=0)
        ckb::TensorLayout::NHWGK,                 // output_layout
        ckb::ConvSpecialization::DEFAULT)         // conv_spec
>(instances);
```

### Parameter Mapping

| CK Template Parameter | Factory Function Parameter | Notes |
|-----------------------|----------------------------|-------|
| `NDimSpatial` (e.g., `2`) | `spatial_dim` | Becomes first function argument |
| `ALayout` (e.g., `NHWGC`) | `input_layout` | Use `ckb::TensorLayout::` prefix |
| `BLayout` (e.g., `GKYXC`) | `weight_layout` | Use `ckb::TensorLayout::` prefix |
| `DsLayout` (e.g., `Empty_Tuple`) | `ds_layouts` | Becomes `{}` for empty, or array like `{ckb::TensorLayout::NHWGK}` |
| `ELayout` (e.g., `NHWGK`) | `output_layout` | Use `ckb::TensorLayout::` prefix |
| `ConvSpec` (e.g., `ConvFwdDefault`) | `conv_spec` | Use `ckb::ConvSpecialization::` prefix |
| `DsDataTypes` | `ds_types` | Optional parameter, defaults to `{}` |
| `OutElementOp` | `output_op` | Optional parameter, defaults to `PASS_THROUGH` |

### NumDTensor Template Parameter

The `NumDTensor` template parameter must be determined from the `DsLayout` and `DsDataTypes`:
- `Empty_Tuple` → `NumDTensor = 0`, `ds_layouts = {}`
- `Tuple<Layout1>` → `NumDTensor = 1`, `ds_layouts = {ckb::TensorLayout::...}`
- `Tuple<Layout1, Layout2>` → `NumDTensor = 2`, `ds_layouts = {ckb::TensorLayout::..., ckb::TensorLayout::...}`

### Layout and Specialization Aliases

To improve readability and match the original CK style, define `constexpr auto` aliases at the start of each function for the layouts and specializations used in that file:

```cpp
// Layout aliases (define only those used in the file)
constexpr auto GNHWC = ckb::TensorLayout::GNHWC;
constexpr auto NHWGC = ckb::TensorLayout::NHWGC;
constexpr auto GKYXC = ckb::TensorLayout::GKYXC;
constexpr auto GNHWK = ckb::TensorLayout::GNHWK;
constexpr auto NHWGK = ckb::TensorLayout::NHWGK;
constexpr auto NGCHW = ckb::TensorLayout::NGCHW;
constexpr auto GKCYX = ckb::TensorLayout::GKCYX;
constexpr auto NGKHW = ckb::TensorLayout::NGKHW;

// Specialization aliases (define only those used in the file)
constexpr auto ConvFwdDefault = ckb::ConvSpecialization::DEFAULT;
constexpr auto ConvFwd1x1P0   = ckb::ConvSpecialization::FILTER_1X1_PAD_0;
constexpr auto ConvFwd1x1S1P0 = ckb::ConvSpecialization::FILTER_1X1_STRIDE_1_PAD_0;
constexpr auto ConvFwdOddC    = ckb::ConvSpecialization::ODD_C;
```

**Important:** Only define the aliases that are actually used in the file to avoid namespace pollution.

## Function Signature Conversion

### Original CK Signature

```cpp
void add_device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_instances(
    std::vector<std::unique_ptr<DeviceGroupedConvFwdMultipleABD<2,
                                                                NHWGC,
                                                                GKYXC,
                                                                Empty_Tuple,
                                                                NHWGK,
                                                                F16,
                                                                F16,
                                                                Empty_Tuple,
                                                                F16,
                                                                PassThrough,
                                                                PassThrough,
                                                                PassThrough>>>& instances)
```

### Converted MIOpen Signature

```cpp
void add_device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_instances(
    std::vector<std::unique_ptr<DeviceGroupedConvFwdMultipleABD>>& instances)
```

**Key Change:** The template parameters are removed from `DeviceGroupedConvFwdMultipleABD` in the MIOpen version because the builder system handles type information internally.

## Conversion Steps for Each File

### 1. Update Copyright and Includes

**Original:**
```cpp
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ck/library/tensor_operation_instance/add_device_operation_instance.hpp"
#include "ck/library/tensor_operation_instance/gpu/grouped_conv_fwd/device_grouped_conv_fwd_xdl_instance.hpp"
```

**Converted:**
```cpp
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/ck_builder/kernel_instantiation.hpp>
#include <miopen/ck_builder/factories/grouped_conv_fwd/device_grouped_conv_fwd_xdl_instance.hpp>
```

### 2. Update Namespace

**Original:**
```cpp
namespace ck {
namespace tensor_operation {
namespace device {
namespace instance {
```

**Converted:**
```cpp
namespace miopen {
namespace conv {
namespace ck_builder {
namespace instance {
```

### 3. Simplify Function Signature

Remove all template parameters from `DeviceGroupedConvFwdMultipleABD` in the function signature.

### 4. Add Namespace Aliases and Constant Definitions (at function start)

```cpp
namespace ckb = ck_tile::builder;
using namespace factories::grouped_conv_fwd;

// Layout aliases (only define those used in this file)
constexpr auto NHWGC = ckb::TensorLayout::NHWGC;
constexpr auto GKYXC = ckb::TensorLayout::GKYXC;
constexpr auto NHWGK = ckb::TensorLayout::NHWGK;

// Specialization aliases (only define those used in this file)
constexpr auto ConvFwdDefault = ckb::ConvSpecialization::DEFAULT;
constexpr auto ConvFwd1x1P0   = ckb::ConvSpecialization::FILTER_1X1_PAD_0;
constexpr auto ConvFwd1x1S1P0 = ckb::ConvSpecialization::FILTER_1X1_STRIDE_1_PAD_0;
constexpr auto ConvFwdOddC    = ckb::ConvSpecialization::ODD_C;
```

### 5. Convert Each add_device_operation_instances Call

For each call in the original function:

1. Identify the tuple template alias name (e.g., `device_grouped_conv_fwd_xdl_f16_instances`)
2. Identify the template parameters
3. Convert template parameters to function arguments
4. Determine `NumDTensor` from `DsLayout`/`DsDataTypes`
5. Call the new `add_device_operation_instances<...>(instances)`

**Example Conversion:**

Original:
```cpp
add_device_operation_instances(instances,
                               device_grouped_conv_fwd_xdl_f16_instances<2,
                                                                         NHWGC,
                                                                         GKYXC,
                                                                         Empty_Tuple,
                                                                         NHWGK,
                                                                         ConvFwdDefault>{});
```

Converted:
```cpp
add_device_operation_instances<
    device_grouped_conv_fwd_xdl_f16_instances<0>(
        2,
        NHWGC,
        GKYXC,
        {},
        NHWGK,
        ConvFwdDefault)
>(instances);
```

Note: The layout and specialization aliases (NHWGC, GKYXC, etc.) are defined earlier in the function body.

### 6. Handle Optional Parameters

Some factory functions have optional parameters with defaults:
- `ds_types` - defaults to `{}`
- `output_op` - defaults to `ckb::ElementwiseOperation::PASS_THROUGH`

Only specify these if they differ from the default.

## File Organization

### Total Files to Convert: 96

#### DL Files (4 files)
```
dl/device_grouped_conv2d_fwd_dl_gnhwc_gkyxc_gnhwk_f16_instance.cpp
dl/device_grouped_conv2d_fwd_dl_gnhwc_gkyxc_gnhwk_f32_instance.cpp
dl/device_grouped_conv2d_fwd_dl_nhwgc_gkyxc_nhwgk_f16_instance.cpp
dl/device_grouped_conv2d_fwd_dl_nhwgc_gkyxc_nhwgk_f32_instance.cpp
```

#### WMMA Files (28 files)
```
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_bf16_instance_part1.cpp
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_bf16_instance_part2.cpp
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_bf16_instance_part3.cpp
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_bf16_instance_part4.cpp
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_f16_instance_part1.cpp
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_f16_instance_part2.cpp
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_f16_instance_part3.cpp
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_f16_instance_part4.cpp
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_wave_transfer_nhwgc_gkyxc_nhwgk_bf16_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_wave_transfer_nhwgc_gkyxc_nhwgk_f16_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_f16_1x1p0_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_f16_1x1s1p0_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_f16_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_f16_oddc_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_i8_1x1p0_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_i8_1x1s1p0_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_i8_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_i8_oddc_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_f16_1x1p0_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_f16_1x1s1p0_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_f16_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_f16_oddc_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_i8_1x1p0_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_i8_1x1s1p0_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_i8_instance.cpp
wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_i8_oddc_instance.cpp
wmma/large_tensor/device_grouped_conv2d_fwd_wmma_cshufflev3_large_tensor_nhwgc_gkyxc_nhwgk_bf16_instance.cpp
wmma/large_tensor/device_grouped_conv2d_fwd_wmma_cshufflev3_large_tensor_nhwgc_gkyxc_nhwgk_f16_instance.cpp
```

#### XDL Files (64 files)
```
xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_comp_2x_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_comp_part2_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_comp_2x_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_comp_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_comp_part2_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_comp_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_comp_2x_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_comp_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_comp_part2_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_comp_2x_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_comp_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_comp_part2_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_comp_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_comp_instance.cpp
xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_int8_comp_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_gnhwc_gkyxc_gnhwk_bf16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_gnhwc_gkyxc_gnhwk_f16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_gnhwc_gkyxc_gnhwk_f32_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_16x16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_16x16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_16x16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkyxc_ngkhw_bf16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkyxc_ngkhw_f16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkyxc_ngkhw_f32_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkyxc_ngkhw_int8_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_16x16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_16x16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_16x16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_16x16_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_instance.cpp
xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_int8_instance.cpp
xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_bf16_instance.cpp
xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_f16_instance.cpp
xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_f32_instance.cpp
xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_f32_tf32_instance.cpp
xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_int8_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_mem_inter_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_mem_intra_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_mem_inter_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_mem_intra_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_mem_inter_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_mem_intra_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_direct_load_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_mem_inter_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_mem_intra_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_direct_load_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_mem_inter_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_mem_intra_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_mem_inter_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_mem_intra_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_mem_inter_instance.cpp
xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_mem_intra_instance.cpp
xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_ngchw_gkcyx_ngkhw_bf16_instance.cpp
xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_ngchw_gkcyx_ngkhw_f16_instance.cpp
xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_ngchw_gkcyx_ngkhw_f32_instance.cpp
xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_bf16_instance.cpp
xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_f16_instance.cpp
xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_f32_instance.cpp
xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_f32_tf32_instance.cpp
xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_int8_instance.cpp
```

## Conversion Process

### Prerequisites

Before starting conversions, ensure all factory header files (`.hpp`) have been converted as documented in `GROUPED_CONV_FWD_CONVERSION_PLAN.md`. The .cpp files depend on these factory functions.

### Recommended Approach

Convert files in batches by subdirectory:

1. **DL files (4 files)** - Simplest, good starting point
2. **WMMA base files (18 files)** - Moderate complexity
3. **WMMA V3 files (8 files)** - Note: V3 templates are unsupported, these will need special handling
4. **WMMA large tensor files (2 files)** - Note: V3 large tensor is unsupported
5. **XDL base files (19 files)** - Most common pattern
6. **XDL comp files (15 files)** - Compression-specific
7. **XDL large tensor files (5 files)** - Large tensor support
8. **XDL mem files (16 files)** - Memory scheduling variants
9. **XDL merged groups files (8 files)** - Merged group optimization

### Per-File Checklist

For each `.cpp` file:

- [ ] Read the source file
- [ ] Identify the subdirectory (dl, wmma, xdl, etc.)
- [ ] Identify the factory function(s) being called (tuple template aliases)
- [ ] Identify all `add_device_operation_instances` calls
- [ ] For each call:
  - [ ] Extract template parameters
  - [ ] Determine `NumDTensor` from `DsLayout`
  - [ ] Identify which layouts are used (for aliases)
  - [ ] Identify which conv specs are used (for aliases)
  - [ ] Check if `DsDataTypes` or `OutElementOp` differ from defaults
- [ ] Create target file with:
  - [ ] Updated copyright and includes
  - [ ] Updated namespace
  - [ ] Simplified function signature
  - [ ] Namespace aliases (`namespace ckb`, `using namespace factories`)
  - [ ] Layout aliases (only those used in the file)
  - [ ] Specialization aliases (only those used in the file)
  - [ ] Data type aliases if needed (F16, BF16, F32, I8, etc.)
  - [ ] Converted `add_device_operation_instances<...>` calls
- [ ] Add file to `src/kernels/ck_builder/CMakeLists.txt`:
  - [ ] Determine the correct source list section (dl, wmma, xdl, etc.)
  - [ ] Add relative path from `src/kernels/ck_builder/` in alphabetical order
  - [ ] Verify CMakeLists.txt syntax
- [ ] Verify file compiles without errors or warnings

## Special Cases

### 1. Files with Multiple Calls

Some files call `add_device_operation_instances` multiple times with different conv specializations. Each call must be converted separately.

Example:
```cpp
// Original
add_device_operation_instances(instances,
                               device_grouped_conv_fwd_xdl_f16_instances<2, NHWGC, GKYXC, Empty_Tuple, NHWGK, ConvFwdDefault>{});
add_device_operation_instances(instances,
                               device_grouped_conv_fwd_xdl_f16_instances<2, NHWGC, GKYXC, Empty_Tuple, NHWGK, ConvFwd1x1P0>{});

// Converted (with aliases defined earlier in the function)
add_device_operation_instances<
    device_grouped_conv_fwd_xdl_f16_instances<0>(
        2, NHWGC, GKYXC, {}, NHWGK, ConvFwdDefault)
>(instances);
add_device_operation_instances<
    device_grouped_conv_fwd_xdl_f16_instances<0>(
        2, NHWGC, GKYXC, {}, NHWGK, ConvFwd1x1P0)
>(instances);
```

### 2. Files with Part Suffixes

Some files have `_part1`, `_part2`, etc. suffixes because they were split for compilation performance. The factory functions have matching suffixes (e.g., `device_grouped_conv_fwd_wmma_cshufflev3_f16_instances_part1`).

### 3. WMMA V3 and V3 Large Tensor Files

These files use unsupported template classes (`DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3`, `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor`). The factory headers have stub implementations that return empty arrays. These conversions should still be performed, but the resulting .cpp files will not generate any kernel instances.

### 4. Files with Non-Default OutputElementOp

If the original file uses an `OutElementOp` other than `PassThrough`, this must be passed as the `output_op` parameter to the factory function. Check the function signature in the original file.

### 5. Files with DsDataTypes

If the original file has non-empty `DsDataTypes` (e.g., `Tuple<F32>` instead of `Empty_Tuple`), this must be converted to the `ds_types` parameter. The `NumDTensor` template parameter must match the size.

Example:
```cpp
// Original: DsDataTypes = Tuple<F32>
add_device_operation_instances(instances,
                               some_factory<2, NHWGC, GKYXC, Tuple<NHWGK>, NHWGK, ConvFwdDefault>{});

// Converted: NumDTensor=1, ds_types={F32}
// (with layout/specialization aliases and F32 data type alias defined earlier)
add_device_operation_instances<
    some_factory<1>(
        2,
        NHWGC,
        GKYXC,
        {NHWGK},
        NHWGK,
        ConvFwdDefault,
        {F32})  // ds_types parameter
>(instances);
```

## CMakeLists.txt Updates

**CRITICAL:** Each converted `.cpp` file must be added to the main CMakeLists.txt file at `src/kernels/ck_builder/CMakeLists.txt` to ensure it gets compiled.

### CMakeLists.txt Location

All .cpp files are registered in a **single CMakeLists.txt**:
```
src/kernels/ck_builder/CMakeLists.txt
```

The .cpp files themselves are organized in subdirectories:
```
src/kernels/ck_builder/factories/grouped_conv2d_fwd/
├── dl/
│   └── *.cpp files
├── wmma/
│   ├── *.cpp files
│   └── large_tensor/
│       └── *.cpp files
└── xdl/
    ├── *.cpp files
    ├── comp/
    │   └── *.cpp files
    ├── large_tensor/
    │   └── *.cpp files
    ├── mem/
    │   └── *.cpp files
    └── merged_groups/
        └── *.cpp files
```

### Adding Files to CMakeLists.txt

For each converted `.cpp` file:

1. **Open** `src/kernels/ck_builder/CMakeLists.txt`
2. **Find the appropriate source list variable** based on subdirectory:
   - DL files → Add to grouped_conv2d_fwd_dl section
   - WMMA files → Add to grouped_conv2d_fwd_wmma section
   - XDL files → Add to appropriate xdl subsection (base, comp, large_tensor, mem, merged_groups)
3. **Add the relative path** from `src/kernels/ck_builder/` (e.g., `factories/grouped_conv2d_fwd/dl/device_grouped_conv2d_fwd_dl_gnhwc_gkyxc_gnhwk_f16_instance.cpp`)
4. **Maintain alphabetical ordering** within each section
5. **Follow the existing pattern** in the CMakeLists.txt

Example CMakeLists.txt section:
```cmake
# Grouped Conv2D Forward - XDL
set(GROUPED_CONV2D_FWD_XDL_SOURCES
    factories/grouped_conv2d_fwd/xdl/device_grouped_conv2d_fwd_xdl_gnhwc_gkyxc_gnhwk_bf16_instance.cpp
    factories/grouped_conv2d_fwd/xdl/device_grouped_conv2d_fwd_xdl_gnhwc_gkyxc_gnhwk_f16_instance.cpp
    factories/grouped_conv2d_fwd/xdl/device_grouped_conv2d_fwd_xdl_gnhwc_gkyxc_gnhwk_f32_instance.cpp
    # ... more files
)

# Grouped Conv2D Forward - DL
set(GROUPED_CONV2D_FWD_DL_SOURCES
    factories/grouped_conv2d_fwd/dl/device_grouped_conv2d_fwd_dl_gnhwc_gkyxc_gnhwk_f16_instance.cpp
    factories/grouped_conv2d_fwd/dl/device_grouped_conv2d_fwd_dl_gnhwc_gkyxc_gnhwk_f32_instance.cpp
    # ... more files
)
```

### Verification Checklist (Per File)

After adding to CMakeLists.txt:
- [ ] File is listed in `src/kernels/ck_builder/CMakeLists.txt`
- [ ] Path is relative to `src/kernels/ck_builder/` directory
- [ ] File is in the correct section for its subdirectory
- [ ] Filename matches exactly (including any `_part1`, `_part2` suffixes)
- [ ] Files are in alphabetical order within the section
- [ ] CMakeLists.txt compiles without errors

## Verification and Testing

### Automated Verification by Agent

**IMPORTANT:** Verification should be performed by a dedicated agent to ensure thorough checking. When launching the verification agent:

```
Launch a new agent with the following instructions:

"Your task is to verify the conversion of grouped_conv2d_fwd .cpp files from ComposableKernel to MIOpen CK Builder.

Before starting verification, you MUST read:
1. GROUPED_CONV_FWD_CONVERSION_PLAN.md - Original header file conversion plan
2. CPP_CONVERSION_PLAN.md - This .cpp file conversion plan
3. src/kernels/ck_builder/README.md - CK Builder overview
4. src/kernels/ck_builder/include/miopen/ck_builder/instance_data/README.md - Instance data documentation
5. All relevant helper function headers in instance_data/ directory
6. The original source files being verified
7. The converted target files being verified

For each converted .cpp file, verify:
1. All includes are correct and point to MIOpen headers
2. Namespace is updated from ck::tensor_operation::device::instance to miopen::conv::ck_builder::instance
3. Function signature has simplified DeviceGroupedConvFwdMultipleABD (no template params)
4. Layout and specialization aliases are defined at function start
5. All add_device_operation_instances calls use the new template parameter syntax
6. Template parameters are correctly converted to function arguments
7. NumDTensor is correctly determined from DsLayout/DsDataTypes
8. Layout names use the constexpr auto aliases (not fully qualified)
9. Specialization names use the constexpr auto aliases (not fully qualified)
10. The number of add_device_operation_instances calls matches the original
11. Each converted call references the correct factory function
12. File is added to src/kernels/ck_builder/CMakeLists.txt in the correct section and alphabetical order
13. File compiles without errors

After verification, provide a summary report listing:
- Files verified successfully
- Files with issues (with detailed descriptions)
- Compilation status
- Any missing CMakeLists.txt entries"
```

### Manual Verification (Per File)

After conversion, each file should:

1. **Structural Checks:**
   - [ ] Correct copyright header (MIT license, AMD copyright)
   - [ ] Includes updated to MIOpen headers
   - [ ] Namespace changed to miopen::conv::ck_builder::instance
   - [ ] Function signature simplified (no template params on DeviceGroupedConvFwdMultipleABD)
   - [ ] Layout and specialization aliases defined

2. **Conversion Accuracy:**
   - [ ] Same number of `add_device_operation_instances` calls as original
   - [ ] Correct factory functions referenced
   - [ ] Template parameters correctly mapped to function arguments
   - [ ] NumDTensor correctly determined and specified
   - [ ] All conv specializations preserved from original

3. **Code Quality:**
   - [ ] Uses short aliases for layouts/specializations (not fully qualified)
   - [ ] Proper formatting and indentation
   - [ ] Comments preserved where relevant

4. **Build Integration:**
   - [ ] File added to `src/kernels/ck_builder/CMakeLists.txt` in correct section
   - [ ] Relative path is correct
   - [ ] File compiles without errors
   - [ ] No warnings generated

### Testing

Once all files are converted and verified:

1. **Compilation Test:**
   ```bash
   cd build
   cmake ..
   make ck_builder_grouped_conv2d_fwd
   ```

2. **Static Analysis:**
   - Run static tests to verify kernel instantiation
   - Check that constexpr factory functions are evaluated at compile time

3. **Kernel Count Verification:**
   - Compare total kernel instance count against original CK library
   - Ensure no instances were lost or duplicated during conversion

4. **Regression Testing:**
   - If integration tests exist, run them to ensure functional equivalence
   - Compare kernel selection behavior with original CK implementation

## Dependencies

This conversion depends on:

1. **Factory header files (`.hpp`)** being fully converted (see `GROUPED_CONV_FWD_CONVERSION_PLAN.md`)
2. **The new `add_device_operation_instances` function** in `kernel_instantiation.hpp`
3. **All helper functions** in `instance_data/*.hpp` (xdl.hpp, wmma.hpp, dl.hpp, xdl_v3.hpp, xdl_large_tensor.hpp, wmma_v3.hpp, wmma_v3_large_tensor.hpp)
4. **CMakeLists.txt** at `src/kernels/ck_builder/CMakeLists.txt` with appropriate source list sections
5. **DeviceGroupedConvFwdMultipleABD** base class definition (simplified interface without template parameters)

### Prerequisite Verification

Before starting .cpp conversions, verify:

- [ ] All 24 factory header files from `GROUPED_CONV_FWD_CONVERSION_PLAN.md` are converted
- [ ] `kernel_instantiation.hpp` contains the new `add_device_operation_instances<auto arr>` function
- [ ] All helper functions in `instance_data/` directory are available
- [ ] Directory structure exists: `src/kernels/ck_builder/factories/grouped_conv2d_fwd/` with all subdirectories
- [ ] `src/kernels/ck_builder/CMakeLists.txt` exists and has sections for grouped_conv2d_fwd sources

## Progress Tracking

Use the following checklist to track conversion progress:

### DL Files (4)
- [ ] dl/device_grouped_conv2d_fwd_dl_gnhwc_gkyxc_gnhwk_f16_instance.cpp
- [ ] dl/device_grouped_conv2d_fwd_dl_gnhwc_gkyxc_gnhwk_f32_instance.cpp
- [ ] dl/device_grouped_conv2d_fwd_dl_nhwgc_gkyxc_nhwgk_f16_instance.cpp
- [ ] dl/device_grouped_conv2d_fwd_dl_nhwgc_gkyxc_nhwgk_f32_instance.cpp

### WMMA Files (28)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_f16_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_f16_1x1p0_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_f16_1x1s1p0_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_f16_oddc_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_i8_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_i8_1x1p0_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_i8_1x1s1p0_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_gnhwc_gkyxc_gnhwk_i8_oddc_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_f16_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_f16_1x1p0_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_f16_1x1s1p0_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_f16_oddc_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_i8_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_i8_1x1p0_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_i8_1x1s1p0_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_nhwgc_gkyxc_nhwgk_i8_oddc_instance.cpp
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_f16_instance_part1.cpp (V3 - unsupported)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_f16_instance_part2.cpp (V3 - unsupported)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_f16_instance_part3.cpp (V3 - unsupported)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_f16_instance_part4.cpp (V3 - unsupported)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_bf16_instance_part1.cpp (V3 - unsupported)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_bf16_instance_part2.cpp (V3 - unsupported)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_bf16_instance_part3.cpp (V3 - unsupported)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_nhwgc_gkyxc_nhwgk_bf16_instance_part4.cpp (V3 - unsupported)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_wave_transfer_nhwgc_gkyxc_nhwgk_f16_instance.cpp (V3 - unsupported)
- [ ] wmma/device_grouped_conv2d_fwd_wmma_cshufflev3_wave_transfer_nhwgc_gkyxc_nhwgk_bf16_instance.cpp (V3 - unsupported)
- [ ] wmma/large_tensor/device_grouped_conv2d_fwd_wmma_cshufflev3_large_tensor_nhwgc_gkyxc_nhwgk_f16_instance.cpp (V3 - unsupported)
- [ ] wmma/large_tensor/device_grouped_conv2d_fwd_wmma_cshufflev3_large_tensor_nhwgc_gkyxc_nhwgk_bf16_instance.cpp (V3 - unsupported)

### XDL Files (64)
- [ ] xdl/device_grouped_conv2d_fwd_xdl_gnhwc_gkyxc_gnhwk_bf16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_gnhwc_gkyxc_gnhwk_f16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_gnhwc_gkyxc_gnhwk_f32_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_16x16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_16x16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_16x16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_16x16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_int8_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_16x16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_16x16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_16x16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkyxc_ngkhw_bf16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkyxc_ngkhw_f16_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkyxc_ngkhw_f32_instance.cpp
- [ ] xdl/device_grouped_conv2d_fwd_xdl_ngchw_gkyxc_ngkhw_int8_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_comp_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_comp_2x_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_comp_part2_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_comp_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_comp_2x_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_comp_part2_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_comp_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_comp_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_int8_comp_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_comp_2x_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_comp_part2_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_comp_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_comp_2x_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_comp_part2_instance.cpp
- [ ] xdl/comp/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_comp_instance.cpp
- [ ] xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_bf16_instance.cpp
- [ ] xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_f16_instance.cpp
- [ ] xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_f32_instance.cpp
- [ ] xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_f32_tf32_instance.cpp
- [ ] xdl/large_tensor/device_grouped_conv2d_fwd_xdl_large_tensor_nhwgc_gkyxc_nhwgk_int8_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_mem_inter_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_mem_intra_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_bf16_direct_load_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_mem_inter_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_mem_intra_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f16_direct_load_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_mem_inter_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_mem_intra_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_mem_inter_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_nhwgc_gkyxc_nhwgk_f32_tf32_mem_intra_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_mem_inter_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_mem_intra_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_mem_inter_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f16_mem_intra_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_mem_inter_instance.cpp
- [ ] xdl/mem/device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_f32_mem_intra_instance.cpp
- [ ] xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_bf16_instance.cpp
- [ ] xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_f16_instance.cpp
- [ ] xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_f32_instance.cpp
- [ ] xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_f32_tf32_instance.cpp
- [ ] xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_nhwgc_gkyxc_nhwgk_int8_instance.cpp
- [ ] xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_ngchw_gkcyx_ngkhw_bf16_instance.cpp
- [ ] xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_ngchw_gkcyx_ngkhw_f16_instance.cpp
- [ ] xdl/merged_groups/device_grouped_conv2d_fwd_xdl_merged_groups_ngchw_gkcyx_ngkhw_f32_instance.cpp

## Summary

This plan outlines the conversion of 96 `.cpp` files from ComposableKernel to MIOpen's CK Builder framework. Each file converts calls from the old tuple-based `add_device_operation_instances` to the new constexpr array-based version. The conversion is mechanical but requires careful attention to:

1. Template parameter → function argument mapping
2. Layout and specialization enum conversions
3. NumDTensor determination from DsLayout
4. Proper handling of optional parameters
5. Namespace and include updates

The files should be converted in subdirectory batches, with DL files serving as the simplest starting point.
