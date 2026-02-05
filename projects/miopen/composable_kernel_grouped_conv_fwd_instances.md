# Composable Kernel - Grouped Convolution Forward Concrete Kernel Instances

This document lists all concrete kernel instances (Device* classes) referenced by the `add_*` functions in:
`/home/AMD/dahawkin/work/ck_study/composable_kernel/library/include/ck/library/tensor_operation_instance/gpu/grouped_convolution_forward.hpp`

## Complete List of Concrete Kernel Classes

### 1. DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle

**Implementation Header**: `ck/tensor_operation/gpu/device/impl/device_grouped_conv_fwd_multiple_abd_xdl_cshuffle.hpp`

**Instance Definition File**: `device_grouped_conv_fwd_xdl_instance.hpp`

**Description**: Standard XDL (Matrix Core) based implementation for grouped convolution forward operations.

**Supported Configurations**:
- **Data Types**: F16, BF16, F32, TF32, INT8, F8, BF8
- **Spatial Dimensions**: 1D, 2D, 3D
- **Layouts**: 
  - 1D: GNWC/GKXC/GNWK
  - 2D: GNHWC/GKYXC/GNHWK, NHWGC/GKYXC/NHWGK, NGCHW/GKYXC/NGKHW
  - 3D: GNDHWC/GKZYXC/GNDHWK, NDHWGC/GKZYXC/NDHWGK, NGCDHW/GKCZYX/NGKDHW

**Variants**:
- Generic instances
- 16x16 instances (optimized for 16x16 WMMA operations)
- NCHW layout instances
- Mixed precision instances (F8 compute types)

---

### 2. DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle_V3

**Implementation Header**: `ck/tensor_operation/gpu/device/impl/device_grouped_conv_fwd_multiple_abd_xdl_cshuffle_v3.hpp`

**Instance Definition Files**: 
- `device_grouped_conv_fwd_xdl_mem_instance.hpp`
- `device_grouped_conv_fwd_xdl_comp_instance.hpp`

**Description**: XDL V3 (newer Matrix Core) based implementation with advanced memory and compute optimizations.

**Supported Configurations**:
- **Data Types**: F16, BF16, F32, TF32, INT8
- **Spatial Dimensions**: 2D, 3D
- **Layouts**: NHWGC/GKYXC/NHWGK, NDHWGC/GKZYXC/NDHWGK, NGCHW/GKCYX/NGKHW, NGCDHW/GKCZYX/NGKDHW

**Variants**:
- **Memory-optimized**:
  - `mem_inter` - Inter-wave memory optimization
  - `mem_intra` - Intra-wave memory optimization
- **Compute-optimized**:
  - `comp` - Compute-friendly instances
  - `comp_2x` - Double-rate MFMA instances (for gfx950)
  - `comp_part2` - Additional compute instances (not working on gfx950)
- **Direct load** instances
- **Pipeline versions**: v1, v3, v4, v5
- **Pipeline schedulers**: Intrawave, Interwave

---

### 3. DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor

**Implementation Header**: `ck/tensor_operation/gpu/device/impl/device_grouped_conv_fwd_multiple_d_xdl_large_tensor_cshuffle.hpp`

**Instance Definition File**: `device_grouped_conv_fwd_xdl_large_tensor_instance.hpp`

**Description**: XDL-based implementation optimized for large tensor operations.

**Supported Configurations**:
- **Data Types**: F16, BF16, F32, TF32, INT8
- **Spatial Dimensions**: 2D, 3D
- **Layouts**: NHWGC/GKYXC/NHWGK, NDHWGC/GKZYXC/NDHWGK, NGCHW/GKCYX/NGKHW, NGCDHW/GKCZYX/NGKDHW

**Key Features**:
- Optimized for large tensor dimensions
- Supports both standard and TF32 compute types

---

### 4. DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3

**Implementation Header**: `ck/tensor_operation/gpu/device/impl/device_grouped_conv_fwd_multiple_abd_wmma_cshuffle_v3.hpp`

**Instance Definition Files**:
- `device_grouped_conv_fwd_wmma_cshufflev3_instance.hpp`
- `device_grouped_conv_fwd_wmma_cshufflev3_outelementop_instance.hpp`
- `device_grouped_conv_fwd_wmma_cshufflev3_scale_instance.hpp`
- `device_grouped_conv_fwd_mem_inter_wmma_cshufflev3_instance.hpp`
- `device_grouped_conv_fwd_mem_intra_wmma_cshufflev3_instance.hpp`
- `device_grouped_conv_fwd_wmma_cshufflev3_wave_transfer_instance.hpp`

**Description**: WMMA (Wave Matrix Multiply Accumulate) V3 implementation.

**Supported Configurations**:
- **Data Types**: F16, BF16, F8, BF8
- **Spatial Dimensions**: 2D, 3D
- **Layouts**: NHWGC/GKYXC/NHWGK, NDHWGC/GKZYXC/NDHWGK

**Variants**:
- Standard instances (part1, part2, part3, part4)
- Wave transfer instances
- Memory-optimized instances (mem_inter, mem_intra)
- Scale operation instances
- Mixed precision instances (F8/BF8 combinations)

**Pipeline Features**:
- Pipeline schedulers: Intrawave, Interwave
- Pipeline versions: v1, v3, v4, v5
- Support for various output element operations

---

### 5. DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor

**Implementation Header**: `ck/tensor_operation/gpu/device/impl/device_grouped_conv_fwd_multiple_d_wmma_cshuffle_v3_large_tensor.hpp`

**Instance Definition File**: `device_grouped_conv_fwd_wmma_cshufflev3_large_tensor_instance.hpp`

**Description**: WMMA V3 implementation optimized for large tensor operations.

**Supported Configurations**:
- **Data Types**: F16, BF16
- **Spatial Dimensions**: 2D, 3D
- **Layouts**: NHWGC/GKYXC/NHWGK, NDHWGC/GKZYXC/NDHWGK

**Key Features**:
- Optimized for large tensor dimensions
- Multiple block size configurations (64, 128, 256)

---

### 6. DeviceGroupedConvFwdMultipleD_Wmma_CShuffle

**Implementation Header**: `ck/tensor_operation/gpu/device/impl/device_grouped_conv_fwd_multiple_d_wmma_cshuffle.hpp`

**Instance Definition File**: `device_grouped_conv_fwd_wmma_instance.hpp`

**Description**: Older WMMA implementation (enabled when CK_USE_WMMA_OLD is defined).

**Supported Configurations**:
- **Data Types**: F16, INT8
- **Spatial Dimensions**: 2D, 3D
- **Layouts**: GNHWC/GKYXC/GNHWK, NHWGC/GKYXC/NHWGK, GNDHWC/GKZYXC/GNDHWK, NDHWGC/GKZYXC/NDHWGK

**Specializations**:
- Default convolution
- Filter 1x1 Pad 0
- Filter 1x1 Stride 1 Pad 0
- Odd C (odd channel count)

**Block Sizes**: 32, 64, 128, 256

---

### 7. DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK

**Implementation Header**: `ck/tensor_operation/gpu/device/impl/device_grouped_conv_fwd_dl_multiple_d_nhwc_kyxc_nhwk.hpp`

**Instance Definition File**: `device_grouped_conv_fwd_dl_instance.hpp`

**Description**: DL (Direct Lowering) based implementation for grouped convolution forward operations.

**Supported Configurations**:
- **Data Types**: F16, F32
- **Spatial Dimensions**: 2D
- **Layouts**: GNHWC/GKYXC/GNHWK, NHWGC/GKYXC/NHWGK (for DL kernels)

**Key Features**:
- Specialized for NHWC/KYXC/NHWK layout patterns
- Generic instances with various block configurations

---

## Summary

**Total Concrete Kernel Classes**: 7

These kernel classes are instantiated with hundreds of different template parameter combinations to support:
- Multiple data types (F8, BF8, F16, BF16, F32, TF32, INT8)
- Various tensor layouts (NHWC, NCHW, and their variants)
- Different spatial dimensions (1D, 2D, 3D convolutions)
- Multiple optimization strategies (compute-friendly, memory-friendly, large tensor)
- Various block sizes and tile configurations
- Different pipeline scheduling strategies

All instances are conditionally compiled based on preprocessor flags like `CK_ENABLE_FP16`, `CK_ENABLE_BF16`, `CK_ENABLE_FP32`, `CK_ENABLE_INT8`, `CK_ENABLE_FP8`, `CK_ENABLE_BF8`, `CK_ENABLE_TF32`, `CK_USE_XDL`, `CK_USE_WMMA`, and `DL_KERNELS`.
