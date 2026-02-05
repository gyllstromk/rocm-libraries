# CK Builder Struct Implementation Plan
## Grouped Convolution Forward Kernel Instance Data

**Target Audience**: Junior developer with senior developer oversight  
**Date**: February 5, 2026  
**Project**: MIOpen CK Builder Integration

---

## Executive Summary

This document provides a step-by-step plan to create new struct definitions for CK Builder to represent parameters for grouped convolution forward kernels. The goal is to migrate kernel instances from their current representation (tuples of template parameters) to CK Builder's modern C++20 structural non-type template parameter approach.

### Kernel Support Status

| # | Kernel Type | CK Builder Support | Action Required |
|---|-------------|-------------------|-----------------|
| 1 | `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle` | ✅ Supported | Create structs (reference: `xdl.hpp`) |
| 2 | `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle_V3` | ✅ Supported | Create structs (reference: `xdl_v3.hpp`) |
| 3 | `DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor` | ✅ Supported | Create structs |
| 4 | `DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3` | ❌ **NOT SUPPORTED** | Flag for future work |
| 5 | `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor` | ❌ **NOT SUPPORTED** | Flag for future work |
| 6 | `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle` | ✅ Supported | Create structs |
| 7 | `DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK` | ✅ Supported | Create structs |

---

## Background

### What is CK Builder?

CK Builder is an experimental feature in Composable Kernel that provides a high-level interface for constructing kernel operations using modern C++20 features:
- **POD structs as non-type template parameters**: Instead of long lists of template parameters
- **Concepts and constraints**: For compile-time validation
- **Designated initializers**: For clear, readable struct construction

### Migration Pattern

**Old approach** (CK library):
```cpp
std::tuple<
    DeviceKernel<NDim, Layout1, Layout2, ..., DataType1, DataType2, ..., 
                 BlockSize, MPerBlock, NPerBlock, ...>,
    // More instances...
>
```

**New approach** (CK Builder):
```cpp
constexpr std::array instances = {
    DeviceKernel(spatial_dim, layouts..., data_types..., block_params...),
    // More instances...
};

Note that the helper function should have the same name as the kernel it's designed to create.
```

---

## Prerequisites

### Required Knowledge
- C++20 features (concepts, constexpr, designated initializers)
- Understanding of convolution operations
- Familiarity with template metaprogramming
- Basic understanding of GPU kernel parameters

### Required Files to Review
1. **Existing examples**:
   - `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl.hpp`
   - `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_v3.hpp`

2. **CK Builder documentation**:
   - `/home/AMD/dahawkin/work/ck_study/composable_kernel/experimental/builder/README.md`
   - `/home/AMD/dahawkin/work/ck_study/composable_kernel/experimental/builder/include/ck_tile/builder/README.md`

3. **MIOpen CK Builder integration documentation**
   - `/home/AMD/dahawkin/work/ck_study/rocm-libraries/projects/miopen/src/kernels/ck_builder/include/miopen/ck_builder/instance_data/README.md`

4. **Factory implementations**:
   - `conv_fwd_xdl_factory.hpp` - For XDL kernels
   - `conv_fwd_v3_factory.hpp` - For XDL V3 kernels
   - `conv_fwd_large_tensor_factory.hpp` - For large tensor kernels
   - `conv_fwd_wmma_factory.hpp` - For WMMA kernels
   - `conv_fwd_dl_factory.hpp` - For DL kernels

5. **Concepts and constraints**:
   - `conv_algorithm_concepts.hpp` - Algorithm descriptor concepts
   - `conv_signature_concepts.hpp` - Signature descriptor concepts

---

## Common Structure Pattern

All kernel instance files follow this pattern:

### 1. Signature Struct
Describes the problem signature (what operation to perform):
```cpp
struct SomeSignature {
    int spatial_dim;                    // 1D, 2D, or 3D convolution
    ckb::ConvDirection direction;       // FORWARD, BACKWARD_DATA, BACKWARD_WEIGHT
    TensorDescriptor input;             // Input tensor config
    TensorDescriptor weight;            // Weight tensor config
    TensorDescriptor output;            // Output tensor config
    ckb::DataType data_type;            // Primary data type
    ckb::DataType accumulation_data_type; // Accumulation type
};
```

### 2. Algorithm Struct
Describes how to execute the operation (algorithm parameters):
```cpp
struct SomeAlgorithm {
    struct ThreadBlock { ... } thread_block;
    struct GridwiseGemm { ... } gridwise_gemm;
    struct TransferABC { ... } transfer;
    // Specializations and tuning parameters
    ConvSpecial fwd_specialization;
    GemmSpecial gemm_specialization;
    std::size_t num_gemm_k_prefetch_stages;
    // ... more fields specific to algorithm type
};
```

### 3. Instance Struct
Combines signature and algorithm:
```cpp
struct SomeInstance {
    SomeSignature signature;
    SomeAlgorithm algorithm;
};
```

### 4. Helper Function
Converts old template parameters to new struct format:
```cpp
template<std::size_t NumDTensor>
constexpr SomeInstance DeviceSomeKernel(
    // Parameters matching old template parameter order
    std::size_t spatial_dim,
    ckb::TensorLayout input_layout,
    // ... all other parameters
) {
    return SomeInstance{
        .signature = { /* ... */ },
        .algorithm = { /* ... */ }
    };
}
```

---

## Implementation Tasks

### Task 1: Create Large Tensor XDL Structs
**File**: `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_large_tensor.hpp`

**Kernel**: `DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor`

**Factory Reference**: `conv_fwd_large_tensor_factory.hpp`

**Concept to Satisfy**: `factory::LargeTensorAlgorithm`

#### Steps:

1. **Create the file header**:
   ```cpp
   // Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
   // SPDX-License-Identifier: MIT
   
   #pragma once
   
   #include "xdl.hpp"  // Reuse XdlSignature
   
   namespace miopen {
   namespace conv {
   namespace ck_builder {
   namespace instance {
   namespace ckb = ck_tile::builder;
   ```

2. **Define the algorithm struct**:
   - Start with `XdlAlgorithm` as a base (from `xdl.hpp`)
   - Add the `specialization` field:
     ```cpp
     struct XdlLargeTensorAlgorithm {
         // Include all fields from XdlAlgorithm
         struct ThreadBlock { ... } thread_block;
         struct GridwiseGemm { ... } gridwise_gemm;
         struct TransferABC { ... } transfer;
         ConvSpecial fwd_specialization;
         GemmSpecial gemm_specialization;
         std::size_t num_gemm_k_prefetch_stages;
         std::size_t num_conv_groups_to_merge;
         PipeSched loop_scheduler;
         
         // Large tensor specific field
         ConvAlgorithmSpecialization specialization = 
             ConvAlgorithmSpecialization::LARGE_TENSOR;
     };
     
     static_assert(ckb::factory::LargeTensorAlgorithm<XdlLargeTensorAlgorithm>);
     ```

3. **Define the instance struct**:
   ```cpp
   struct XdlLargeTensorInstance {
       XdlSignature signature;  // Reuse from xdl.hpp
       XdlLargeTensorAlgorithm algorithm;
   };
   ```

4. **Create the helper function**:
   - Review the factory to understand parameter mapping
   - The factory shows it uses the same parameters as regular XDL
   - Create function signature matching `DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor` template parameters
   - Map parameters to struct fields (similar to `xdl.hpp` but with specialization field set)

5. **Verify concept satisfaction**:
   - Add `static_assert` to verify the algorithm satisfies `factory::LargeTensorAlgorithm`
   - Check that all required fields are present

#### Key Differences from Regular XDL:
- Uses `DeviceGroupedConvFwdMultipleD` (not `MultipleABD`) - note the "D" vs "ABD"
- Has `specialization` field set to `LARGE_TENSOR`
- Optimized for large tensor dimensions
- Does NOT have `num_conv_groups_to_merge` parameter in the factory (check factory carefully)

---

### Task 2: Create WMMA Structs
**File**: `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/wmma.hpp`

**Kernel**: `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle`

**Factory Reference**: `conv_fwd_wmma_factory.hpp`

**Concept to Satisfy**: `factory::FwdWmmaAlgorithm`

#### Steps:

1. **Create the file header** (similar to Task 1)

2. **Define WmmaAlgorithm struct**:
   ```cpp
   struct WmmaAlgorithm {
       using ConvSpecial = ckb::ConvSpecialization;
       using GemmSpecial = ckb::GemmSpecialization;
       using PipeSched   = ckb::PipelineScheduler;
       
       struct ThreadBlock {
           std::size_t block_size;
           struct TileSize {
               std::size_t m;
               std::size_t n;
               std::size_t k;
           } tile_size;
       } thread_block;
       
       static_assert(ckb::ThreadBlockDescriptor<ThreadBlock>);
       
       struct GridwiseGemm {
           std::size_t k1;  // Note: WMMA uses k1, not ak1/bk1
           struct WmmaParams {
               std::size_t m_per_wmma      = 16;
               std::size_t n_per_wmma      = 16;
               std::size_t m_wmma_per_wave = 4;
               std::size_t n_wmma_per_wave = 1;
           } wmma_params;  // Note: wmma_params, not xdl_params
           static_assert(ckb::GridwiseWmmaGemmDescriptor<WmmaParams>);
       } gridwise_gemm;
       
       static_assert(ckb::SpecifiesGridwiseWmmaGemm<GridwiseGemm>);
       
       // Transfer structures (similar to XDL)
       struct TransferABC {
           struct TransferAB {
               struct BlockTransfer { ... } block_transfer;
               struct LdsTransfer { ... } lds_transfer;
               struct BlockTransferAccessOrder { ... } thread_cluster_arrange_order;
               struct SrcAccessOrder { ... } src_access_order;
           };
           TransferAB a;
           TransferAB b;
           struct TransferC { ... } c;
       } transfer;
       
       ConvSpecial fwd_specialization;
       GemmSpecial gemm_specialization;
       std::size_t num_gemm_k_prefetch_stages;
       PipeSched loop_scheduler;
       ckb::PipelineVersion pipeline_version;  // WMMA-specific
   };
   
   static_assert(ckb::factory::FwdWmmaAlgorithm<WmmaAlgorithm>);
   ```

3. **Define signature and instance structs**:
   ```cpp
   struct WmmaSignature {
       // Same structure as XdlSignature
       int spatial_dim;
       ckb::ConvDirection direction;
       TensorDescriptor input;
       TensorDescriptor weight;
       TensorDescriptor output;
       ckb::DataType data_type;
       ckb::DataType accumulation_data_type;
   };
   
   struct WmmaInstance {
       WmmaSignature signature;
       WmmaAlgorithm algorithm;
   };
   ```

4. **Create helper function**:
   - Review `DeviceGroupedConvFwdMultipleD_Wmma_CShuffle` template parameters
   - Note: Uses `MultipleD` not `MultipleABD`
   - Map parameters focusing on WMMA-specific fields (k1, wmma_params, pipeline_version)

#### Key Differences from XDL:
- Uses `GridwiseWmmaGemmDescriptor` instead of `GridwiseXdlGemmDescriptor`
- Has `k1` instead of `ak1`/`bk1`
- Has `wmma_params` instead of `xdl_params`
- Has `pipeline_version` field
- Different concept: `FwdWmmaAlgorithm` instead of `FwdXdlAlgorithm`

---

### Task 3: Create DL (Direct Lowering) Structs
**File**: `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/dl.hpp`

**Kernel**: `DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK`

**Factory Reference**: `conv_fwd_dl_factory.hpp`

**Concept to Satisfy**: `factory::FwdDlAlgorithm`

#### Steps:

1. **Create the file header** (similar to previous tasks)

2. **Define DlAlgorithm struct**:
   ```cpp
   struct DlAlgorithm {
       using ConvSpecial = ckb::ConvSpecialization;
       using GemmSpecial = ckb::GemmSpecialization;
       
       struct ThreadBlock {
           std::size_t block_size;
           struct TileSize {
               std::size_t m;
               std::size_t n;
               std::size_t k;
           } tile_size;
       } thread_block;
       
       static_assert(ckb::ThreadBlockDescriptor<ThreadBlock>);
       
       // DL-specific thread configuration
       struct ThreadConfig {
           std::size_t k0_per_block;
           std::size_t k1;
           std::size_t m1_per_thread;
           std::size_t n1_per_thread;
           std::size_t k_per_thread;
       } thread_config;
       
       static_assert(ckb::DlThreadConfigDescriptor<ThreadConfig>);
       
       // DL-specific thread cluster
       struct ThreadCluster {
           std::array<std::size_t, 2> m1_xs;
           std::array<std::size_t, 2> n1_xs;
       } thread_cluster;
       
       static_assert(ckb::DlThreadClusterDescriptor<ThreadCluster>);
       
       // DL-specific transfer structures
       struct TransferABC {
           struct DlBlockTransferA {
               std::array<std::size_t, 4> thread_slice_lengths;
               std::array<std::size_t, 4> thread_cluster_lengths;
               std::array<std::size_t, 4> thread_cluster_arrange_order;
               std::array<std::size_t, 4> src_access_order;
               std::array<std::size_t, 4> src_vector_tensor_lengths;
               std::array<std::size_t, 4> src_vector_tensor_contiguous_dim_order;
               std::array<std::size_t, 4> dst_vector_tensor_lengths;
           } a;
           
           static_assert(ckb::DlBlockTransferDescriptor4D<DlBlockTransferA>);
           
           struct DlBlockTransferB {
               // Same structure as A
           } b;
           
           static_assert(ckb::DlBlockTransferDescriptor4D<DlBlockTransferB>);
           
           struct DlEpilogue {
               std::array<std::size_t, 6> src_dst_access_order;
               std::size_t src_dst_vector_dim;
               std::size_t dst_scalar_per_vector;
           } c;
           
           static_assert(ckb::DlEpilogueDescriptor<DlEpilogue>);
       } transfer;
       
       ConvSpecial fwd_specialization;
       GemmSpecial gemm_specialization;
   };
   
   static_assert(ckb::factory::FwdDlAlgorithm<DlAlgorithm>);
   ```

3. **Define signature and instance structs** (similar to previous tasks)

4. **Create helper function**:
   - Review `DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK` template parameters
   - Note the very different parameter structure for DL kernels
   - Map DL-specific parameters (thread config, thread cluster, block transfers)

#### Key Differences from XDL/WMMA:
- No gridwise GEMM parameters
- Has DL-specific `ThreadConfig` and `ThreadCluster`
- Block transfers use 4D descriptors (K0_M0_M1_K1 format)
- Epilogue uses 6D access order
- Different concept: `FwdDlAlgorithm`
- Only supports 2D convolutions with specific layouts (NHWC/KYXC/NHWK)

---

### Task 4: Document Unsupported Kernels

**File**: `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/UNSUPPORTED.md`

Create a document listing kernels that cannot be migrated yet:

```markdown
# Unsupported CK Builder Kernels

The following grouped convolution forward kernels do not have CK Builder factory support and cannot be migrated at this time:

## 1. DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3

**Status**: No factory implementation found

**Description**: WMMA V3 implementation with advanced memory and compute optimizations

**Variants**:
- Standard instances (part1, part2, part3, part4)
- Wave transfer instances
- Memory-optimized instances (mem_inter, mem_intra)
- Scale operation instances
- Mixed precision instances (F8/BF8 combinations)

**Required Factory Concept**: Would need `FwdWmmaV3Algorithm` concept (does not exist)

**Recommendation**: Wait for CK Builder team to implement WMMA V3 factory support

---

## 2. DeviceGroupedConvFwdMultipleD_Wmma_CShuffle_V3_Large_Tensor

**Status**: No factory implementation found

**Description**: WMMA V3 implementation optimized for large tensor operations

**Variants**:
- Multiple block size configurations (64, 128, 256)

**Required Factory Concept**: Would need `FwdWmmaV3LargeTensorAlgorithm` concept (does not exist)

**Recommendation**: Wait for CK Builder team to implement WMMA V3 large tensor factory support

---

## Next Steps

1. Monitor CK Builder development for WMMA V3 support
2. When factories are added, create corresponding structs following the patterns in this implementation plan
3. Update this document when support becomes available
```

---

## Testing Strategy

### 1. Compilation Tests
For each new struct file, verify it compiles:
```bash
cd /home/AMD/dahawkin/work/ck_study/composable_kernel
mkdir -p build && cd build
ninja -j$(nproc) miopen_gtest
```

### 2. Concept Verification
Each algorithm struct must satisfy its corresponding concept. Add static assertions:
```cpp
static_assert(ckb::factory::LargeTensorAlgorithm<XdlLargeTensorAlgorithm>);
static_assert(ckb::factory::FwdWmmaAlgorithm<WmmaAlgorithm>);
static_assert(ckb::factory::FwdDlAlgorithm<DlAlgorithm>);
```

### 3. Factory Instantiation Tests
Verify that the factory can instantiate kernels with your structs:
```cpp
// Example test
constexpr auto test_instance = DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor(
    /* parameters */
);
using Factory = ckb::factory::ConvFwdLargeTensorFactory<
    test_instance.signature,
    test_instance.algorithm,
    "test"
>;
using Instance = typename Factory::Instance;
// Should compile without errors
```

### 4. Parameter Mapping Verification
Create a checklist for each helper function to ensure all template parameters are mapped:
- [ ] Spatial dimension
- [ ] All layouts (input, weight, output, Ds)
- [ ] All data types (input, weight, accumulation, output, Ds, compute types)
- [ ] Specializations (conv, gemm)
- [ ] Block dimensions (block_size, m_per_block, n_per_block, k_per_block)
- [ ] GEMM parameters (ak1/bk1 or k1, XDL/WMMA params)
- [ ] Transfer parameters (A, B, C)
- [ ] Pipeline parameters (prefetch stages, scheduler, version)
- [ ] Optimization parameters (groups to merge, etc.)

---

## Common Pitfalls and Solutions

### Pitfall 1: Incorrect Concept Satisfaction
**Problem**: Algorithm struct doesn't satisfy the required concept

**Solution**: 
- Carefully review the concept definition in `conv_algorithm_concepts.hpp`
- Ensure all required fields are present with correct types
- Check field names match exactly (e.g., `fwd_specialization` not `conv_specialization`)

### Pitfall 2: Parameter Order Mismatch
**Problem**: Helper function parameters don't match original template parameter order

**Solution**:
- Review the original kernel class template parameters in CK library
- Create a side-by-side comparison table
- Follow the exact order to maintain compatibility

### Pitfall 3: Missing Static Assertions
**Problem**: Nested structs don't have concept verification

**Solution**:
- Add `static_assert` after each nested struct definition
- Verify against the appropriate descriptor concept
- Example: `static_assert(ckb::ThreadBlockDescriptor<ThreadBlock>);`

### Pitfall 4: Incorrect Array Sizes
**Problem**: Arrays have wrong dimensions (e.g., 3 vs 4 elements)

**Solution**:
- Check the factory to see what sequence type is expected
- DL kernels often use 4D or 5D arrays
- XDL/WMMA typically use 3D arrays for thread clusters

### Pitfall 5: Reusing Wrong Base Struct
**Problem**: Trying to reuse XDL structs for WMMA or vice versa

**Solution**:
- Each kernel type has different requirements
- Create separate structs even if they look similar
- Only reuse when the factory explicitly shows it's compatible

---

## File Organization

```
src/kernels/ck_builder/include/miopen/ck_builder/instance_data/
├── README.md                    # Existing documentation
├── xdl.hpp                      # Existing - XDL kernels
├── xdl_v3.hpp                   # Existing - XDL V3 kernels
├── xdl_large_tensor.hpp         # NEW - Task 1
├── wmma.hpp                     # NEW - Task 2
├── dl.hpp                       # NEW - Task 3
└── UNSUPPORTED.md               # NEW - Task 4
```

---

## Validation Checklist

Before considering a task complete, verify:

- [ ] File compiles without errors
- [ ] All static assertions pass
- [ ] Concept satisfaction verified
- [ ] Helper function parameter order matches original kernel
- [ ] All template parameters are mapped to struct fields
- [ ] Code follows existing style (formatting, naming conventions)
- [ ] Comments explain non-obvious mappings
- [ ] Factory can instantiate with the new structs
- [ ] No warnings from compiler
- [ ] Peer review completed

---

## References

### CK Builder Documentation
- Main README: `/home/AMD/dahawkin/work/ck_study/composable_kernel/experimental/builder/README.md`
- Builder concepts: `conv_algorithm_concepts.hpp`
- Factory implementations: `factory/` directory

### Existing Examples
- XDL example: `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl.hpp`
- XDL V3 example: `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_v3.hpp`

### Original Kernel Definitions
- CK library instances: `/home/AMD/dahawkin/work/ck_study/composable_kernel/library/include/ck/library/tensor_operation_instance/gpu/grouped_convolution_forward.hpp`

---

## Support and Questions

When encountering issues:

1. **Check existing examples**: Review `xdl.hpp` and `xdl_v3.hpp` for similar patterns
2. **Review factory code**: The factory shows exactly what fields are needed
3. **Check concepts**: Concept definitions show required struct structure
4. **Consult senior developer**: For architectural decisions or unclear mappings
5. **Test incrementally**: Build and test after each major struct addition

---

## Appendix A: Template Parameter Mapping Example

Example for `DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor`:

| Template Parameter Position | Parameter Name | Struct Location |
|----------------------------|----------------|-----------------|
| 1 | `NDimSpatial` | `signature.spatial_dim` |
| 2 | `InLayout` | `signature.input.config.layout` |
| 3 | `WeiLayout` | `signature.weight.config.layout` |
| 4 | `DsLayout` | (array parameter, special handling) |
| 5 | `OutLayout` | `signature.output.config.layout` |
| 6 | `InDataType` | `signature.input.config.data_type` |
| 7 | `WeiDataType` | `signature.weight.config.data_type` |
| 8 | `AccDataType` | `signature.accumulation_data_type` |
| ... | ... | ... |
| 17 | `NumGemmKPrefetchStage` | `algorithm.num_gemm_k_prefetch_stages` |
| 18 | `BlockSize` | `algorithm.thread_block.block_size` |
| 19 | `MPerBlock` | `algorithm.thread_block.tile_size.m` |
| 20 | `NPerBlock` | `algorithm.thread_block.tile_size.n` |
| 21 | `KPerBlock` | `algorithm.thread_block.tile_size.k` |
| ... | ... | ... |

---

## Appendix B: Concept Hierarchy

```
ConvAlgorithmDescriptor (base)
├── FwdXdlAlgorithmBase
│   ├── FwdXdlAlgorithm (generic)
│   └── LargeTensorAlgorithm (specialized)
├── FwdXdlV3Algorithm
├── FwdWmmaAlgorithm
└── FwdDlAlgorithm
```

Each concept builds on previous requirements and adds specific constraints.

---

## Appendix C: Quick Reference - Struct Field Names

### Common Fields (Most Algorithms)
- `thread_block.block_size`
- `thread_block.tile_size.{m,n,k}`
- `fwd_specialization` or `bwd_weight_specialization`
- `gemm_specialization`
- `transfer.a.block_transfer`
- `transfer.b.block_transfer`
- `transfer.c.thread_cluster_dims`

### XDL-Specific
- `gridwise_gemm.ak1`
- `gridwise_gemm.bk1`
- `gridwise_gemm.xdl_params.{m_per_xdl, n_per_xdl, m_xdl_per_wave, n_xdl_per_wave}`
- `num_gemm_k_prefetch_stages`
- `loop_scheduler`

### XDL V3-Specific (in addition to XDL)
- `block_gemm_pipeline.scheduler`
- `block_gemm_pipeline.pipeline_version`
- `direct_load`

### WMMA-Specific
- `gridwise_gemm.k1` (not ak1/bk1)
- `gridwise_gemm.wmma_params` (not xdl_params)
- `pipeline_version`

### DL-Specific
- `thread_config.{k0_per_block, k1, m1_per_thread, n1_per_thread, k_per_thread}`
- `thread_cluster.{m1_xs, n1_xs}`
- `transfer.a.{thread_slice_lengths, thread_cluster_lengths, ...}` (4D arrays)

---

**End of Implementation Plan**
