# Elementwise Operations Implementation Plan for CK Builder

## Overview

This document provides a detailed implementation plan for adding elementwise operation support to the CK Builder instance data structures in MIOpen. The structs currently accept elementwise operation parameters but do not store them in the appropriate fields.

## Problem Statement

The instance data helper functions in the following files accept elementwise operation parameters (positions 10-14 in their parameter lists) but these parameters are not stored in the corresponding algorithm structs:

- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl.hpp`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_v3.hpp`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/dl.hpp`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_large_tensor.hpp` (parameters not even in signature!)
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/wmma.hpp` (if applicable)

### Legacy CK Behavior

The legacy CK library uses three elementwise operations:
1. **Input elementwise operation** (A tensor) - typically `PassThrough`
2. **Weight elementwise operation** (B tensor) - typically `PassThrough`
3. **Output/CDE elementwise operation** (C/D/E tensors) - varies (e.g., `OutElementOp`, `CDEElementOp`)

## Implementation Plan

This plan is designed to be implementable by a junior or intermediate developer with oversight from a senior developer.

---

## Phase 1: Add Elementwise Operation Fields to Structs

### Task 1.1: Define Elementwise Operation Type

**Objective:** Identify the correct type for elementwise operations in CK Builder.

**Steps:**
1. Locate the CK Builder types header file (likely at `ck_tile/builder/types.hpp` in the composablekernel project)
2. Search for elementwise operation enum or type definitions
3. Document the available elementwise operation values (e.g., `PASSTHROUGH`, `RELU`, `ADD`, etc.)
4. Determine the correct namespace and type name (likely `ckb::ElementwiseOp` or similar)

**Expected Output:**
- Documentation of the elementwise operation type
- List of available operation values
- Example usage

**Senior Review Checkpoint:** Verify the correct type has been identified before proceeding.

---

### Task 1.2: Add Elementwise Fields to Algorithm Structs

**Objective:** Add elementwise operation fields to all algorithm structs.

**Files to Modify:**
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl.hpp` - `XdlAlgorithm`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_v3.hpp` - `XdlV3Algorithm`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/dl.hpp` - `DlAlgorithm`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_large_tensor.hpp` - `XdlLargeTensorAlgorithm`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/wmma.hpp` - `WmmaAlgorithm` (if it exists)

**Implementation:**

Add the following struct to each algorithm struct (placement: near specializations or at the end before static_asserts):

```cpp
struct ElementwiseOps
{
    ckb::ElementwiseOp input_op;   // A elementwise operation
    ckb::ElementwiseOp weight_op;  // B elementwise operation  
    ckb::ElementwiseOp output_op;  // CDE elementwise operation
} elementwise_ops;
```

**Example for `XdlAlgorithm` in `xdl.hpp`:**

```cpp
struct XdlAlgorithm
{
    // ... existing fields ...
    
    ConvSpecial fwd_specialization;
    GemmSpecial gemm_specialization;

    std::size_t num_gemm_k_prefetch_stages;
    std::size_t num_conv_groups_to_merge;
    PipeSched loop_scheduler;
    
    // NEW: Add elementwise operations
    struct ElementwiseOps
    {
        ckb::ElementwiseOp input_op;
        ckb::ElementwiseOp weight_op;
        ckb::ElementwiseOp output_op;
    } elementwise_ops;
};
```

**Senior Review Checkpoint:** Review struct changes for consistency across all files.

---

### Task 1.3: Verify Concepts Still Pass

**Objective:** Ensure the modified structs still satisfy CK Builder concepts.

**Steps:**
1. After adding the elementwise fields, attempt to compile the project
2. Check that all `static_assert` statements still pass
3. If compilation fails:
   - Review the CK Builder concept requirements
   - Consult CK Builder documentation or examples
   - Adjust field names or structure to match expected schema
   - May need to add additional static_asserts for the new fields

**Expected Outcome:**
- All existing `static_assert` statements pass
- No compilation errors related to concept violations

**Senior Review Checkpoint:** Verify concept compliance before proceeding to Phase 2.

---

## Phase 2: Update Helper Functions to Store Elementwise Operations

### Task 2.1: Add Parameters to Helper Function Signatures

**Objective:** Add three elementwise operation parameters to all helper functions.

**Files to Modify:**
- `xdl.hpp` - `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle`
- `xdl_v3.hpp` - `DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle_V3`
- `dl.hpp` - `DeviceGroupedConvFwdDlMultipleD_NHWC_KYXC_NHWK`
- `xdl_large_tensor.hpp` - `DeviceGroupedConvFwdMultipleD_Xdl_CShuffle_Large_Tensor` ⚠️ **CRITICAL**
- `wmma.hpp` - (if applicable)

**Parameter Names:**
- `input_elementwise_op` (type: `ckb::ElementwiseOp`)
- `weight_elementwise_op` (type: `ckb::ElementwiseOp`)
- `output_elementwise_op` (type: `ckb::ElementwiseOp`)

**Parameter Position:**
Insert after data type parameters, before specialization parameters.

**Example for `xdl.hpp`:**

```cpp
template<std::size_t NumDTensor>
constexpr XdlInstance DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle(
    // ... existing parameters ...
    ckb::DataType output_data_type,
    // 12-14. Elementwise operations
    ckb::ElementwiseOp input_elementwise_op,
    ckb::ElementwiseOp weight_elementwise_op,
    ckb::ElementwiseOp output_elementwise_op,
    // 15-16. Specializations (renumber from 12-13)
    ckb::ConvSpecialization conv_fwd_specialization,
    ckb::GemmSpecialization gemm_specialization,
    // ... rest of parameters ...
)
```

**⚠️ SPECIAL CASE: `xdl_large_tensor.hpp`**

This file currently does NOT have elementwise operation parameters in the function signature at all. You must:
1. Add the three parameters between `output_data_type` and `conv_fwd_specialization`
2. Update ALL subsequent parameter numbers in comments (increment by 3)
   - Current: 12-13 → New: 15-16 (specializations)
   - Current: 14 → New: 17 (num_gemm_k_prefetch_stage)
   - And so on...

**Senior Review Checkpoint:** Review parameter additions and comment updates.

---

### Task 2.2: Assign Parameters to Struct Fields

**Objective:** Store the elementwise operation parameters in the algorithm struct fields.

**Implementation:**

In the return statement of each helper function, add the elementwise_ops initialization:

```cpp
return XdlInstance{
    .signature = {
        // ... existing signature fields ...
    },
    .algorithm = {
        // ... existing algorithm fields ...
        .fwd_specialization         = conv_fwd_specialization,
        .gemm_specialization        = gemm_specialization,
        .num_gemm_k_prefetch_stages = num_gemm_k_prefetch_stage,
        .num_conv_groups_to_merge   = num_conv_groups_to_merge,
        .loop_scheduler             = loop_scheduler,
        // NEW: Add elementwise operations
        .elementwise_ops = {
            .input_op  = input_elementwise_op,
            .weight_op = weight_elementwise_op,
            .output_op = output_elementwise_op
        }
    }
};
```

**Apply to all helper functions in:**
- `xdl.hpp`
- `xdl_v3.hpp`
- `dl.hpp`
- `xdl_large_tensor.hpp`
- `wmma.hpp` (if applicable)

**Note:** For `xdl_v3.hpp`, the placement may differ slightly due to the `block_gemm_pipeline` field.

**Senior Review Checkpoint:** Verify correct field assignments in all files.

---

### Task 2.3: Update All Helper Functions and Comments

**Objective:** Ensure all helper functions are updated and comments are accurate.

**Steps:**
1. Update the comment that says "Elementwise operations (not stored...)" to remove "not stored" text
2. For `xdl_large_tensor.hpp`, renumber ALL parameter comments after the insertion point
3. Verify consistency across all files
4. Add documentation explaining what each elementwise operation does

**Example Comment Update:**

Before:
```cpp
// 12-14. Elementwise operations (not stored in XdlSignature/XdlAlgorithm currently)
```

After:
```cpp
// 12-14. Elementwise operations
// - input_elementwise_op: Operation applied to input tensor (A)
// - weight_elementwise_op: Operation applied to weight tensor (B)
// - output_elementwise_op: Operation applied to output tensor (CDE)
```

**Senior Review Checkpoint:** Final review of all changes in Phase 2.

---

## Phase 3: Update Static Tests

### Task 3.1: Update Existing Static Tests with Passthrough Ops

**Objective:** Update all existing static tests to include elementwise operation parameters.

**Files to Modify:**
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_xdl_f32.cpp`
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_xdl_v3_f32.cpp`
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_xdl_large_tensor_f32.cpp`
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_dl_f32.cpp`
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_wmma_f32.cpp`

**Implementation:**

Add three elementwise operation parameters to each test instance, using `PASSTHROUGH` to maintain existing behavior:

```cpp
[[maybe_unused]] constexpr auto grouped_conv_2d_fwd_xdl_v3_f32_instance_1 =
    DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle_V3<0>(
        // ... existing parameters ...
        ckb::DataType::FP32,               // output_data_type
        
        // NEW: Add elementwise operations
        ckb::ElementwiseOp::PASSTHROUGH,   // input_elementwise_op
        ckb::ElementwiseOp::PASSTHROUGH,   // weight_elementwise_op
        ckb::ElementwiseOp::PASSTHROUGH,   // output_elementwise_op
        
        // Specializations
        ckb::ConvSpecialization::DEFAULT,
        // ... rest of parameters ...
    );
```

**Note:** The exact enum value name may differ (e.g., `PASS_THROUGH`, `PassThrough`, etc.) - use the value identified in Task 1.1.

**Senior Review Checkpoint:** Verify all tests compile successfully.

---

### Task 3.2: Create New Test with Non-Passthrough Elementwise Ops

**Objective:** Create a test that uses actual elementwise operations to verify the builder accepts them.

**New File:** `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_xdl_v3_f32_with_relu.cpp`

**Implementation:**

```cpp
// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/ck_builder/instance_data/xdl_v3.hpp>
#include <array>

namespace miopen {
namespace conv {
namespace ck_builder {
namespace instance {

// Test instance with RELU output elementwise operation
// This verifies the builder accepts non-passthrough elementwise operations
[[maybe_unused]] constexpr auto grouped_conv_2d_fwd_xdl_v3_f32_with_relu =
    DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle_V3<0>(
        // ... copy parameters from existing test ...
        ckb::DataType::FP32,               // output_data_type
        
        // Elementwise operations - using RELU for output
        ckb::ElementwiseOp::PASSTHROUGH,   // input_elementwise_op
        ckb::ElementwiseOp::PASSTHROUGH,   // weight_elementwise_op
        ckb::ElementwiseOp::RELU,          // output_elementwise_op (NON-PASSTHROUGH)
        
        // ... rest of parameters ...
    );

// Verify the instance satisfies the concept
static_assert(ckb::factory::FwdXdlV3Algorithm<decltype(grouped_conv_2d_fwd_xdl_v3_f32_with_relu.algorithm)>);

} // namespace instance
} // namespace ck_builder
} // namespace conv
} // namespace miopen
```

**Note:** Use an appropriate elementwise operation based on what's available in CK Builder (identified in Task 1.1). If RELU is not available, use another non-passthrough operation.

**Senior Review Checkpoint:** Verify the test compiles and the concept is satisfied.

---

### Task 3.3: Add Test for Invalid Elementwise Combinations (If Applicable)

**Objective:** If the builder has constraints on elementwise operation combinations, create a test to verify they're enforced.

**Steps:**
1. Review CK Builder documentation for any constraints on elementwise operations
2. If constraints exist, create a test that intentionally violates them
3. Use `static_assert(!concept)` to verify the invalid combination is rejected at compile time

**Example (if applicable):**

```cpp
// Test that invalid elementwise combination is rejected
// This should fail to satisfy the concept
[[maybe_unused]] constexpr auto invalid_elementwise_combo =
    DeviceGroupedConvFwdMultipleABD_Xdl_CShuffle_V3<0>(
        // ... parameters ...
        ckb::ElementwiseOp::RELU,          // input (invalid for this position)
        ckb::ElementwiseOp::RELU,          // weight (invalid for this position)
        ckb::ElementwiseOp::PASSTHROUGH,   // output
        // ... rest ...
    );

// Verify this does NOT satisfy the concept
static_assert(!ckb::factory::FwdXdlV3Algorithm<decltype(invalid_elementwise_combo.algorithm)>,
              "Invalid elementwise combination should be rejected");
```

**Note:** Only create this test if there are actual constraints. If all combinations are valid, skip this task.

**Senior Review Checkpoint:** Verify constraint testing is appropriate and correct.

---

## Phase 4: Documentation and Validation

### Task 4.1: Update Comments and Documentation

**Objective:** Ensure all code is well-documented.

**Steps:**
1. Remove all "not stored in XdlSignature/XdlAlgorithm currently" comments
2. Add documentation for the new `ElementwiseOps` struct in each algorithm
3. Document the purpose of each elementwise operation parameter
4. Update any README files if necessary
5. Add comments explaining any constraints or valid combinations

**Example Documentation:**

```cpp
/// Elementwise operations applied during convolution
/// These operations are applied to tensors during the computation:
/// - input_op: Applied to input tensor (A) before GEMM
/// - weight_op: Applied to weight tensor (B) before GEMM
/// - output_op: Applied to output tensor (CDE) after GEMM (epilogue)
struct ElementwiseOps
{
    ckb::ElementwiseOp input_op;
    ckb::ElementwiseOp weight_op;
    ckb::ElementwiseOp output_op;
} elementwise_ops;
```

**Senior Review Checkpoint:** Review documentation for clarity and completeness.

---

### Task 4.2: Verify Compilation of All Tests

**Objective:** Ensure the entire project compiles successfully.

**Steps:**
1. Clean the build directory
2. Rebuild the project with all static tests
3. Verify no compilation errors
4. Verify all `static_assert` statements pass
5. Check for any warnings related to the changes

**Commands:**
```bash
# From the build directory
cmake --build . --target clean
cmake --build . --parallel
```

**Expected Outcome:**
- Clean compilation with no errors
- All static tests compile successfully
- No new warnings introduced

**Senior Review Checkpoint:** Review build output and verify success.

---

### Task 4.3: Senior Review at Each Checkpoint

**Objective:** Ensure quality and correctness throughout implementation.

**Review Points:**

1. **After Phase 1:**
   - Verify correct elementwise operation type identified
   - Review struct field additions for consistency
   - Confirm concept compliance

2. **After Phase 2:**
   - Review parameter additions to all helper functions
   - Verify correct field assignments
   - Check comment accuracy and completeness

3. **After Phase 3:**
   - Review test updates and new tests
   - Verify test coverage is adequate
   - Confirm all tests compile and pass

4. **After Phase 4:**
   - Final code review
   - Documentation review
   - Verify no regressions
   - Approve for integration

---

## Key Considerations

### 1. Type Discovery
The exact type for elementwise operations must be found in CK Builder's `types.hpp`. This is the critical first step that enables all subsequent work.

### 2. Builder Concepts
CK Builder uses C++20 concepts to validate structs. Any field additions must satisfy these concepts, which may have specific naming or structural requirements. If concepts fail, consult CK Builder documentation.

### 3. Backward Compatibility
Consider adding default parameter values to maintain backward compatibility:

```cpp
ckb::ElementwiseOp input_elementwise_op = ckb::ElementwiseOp::PASSTHROUGH,
ckb::ElementwiseOp weight_elementwise_op = ckb::ElementwiseOp::PASSTHROUGH,
ckb::ElementwiseOp output_elementwise_op = ckb::ElementwiseOp::PASSTHROUGH,
```

However, this may not be necessary if all call sites are updated in Phase 3.

### 4. Testing Strategy
- Start with passthrough operations (no-op) to ensure the plumbing works
- Then test with actual operations (e.g., RELU)
- Test invalid combinations if constraints exist

### 5. Multiple D Tensors
The `NumDTensor` template parameter suggests support for multiple auxiliary tensors. The current implementation assumes elementwise operations apply uniformly, but this may need refinement based on CK Builder requirements.

### 6. Special Case: xdl_large_tensor.hpp
This file requires extra attention because:
- Parameters must be ADDED to the signature (not just stored)
- All subsequent parameter numbers in comments must be updated
- More extensive testing is needed to ensure correctness

---

## Success Criteria

The implementation is complete when:

1. ✅ All algorithm structs have `elementwise_ops` fields
2. ✅ All helper functions accept and store elementwise operation parameters
3. ✅ All existing static tests compile with passthrough operations
4. ✅ New tests verify non-passthrough operations work
5. ✅ All `static_assert` concept checks pass
6. ✅ Documentation is complete and accurate
7. ✅ No compilation errors or warnings
8. ✅ Senior developer has reviewed and approved all changes

---

## Estimated Effort

- **Phase 1:** 2-4 hours (including type discovery and concept verification)
- **Phase 2:** 3-5 hours (careful parameter addition and field assignment)
- **Phase 3:** 2-3 hours (test updates and new test creation)
- **Phase 4:** 1-2 hours (documentation and final verification)

**Total:** 8-14 hours for a junior/intermediate developer with senior oversight

---

## Questions or Issues?

If you encounter any issues during implementation:

1. Check CK Builder documentation for concept requirements
2. Review existing CK library code for patterns
3. Consult with senior developer at designated checkpoints
4. Document any deviations from this plan with rationale

---

## Appendix: File Locations

### Instance Data Files
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl.hpp`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_v3.hpp`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/dl.hpp`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/xdl_large_tensor.hpp`
- `src/kernels/ck_builder/include/miopen/ck_builder/instance_data/wmma.hpp`

### Static Test Files
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_xdl_f32.cpp`
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_xdl_v3_f32.cpp`
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_xdl_large_tensor_f32.cpp`
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_dl_f32.cpp`
- `src/kernels/ck_builder/static_tests/grouped_conv_2d_fwd_wmma_f32.cpp`

### Reference Files

Read these reference files and all linked or referred to files.

- `src/kernels/ck_builder/include/miopen/ck_builder/shared.hpp`
- `src/kernels/ck_builder/README.md`
