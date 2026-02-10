// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/ck_builder/kernel_instantiation.hpp>
#include <miopen/ck_builder/factories/grouped_conv_fwd/device_grouped_conv_fwd_xdl_comp_instance.hpp>

namespace miopen {
namespace conv {
namespace ck_builder {
namespace instance {

using DeviceOp = ck::tensor_operation::device::BaseOperator;

// Compilation parameters for in[n, g, c, hi, wi] * wei[g, k, c, y, x] = out[n, g, k, ho, wo]
// instances not working on gfx950
void add_device_grouped_conv2d_fwd_xdl_ngchw_gkcyx_ngkhw_bf16_comp_part2_instances(
    std::vector<std::unique_ptr<DeviceOp>>& /*instances*/)
{
    // TODO: should only run when device != gfx950
    // These instances are currently disabled in CK upstream to improve compilation time
#if 0
    namespace ckb = ck_tile::builder;
    using namespace factories::grouped_conv_fwd;

    // Layout aliases
    constexpr auto NGCHW = ckb::TensorLayout::NGCHW;
    constexpr auto GKCYX = ckb::TensorLayout::GKCYX;
    constexpr auto NGKHW = ckb::TensorLayout::NGKHW;

    // Specialization aliases
    constexpr auto ConvFwdDefault = ckb::ConvSpecialization::DEFAULT;

    add_device_operation_instances<
        device_grouped_conv_fwd_xdl_bf16_comp_instances_part2<0>(
            2, NGCHW, GKCYX, {}, NGKHW, ConvFwdDefault)
    >(instances);
#endif
}

} // namespace instance
} // namespace ck_builder
} // namespace conv
} // namespace miopen
