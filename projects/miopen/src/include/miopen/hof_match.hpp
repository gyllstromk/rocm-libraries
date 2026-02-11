// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifndef GUARD_MLOPEN_HOF_MATCH_HPP
#define GUARD_MLOPEN_HOF_MATCH_HPP

#include <utility>

namespace miopen {

template <typename... Ts>
struct hof_match : Ts...
{
    using Ts::operator()...;
};

template <typename... Ts>
hof_match(Ts...) -> hof_match<Ts...>;

} // namespace miopen

#endif
