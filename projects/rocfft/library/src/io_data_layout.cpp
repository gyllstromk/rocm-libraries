// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "io_data_layout.h"
#include "../../shared/arithmetic.h"
#include "../../shared/ptrdiff.h"
#include "rocfft_current_function.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>

namespace
{
    std::vector<size_t> concatenate(const std::vector<size_t>& a, const std::vector<size_t>& b)
    {
        std::vector<size_t> ret = a;
        ret.insert(ret.end(), b.begin(), b.end());
        return ret;
    }
    std::vector<size_t> concatenate(const std::vector<size_t>& a, const size_t& b)
    {
        std::vector<size_t> ret = a;
        ret.push_back(b);
        return ret;
    }
}

const io_data_layout_t::axis_t& io_data_layout_t::operator[](size_t axis_idx) const
{
    if(axis_idx >= len_axes.size() + batch_axes.size())
        throw std::invalid_argument(std::string(ROCFFT_CURRENT_FUNCTION)
                                    + " accessing an out-of-range layout axis.");
    return axis_idx < len_axes.size() ? len_axes[axis_idx] : batch_axes[axis_idx - len_axes.size()];
}

io_data_layout_t::axis_t& io_data_layout_t::operator[](size_t axis_idx)
{
    if(axis_idx >= len_axes.size() + batch_axes.size())
        throw std::invalid_argument(std::string(ROCFFT_CURRENT_FUNCTION)
                                    + " accessing an out-of-range layout axis.");
    return axis_idx < len_axes.size() ? len_axes[axis_idx] : batch_axes[axis_idx - len_axes.size()];
}

io_data_layout_t::io_data_layout_t(const std::vector<size_t>& lower,
                                   const std::vector<size_t>& upper,
                                   const std::vector<size_t>& strides,
                                   size_t                     batch_rank)
    : len_axes(batch_rank < lower.size() ? lower.size() - batch_rank : 0)
    , batch_axes(batch_rank)
{
    if(batch_rank >= lower.size())
        throw std::invalid_argument(std::string(ROCFFT_CURRENT_FUNCTION)
                                    + " does not accept 0-dimensional lengths or batches");
    if(lower.size() != upper.size() || lower.size() != strides.size())
        throw std::invalid_argument(std::string(ROCFFT_CURRENT_FUNCTION)
                                    + " requires lower, upper, and strides to be of the same.");

    for(size_t dim = 0; dim < lower.size(); dim++)
    {
        if(lower[dim] >= upper[dim])
        {
            throw std::invalid_argument(
                std::string(ROCFFT_CURRENT_FUNCTION)
                + " detected and invalid range of logical indices along dimension "
                + std::to_string(dim));
        }
        (*this)[dim].lower  = lower[dim];
        (*this)[dim].upper  = upper[dim];
        (*this)[dim].stride = strides[dim];
    }
}

io_data_layout_t::io_data_layout_t(const size_t* lower,
                                   const size_t* upper,
                                   const size_t* strides,
                                   size_t        dim_count)
    : io_data_layout_t(
        lower ? std::vector<size_t>(lower, lower + dim_count) : std::vector<size_t>{},
        upper ? std::vector<size_t>(upper, upper + dim_count) : std::vector<size_t>{},
        strides ? std::vector<size_t>(strides, strides + dim_count) : std::vector<size_t>{},
        1ULL)
{
}

io_data_layout_t::io_data_layout_t(const std::vector<size_t>& lengths,
                                   const std::vector<size_t>& strides,
                                   const std::vector<size_t>& batches,
                                   const std::vector<size_t>& distances)
    : io_data_layout_t(std::vector<size_t>(lengths.size() + batches.size(), 0),
                       concatenate(lengths, batches),
                       concatenate(strides, distances),
                       batches.size())
{
    // If successful, the constructor delegation used above is fine iff
    if(strides.size() != lengths.size() || distances.size() != batches.size())
        throw std::invalid_argument(std::string(ROCFFT_CURRENT_FUNCTION)
                                    + " requires strides (resp. distances) and lengths (resp. "
                                      "batches) to be of the same size.");
}

io_data_layout_t::io_data_layout_t(const std::vector<size_t>& lengths,
                                   const std::vector<size_t>& strides,
                                   size_t                     batch,
                                   size_t                     distance)
    : io_data_layout_t(std::vector<size_t>(lengths.size() + 1, 0),
                       concatenate(lengths, batch),
                       concatenate(strides, distance),
                       1)
{
}

io_data_layout_t::io_data_layout_t(const std::vector<size_t>& lengths,
                                   const std::vector<size_t>& batches,
                                   bool                       real_case_with_padding)
{
    const std::vector<size_t> empty_for_default_strides_and_dist = {};
    reset(lengths,
          empty_for_default_strides_and_dist,
          batches,
          empty_for_default_strides_and_dist,
          real_case_with_padding);
}

io_data_layout_t::io_data_layout_t(const std::vector<size_t>& lengths,
                                   size_t                     batch,
                                   bool                       real_case_with_padding)
    : io_data_layout_t(lengths, std::vector<size_t>(1, batch), real_case_with_padding)
{
}

size_t io_data_layout_t::get_len_rank() const
{
    return len_axes.size();
}

size_t io_data_layout_t::get_batch_rank() const
{
    return batch_axes.size();
}
size_t io_data_layout_t::get_full_rank() const
{
    return len_axes.size() + batch_axes.size();
}

std::vector<size_t> io_data_layout_t::lengths_and_batches() const
{
    std::vector<size_t> ret(len_axes.size() + batch_axes.size());
    for(size_t dim = 0; dim < len_axes.size() + batch_axes.size(); dim++)
        ret[dim] = (*this)[dim].logical_range();

    return ret;
}

std::vector<size_t> io_data_layout_t::strides_and_distances() const
{
    std::vector<size_t> ret(len_axes.size() + batch_axes.size());
    for(size_t dim = 0; dim < len_axes.size() + batch_axes.size(); dim++)
        ret[dim] = (*this)[dim].stride;

    return ret;
}

std::vector<size_t> io_data_layout_t::contiguous_strides_and_distances() const
{
    if(is_contiguous())
    {
        // a layout may be "contiguous" even if not ordered by increasing strides, e.g.,
        // lower := {0, 0}, upper := {a, b} and strides := {b, 1} is continuous...
        return strides_and_distances();
    }

    std::vector<size_t> ret(len_axes.size() + batch_axes.size(), 1);
    for(size_t dim = 1; dim < len_axes.size() + batch_axes.size(); dim++)
        ret[dim] = ret[dim - 1] * (*this)[dim - 1].logical_range();

    return ret;
}

std::vector<size_t> io_data_layout_t::lengths() const
{
    std::vector<size_t> ret(len_axes.size());
    for(size_t dim = 0; dim < len_axes.size(); dim++)
        ret[dim] = len_axes[dim].logical_range();

    return ret;
}

std::vector<size_t> io_data_layout_t::strides() const
{
    std::vector<size_t> ret(len_axes.size());
    for(size_t dim = 0; dim < len_axes.size(); dim++)
        ret[dim] = len_axes[dim].stride;

    return ret;
}

std::vector<size_t> io_data_layout_t::batches() const
{
    std::vector<size_t> ret(batch_axes.size());
    for(size_t dim = 0; dim < batch_axes.size(); dim++)
        ret[dim] = batch_axes[dim].logical_range();

    return ret;
}

std::vector<size_t> io_data_layout_t::distances() const
{
    std::vector<size_t> ret(batch_axes.size());
    for(size_t dim = 0; dim < batch_axes.size(); dim++)
        ret[dim] = batch_axes[dim].stride;

    return ret;
}

size_t io_data_layout_t::batch() const
{
    if(batch_axes.size() != 1)
        throw std::logic_error(std::string(ROCFFT_CURRENT_FUNCTION)
                               + " is restricted to data layouts with only one batch dimension.");
    return batch_axes[0].logical_range();
}

size_t io_data_layout_t::distance() const
{
    if(batch_axes.size() != 1)
        throw std::logic_error(std::string(ROCFFT_CURRENT_FUNCTION)
                               + " is restricted to data layouts with only one batch dimension.");
    return batch_axes[0].stride;
}

std::vector<size_t> io_data_layout_t::upper() const
{
    std::vector<size_t> ret(len_axes.size() + batch_axes.size());
    for(size_t dim = 0; dim < len_axes.size() + batch_axes.size(); dim++)
        ret[dim] = (*this)[dim].upper;

    return ret;
}

std::vector<size_t> io_data_layout_t::lower() const
{
    std::vector<size_t> ret(len_axes.size() + batch_axes.size());
    for(size_t dim = 0; dim < len_axes.size() + batch_axes.size(); dim++)
        ret[dim] = (*this)[dim].lower;

    return ret;
}

size_t io_data_layout_t::logical_count() const
{
    auto len_and_batches = lengths_and_batches();
    return product(len_and_batches.begin(), len_and_batches.end());
}

size_t io_data_layout_t::elem_count_in_buffer() const
{
    return compute_ptrdiff(lengths_and_batches(), strides_and_distances());
}

bool io_data_layout_t::overlaps(const io_data_layout_t& other) const
{
    if(len_axes.size() != other.len_axes.size() || batch_axes.size() != other.batch_axes.size())
        throw std::invalid_argument("Inconsistent ranks between *this and other for "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));
    // check for non-empty intersection of logical range for all dimensions
    bool ret = true;
    for(size_t dim = 0; ret && dim < get_full_rank(); dim++)
    {
        ret &= std::max((*this)[dim].lower, other[dim].lower)
               < std::min((*this)[dim].upper, other[dim].upper);
    }
    return ret;
}

bool io_data_layout_t::is_logically_equal_to(const io_data_layout_t& other,
                                             bool                    exclude_inner_most_dim) const
{
    if(len_axes.size() != other.len_axes.size() || batch_axes.size() != other.batch_axes.size())
        throw std::invalid_argument("Inconsistent ranks between *this and other for "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));
    bool ret = true;
    for(size_t dim = exclude_inner_most_dim ? 1 : 0; ret && dim < get_full_rank(); dim++)
        ret &= (*this)[dim].is_logically_equal_to(other[dim]);
    return ret;
}

io_data_layout_t io_data_layout_t::make_contiguous_intersection_of(const io_data_layout_t& first,
                                                                   const io_data_layout_t& second)
{
    if(first.len_axes.size() != second.len_axes.size()
       || first.batch_axes.size() != second.batch_axes.size())
        throw std::invalid_argument("Inconsistent ranks between first and second arguments of "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));
    if(!first.overlaps(second))
        throw std::invalid_argument(std::string(ROCFFT_CURRENT_FUNCTION)
                                    + " requires the two layout arguments to intersect");
    io_data_layout_t ret;
    ret.len_axes.resize(first.len_axes.size());
    ret.batch_axes.resize(first.batch_axes.size());
    for(size_t dim = 0; dim < first.get_full_rank(); dim++)
    {
        ret[dim].lower = std::max(first[dim].lower, second[dim].lower);
        ret[dim].upper = std::min(first[dim].upper, second[dim].upper);
        if(dim == 0)
            ret[dim].stride = 1;
        else
            ret[dim].stride = ret[dim - 1].stride * ret[dim - 1].logical_range();
    }
    return ret;
}

void io_data_layout_t::sort_lengths_by_increasing_strides(io_data_layout_t& first,
                                                          io_data_layout_t& second,
                                                          bool              exclude_inner_most_dim)
{
    if(first.len_axes.size() != second.len_axes.size()
       || first.batch_axes.size() != second.batch_axes.size())
        throw std::invalid_argument("Inconsistent ranks between first and second arguments of "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));

    if(!first.is_logically_equal_to(second, exclude_inner_most_dim))
        throw std::invalid_argument("Logically-inconsistent arguments passed to "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));

    const size_t start_dim = exclude_inner_most_dim ? 1 : 0;
    first.remove_unit_range_axes(exclude_inner_most_dim);
    second.remove_unit_range_axes(exclude_inner_most_dim);
    if(first.get_len_rank() > start_dim + 1 && second.get_len_rank() > start_dim + 1)
    {
        auto first_copy  = first;
        auto second_copy = second;
        // sort lengths by increasing strides (use copies as independent
        // sorting may introduce inconsistencies)
        std::sort(first_copy.len_axes.begin() + start_dim, first_copy.len_axes.end());
        std::sort(second_copy.len_axes.begin() + start_dim, second_copy.len_axes.end());
        if(first_copy.is_logically_equal_to(second_copy))
        {
            first.len_axes  = std::move(first_copy.len_axes);
            second.len_axes = std::move(second_copy.len_axes);
        }
    }

    if(!first.is_logically_equal_to(second, exclude_inner_most_dim))
        throw std::logic_error("Consistency between both data layouts broken by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
}

bool io_data_layout_t::contains_logical_range_of(const io_data_layout_t& other) const
{
    if(len_axes.size() != other.len_axes.size() || batch_axes.size() != other.batch_axes.size())
        throw std::invalid_argument("Inconsistent ranks between *this and other for "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));
    bool ret = true;
    for(size_t dim = 0; ret && dim < get_full_rank(); dim++)
        ret &= (*this)[dim].contains_logical_range_of(other[dim]);
    return ret;
}

size_t io_data_layout_t::slowest_varying_axis() const
{
    size_t ret = 0;
    for(size_t dim = 1; dim < get_full_rank(); dim++)
    {
        if((*this)[dim].logical_range() == 1)
            continue; // irrelevant unit length
        if((*this)[ret].logical_range() == 1 /*current max is irrelevant (unit length)*/
           || (*this)[ret].stride < (*this)[dim].stride)
        {
            ret = dim;
        }
    }
    return ret;
}

size_t io_data_layout_t::offset_in(const io_data_layout_t& other) const
{
    if(!other.contains_logical_range_of(*this))
    {
        throw std::invalid_argument(
            std::string(ROCFFT_CURRENT_FUNCTION)
            + " requires this object to be logically contained in the passed layout.");
    }

    size_t offset = 0;
    for(size_t dim = 0; dim < get_full_rank(); dim++)
        offset += other[dim].stride * ((*this)[dim].lower - other[dim].lower);

    return offset;
}

bool io_data_layout_t::is_continuous_in(const io_data_layout_t& other) const
{
    if(len_axes.size() != other.len_axes.size() || batch_axes.size() != other.batch_axes.size())
        throw std::invalid_argument("Inconsistent ranks between *this and other for "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));

    bool ret = true;
    for(size_t dim = 0; ret && dim < len_axes.size() + batch_axes.size(); dim++)
    {
        if(dim == other.slowest_varying_axis())
        {
            ret &= other[dim].contains_logical_range_of((*this)[dim]);
            if((*this)[dim].logical_range() > 1)
                ret &= (*this)[dim].stride == other[dim].stride;
        }
        else
            ret &= other[dim] == (*this)[dim];
    }
    return ret;
}

std::string io_data_layout_t::str() const
{
    std::string ret;
    ret += "lower";
    for(const auto& l : lower())
    {
        ret += " ";
        ret += std::to_string(l);
    }

    ret += " upper";
    for(const auto& u : upper())
    {
        ret += " ";
        ret += std::to_string(u);
    }

    ret += " stride";
    for(const auto& s_or_d : strides_and_distances())
    {
        ret += " ";
        ret += std::to_string(s_or_d);
    }
    return ret;
}

void io_data_layout_t::clear()
{
    len_axes.clear();
    batch_axes.clear();
}

void io_data_layout_t::reset(const std::vector<size_t>& lengths,
                             const std::vector<size_t>& strides,
                             const std::vector<size_t>& batches,
                             const std::vector<size_t>& distances,
                             bool                       real_case_with_padding)
{
    if(lengths.empty()
       || std::any_of(lengths.begin(), lengths.end(), [](const auto& len) { return len == 0; })
       || batches.empty()
       || std::any_of(batches.begin(), batches.end(), [](const auto& batch) { return batch == 0; }))
        throw std::invalid_argument(std::string(ROCFFT_CURRENT_FUNCTION)
                                    + " requires non-empty lengths and batches");
    if(!strides.empty() && strides.size() != lengths.size())
        throw std::invalid_argument(
            std::string(ROCFFT_CURRENT_FUNCTION)
            + " requires strides to be of the same size as lengths if not empty.");
    if(!distances.empty() && distances.size() != batches.size())
        throw std::invalid_argument(
            std::string(ROCFFT_CURRENT_FUNCTION)
            + " requires distances to be of the same size as batches if not empty.");
    clear();
    len_axes.resize(lengths.size());
    batch_axes.resize(batches.size());
    for(size_t dim = 0; dim < lengths.size() + batches.size(); dim++)
    {
        (*this)[dim].lower = 0;
        (*this)[dim].upper = dim < lengths.size() ? lengths[dim] : batches[dim - lengths.size()];
        const bool set_default_axis_stride = (dim < lengths.size() && strides.empty())
                                             || (dim >= lengths.size() && distances.empty());
        if(dim == 0)
        {
            if(set_default_axis_stride)
                (*this)[dim].stride = 1;
            else
            {
                // dim == 0 cannot be a batch dimension as empty lengths are not accepted
                (*this)[dim].stride = strides[dim];
            }
        }
        else if(real_case_with_padding && dim == 1 && set_default_axis_stride)
            (*this)[dim].stride = 2 * (lengths[dim - 1] / 2 + 1) * (*this)[dim - 1].stride;
        else
        {
            if(set_default_axis_stride)
                (*this)[dim].stride = (*this)[dim - 1].stride * (*this)[dim - 1].logical_range();
            else if(dim < lengths.size())
                (*this)[dim].stride = strides[dim];
            else
                (*this)[dim].stride = distances[dim - lengths.size()];
        }
    }
}

void io_data_layout_t::remove_unit_range_axes(bool exclude_inner_most_dim)
{
    auto remove_unit_axes_from = [](std::vector<axis_t>& axes, size_t start_dim) {
        size_t dim = start_dim;
        while(dim < axes.size())
        {
            if(axes[dim].logical_range() == 1 && axes.size() > 1)
                axes.erase(axes.begin() + dim);
            else
                dim++;
        }
    };
    remove_unit_axes_from(len_axes, exclude_inner_most_dim ? 1 : 0);
    remove_unit_axes_from(batch_axes, 0);
}
