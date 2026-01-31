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

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>

#if defined(DEBUG)
#include "rocfft_current_function.h"
#endif // defined(DEBUG)

io_data_layout_t::io_data_layout_t(const size_t* lower,
                                   const size_t* upper,
                                   const size_t* strides,
                                   size_t        _len_rank,
                                   size_t        _batch_rank)
    : len_rank(_len_rank)
    , batch_rank(_batch_rank)
    , axes(_len_rank + _batch_rank)
{
    if(_len_rank < 1 || _batch_rank < 1)
        throw std::invalid_argument(
            "io_data_layout_t objects cannot have 0-dimensional lengths or batches");
    if(!lower || !upper || !strides)
    {
        throw std::invalid_argument("io_data_layout_t objects cannot be constructed due to invalid "
                                    "lower, upper, or strides pointer argument");
    }
    for(size_t dim = 0; dim < axes.size(); dim++)
    {
        if(lower[dim] >= upper[dim])
            throw std::invalid_argument(
                "Invalid range of logical indices for constructing a io_data_layout_t object");
        axes[dim].lower  = lower[dim];
        axes[dim].upper  = upper[dim];
        axes[dim].stride = strides[dim];
    }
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
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    return len_rank;
}

size_t io_data_layout_t::get_batch_rank() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    return batch_rank;
}
size_t io_data_layout_t::get_full_rank() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    return axes.size();
}

std::vector<size_t> io_data_layout_t::lengths_and_batches() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    std::vector<size_t> ret(axes.size());
    for(size_t dim = 0; dim < axes.size(); dim++)
        ret[dim] = axes[dim].logical_length();

    return ret;
}

std::vector<size_t> io_data_layout_t::strides_and_distances() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    std::vector<size_t> ret(axes.size());
    for(size_t dim = 0; dim < axes.size(); dim++)
        ret[dim] = axes[dim].stride;

    return ret;
}

std::vector<size_t> io_data_layout_t::contiguous_strides_and_distances() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    if(is_contiguous())
    {
        // a layout may be "contiguous" even if out of order, e.g.,
        // lower   : {0, 0}
        // upper   : {a, b} (a > 1, b > 1)
        // strides : {b, 1}
        return strides_and_distances();
    }
    std::vector<size_t> ret(get_full_rank(), 1);
    for(size_t dim = 1; dim < ret.size(); dim++)
        ret[dim] = ret[dim - 1] * axes[dim - 1].logical_length();

    return ret;
}

std::vector<size_t> io_data_layout_t::lengths() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    std::vector<size_t> ret(len_rank);
    for(size_t dim = 0; dim < len_rank; dim++)
        ret[dim] = axes[dim].logical_length();

    return ret;
}

std::vector<size_t> io_data_layout_t::strides() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
    std::vector<size_t> ret(len_rank);
    for(size_t dim = 0; dim < len_rank; dim++)
        ret[dim] = axes[dim].stride;

    return ret;
}

std::vector<size_t> io_data_layout_t::batches() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    std::vector<size_t> ret(batch_rank);
    for(size_t dim = len_rank; dim < len_rank + batch_rank; dim++)
        ret[dim - len_rank] = axes[dim].logical_length();

    return ret;
}

std::vector<size_t> io_data_layout_t::distances() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    std::vector<size_t> ret(batch_rank);
    for(size_t dim = len_rank; dim < len_rank + batch_rank; dim++)
        ret[dim - len_rank] = axes[dim].stride;

    return ret;
}

size_t io_data_layout_t::batch() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    if(batch_rank != 1)
        throw std::logic_error(std::string(ROCFFT_CURRENT_FUNCTION)
                               + " is restricted to data layouts with one batch dimension.");
    return axes[len_rank].logical_length();
}

size_t io_data_layout_t::distance() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    if(batch_rank != 1)
        throw std::logic_error(std::string(ROCFFT_CURRENT_FUNCTION)
                               + " is restricted to data layouts with one batch dimension.");
    return axes[len_rank].stride;
}

std::vector<size_t> io_data_layout_t::upper() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    std::vector<size_t> ret(axes.size());
    for(size_t dim = 0; dim < axes.size(); dim++)
        ret[dim] = axes[dim].upper;

    return ret;
}

std::vector<size_t> io_data_layout_t::lower() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    std::vector<size_t> ret(axes.size());
    for(size_t dim = 0; dim < axes.size(); dim++)
        ret[dim] = axes[dim].lower;

    return ret;
}

size_t io_data_layout_t::logical_count() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    auto len_and_batches = lengths_and_batches();
    return product(len_and_batches.begin(), len_and_batches.end());
}

size_t io_data_layout_t::full_count() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    return compute_ptrdiff(lengths_and_batches(), strides_and_distances());
}

bool io_data_layout_t::overlaps(const io_data_layout_t& other) const
{
#ifdef DEBUG
    if(has_invalid_state() || other.has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    if(len_rank != other.len_rank || batch_rank != other.batch_rank)
        throw std::invalid_argument("Inconsistent ranks between *this and other for "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));
    // check for non-empty intersection of logical range for all dimensions
    bool ret = get_full_rank() > 0;
    for(size_t dim = 0; ret && dim < get_full_rank(); dim++)
    {
        ret &= std::max(axes[dim].lower, other.axes[dim].lower)
               < std::min(axes[dim].upper, other.axes[dim].upper);
    }
    return ret;
}

io_data_layout_t io_data_layout_t::make_contiguous_intersection_of(const io_data_layout_t& first,
                                                                   const io_data_layout_t& second)
{
#ifdef DEBUG
    if(first.has_invalid_state() || second.has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    if(first.len_rank != second.len_rank || first.batch_rank != second.batch_rank)
        throw std::invalid_argument("Inconsistent ranks between first and second arguments of "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));
    if(!first.overlaps(second))
        throw std::invalid_argument(std::string(ROCFFT_CURRENT_FUNCTION)
                                    + " requires the two layout arguments to intersect");
    io_data_layout_t ret;
    ret.len_rank   = first.len_rank;
    ret.batch_rank = first.batch_rank;
    ret.axes.resize(ret.len_rank + ret.batch_rank);
    for(size_t dim = 0; dim < ret.axes.size(); dim++)
    {
        ret.axes[dim].lower = std::max(first.axes[dim].lower, second.axes[dim].lower);
        ret.axes[dim].upper = std::min(first.axes[dim].upper, second.axes[dim].upper);
        if(dim == 0)
            ret.axes[dim].stride = 1;
        else
            ret.axes[dim].stride = ret.axes[dim - 1].stride * ret.axes[dim - 1].logical_length();
    }
    return ret;
}

bool io_data_layout_t::contains_logical_range_of(const io_data_layout_t& other) const
{
#ifdef DEBUG
    if(has_invalid_state() || other.has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    if(len_rank != other.len_rank || batch_rank != other.batch_rank)
        throw std::invalid_argument("Inconsistent ranks between *this and other for "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));
    bool ret = true;
    for(size_t dim = 0; ret && dim < axes.size(); dim++)
        ret &= axes[dim].contains_logical_range_of(other.axes[dim]);
    return ret;
}

size_t io_data_layout_t::slowest_varying_dimension() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    size_t ret = 0;
    for(size_t dim = 1; dim < axes.size(); dim++)
    {
        if(axes[dim].upper == axes[dim].lower + 1)
            continue; // irrelevant unit length
        if(axes[ret].upper == axes[ret].lower + 1 /*current max is irrelevant (unit length)*/
           || axes[ret].stride < axes[dim].stride)
            ret = dim;
    }
    return ret;
}

size_t io_data_layout_t::offset_in(const io_data_layout_t& other) const
{
#ifdef DEBUG
    if(has_invalid_state() || other.has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    if(!other.contains_logical_range_of(*this))
    {
        throw std::invalid_argument(
            std::string(ROCFFT_CURRENT_FUNCTION)
            + " requires this object to be logically contained in the passed layout.");
    }
    return std::inner_product(other.axes.begin(),
                              other.axes.end(),
                              axes.begin(),
                              0,
                              std::plus<size_t>(),
                              [](const auto& other_dim, const auto& this_dim) {
                                  return other_dim.stride * (this_dim.lower - other_dim.lower);
                              });
}

bool io_data_layout_t::is_continuous_in(const io_data_layout_t& other) const
{
#ifdef DEBUG
    if(has_invalid_state() || other.has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    if(len_rank != other.len_rank || batch_rank != other.batch_rank)
        throw std::invalid_argument("Inconsistent ranks between *this and other for "
                                    + std::string(ROCFFT_CURRENT_FUNCTION));

    bool ret = true;
    for(size_t dim = 0; ret && dim < axes.size(); dim++)
    {
        if(dim == other.slowest_varying_dimension())
        {
            ret &= other.axes[dim].contains_logical_range_of(axes[dim])
                   && (axes[dim].logical_length() == 1
                       || axes[dim].stride == other.axes[dim].stride);
        }
        else
            ret &= other.axes[dim] == axes[dim];
    }
    return ret;
}

std::string io_data_layout_t::str() const
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif

    std::string ret;
    ret += "lower";
    for(const auto& axis : axes)
    {
        ret += " ";
        ret += std::to_string(axis.lower);
    }

    ret += " upper";
    for(const auto& axis : axes)
    {
        ret += " ";
        ret += std::to_string(axis.upper);
    }

    ret += " stride";
    for(const auto& axis : axes)
    {
        ret += " ";
        ret += std::to_string(axis.stride);
    }
    return ret;
}

void io_data_layout_t::clear()
{
    axes.clear();
    len_rank = batch_rank = 0;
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
    len_rank   = lengths.size();
    batch_rank = batches.size();
    axes.resize(len_rank + batch_rank);
    for(size_t dim = 0; dim < axes.size(); dim++)
    {
        axes[dim].lower = 0;
        axes[dim].upper = dim < len_rank ? lengths[dim] : batches[dim - len_rank];
        const bool set_default_axis_stride
            = (dim < len_rank && strides.empty()) || (dim >= len_rank && batches.empty());
        if(dim == 0)
        {
            if(set_default_axis_stride)
                axes[dim].stride = 1;
            else
            {
                // dim == 0 cannot be a batch dimension as empty lengths are not accepted
                axes[dim].stride = strides[dim];
            }
        }
        else if(real_case_with_padding && dim == 1 && set_default_axis_stride)
            axes[dim].stride = 2 * (lengths[dim - 1] / 2 + 1) * axes[dim - 1].stride;
        else
        {
            if(set_default_axis_stride)
                axes[dim].stride = axes[dim - 1].stride * lengths[dim - 1];
            else if(dim < len_rank)
                axes[dim].stride = strides[dim];
            else
                axes[dim].stride = distances[dim - len_rank];
        }
    }
}

void io_data_layout_t::remove_unit_lengths(const size_t& start_dim)
{
#ifdef DEBUG
    if(has_invalid_state())
        throw std::logic_error("Invalid object's state detected by "
                               + std::string(ROCFFT_CURRENT_FUNCTION));
#endif
    size_t dim = start_dim;
    while(dim < len_rank)
    {
        if(axes[dim].logical_length() == 1 && len_rank > 1)
        {
            axes.erase(axes.begin() + dim);
            len_rank--;
            // do not increment dim
        }
        else
        {
            dim++;
        }
    }
}
