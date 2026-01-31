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

#ifndef IO_DATA_LAYOUT_H
#define IO_DATA_LAYOUT_H

#include "rocfft/rocfft.h"

#include <array>
#include <cstring>
#include <string>
#include <vector>

enum class io_data_label
{
    IN,
    OUT
};

// TODO: document
struct io_data_layout_t
{
    // default copy and move constructor/assignment operators
    io_data_layout_t(const io_data_layout_t&) = default;
    io_data_layout_t& operator=(const io_data_layout_t&) = default;
    io_data_layout_t(io_data_layout_t&&)                 = default;
    io_data_layout_t& operator=(io_data_layout_t&&) = default;

    io_data_layout_t(const size_t* lower,
                     const size_t* upper,
                     const size_t* strides,
                     size_t        _len_rank,
                     size_t        _batch_rank);

    io_data_layout_t(const std::vector<size_t>& lengths,
                     const std::vector<size_t>& batches,
                     bool                       real_case_with_padding = false);

    io_data_layout_t(const std::vector<size_t>& lengths,
                     size_t                     batch,
                     bool                       real_case_with_padding = false);

    /**
     * @brief Construct the (undistributed) I/O data layout considered by a
     * plan.
     * 
     * @param[in] plan pointer to an initialized and validated `rocfft_plan_t`
     * object. An exception is thrown if the plan's I/O data of interest is
     * distributed, i.e., if the plan's I/O of interet is divided across more
     * than one brick.
     * @param[in] io indicates if the input (`io_data_label::IN`) or output
     * (`io_data_label::OUT`) data layout is to be constructed. No other
     * value is accepted.
     */
    io_data_layout_t(const rocfft_plan_t* plan, io_data_label io);

    size_t get_len_rank() const;
    size_t get_batch_rank() const;
    size_t get_full_rank() const;

    std::vector<size_t> lengths_and_batches() const;
    std::vector<size_t> strides_and_distances() const;
    std::vector<size_t> contiguous_strides_and_distances() const;
    std::vector<size_t> upper() const;
    std::vector<size_t> lower() const;
    std::vector<size_t> lengths() const;
    std::vector<size_t> strides() const;
    std::vector<size_t> batches() const;
    std::vector<size_t> distances() const;
    // member functions that would throw if invoked by objects with batch_rank > 1:
    size_t batch() const;
    size_t distance() const;

    bool contains_logical_range_of(const io_data_layout_t& other) const;

    size_t slowest_varying_dimension() const;

    /**
     * @brief compute the offset of this layout's first element in another
     * data layout (which must logically contain this one).
     * 
     * @param[in] other data layout containing the logical range of this object.
     * @return size_t the offset of this data layout's first element into the
     * `other` data layout (in number of data layout's base element, which is
     * assumed identical between both bricks).
     */
    size_t offset_in(const io_data_layout_t& other) const;

    /**
     * @brief check if this layout is a continuous chunk of another, i.e., if
     * - both layouts have identical strides along all non-trivial dimensions;
     * - both layouts have identical coordinates along all dimensions except
     *   for `other`'s slowest-varying dimension;
     * - `other` contains this layout's.
     * 
     * @param[in] other data layout in which the continuous inclusion of this
     * object is verified.
     */
    bool is_continuous_in(const io_data_layout_t& other) const;

    // creates a string reporting this object's state
    std::string str() const;

    size_t logical_count() const;
    size_t full_count() const;

    bool overlaps(const io_data_layout_t& other) const;

    bool is_contiguous() const
    {
        return full_count() == logical_count();
    }

    // layout comparison
    inline bool operator==(const io_data_layout_t& other) const
    {
        return len_rank == other.len_rank && batch_rank == other.batch_rank && axes == other.axes;
    }

    static io_data_layout_t make_contiguous_intersection_of(const io_data_layout_t& first,
                                                            const io_data_layout_t& second);

private:
    struct axis_t
    {
        size_t lower;
        size_t upper;
        size_t stride;

        inline bool operator==(const axis_t& other) const
        {
            // stride is irrelevant when comparing two layout's axes of unit length
            return lower == other.lower && upper == other.upper
                   && (upper == lower + 1 || stride == other.stride);
        }
        // stride-based comparison for non-trivial axes
        // axes of unit logical length are irrelevant and never considered
        // "smaller" than another non-trivial axis (for sorting purposes)
        inline bool operator<(const axis_t& other) const
        {
            if(logical_length() == 1)
                return false;
            if(other.logical_length() == 1)
                return true;
            return stride < other.stride;
        }
        inline size_t logical_length() const
        {
            return upper - lower;
        }
        inline bool contains_logical_range_of(const axis_t& other) const
        {
            return lower <= other.lower && other.upper <= upper;
        }
        inline bool empty() const
        {
            return lower == upper;
        }
    };

    inline bool has_invalid_state() const
    {
        return len_rank < 1 || batch_rank < 1 || axes.size() != len_rank + batch_rank;
    }

    // Prevent ill-defined io_data_layout_t objects by privatizing
    // members, default constructor, and non-const member function.

    // number of length dimensions
    size_t len_rank;
    // number of batch dimensions
    size_t batch_rank;
    // all data layout axes; `len_rank` length dimensions
    // first, `batch_rank` batch dimensions next.
    std::vector<axis_t> axes;

    io_data_layout_t() = default;
    void clear();
    void reset(const std::vector<size_t>& lengths,
               const std::vector<size_t>& strides,
               const std::vector<size_t>& batches,
               const std::vector<size_t>& distances,
               bool                       real_case_with_padding);

    void remove_unit_lengths(const size_t& start_dim);

    // rocfft_plan_description_t and TreeNode objects need access to private members
    friend struct rocfft_plan_description_t;
    friend class TreeNode;
    // The following functions need access to private members
    friend rocfft_status    rocfft_plan_description_set_data_layout(rocfft_plan_description,
                                                                    const rocfft_array_type,
                                                                    const rocfft_array_type,
                                                                    const size_t*,
                                                                    const size_t*,
                                                                    const size_t,
                                                                    const size_t*,
                                                                    const size_t,
                                                                    const size_t,
                                                                    const size_t*,
                                                                    const size_t);
    friend io_data_layout_t contiguous_copy_of(const io_data_layout_t&);
};

#endif // IO_DATA_LAYOUT_H
