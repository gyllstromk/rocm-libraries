// Copyright (C) 2016 - 2023 Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef PLAN_H
#define PLAN_H

#include <array>
#include <complex>
#include <cstring>
#include <list>
#include <set>
#include <vector>

#include "../../../shared/array_predicate.h"
#include "function_pool.h"
#include "io_data_layout.h"
#include "load_store_ops.h"
#include "rocfft_mpi.h"
#include "tree_node.h"

// Calculate the maximum pow number with the given base number
template <int base>
constexpr size_t PowMax()
{
    size_t u = base;
    while(u < std::numeric_limits<size_t>::max() / base)
    {
        u = u * base;
    }
    return u;
}

// types of grid layouts for global transpositions
enum class grid_layout
{
    invalid = 0,
    slab    = 1,
    pencil  = 2,
    brick   = 3
};
using transpose_type = std::pair<grid_layout, grid_layout>;

// Generic function to check is pow of a given base number or not
template <int base>
static inline bool IsPow(size_t u)
{
    constexpr size_t max = PowMax<base>(); //Practically, we could save this by using 3486784401
    return (u > 0 && max % u == 0);
}

struct rocfft_brick_t
{
    // no default constructor
    rocfft_brick_t() = delete;
    // default move and copy constructors
    rocfft_brick_t(const rocfft_brick_t&) = default;
    rocfft_brick_t& operator=(const rocfft_brick_t&) = default;
    rocfft_brick_t(rocfft_brick_t&&)                 = default;
    rocfft_brick_t& operator=(rocfft_brick_t&&) = default;

    //    /**
    //     * @brief Construct a new rocfft_brick_t object that's capturing a
    //     * single-device plan's input or output data layout. The brick's
    //     * location is set to match the plan's
    //     *
    //     * @param[in] single_device_plan single-device execution plan of whose
    //     * I/O data layout is to be considered
    //     * @param[in] io indicates if the constructed brick must capture the
    //     * input (`io == rocfft_io::INPUT`) or output (`io == rocfft_io::OUTPUT`)
    //     * data layout of the single-device execution plan. No other value is
    //     * allowed for io.
    //     */
    //    rocfft_brick_t(const ExecPlan& single_device_plan, rocfft_io io)
    //    {
    //        if(io != rocfft_io::INPUT && io != rocfft_io::OUTPUT)
    //            throw std::invalid_argument("unknown io argument in rocfft_brick_t constructor");
    //        if(!single_device_plan.rootPlan)
    //            throw std::invalid_argument("rootPlan member must be set to determine the I/O data "
    //                                        "layout of an execution plan");
    //        const auto& root_plan = *single_device_plan.rootPlan;
    //        if(io == rocfft_io::INPUT)
    //        {
    //            upper  = root_plan.length;
    //            stride = root_plan.inStride;
    //            upper.push_back(root_plan.batch);
    //            stride.push_back(root_plan.iDist);
    //            lower.resize(upper.size(), 0);
    //            location = single_device_plan.location;
    //        }
    //        else
    //        {
    //            upper  = root_plan.outputLength;
    //            stride = root_plan.outStride;
    //            upper.push_back(root_plan.batch);
    //            stride.push_back(root_plan.oDist);
    //            lower.resize(upper.size(), 0);
    //            location = single_device_plan.location;
    //        }
    //    }

    rocfft_brick_t(const std::vector<size_t>& lengths, size_t batch, rocfft_location_t loc = {0, 0})
        : layout(lengths, batch)
        , location(loc)
    {
    }

    // all vectors here are column-major, with same length as FFT
    // dimension + 1 (for batch dimension)
    rocfft_brick_t(const size_t*            field_lower,
                   const size_t*            field_upper,
                   const size_t*            brick_stride,
                   size_t                   len_rank,
                   size_t                   batch_rank,
                   const rocfft_location_t& location)
        : layout(field_lower, field_upper, brick_stride, len_rank, batch_rank)
        , location(location)
    {
    }

    // Data layout of the brick
    io_data_layout_t layout;
    // Location of the brick
    rocfft_location_t location;

    bool operator==(const rocfft_brick_t& other) const
    {
        return layout == other.layout && location == other.location;
    }

    std::string str() const;
};

struct rocfft_field_t
{
    std::vector<rocfft_brick_t> bricks;
};

struct rocfft_plan_description_t
{
    rocfft_array_type inArrayType  = rocfft_array_type_unset;
    rocfft_array_type outArrayType = rocfft_array_type_unset;

    io_data_layout_t input_layout;
    io_data_layout_t output_layout;

    std::array<size_t, 2> inOffset  = {0, 0};
    std::array<size_t, 2> outOffset = {0, 0};

    std::vector<rocfft_field_t> inFields;
    std::vector<rocfft_field_t> outFields;

    // Multi-process communicator info:
    rocfft_comm_type comm_type = rocfft_comm_none;
#ifdef ROCFFT_MPI_ENABLE
    // this is the communicator that was directly provided by the user
    // - we don't own it so it doesn't need to be wrapped or freed
    MPI_Comm user_mpi_comm = MPI_COMM_NULL;
#endif

    LoadOps  loadOps;
    StoreOps storeOps;

    rocfft_plan_description_t()  = default;
    ~rocfft_plan_description_t() = default;

    // A plan description is created in a vacuum and does not know what
    // type of transform it will be for.  Once that's known, we can
    // initialize default values for in/out type, stride, dist if they're
    // unspecified.
    void init_defaults(rocfft_transform_type   transformType,
                       rocfft_result_placement placement,
                       const size_t*           user_lengths,
                       const size_t            len_rank,
                       const size_t            number_of_transforms);

    // Users can provide lengths+strides in any order, but we'll
    // construct the most sensible plans if they're in row-major order.
    // Sort the FFT dimensions.
    //
    // This should be done when the plan parameters are known, but
    // before we start creating any child nodes from the root plan.
    void sort_io_layouts(bool exclude_inner_most_dim);

    // Count the number of pointers required for either input or output
    // - planar data requires two pointers, real + complex require one.
    // But if fields are declared then the number of pointers is the
    // number of bricks in the fields.
    static size_t count_pointers(const std::vector<rocfft_field_t>& fields,
                                 rocfft_array_type                  arrayType,
                                 int                                comm_rank)
    {
        if(fields.empty())
            return array_type_is_planar(arrayType) ? 2 : 1;
        size_t fieldPtrs = 0;
        for(auto& f : fields)
        {
            fieldPtrs += std::count_if(
                f.bricks.begin(), f.bricks.end(), [comm_rank](const rocfft_brick_t& b) {
                    return b.get_location().comm_rank == comm_rank;
                });
        }
        return fieldPtrs;
    }

    // returns true if a field has bricks such that any rank has
    // bricks on more than one device
    static bool multiple_devices_in_rank(const rocfft_field_t& field);
};

struct rocfft_plan_t
{
#ifdef ROCFFT_MPI_ENABLE
    MPI_Comm_wrapper_t mpi_comm;
#endif

    rocfft_result_placement placement     = rocfft_placement_inplace;
    rocfft_transform_type   transformType = rocfft_transform_type_complex_forward;
    rocfft_precision        precision     = rocfft_precision_single;

    rocfft_plan_description_t desc;

    rocfft_plan_t() = default;

    size_t              rank() const;
    std::vector<size_t> lengths(io_data_label io) const;
    std::vector<size_t> strides(io_data_label io) const;
    size_t              batch() const;
    size_t              distance(io_data_label io) const;

    // Add a multi-plan item for execution.  Returns the index of the
    // new item in the overall multi-GPU plan.  Also provide a
    // vector of indexes of other items that must complete before this
    // item can run.
    size_t AddMultiPlanItem(std::unique_ptr<MultiPlanItem>&& item,
                            const std::vector<size_t>&       antecedents);

    // Add a new antecedent for an existing item index
    void AddAntecedent(size_t itemIdx, size_t antecedentIdx);

    // Execute the multi-GPU plan.
    void Execute(void* in_buffer[], void* out_buffer[], rocfft_execution_info info);

    size_t WorkBufBytes() const;

    // Insert core execPlan into multi-item plan, surrounding it with
    // sufficient items to gather/scatter to/from a single device if
    // the plan needs it.  Gathering all the data to a single device is
    // suboptimal but is a first step towards proper multi-device
    // logic.
    void GatherScatterSingleDevicePlan(std::unique_ptr<ExecPlan>&& execPlan);

    // Construct an optimized multi-device plan for the FFT
    // parameters in *this.  Returns false if:
    // - multiple devices are not requested for this FFT, or
    // - we have no particular optimization for this FFT and we'll need
    //   to fall back to a single-device plan
    bool BuildOptMultiDevicePlan();

    // check log level, log the topologically sorted plan if plan
    // logging is enabled
    void LogSortedPlan(const std::vector<size_t>& sortedIdx) const;

    // log field layout at plan level
    static void LogFields(const char* description, const std::vector<rocfft_field_t>& fields);

    // throw exception if input/output fields are not valid (e.g. they
    // don't cover the whole index space, or bricks overlap)
    void ValidateFields() const;

    // Get the local communication rank
    int get_local_comm_rank() const;
    // Get number of ranks in the local communicator
    int get_local_comm_size() const;

    // During plan creation, InternalTempBuffer remembers how much
    // space will be needed but doesn't allocate.  Allocate the buffers
    // after the space requirements are finalized.
    void AllocateInternalTempBuffers();

    // returns the current rocfft_location_t (process rank + current device ID)
    // seen by this object
    rocfft_location_t get_current_location() const;

    /**
     * @brief verifies if the plan configuration is such that a single-device plan
     * is capable of reading (resp. writing) all its execution-time input (resp.
     * output) buffer argument(s).
     * 
     * @tparam io non-type templating argument of value `io_data_label::IN` (resp.
     * `io_data_label::OUT`).
     * @param[out] single_device_data_location pointer to a `rocfft_location_t` object
     * or `nullptr` (ignored if `nullptr`). If not `nullptr`, `*single_device_data_location`
     * is set to the (expected) location of the plan's execution-time input (resp. output)
     * buffer when this function returns `true` (ignored if this function returns `false`).
     * @return `true` if a single-device plan is capable of reading (resp. writing)
     * this plan's expected input (resp. output) execution-time data buffer.
     * @return `false` otherwise.
     * 
     * NOTE: this assumes that fields were validated prior.
     */
    template <io_data_label io>
    bool expects_single_device_data_for(rocfft_location_t* single_device_data_location
                                        = nullptr) const;

    /**
     * @brief returns `true` if the plan configuration is consistent with
     * a single-device configuration.
     * 
     * @param[out] single_device_io_location pointer to a `rocfft_location_t` object
     * or `nullptr` (ignored if `nullptr`). If not `nullptr`, `*single_device_io_location`
     * is set to the (expected) location of the plan's execution-time input and output
     * buffers when this function returns `true` (ignored if this function returns `false`).
     * 
     * NOTE: this assumes that fields were validated prior.
     */
    bool is_single_device(rocfft_location_t* single_device_io_location = nullptr) const;

private:
    // Multi-node or multi-GPU plan is built up from a vector of plan
    // items.  Items can launch kernels on a device, or move
    // data between devices.
    std::vector<std::unique_ptr<MultiPlanItem>> multiPlan;

    // Communicate bricks on all ranks to all other ranks
    rocfft_status allgather_brick_params_mpi(rocfft_plan& plan);

    // Adjacency list describing dependencies between multiPlan items.
    // Size of this vector == multiPlan.size().
    //
    // The size_t's at multiPlanAntecedents[i] are the indexes in
    // multiPlan that need to complete before multiPlan[i] can run
    // (i.e. its antecedents).
    std::vector<std::vector<size_t>> multiPlanAntecedents;

    // Return a stack of multiPlan indexes that are in topological
    // order.  Traverse this vector in reverse order to follow the
    // sorting.
    std::vector<size_t> MultiPlanTopologicalSort() const;

    // Recursive utility function to do depth-first search.  tracks
    // visited indexes as it goes along.
    void TopologicalSortDFS(size_t               idx,
                            std::vector<bool>&   visited,
                            std::vector<size_t>& sorted) const;

    // Temp buffers allocated during plan creation for multi-device
    // plans are remembered here.  Mapped per-location.  Individual
    // plan items can have void*'s that point to these buffers.
    std::multimap<rocfft_location_t, std::shared_ptr<InternalTempBuffer>> tempBuffers;

    /**
     * @brief create the plan items required to gather the input data buffer(s) of a
     * multi-device transform into the input buffer of the (single-device) execution
     * plan (respecting that plan's input data layout).
     * 
     * @param[in] execution_plan single-device execution plan.
     * @param[in] input_bricks input bricks, describing the data layout observed
     * in every (user's) input buffer of the multi-device transform.
     * @param[in] antecedents indices of the plan items that must complete before
     * the gather steps may be initiated.
     * @return std::vector<size_t> of indices of (created) plan items. When the
     * corresponding plan items complete, the execution plan's input buffer is
     * set for computations.
     */
    std::vector<size_t> CreateInputGatheringItems(const ExecPlan&                    execution_plan,
                                                  const std::vector<rocfft_brick_t>& input_bricks,
                                                  const std::vector<size_t>& antecedents = {});

    /**
     * @brief create the plan items required to scatter the output buffer of the
     * (single-device) execution plan (respecting that plan's output data layout)
     * into the output data buffer(s) of a multi-device transform.
     * 
     * @param[in] execution_plan single-device execution plan.
     * @param[in] output_bricks output bricks, describing the data layout observed
     * in every (user's) output buffer of the multi-device transform.
     * @param[in] antecedents indices of the plan items that must complete before
     * the scatter steps may be initiated. 
     * @return std::vector<size_t> of indices of (created) plan items. When the
     * corresponding plan items complete, the user's output buffers are set with
     * the relevant transform's results.
     */
    std::vector<size_t>
        CreateOutputScatteringItems(const ExecPlan&                    execution_plan,
                                    const std::vector<rocfft_brick_t>& output_bricks,
                                    const std::vector<size_t>&         antecedents);

    // Transpose the input field to the output field by adding work items
    // to the plan.  Antecedents are provided as a vector of item
    // indexes, one per brick.  Final work item per brick (that future
    // per-brick operations can depend on) is returned in outputItems.
    //
    // transposeNumber identifies this particular transpose in the
    // plan, for debugging.
    void GlobalTranspose(size_t                     elem_size,
                         const rocfft_field_t&      inField,
                         const rocfft_field_t&      outField,
                         std::vector<BufferPtr>&    input,
                         std::vector<BufferPtr>&    output,
                         const std::vector<size_t>& inputAntecedents,
                         std::vector<size_t>&       outputItems,
                         size_t                     transposeNumber);

    // default global all-to-all transpose
    void GlobalTransposeA2A(size_t                     elem_size,
                            const rocfft_field_t&      inField,
                            const rocfft_field_t&      outField,
                            std::vector<BufferPtr>&    input,
                            std::vector<BufferPtr>&    output,
                            const std::vector<size_t>& inputAntecedents,
                            std::vector<size_t>&       outputItems,
                            const std::string&         itemGroup);

    // fallback case for global transpose that uses point-to-point
    // communications, for when all-to-all isn't possible.
    void GlobalTransposeP2P(size_t                     elem_size,
                            const rocfft_field_t&      inField,
                            const rocfft_field_t&      outField,
                            std::vector<BufferPtr>&    input,
                            std::vector<BufferPtr>&    output,
                            const std::vector<size_t>& inputAntecedents,
                            std::vector<size_t>&       outputItems,
                            const std::string&         itemGroup);

    // Transform (complex-complex FFT) a whole field along specified
    // dimensions.  Input and output ptrs are provided as a vector of
    // BufferPtrs, one per brick in the field.
    //
    // Input antecedents, if provided, are the last items from the
    // previous global operation (e.g. a global transpose).  Operations
    // in this transform will depend on those antecedents that touch the
    // same buffers.
    //
    // Work items are added to the plan.  Final work item per brick (that
    // future per-brick operations can depend on) is returned in
    // outputItems.
    void C2CField(const rocfft_field_t&          field,
                  const std::vector<size_t>&     fftDims,
                  std::vector<BufferPtr>&        input,
                  std::vector<BufferPtr>&        output,
                  const std::optional<LoadOps>&  loadOps,
                  const std::optional<StoreOps>& storeOps,
                  const std::vector<size_t>&     inputAntecedents,
                  std::vector<size_t>&           outputItems);
};

bool PlanPowX(ExecPlan& execPlan);
bool GetTuningKernelInfo(ExecPlan& execPlan);
void RuntimeCompilePlan(ExecPlan& execPlan);

#endif // PLAN_H
