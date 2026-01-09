/*******************************************************************************
 *
 * MIT License
 *
 * Copyright 2024-2025 AMD ROCm(TM) Software
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <rocRoller/InstructionValues/Register.hpp>
#include <rocRoller/InstructionValues/RegisterAllocator.hpp>
#include <rocRoller/Utilities/Error.hpp>

// Used for std::iota
#include <numeric>

namespace rocRoller
{
    namespace Register
    {
        inline std::string toString(AllocatorScheme a)
        {
            switch(a)
            {
            case AllocatorScheme::FirstFit:
                return "FirstFit";
            case AllocatorScheme::PerfectFit:
                return "PerfectFit";
            default:
                break;
            }

            Throw<FatalError>("Invalid AllocatorScheme");
        }

        inline std::ostream& operator<<(std::ostream& stream, AllocatorScheme const& a)
        {
            return stream << toString(a);
        }

        inline Allocator::Allocator(Type regType, int count, AllocatorScheme scheme)
            : m_regType(regType)
            , m_registers(count)
            , m_scheme(scheme)
        {
        }

        inline Type Allocator::regType() const
        {
            return m_regType;
        }

        inline std::string Allocator::toString() const
        {
            std::ostringstream msg;

            size_t                                        nextIdx = 0;
            std::map<std::shared_ptr<Allocation>, size_t> allocs;

            for(size_t i = 0; i < m_registers.size(); i++)
            {
                msg << std::setw(4) << i << ": ";
                if(m_registers[i].expired())
                {
                    msg << " (free)";
                }
                else
                {
                    auto myAlloc = m_registers[i].lock();
                    auto iter    = allocs.find(myAlloc);

                    if(iter == allocs.end())
                    {
                        iter = allocs.insert(std::make_pair(myAlloc, nextIdx)).first;
                        nextIdx++;
                    }

                    msg << "(" << iter->second << "): " << iter->first->descriptiveComment("");
                }

                msg << std::endl;
            }

            return msg.str();
        }

        inline void Allocator::allocate(AllocationPtr alloc)
        {
            auto registers = findFree(alloc->registerCount(), alloc->options());
            AssertFatal(!registers.empty(),
                        "No more ",
                        m_regType,
                        " registers!\n",
                        toString(),
                        alloc->options(),
                        ShowValue(alloc->registerCount()));

            allocate(alloc, std::move(registers));
        }

        inline void Allocator::allocate(AllocationPtr alloc, std::vector<int> const& registers)
        {
            for(auto idx : registers)
            {
                m_registers[idx] = alloc;
                m_maxUsed        = std::max(m_maxUsed, idx);
            }

            alloc->setAllocation(shared_from_this(), registers);
        }

        inline void Allocator::allocate(AllocationPtr alloc, std::vector<int>&& registers)
        {
            for(auto idx : registers)
            {
                m_registers[idx] = alloc;
                m_maxUsed        = std::max(m_maxUsed, idx);
            }

            alloc->setAllocation(shared_from_this(), std::move(registers));
        }

        inline bool Allocator::canAllocate(std::shared_ptr<const Allocation> alloc) const
        {
            auto theRegisters = findFree(alloc->registerCount(), alloc->options());
            return !theRegisters.empty();
        }

        template <std::ranges::forward_range T>
        AllocationPtr Allocator::reassign(T const& indices)
        {
            std::vector<int> registers(indices.begin(), indices.end());

            AssertFatal(registers.size() != 0);

            auto firstAlloc = m_registers.at(registers[0]).lock();
            AssertFatal(firstAlloc);

            for(auto index : registers)
                AssertFatal(m_registers.at(index).lock() == firstAlloc);

            auto newAlloc = std::make_shared<Allocation>(
                firstAlloc->m_context.lock(),
                m_regType,
                DataType::Raw32,
                registers.size(),
                Register::AllocationOptions{.contiguousChunkWidth = Register::MANUAL});

            allocate(newAlloc, registers);

            return newAlloc;
        }

        inline std::vector<int> Allocator::findFree(int                      count,
                                                    AllocationOptions const& options) const
        {
            AssertFatal(count > 0, "Invalid register count for findFree", ShowValue(count));

            switch(m_scheme)
            {
            case AllocatorScheme::FirstFit:
                return findFreeFirstFit(count, options);
            case AllocatorScheme::PerfectFit:
                return tryPerfectFit(count, options);
            default:
                Throw<FatalError>("Allocator scheme not implemented.");
            }
        }

        inline std::vector<int> Allocator::findFreeFirstFit(int                      count,
                                                            AllocationOptions const& options) const
        {
            AssertFatal(count >= 0, "Negative count");
            AssertFatal(options.alignment <= options.contiguousChunkWidth,
                        "Not yet supported",
                        ShowValue(options));

            auto width = options.contiguousChunkWidth;

            std::vector<int> rv;
            rv.reserve(count);

            int idx = 0;

            while(rv.size() < count)
            {
                auto [start, blockSize] = findContiguousRange(idx, width, options, rv);
                idx                     = start;

                if(idx >= 0)
                {
                    std::vector<int> indices(width);
                    std::iota(indices.begin(), indices.end(), idx);
                    rv.insert(rv.begin(), indices.begin(), indices.end());
                }
                else
                {
                    return {};
                }
            }

            return rv;
        }

        inline std::vector<int> Allocator::tryPerfectFit(int                      count,
                                                         AllocationOptions const& options) const
        {
            AssertFatal(options.alignment <= options.contiguousChunkWidth,
                        "Not yet supported",
                        ShowValue(options));
            AssertFatal(count > 0, "Invalid register count for tryPerfectFit", ShowValue(count));

            std::vector<int> rv;
            rv.reserve(count);

            // Width of chunks
            auto width = options.contiguousChunkWidth;

            // Remaining number of registers left to handle
            int currentCount = count;

            while(currentCount > 0)
            {
                // If the last chunk is smaller than the given width, allocate what's left
                width = std::min(width, currentCount);

                // Gather all candidate holes (not including trailing space at end of register pool)
                // Each candidate is {startIndex, blockSize}
                std::vector<std::pair<int, int>> candidates;
                int                              candidateIdx = 0;
                std::pair<int, int>              endCandidate = {-1, 0};
                while(static_cast<size_t>(candidateIdx) < m_registers.size())
                {
                    auto candidate = findContiguousRange(candidateIdx, width, options, rv);
                    candidateIdx   = candidate.first;
                    int blockSize  = candidate.second;
                    int blockEnd   = candidateIdx + blockSize;

                    // No more candidates
                    if(candidateIdx < 0)
                        break;

                    // Save last candidate index
                    if(blockEnd >= m_registers.size())
                    {
                        endCandidate = candidate;
                        break;
                    }

                    // Only include large enough blocks
                    if(blockSize >= width)
                        candidates.push_back(candidate);

                    candidateIdx = blockEnd;
                }

                bool found = false;

                // 1. Look for perfect fit (exact size match)
                for(auto const& [idx, blockSize] : candidates)
                {
                    if(blockSize == width)
                    {
                        std::vector<int> indices(width);
                        std::iota(indices.begin(), indices.end(), idx);
                        rv.insert(rv.end(), indices.begin(), indices.end());
                        found = true;
                        break;
                    }
                }

                // 2. Look for perfect alignment (no gap created) at start or end of a hole
                if(!found)
                {
                    for(auto const& [idx, blockSize] : candidates)
                    {
                        // Check start: perfect alignment means no gap before idx
                        // This is true if idx == 0 or register at (idx-1) is not free
                        // (i.e., the hole starts right after a used register)
                        bool startAligned = (idx == 0) || !isFree(idx - 1);

                        if(startAligned)
                        {
                            std::vector<int> indices(width);
                            std::iota(indices.begin(), indices.end(), idx);
                            rv.insert(rv.end(), indices.begin(), indices.end());
                            found = true;
                            break;
                        }

                        // Check end: see if we can allocate at the end without creating a gap
                        int endStart        = idx + blockSize - width;
                        int alignedEndStart = align(endStart, options);
                        // Perfect alignment at end means the aligned position equals the natural end position
                        bool endAligned = (alignedEndStart == endStart);

                        if(endAligned)
                        {
                            std::vector<int> indices(width);
                            std::iota(indices.begin(), indices.end(), endStart);
                            rv.insert(rv.end(), indices.begin(), indices.end());
                            found = true;
                            break;
                        }
                    }
                }

                // 3. Allocate at start of a candidate (may create alignment gap)
                if(!found)
                {
                    for(auto const& [idx, blockSize] : candidates)
                    {
                        // Allocate from the start (idx is already aligned)
                        std::vector<int> indices(width);
                        std::iota(indices.begin(), indices.end(), idx);
                        rv.insert(rv.end(), indices.begin(), indices.end());
                        found = true;
                        break;
                    }
                }

                // 4. Last resort: allocate at the end of the register space
                if(!found)
                {
                    if(endCandidate.first >= 0 && endCandidate.second >= width)
                    {
                        int              start = endCandidate.first;
                        std::vector<int> indices(width);
                        std::iota(indices.begin(), indices.end(), start);
                        rv.insert(rv.end(), indices.begin(), indices.end());
                        found = true;
                    }
                }

                if(!found)
                {
                    // Could not allocate this chunk, full failure
                    return {};
                }

                currentCount -= width;
            }

            return rv;
        }

        inline std::pair<int, int>
            Allocator::findContiguousRange(int                      start,
                                           int                      regCount,
                                           AllocationOptions const& options,
                                           std::vector<int> const&  reservedIndices) const
        {
            AssertFatal(start >= 0 && regCount >= 0, "Negative arguments");

            // The start should always be aligned
            start = align(start, options);

            while(start < m_registers.size())
            {
                // Number of free registers in this block
                int blockSize = 0;

                for(int i = start; i < m_registers.size(); i++)
                {
                    // Check if register is not free, or if it's in our reserved list
                    if(!isFree(i)
                       || std::find(reservedIndices.begin(), reservedIndices.end(), i)
                              != reservedIndices.end()
                       || (regCount > 1 && regCount % options.alignment != 0
                           && i - start == regCount))
                    {
                        break;
                    }

                    blockSize++;
                }

                // If the block is large enough, we have succeeded
                if(blockSize >= regCount)
                    return {start, blockSize};

                // Increment start by block size, or by 1 if in non-free section
                int increment = blockSize > 0 ? blockSize : 1;

                start = align(start + increment, options);
            }

            return {-1, 0};
        }

        constexpr inline int Allocator::align(int start, AllocationOptions const& options)
        {
            AssertFatal(options.alignment <= 1 || options.alignmentPhase < options.alignment,
                        ShowValue(options.alignment),
                        ShowValue(options.alignmentPhase));

            if(options.alignment <= 1)
                return start;

            while((start % options.alignment) != options.alignmentPhase)
                start++;

            return start;
        }

        inline size_t Allocator::size() const
        {
            return m_registers.size();
        }

        inline int Allocator::maxUsed() const
        {
            return m_maxUsed;
        }

        inline int Allocator::useCount() const
        {
            return maxUsed() + 1;
        }

        inline bool Allocator::isFree(int idx) const
        {
            return m_registers[idx].expired();
        }

        inline int Allocator::currentlyFree() const
        {
            int rv = 0;
            for(int idx = 0; idx < size(); idx++)
                if(isFree(idx))
                    rv++;

            return rv;
        }

        inline void Allocator::free(std::vector<int> const& registers)
        {
            for(int idx : registers)
                m_registers[idx].reset();
        }
    }
}
