#ifndef _NBL_HLSL_SCAN_CHAINED_SCAN_INCLUDED_
#define _NBL_HLSL_SCAN_CHAINED_SCAN_INCLUDED_

#include "nbl/builtin/hlsl/concepts/accessors/device_arithmetic.hlsl"
#include "nbl/builtin/hlsl/workgroup2/arithmetic.hlsl"

groupshared bool sIsLocked;
groupshared uint16_t sCurrGroupIdx;

namespace nbl
{
namespace hlsl
{
namespace scan
{

namespace impl
{
template<uint16_t WorkgroupSizeLog2, uint16_t VirtualWorkgroupSize, uint16_t ItemsPerInvocation>
struct WorkgroupDataProxy
{
    using dtype_t = vector<uint32_t, ItemsPerInvocation>;

    NBL_CONSTEXPR_STATIC_INLINE uint32_t WorkgroupSize = 1u << WorkgroupSizeLog2;
    NBL_CONSTEXPR_STATIC_INLINE uint16_t PreloadedDataCount = uint16_t(VirtualWorkgroupSize / WorkgroupSize);

    static WorkgroupDataProxy<WorkgroupSizeLog2, VirtualWorkgroupSize, ItemsPerInvocation> create(const uint64_t inputBuf, const uint64_t outputBuf, const uint16_t workgroupId)
    {
        WorkgroupDataProxy<WorkgroupSizeLog2, VirtualWorkgroupSize, ItemsPerInvocation> retval;
        retval.accessor = DoubleLegacyBdaAccessor<dtype_t>::create(inputBuf, outputBuf);
        retval.workgroupID = workgroupId;
        return retval;
    }

    template<typename AccessType, typename IndexType>
    void get(const IndexType ix, NBL_REF_ARG(AccessType) value)
    {
        value = preloaded[ix>>WorkgroupSizeLog2];
    }
    template<typename AccessType, typename IndexType>
    void set(const IndexType ix, const AccessType value)
    {
        preloaded[ix>>WorkgroupSizeLog2] = value;
    }

    void preload()
    {
        const uint16_t invocIx = workgroup::SubgroupContiguousIndex();
        NBL_UNROLL
        for (uint16_t idx = 0; idx < PreloadedDataCount; idx++)
            accessor.get(workgroupID * VirtualWorkgroupSize + idx * WorkgroupSize + invocIx, preloaded[idx]);
    }

    void workgroupExecutionAndMemoryBarrier()
    {
        spirv::controlBarrier(spv::ScopeWorkgroup, spv::ScopeWorkgroup, spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask);
        //glsl::memoryBarrierShared(); implied by the above
    }

    DoubleLegacyBdaAccessor<dtype_t> accessor;
    dtype_t preloaded[PreloadedDataCount];
    uint32_t workgroupID;
};

template<class Config, class BinOp, bool Exclusive, class device_capabilities>
struct Scan
{
    using scalar_t = typename BinOp::type_t;
    using vector_t = vector<scalar_t, Config::ItemsPerInvocation_0>;   // data accessor needs to be this type
    using binop_t = BinOp;

    NBL_CONSTEXPR_STATIC_INLINE uint32_t Flag_NotReady = 0;
    NBL_CONSTEXPR_STATIC_INLINE uint32_t Flag_Reduction = 1;    // workgroup only has local reduction ready
    NBL_CONSTEXPR_STATIC_INLINE uint32_t Flag_Inclusive = 2;    // workgroup has summed all preceding groups and added to own sum
    NBL_CONSTEXPR_STATIC_INLINE uint32_t Flag_Mask = 3;
    
    NBL_CONSTEXPR_STATIC_INLINE uint16_t Flag_Shift = 2;

    // IMPORTANT NOTE: for binary operations scalar precision, we reserve two bits for packing extra flags
    // thus, the user will only get 30-bit precision if they use uint32_t

    NBL_CONSTEXPR_STATIC_INLINE uint32_t WorkgroupSize = 1u << Config::WorkgroupSizeLog2;
    NBL_CONSTEXPR_STATIC_INLINE uint16_t ItemsPerInvoc = uint16_t(Config::VirtualWorkgroupSize / WorkgroupSize);
    NBL_CONSTEXPR_STATIC_INLINE uint16_t MaxSpinCount = uint16_t(4u);

    template<class DataAccessor, class ScratchAccessor, class ReductionAccessor, class WorkgroupCounter>
    void __call(NBL_REF_ARG(DataAccessor) dataAccessor, NBL_REF_ARG(ScratchAccessor) scratchAccessor, NBL_REF_ARG(ReductionAccessor) workgroupReduction, NBL_REF_ARG(WorkgroupCounter) workgroupCounter)
    {        
        const uint16_t invocIx = workgroup::SubgroupContiguousIndex();
        if (invocIx == 0u)
        {
            // Vulkan doesn't promise that workgroups start in ID order, or that a lower-numbered workgroup ever makes progress while a higher one spins.
            // That's why we get our id (ticket) with an atomic counter on first thread of the workgroup. 
            // We have fallbacks for these scenarios, so this is mostly for avoiding the fallback paths when we can, and it's also good practice'.
            // const uint32_t id = workgroupCounter.atomicAdd(0u, 1u);
            const uint32_t id = spirv::atomicIAdd<uint32_t>(workgroupCounter.ptr.template deref().__get_spv_ptr(), spv::ScopeDevice, spv::MemorySemanticsMaskNone, 1u);
            sCurrGroupIdx = _static_cast<uint16_t>(id);
            sIsLocked = true;
        }
        // scratchAccessor.workgroupExecutionAndMemoryBarrier();
        spirv::controlBarrier(spv::ScopeWorkgroup, spv::ScopeWorkgroup, spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask);

        uint16_t workgroupId = sCurrGroupIdx;

        binop_t binop;
        using wg_data_proxy_t = WorkgroupDataProxy<Config::WorkgroupSizeLog2,Config::VirtualWorkgroupSize,Config::ItemsPerInvocation_0>;
        wg_data_proxy_t wgDataAccessor = wg_data_proxy_t::create(dataAccessor.getInputBufAddr(), dataAccessor.getOutputBufAddr(), workgroupId);
        scalar_t currGroupReduction;
        {
            wgDataAccessor.preload();

            // should be the last element of the last workgroup thread
            // don't know what it's like if virtual workgroup size doesn't divide by workgroup size exactly
            const uint32_t lastInvocIx = spirv::SubgroupSize * spirv::NumSubgroups - 1u;
            scalar_t lastElem;
            if (invocIx == lastInvocIx)
                lastElem = wgDataAccessor.preloaded[wg_data_proxy_t::PreloadedDataCount-1u][Config::ItemsPerInvocation_0-1u];

            if (Exclusive)
                workgroup2::exclusive_scan<Config,BinOp,device_capabilities>::template __call<wg_data_proxy_t, ScratchAccessor>(wgDataAccessor, scratchAccessor);
            else
                workgroup2::inclusive_scan<Config,BinOp,device_capabilities>::template __call<wg_data_proxy_t, ScratchAccessor>(wgDataAccessor, scratchAccessor);
            // scratchAccessor.workgroupExecutionAndMemoryBarrier();
            spirv::controlBarrier(spv::ScopeWorkgroup, spv::ScopeWorkgroup, spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask);

            if (invocIx == lastInvocIx)
            {
                currGroupReduction = wgDataAccessor.preloaded[wg_data_proxy_t::PreloadedDataCount-1u][Config::ItemsPerInvocation_0-1u];
                if (Exclusive)
                    currGroupReduction = binop(currGroupReduction, lastElem);
                scratchAccessor.template set<scalar_t, uint32_t>(0u, currGroupReduction);
            }
            // scratchAccessor.workgroupExecutionAndMemoryBarrier();
            spirv::controlBarrier(spv::ScopeWorkgroup, spv::ScopeWorkgroup, spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask);

            scratchAccessor.template get<scalar_t, uint32_t>(0u, currGroupReduction);
        }

        if (invocIx == 0u)
        {
            const scalar_t storeVal = hlsl::mix(Flag_Inclusive, Flag_Reduction, workgroupId > 0u) | currGroupReduction << Flag_Shift;
            // workgroupReduction.atomicStore(workgroupId, storeVal);
            bda::__ptr<scalar_t> target = workgroupReduction.ptr + workgroupId;
            spirv::atomicStore(target.template deref().__get_spv_ptr(), spv::ScopeDevice, spv::MemorySemanticsReleaseMask | spv::MemorySemanticsUniformMemoryMask, storeVal);
        }

        if (workgroupId > 0u)
        {
            bool locked = sIsLocked;

            scalar_t prevReduction = binop_t::identity;
            uint16_t lookbackIx = workgroupId - uint16_t(1u);

            while (locked)
            {
                // lookback: try to get reduction from previous workgroups
                if (invocIx == 0u)
                {
                    uint16_t spinCount = uint16_t(0u);
                    [loop]
                    while (spinCount < MaxSpinCount)
                    {
                        scalar_t flagPayload;
                        workgroupReduction.template get<scalar_t, uint32_t>(lookbackIx, flagPayload);

                        if ((flagPayload & Flag_Mask) > Flag_NotReady)
                        {
                            spinCount = uint16_t(0u);
                            prevReduction = binop(prevReduction, flagPayload >> Flag_Shift);
                            if ((flagPayload & Flag_Mask) == Flag_Inclusive)
                            {
                                const scalar_t storeVal = Flag_Inclusive | (binop(prevReduction, currGroupReduction) << Flag_Shift);
                                // workgroupReduction.atomicStore(workgroupId, storeVal);
                                bda::__ptr<scalar_t> target = workgroupReduction.ptr + workgroupId;
                                spirv::atomicStore(target.template deref().__get_spv_ptr(), spv::ScopeDevice, spv::MemorySemanticsReleaseMask | spv::MemorySemanticsUniformMemoryMask, storeVal);
                                scratchAccessor.template set<scalar_t, uint32_t>(0u, prevReduction);
                                sIsLocked = false;
                                break;
                            }
                            else
                                lookbackIx--;
                        }
                        else
                            spinCount++;
                    }

                    // broadcast id and prepare to do reduction ourselves
                    if (spinCount == MaxSpinCount)
                        sCurrGroupIdx = lookbackIx;
                }
                // scratchAccessor.workgroupExecutionAndMemoryBarrier();
                spirv::controlBarrier(spv::ScopeWorkgroup, spv::ScopeWorkgroup, spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask);

                locked = sIsLocked;
                // Fallback path: we spun to MaxSpinCount, but no previous workgroup had their global reduction ready (Flag_Inclusive).
                // So we try to do reduction for all previous work groups one by one until we find a Flag_Inclusive
                if (locked)
                {
                    // do reduction for lookbackIx workgroup
                    uint16_t fallbackGroupId = sCurrGroupIdx;

                    wg_data_proxy_t fallbackDataAccessor = wg_data_proxy_t::create(dataAccessor.getInputBufAddr(), dataAccessor.getOutputBufAddr(), fallbackGroupId);
                    fallbackDataAccessor.preload();
                    scalar_t fallbackReduction = workgroup2::reduction<Config,BinOp,device_capabilities>::template __call<wg_data_proxy_t, ScratchAccessor>(fallbackDataAccessor, scratchAccessor);

                    if (invocIx == 0u)
                    {
                        const scalar_t storeVal = hlsl::mix(Flag_Inclusive, Flag_Reduction, fallbackGroupId > 0u) | (fallbackReduction << Flag_Shift);
                        // const scalar_t fallbackPayload = workgroupReduction.atomicMax(fallbackGroupId, storeVal);
                        bda::__ptr<scalar_t> fallbackTarget = workgroupReduction.ptr + fallbackGroupId;
                        const scalar_t fallbackPayload = spirv::atomicUMax<scalar_t>(fallbackTarget.template deref().__get_spv_ptr(), spv::ScopeDevice, spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsUniformMemoryMask, storeVal);

                        prevReduction = binop(prevReduction, hlsl::mix(fallbackReduction, fallbackPayload >> Flag_Shift, fallbackPayload > scalar_t(0.0)));
                        if (fallbackGroupId == 0u || (fallbackPayload & Flag_Mask) == Flag_Inclusive)
                        {
                            const scalar_t storeVal = Flag_Inclusive | (binop(prevReduction, currGroupReduction) << Flag_Shift);
                            // workgroupReduction.atomicStore(workgroupId, storeVal);
                            bda::__ptr<scalar_t> target = workgroupReduction.ptr + workgroupId;
                            spirv::atomicStore(target.template deref().__get_spv_ptr(), spv::ScopeDevice, spv::MemorySemanticsReleaseMask | spv::MemorySemanticsUniformMemoryMask, storeVal);
                            scratchAccessor.template set<scalar_t, uint32_t>(0u, prevReduction);
                            sIsLocked = false;
                        }
                        else
                            lookbackIx--;
                    }
                    // scratchAccessor.workgroupExecutionAndMemoryBarrier();
                    spirv::controlBarrier(spv::ScopeWorkgroup, spv::ScopeWorkgroup, spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask);

                    locked = sIsLocked;
                }
            }
        }
        // scratchAccessor.workgroupExecutionAndMemoryBarrier();
        spirv::controlBarrier(spv::ScopeWorkgroup, spv::ScopeWorkgroup, spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask);

        dataAccessor.initAtWorkgroupID(workgroupId);

        scalar_t prevReduction = binop_t::identity;
        if (workgroupId)
            scratchAccessor.template get<scalar_t, uint32_t>(0u, prevReduction);

        NBL_UNROLL
        for (uint16_t idx = 0; idx < wg_data_proxy_t::PreloadedDataCount; idx++)
        {
            vector_t data = wgDataAccessor.preloaded[idx];
            NBL_UNROLL
            for (uint16_t i = 0; i < Config::ItemsPerInvocation_0; i++)
                data[i] = binop(prevReduction, data[i]);
            dataAccessor.template set<vector_t, uint32_t>(idx * WorkgroupSize + invocIx, data);
        }
    }
};
}

template<class Config, class BinOp, class device_capabilities=void NBL_PRIMARY_REQUIRES(workgroup2::is_configuration_v<Config>)
struct inclusive_scan
{
    using scalar_t = typename BinOp::type_t;

    template<class DataAccessor, class ScratchAccessor, class ReductionAccessor, class WorkgroupCounter NBL_FUNC_REQUIRES(concepts::accessors::GenericDataAccessor<DataAccessor,scalar_t,uint32_t> && concepts::accessors::GenericSharedMemoryAccessor<ScratchAccessor,scalar_t,uint32_t> && DeviceReductionsAccessor<ReductionAccessor,scalar_t> && GenericAtomicArithmeticAccessor<WorkgroupCounter>)
    static void __call(NBL_REF_ARG(DataAccessor) dataAccessor, NBL_REF_ARG(ScratchAccessor) scratchAccessor, NBL_REF_ARG(ReductionAccessor) workgroupReduction, NBL_REF_ARG(WorkgroupCounter) counter)
    {
        impl::Scan<Config,BinOp,false,device_capabilities> fn;
        fn.template __call<DataAccessor,ScratchAccessor>(dataAccessor, scratchAccessor, workgroupReduction, counter);
    }
};

template<class Config, class BinOp, class device_capabilities=void NBL_PRIMARY_REQUIRES(workgroup2::is_configuration_v<Config>)
struct exclusive_scan
{
    using scalar_t = typename BinOp::type_t;

    template<class DataAccessor, class ScratchAccessor, class ReductionAccessor, class WorkgroupCounter NBL_FUNC_REQUIRES(concepts::accessors::GenericDataAccessor<DataAccessor,scalar_t,uint32_t> && concepts::accessors::GenericSharedMemoryAccessor<ScratchAccessor,scalar_t,uint32_t> && DeviceReductionsAccessor<ReductionAccessor,scalar_t> && GenericAtomicArithmeticAccessor<WorkgroupCounter>)
    static void __call(NBL_REF_ARG(DataAccessor) dataAccessor, NBL_REF_ARG(ScratchAccessor) scratchAccessor, NBL_REF_ARG(ReductionAccessor) workgroupReduction, NBL_REF_ARG(WorkgroupCounter) counter)
    {
        impl::Scan<Config,BinOp,true,device_capabilities> fn;
        fn.template __call<DataAccessor,ScratchAccessor>(dataAccessor, scratchAccessor, workgroupReduction, counter);
    }
};

}
}
}

#endif
