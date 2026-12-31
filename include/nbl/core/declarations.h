// Copyright (C) 2018-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#ifndef _NBL_CORE_DECLARATIONS_H_INCLUDED_
#define _NBL_CORE_DECLARATIONS_H_INCLUDED_

#include "nbl/core/decl/compile_config.h"

//overarching includes (compiler tricks mostly)
#include "nbl/macros.h"
#include "nbl/type_traits.h"

#include "nbl/core/decl/smart_refctd_ptr.h"
#include "nbl/core/decl/BaseClasses.h"
#include "nbl/core/decl/Types.h"

// TODO: split the rest into declarations and definitions
#include "CConcurrentObjectCache.h"
// allocator
#include "nbl/core/alloc/AddressAllocatorBase.h"
#include "nbl/core/alloc/AddressAllocatorConcurrencyAdaptors.h"
#include "nbl/core/alloc/address_allocator_traits.h"
#include "nbl/core/alloc/AlignedBase.h"
#include "nbl/core/alloc/aligned_allocator.h"
#include "nbl/core/alloc/AllocatorTrivialBases.h"
#include "nbl/core/alloc/GeneralpurposeAddressAllocator.h"
#include "nbl/core/alloc/IAddressAllocator.h"
#include "nbl/core/alloc/IAllocator.h"
#include "nbl/core/alloc/LinearAddressAllocator.h"
#include "nbl/core/alloc/null_allocator.h"
#include "nbl/core/alloc/PoolAddressAllocator.h"
#include "nbl/core/alloc/IteratablePoolAddressAllocator.h"
#include "nbl/core/alloc/StackAddressAllocator.h"
#include "nbl/core/alloc/SimpleBlockBasedAllocator.h"
// algorithm
#include "nbl/core/algorithm/radix_sort.h"
#include "nbl/core/algorithm/utility.h"
// containers
#include "nbl/core/containers/dynamic_array.h"
#include "nbl/core/containers/refctd_dynamic_array.h"
#include "nbl/core/containers/FixedCapacityDoublyLinkedList.h"
#include "nbl/core/containers/LRUCache.h"
#include "nbl/core/containers/CMemoryPool.h"
#include "nbl/core/containers/CObjectPool.h"
// hash functions
#include "nbl/core/hash/xxHash256.h"
#include "nbl/core/hash/blake.h"
// math
#include "nbl/builtin/hlsl/math/intutil.hlsl"
#include "nbl/builtin/hlsl/math/floatutil.hlsl"
#include "nbl/builtin/hlsl/math/rational.hlsl"
#include "nbl/builtin/hlsl/tgmath.hlsl"
#include "nbl/builtin/hlsl/colorspace/EOTF.hlsl"
#include "nbl/builtin/hlsl/colorspace/OETF.hlsl"
// memory
#include "nbl/core/memory/memory.h"
#include "nbl/core/memory/new_delete.h"
// samplers
#include "nbl/core/sampling/RandomSampler.h"
#include "nbl/core/sampling/SobolSampler.h"
#include "nbl/core/sampling/OwenSampler.h"
// parallel
#include "nbl/core/parallel/IThreadBound.h"
#include "nbl/core/parallel/unlock_guard.h"
// string
#include "nbl/core/string/stringutil.h"
#include "nbl/core/string/StringLiteral.h"
// util
#include "nbl/core/util/bitflag.h"
#include "nbl/core/util/to_underlying.h"

// other useful things
#include "nbl/core/EventDeferredHandler.h"
#include "nbl/core/IBuffer.h"
#include "nbl/core/IReferenceCounted.h"
#include "nbl/core/StorageTrivializer.h"
#include "nbl/core/SRAIIBasedExiter.h"
#include "nbl/core/SRange.h"
#include "nbl/core/Byteswap.h"
#include "nbl/core/atomic.h"
#include "nbl/core/decl/Types.h"

#endif