// Copyright (C) 2018-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_LIGHTCUT_TREE_NODE_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_LIGHTCUT_TREE_NODE_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/cpp_compat/intrinsics.hlsl>

// Default branching factor, 2, 4 or 8. Define it before the first include of any lightcut_tree header to change it.
#ifndef NBL_LIGHTCUT_TREE_ARITY
#define NBL_LIGHTCUT_TREE_ARITY 4
#endif

namespace nbl
{
namespace hlsl
{
namespace sampling
{

// One decoded child of a wide-node.
template<typename T>
struct LightcutTreeChild
{
   vector<T, 3> center;
   vector<T, 3> halfExtent;
   T            power;
};

// Decoded wide-node view: Arity children + per-slot leaf-bit mask. Arity is 2, 4 or 8, the packed mask is one byte.
template<typename T, uint32_t Arity = NBL_LIGHTCUT_TREE_ARITY>
struct LightcutTreeWideNode
{
   vector<T, 3>         origin;
   LightcutTreeChild<T> children[Arity];
   uint32_t             childLeafMask;
};

// Decoded leaf view, filled by the LeafAccessor (ex40 reads it off the emitter record, the bench leaves it zero).
template<typename T>
struct LightcutTreeLeaf
{
   vector<T, 3> bboxMin;
   vector<T, 3> bboxMax;
   uint32_t     emitterID;
};

} // namespace sampling
} // namespace hlsl
} // namespace nbl

#endif
