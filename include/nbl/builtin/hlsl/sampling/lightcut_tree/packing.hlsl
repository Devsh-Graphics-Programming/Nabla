// Copyright (C) 2018-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_LIGHTCUT_TREE_PACKING_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_LIGHTCUT_TREE_PACKING_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/cpp_compat/intrinsics.hlsl>
#include <nbl/builtin/hlsl/tgmath.hlsl>
#include <nbl/builtin/hlsl/bit.hlsl>
#include <nbl/builtin/hlsl/sampling/lightcut_tree/node.hlsl>

namespace nbl
{
namespace hlsl
{
namespace sampling
{

// packed CWBVH-N wide node shared by the CPU builder and GPU accessor: 16 B header + 4 B per child in whole uint4s
template<uint32_t Arity = NBL_LIGHTCUT_TREE_ARITY>
struct LightcutTreePackedWideNode
{
   // the leaf mask is 8 bits, one per child
   static_assert(Arity == 2u || Arity == 4u || Arity == 8u, "the light tree's Arity must be 2, 4 or 8");
   // uint4 taps holding the children, the slots past Arity are padding
   NBL_CONSTEXPR_STATIC_INLINE uint32_t ChildTaps = (Arity + 3u) / 4u;

   float32_t3 origin;
   uint32_t   expMask;                // 8b exponent x | 8b exponent y | 8b exponent z | 8b leaf mask
   uint32_t4  childPacked[ChildTaps]; // per child: 12b qLo | 12b qHi | 8b power relative to the strongest sibling
};

// ---- encode ----

// smallest biased exponent b with 2^(b-127) >= extent, 0 for a degenerate axis
inline uint32_t lightcutTreePickBiasedExp(const float32_t extent)
{
   if (!(extent > float32_t(0)))
      return 0u;
   const int32_t e = _static_cast<int32_t>(ceil(log2(extent)));
   return _static_cast<uint32_t>(hlsl::clamp(127 + e, 0, 255));
}

// one exponent per axis as in CWBVH, so a flat or thin cluster keeps full precision on its thin axes
inline vector<uint32_t, 3> lightcutTreePickBiasedExp(NBL_CONST_REF_ARG(vector<float32_t, 3>) extent)
{
   return vector<uint32_t, 3>(lightcutTreePickBiasedExp(extent.x), lightcutTreePickBiasedExp(extent.y), lightcutTreePickBiasedExp(extent.z));
}

// 2^(b-127)/15 via the fp32 bit pattern (bias 127 already matches IEEE-754).
inline float32_t lightcutTreeBiasedExpToScale(const uint32_t biasedExp)
{
   const uint32_t bits = (biasedExp & 0xFFu) << 23u;
   return bit_cast<float32_t>(bits) * (float32_t(1) / float32_t(15));
}

inline vector<float32_t, 3> lightcutTreeBiasedExpToScale(NBL_CONST_REF_ARG(vector<uint32_t, 3>) biasedExp)
{
   return vector<float32_t, 3>(lightcutTreeBiasedExpToScale(biasedExp.x), lightcutTreeBiasedExpToScale(biasedExp.y), lightcutTreeBiasedExpToScale(biasedExp.z));
}

// one axis to [0,15], floor for the min and ceil for the max so the decoded box contains the true one
template<bool CeilMode>
uint32_t lightcutTreeQuantize4(const float32_t x, const float32_t invStep)
{
   const float32_t q = CeilMode ? ceil(x * invStep) : floor(x * invStep);
   return _static_cast<uint32_t>(hlsl::clamp(q, float32_t(0), float32_t(15)));
}

// relative to the strongest sibling so the largest child uses the full 8 bits; the descent only compares siblings, so no
// absolute power is stored. ceil, floored to 1, keeps every live child reachable and never under-weights a dim one.
inline uint32_t lightcutTreePackRelPower(const float32_t childPower, const float32_t maxSiblingPowerSafe)
{
   if (!(childPower > float32_t(0)))
      return 0u;
   const float32_t f = hlsl::clamp(childPower / maxSiblingPowerSafe, float32_t(0), float32_t(1));
   return _static_cast<uint32_t>(hlsl::clamp(ceil(f * float32_t(255)), float32_t(1), float32_t(255)));
}

inline uint32_t lightcutTreePackChild(NBL_CONST_REF_ARG(vector<float32_t, 3>) loRel, NBL_CONST_REF_ARG(vector<float32_t, 3>) hiRel, NBL_CONST_REF_ARG(vector<float32_t, 3>) scale, const float32_t childPower, const float32_t maxSiblingPowerSafe)
{
   const vector<float32_t, 3> invStep = vector<float32_t, 3>(
      (scale.x > float32_t(0)) ? (float32_t(1) / scale.x) : float32_t(0),
      (scale.y > float32_t(0)) ? (float32_t(1) / scale.y) : float32_t(0),
      (scale.z > float32_t(0)) ? (float32_t(1) / scale.z) : float32_t(0));
   const uint32_t qLo      = lightcutTreeQuantize4<false>(loRel.x, invStep.x) | (lightcutTreeQuantize4<false>(loRel.y, invStep.y) << 4u) | (lightcutTreeQuantize4<false>(loRel.z, invStep.z) << 8u);
   const uint32_t qHi      = lightcutTreeQuantize4<true>(hiRel.x, invStep.x) | (lightcutTreeQuantize4<true>(hiRel.y, invStep.y) << 4u) | (lightcutTreeQuantize4<true>(hiRel.z, invStep.z) << 8u);
   const uint32_t relPower = lightcutTreePackRelPower(childPower, maxSiblingPowerSafe);
   return (qLo & 0xFFFu) | ((qHi & 0xFFFu) << 12u) | ((relPower & 0xFFu) << 24u);
}

// Assemble bytes 12-15 from the per-axis exponents and the leaf mask (one bit per child, up to 8).
inline uint32_t lightcutTreePackExpMask(NBL_CONST_REF_ARG(vector<uint32_t, 3>) biasedExp, const uint32_t childLeafMask)
{
   return (biasedExp.x & 0xFFu) | ((biasedExp.y & 0xFFu) << 8u) | ((biasedExp.z & 0xFFu) << 16u) | ((childLeafMask & 0xFFu) << 24u);
}

// ---- decode ----

// exact float of an integer below 2^23 through the mantissa bits, full-rate ALU instead of a quarter-rate conversion
inline float32_t lightcutTreeSmallUintToFloat(const uint32_t q)
{
   return bit_cast<float32_t>(q | 0x4B000000u) - float32_t(8388608.0);
}

inline vector<float32_t, 3> lightcutTreeSmallUintToFloat(NBL_CONST_REF_ARG(vector<uint32_t, 3>) q)
{
   return vector<float32_t, 3>(lightcutTreeSmallUintToFloat(q.x), lightcutTreeSmallUintToFloat(q.y), lightcutTreeSmallUintToFloat(q.z));
}

// full wide-node decode: one grid scale per axis; childPower = relPower/255, only meaningful against its siblings
template<typename T, uint32_t Arity>
LightcutTreeWideNode<T, Arity> lightcutTreeUnpackWideNode(NBL_CONST_REF_ARG(LightcutTreePackedWideNode<Arity>) packed)
{
   LightcutTreeWideNode<T, Arity> decoded;
   decoded.origin                             = vector<T, 3>(packed.origin);
   const vector<uint32_t, 3>      biasedExp   = vector<uint32_t, 3>(packed.expMask & 0xFFu, (packed.expMask >> 8u) & 0xFFu, (packed.expMask >> 16u) & 0xFFu);
   const vector<T, 3>             halfScale   = T(0.5) * vector<T, 3>(lightcutTreeBiasedExpToScale(biasedExp));
   decoded.childLeafMask                      = (packed.expMask >> 24u) & 0xFFu;

   // unrolled, a dynamic index into decoded.children would put the array in scratch
   NBL_UNROLL
   for (uint32_t s = 0u; s < Arity; ++s)
   {
      const uint32_t            cp  = packed.childPacked[s >> 2u][s & 3u];
      const vector<uint32_t, 3> qLo = vector<uint32_t, 3>(cp & 0xFu, (cp >> 4u) & 0xFu, (cp >> 8u) & 0xFu);
      const vector<uint32_t, 3> qHi = vector<uint32_t, 3>((cp >> 12u) & 0xFu, (cp >> 16u) & 0xFu, (cp >> 20u) & 0xFu);
      const vector<T, 3>        lo  = vector<T, 3>(lightcutTreeSmallUintToFloat(qLo));
      const vector<T, 3>        hi  = vector<T, 3>(lightcutTreeSmallUintToFloat(qHi));
      decoded.children[s].center     = (hi + lo) * halfScale;
      decoded.children[s].halfExtent = (hi - lo) * halfScale;
      decoded.children[s].power   = T(lightcutTreeSmallUintToFloat(cp >> 24u)) * (T(1) / T(255));
   }
   return decoded;
}

} // namespace sampling
} // namespace hlsl
} // namespace nbl

#endif
