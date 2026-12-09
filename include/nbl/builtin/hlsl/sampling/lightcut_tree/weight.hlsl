// Copyright (C) 2018-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_LIGHTCUT_TREE_WEIGHT_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_LIGHTCUT_TREE_WEIGHT_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/cpp_compat/intrinsics.hlsl>
#include <nbl/builtin/hlsl/tgmath.hlsl>
#include <nbl/builtin/hlsl/sampling/lightcut_tree/node.hlsl>

namespace nbl
{
namespace hlsl
{
namespace sampling
{

// a child cluster's importance for the stochastic light-cut tree descent (Estevez-Kulla 2018), Mode picks the terms
template<typename T, uint32_t Mode>
struct LightcutTreeChildWeight
{
   // every term computed and the result selected: per-lane shading points make the facing tests diverge, so branches
   // would serialize the unrolled children; padding children decode to finite boxes, so the discarded terms stay finite
   static T compute(NBL_CONST_REF_ARG(LightcutTreeChild<T>) c, const vector<T, 3> x, const vector<T, 3> n)
   {
      const bool live = c.power > T(0);

      // Mode is a compile-time template argument, so DXC folds these tests and DCEs the unused branches.
      NBL_IF_CONSTEXPR(Mode == 2u) // uniform over live children
         return hlsl::select(live, T(1), T(0));
      NBL_IF_CONSTEXPR(Mode == 1u) // power only
         return hlsl::select(live, c.power, T(0));

      const T            halfDiagSq     = hlsl::dot(c.halfExtent, c.halfExtent);
      const vector<T, 3> dToCentroid    = c.center - x;
      const T            centroidDistSq = hlsl::dot(dToCentroid, dToCentroid);

      const T distToCentroidSq = hlsl::max(centroidDistSq, halfDiagSq);
      const T dotND            = hlsl::dot(n, dToCentroid);

      const bool fullyFacing = hlsl::select(dotND >= T(0), dotND * dotND >= distToCentroidSq - halfDiagSq, false);

      // sinAlpha^2 of the bbox's angular radius, <= 1 by the distance floor
      const T rcpDist    = rsqrt(distToCentroidSq);
      const T sinAlphaSq = halfDiagSq * rcpDist * rcpDist;
      const T cosAlpha   = sqrt(hlsl::max(T(1) - sinAlphaSq, T(0)));

      // cos(phi - alpha) = cosPhi * cosAlpha + sinPhi * sinAlpha, the second term from one sqrt of two factors each <= 1;
      // the equal sqrt((d^2 - dotND^2) * halfDiagSq) / d^2 overflows fp32 once d * halfDiag passes ~1.8e19
      const T cosPhi         = dotND * rcpDist;
      const T sinPhiSinAlpha = sqrt(hlsl::max(T(1) - cosPhi * cosPhi, T(0)) * sinAlphaSq);
      const T orientFactor   = hlsl::select(fullyFacing, T(1), hlsl::max(cosPhi * cosAlpha + sinPhiSinAlpha, T(0)));
      const bool contributes       = hlsl::select(live, orientFactor > T(0), false);

      T retval;
      NBL_IF_CONSTEXPR (Mode == 3u)
      {
         // Orientation only, NO distance: distance lives in the RIS resample target (numerator).
         retval = c.power * orientFactor;
      }
      else NBL_IF_CONSTEXPR (Mode == 4u)
      {
         // 1 - cosAlpha without a reciprocal: its series where the subtraction would cancel, the subtraction elsewhere
         const T oneMinusCosAlpha = hlsl::select(sinAlphaSq < T(0.01), sinAlphaSq * (T(0.5) + sinAlphaSq * (T(0.125) + sinAlphaSq * T(0.0625))), T(1) - cosAlpha);
         retval = c.power * oneMinusCosAlpha * orientFactor;
      }
      else
      {
         // Mode 0:
         const vector<T, 3> dNear     = hlsl::max<vector<T, 3> >(hlsl::abs(dToCentroid) - c.halfExtent, promote<vector<T, 3> >(T(0)));
         const T            minDistSq = hlsl::dot(dNear, dNear);
         const T            distSq    = hlsl::max(minDistSq, halfDiagSq);
         retval = c.power * orientFactor / distSq;
      }
      return hlsl::select(contributes, retval, T(0));
   }
};

} // namespace sampling
} // namespace hlsl
} // namespace nbl

#endif
