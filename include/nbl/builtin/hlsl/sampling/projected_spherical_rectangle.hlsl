// Copyright (C) 2018-2023 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_PROJECTED_SPHERICAL_RECTANGLE_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_PROJECTED_SPHERICAL_RECTANGLE_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/limits.hlsl>
#include <nbl/builtin/hlsl/math/functions.hlsl>
#include <nbl/builtin/hlsl/sampling/bilinear.hlsl>
#include <nbl/builtin/hlsl/sampling/spherical_rectangle.hlsl>

namespace nbl
{
namespace hlsl
{
namespace sampling
{

// "Practical Warps" projected solid angle sampler for spherical rectangles.
//
// How it works:
//   1. Build a bilinear patch from NdotL at each of the 4 corner directions
//   2. Warp uniform [0,1]^2 through the bilinear to importance-sample NdotL
//   3. Feed the warped UV into the solid angle sampler to get a rect offset
//   4. PDF = (1/SolidAngle) * bilinearPdf
template<typename T, bool UsePdfAsWeight = true>
struct ProjectedSphericalRectangle
{
   using scalar_type  = T;
   using vector2_type = vector<T, 2>;
   using vector3_type = vector<T, 3>;
   using vector4_type = vector<T, 4>;

   // BackwardTractableSampler concept types
   using domain_type   = vector2_type;
   using codomain_type = vector3_type;
   using density_type  = scalar_type;
   using weight_type   = density_type;

   struct cache_type
   {
      typename Bilinear<scalar_type>::cache_type bilinearCache;
      scalar_type sphrectPdf; // inner pdf at the warped point: 1/solidAngle, or the area-fallback Jacobian for small rects
      scalar_type absNdotL; // UsePdfAsWeight==false only, in whichever frame the direction was generated
   };

   // Shared finalization for both create() overloads: builds the bilinear patch, the inner sphrect
   // sampler, and the UsePdfAsWeight=false extras. The two overloads differ only in how they
   // compute bxdfPdfAtVertex (worldspace corner normalizations vs local-frame rsqrt(lenSq)).
   // rcpLenCorner = shapes::SphericalRectangle::cornerRcpLenFromLocal(sa.r0, extents), shared with __cornerCosines.
   static ProjectedSphericalRectangle<T, UsePdfAsWeight> create(NBL_CONST_REF_ARG(shapes::SphericalRectangle<T>) shape, NBL_CONST_REF_ARG(typename shapes::SphericalRectangle<T>::solid_angle_type) sa,
      const vector4_type bxdfPdfAtVertex, const vector4_type rcpLenCorner, const vector3_type _receiverNormal)
   {
      ProjectedSphericalRectangle<T, UsePdfAsWeight> retval;
      retval.bilinearPatch = Bilinear<scalar_type>::create(bxdfPdfAtVertex);
      // Reuse solid_angle_type to avoid recomputing mul(basis, origin - observer)
      retval.sphrect = SphericalRectangle<T>::create(shape.basis, sa, shape.extents);
      NBL_IF_CONSTEXPR(!UsePdfAsWeight)
      {
         retval.receiverNormal      = _receiverNormal;
         retval.receiverNormalLocal = hlsl::mul(shape.basis, _receiverNormal);
         // MIS-only denominator; <true> swaps the 4 acos for acos_csc_approx (consistent both sides, so unbiased).
         retval.projSolidAngle      = shapes::SphericalRectangle<T>::template projectedSolidAngleFromPrecomputed<false>(sa, shape.extents, rcpLenCorner, retval.receiverNormalLocal);
      }
      return retval;
   }

   // floor relative to the brightest corner: below-horizon corners clamp to 0 and would collapse the patch into 1/pdf fireflies
   static vector4_type __floorCorners(const vector4_type corners)
   {
      const scalar_type relativeFloor = _static_cast<scalar_type>(1.0 / 16.0);
      const scalar_type peak          = hlsl::max(hlsl::max(corners.x, corners.y), hlsl::max(corners.z, corners.w));
      return hlsl::max(corners, hlsl::promote<vector4_type>(peak * relativeFloor));
   }

   // Shouldn't produce NAN if all corners have 0 proj solid angle due to min density adds/clamps in the linear sampler
   static ProjectedSphericalRectangle<T, UsePdfAsWeight> create(NBL_CONST_REF_ARG(shapes::CompressedSphericalRectangle<T>) compressed, const vector3_type observer, const vector3_type _receiverNormal, const bool _receiverWasBSDF)
   {
      // 4 normalized worldspace corners dotted with the worldspace receiver normal. Avoids the
      // mul(basis, receiverNormal) data dependency of the uncompressed overload so these 4
      // normalize+dot chains can pipeline alongside the basis/solid-angle work below.
      const vector3_type c0   = compressed.origin - observer;
      const vector3_type c1   = c0 + compressed.right;
      const vector3_type c2   = c0 + compressed.up;
      const vector3_type c3   = c1 + compressed.up;
      const vector4_type dots = vector4_type(
         hlsl::dot(hlsl::normalize(c0), _receiverNormal),
         hlsl::dot(hlsl::normalize(c1), _receiverNormal),
         hlsl::dot(hlsl::normalize(c2), _receiverNormal),
         hlsl::dot(hlsl::normalize(c3), _receiverNormal));
      const scalar_type minimumProjSolidAngle = _static_cast<scalar_type>(0.0);
      const vector4_type bxdfPdfAtVertex      = __floorCorners(math::conditionalAbsOrMax(_receiverWasBSDF, dots, hlsl::promote<vector4_type>(minimumProjSolidAngle)));

      const shapes::SphericalRectangle<T> shape                         = shapes::SphericalRectangle<T>::create(compressed);
      const typename shapes::SphericalRectangle<T>::solid_angle_type sa = shape.solidAngle(observer);
      return create(shape, sa, bxdfPdfAtVertex, shapes::SphericalRectangle<T>::cornerRcpLenFromLocal(sa.r0, shape.extents), _receiverNormal);
   }

   // dot(normalize(corner_i), n) in the rectangle frame from the shared corner rsqrt; bilinear order v00, v10, v01, v11
   static vector4_type __cornerCosines(const vector3_type r0, const vector2_type extents, const vector4_type rcpLenCorner, const vector3_type n, const bool _receiverWasBSDF)
   {
      const scalar_type base_dot = hlsl::dot(r0, n);
      const scalar_type dx       = extents.x * n.x;
      const scalar_type dy       = extents.y * n.y;
      const vector4_type dots    = vector4_type(base_dot, base_dot + dx, base_dot + dy, base_dot + dx + dy);

      // rcpLenCorner is in corner order (x0y0, x1y0, x1y1, x0y1); bilinear wants (x0y0, x1y0, x0y1, x1y1)
      const scalar_type minimumProjSolidAngle = _static_cast<scalar_type>(0.0);
      return __floorCorners(math::conditionalAbsOrMax(_receiverWasBSDF, dots * rcpLenCorner.xywz, hlsl::promote<vector4_type>(minimumProjSolidAngle)));
   }

   // Shouldn't produce NAN if all corners have 0 proj solid angle due to min density adds/clamps in the linear sampler
   static ProjectedSphericalRectangle<T, UsePdfAsWeight> create(NBL_CONST_REF_ARG(shapes::SphericalRectangle<T>) shape, const vector3_type observer, const vector3_type _receiverNormal, const bool _receiverWasBSDF)
   {
      const vector3_type n                                              = hlsl::mul(shape.basis, _receiverNormal);
      const typename shapes::SphericalRectangle<T>::solid_angle_type sa = shape.solidAngle(observer);
      const vector4_type rcpLenCorner                                   = shapes::SphericalRectangle<T>::cornerRcpLenFromLocal(sa.r0, shape.extents);
      return create(shape, sa, __cornerCosines(sa.r0, shape.extents, rcpLenCorner, n, _receiverWasBSDF), rcpLenCorner, _receiverNormal);
   }

   // Orthonormal basis + local r0 (observer at 0) straight in: no normalize/cross round-trip through CompressedSphericalRectangle
   static ProjectedSphericalRectangle<T, UsePdfAsWeight> create(NBL_CONST_REF_ARG(matrix<T, 3, 3>) basis, const vector3_type r0, const vector2_type extents, const vector3_type _receiverNormal, const bool _receiverWasBSDF)
   {
      shapes::SphericalRectangle<T> shape;
      shape.origin  = hlsl::promote<vector3_type>(_static_cast<scalar_type>(0.0));
      shape.basis   = basis;
      shape.extents = extents;
      const vector3_type n                                              = hlsl::mul(basis, _receiverNormal);
      const typename shapes::SphericalRectangle<T>::solid_angle_type sa = shapes::SphericalRectangle<T>::solidAngleFromLocal(r0, extents);
      const vector4_type rcpLenCorner                                   = shapes::SphericalRectangle<T>::cornerRcpLenFromLocal(r0, extents);
      return create(shape, sa, __cornerCosines(r0, extents, rcpLenCorner, n, _receiverWasBSDF), rcpLenCorner, _receiverNormal);
   }

   // returns a normalized 3D direction in the local frame
   codomain_type generateNormalizedLocal(const domain_type u, NBL_REF_ARG(cache_type) cache, NBL_REF_ARG(scalar_type) hitDist) NBL_CONST_MEMBER_FUNC
   {
      const vector2_type warped = bilinearPatch.generate(u, cache.bilinearCache);
      typename SphericalRectangle<scalar_type>::cache_type sphrectCache;
      const vector3_type dir = sphrect.generateNormalizedLocal(warped, sphrectCache, hitDist);
      cache.sphrectPdf       = sphrectCache.pdf;
      NBL_IF_CONSTEXPR(!UsePdfAsWeight)
         cache.absNdotL = hlsl::abs(hlsl::dot(dir, receiverNormalLocal));
      return dir;
   }

   // returns the hit point on the rectangle plane in the local frame's XY (includes the r0 corner), z is sphrect.r0.z
   vector2_type generateLocalBasisXY(const domain_type u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
   {
      const vector2_type warped = bilinearPatch.generate(u, cache.bilinearCache);
      typename SphericalRectangle<scalar_type>::cache_type sphrectCache;
      const vector2_type xy = sphrect.generateLocalBasisXY(warped, sphrectCache);
      cache.sphrectPdf      = sphrectCache.pdf;
      NBL_IF_CONSTEXPR(!UsePdfAsWeight)
      {
         const vector3_type dir = vector3_type(xy, sphrect.r0.z);
         cache.absNdotL         = hlsl::abs(hlsl::dot(dir, receiverNormalLocal)) * hlsl::rsqrt(hlsl::dot(dir, dir));
      }
      return xy;
   }

   // returns a unnormalized 3D direction in the global frame
   codomain_type generateUnnormalized(const domain_type u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
   {
      const vector2_type warped = bilinearPatch.generate(u, cache.bilinearCache);
      typename SphericalRectangle<scalar_type>::cache_type sphrectCache;
      const vector3_type dir = sphrect.generateUnnormalized(warped, sphrectCache);
      cache.sphrectPdf       = sphrectCache.pdf;
      NBL_IF_CONSTEXPR(!UsePdfAsWeight)
         cache.absNdotL = hlsl::abs(hlsl::dot(dir, receiverNormal)) * hlsl::rsqrt(hlsl::dot(dir, dir));
      return dir;
   }

   // returns a normalized 3D direction in the global frame
   codomain_type generate(const domain_type u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
   {
      const vector2_type warped = bilinearPatch.generate(u, cache.bilinearCache);
      typename SphericalRectangle<scalar_type>::cache_type sphrectCache;
      const vector3_type dir = sphrect.generate(warped, sphrectCache);
      cache.sphrectPdf       = sphrectCache.pdf;
      NBL_IF_CONSTEXPR(!UsePdfAsWeight)
         cache.absNdotL = hlsl::abs(hlsl::dot(dir, receiverNormal));
      return dir;
   }

   density_type forwardPdf(const domain_type u, const cache_type cache) NBL_CONST_MEMBER_FUNC
   {
      return bilinearPatch.forwardPdf(u, cache.bilinearCache) * cache.sphrectPdf;
   }

   weight_type forwardWeight(const domain_type u, const cache_type cache) NBL_CONST_MEMBER_FUNC
   {
      NBL_IF_CONSTEXPR(UsePdfAsWeight)
         return forwardPdf(u, cache);
      return cache.absNdotL / projSolidAngle;
   }

   // L is a unit world direction that hits the rectangle; inverts the sphrect warp to find the bilinear patch's output
   density_type backwardPdf(const codomain_type L) NBL_CONST_MEMBER_FUNC
   {
      const vector2_type warped = sphrect.generateInverse(hlsl::mul(sphrect.basis, L));
      return bilinearPatch.backwardPdf(warped) * sphrect.backwardPdf(L);
   }

   weight_type backwardWeight(const codomain_type L) NBL_CONST_MEMBER_FUNC
   {
      NBL_IF_CONSTEXPR(UsePdfAsWeight)
         return backwardPdf(L);
      // make the MIS weight always abs because even when receiver is a BRDF, the samples in lower hemisphere will get killed and MIS weight never used
      return hlsl::abs(hlsl::dot(L, receiverNormal)) / projSolidAngle;
   }

   sampling::SphericalRectangle<T> sphrect;
   Bilinear<scalar_type> bilinearPatch;
   // TODO: same as projected triangle w.r.t. UsePdfAsWeight==false
   vector3_type receiverNormal;
   vector3_type receiverNormalLocal; // receiverNormal in sphrect.basis, for generateNormalizedLocal's cached cosine
   scalar_type projSolidAngle;
};

} // namespace sampling
} // namespace hlsl
} // namespace nbl

#endif
