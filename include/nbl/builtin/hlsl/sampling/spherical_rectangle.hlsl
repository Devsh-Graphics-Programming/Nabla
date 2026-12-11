// Copyright (C) 2018-2023 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_SPHERICAL_RECTANGLE_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_SPHERICAL_RECTANGLE_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/limits.hlsl>
#include <nbl/builtin/hlsl/math/functions.hlsl>
#include <nbl/builtin/hlsl/math/fast_acos.hlsl>
#include <nbl/builtin/hlsl/ieee754.hlsl>
#include <nbl/builtin/hlsl/shapes/spherical_rectangle.hlsl>

namespace nbl
{
namespace hlsl
{
namespace sampling
{

// UseRealSinCos=true  (default): math::sincos uses real sin+cos; full precision near au=n*pi, Jacobian test passes.
// UseRealSinCos=false          : math::sincos uses cos + sqrt(1-c*c); saves one special-function op but loses mantissa as |cos_au| -> 1.
// AreaFallback=true   (default): small rects that break Urena in fp32 switch to area sampling; false drops the test and both branches.
template<typename T, bool UseRealSinCos = true, bool AreaFallback = true>
struct SphericalRectangle
{
   using this_t         = SphericalRectangle<T, UseRealSinCos, AreaFallback>;
   using scalar_type    = T;
   using vector2_type   = vector<T, 2>;
   using vector3_type   = vector<T, 3>;
   using vector4_type   = vector<T, 4>;
   using matrix3x3_type = matrix<T, 3, 3>;

   // BackwardTractableSampler concept types
   using domain_type   = vector2_type;
   using codomain_type = vector3_type;
   using density_type  = scalar_type;
   using weight_type   = density_type;

   struct cache_type
   {
      density_type pdf;
   };

   static this_t create(NBL_CONST_REF_ARG(shapes::SphericalRectangle<T>) rect, const vector3_type observer)
   {
      return create(rect.basis, rect.solidAngle(observer), rect.extents);
   }

   static this_t create(const matrix3x3_type _basis, NBL_CONST_REF_ARG(typename shapes::SphericalRectangle<T>::solid_angle_type) sa, const vector2_type _extents)
   {
      this_t retval;
      retval.basis   = _basis;
      retval.r0      = sa.r0;
      retval.extents = _extents;

      retval.solidAngle    = sa.value;
      retval.rcpSolidAngle = _static_cast<scalar_type>(1.0) / sa.value;
      retval.b0            = sa.n_z[0];
      retval.b1            = sa.n_z[2];
      retval.areaFallback  = false;
      NBL_IF_CONSTEXPR(AreaFallback)
      {
         // Small rects break Urena in fp32; area sampling replaces it only where its pdf (|p|^3) is nearly flat, else grazing rects get terrible.
         const vector2_type lo      = sa.r0.xy;
         const vector2_type hi      = sa.r0.xy + _extents;
         const vector2_type farSq   = hlsl::max<vector2_type>(lo * lo, hi * hi);
         const vector2_type nearSq  = hlsl::select(lo * hi < hlsl::promote<vector2_type>(0.0), hlsl::promote<vector2_type>(0.0), hlsl::min<vector2_type>(lo * lo, hi * hi));
         const scalar_type  zSq     = sa.r0.z * sa.r0.z;
         const bool         flatPdf = (zSq + farSq.x + farSq.y) < _static_cast<scalar_type>(1.1) * (zSq + nearSq.x + nearSq.y);
         retval.areaFallback        = hlsl::select(flatPdf, !(sa.value >= _static_cast<scalar_type>(0.05)), false);
      }

      // Urena's k = 2*pi - gamma2 - gamma3, kept as its cosine and sine so setup needs no arccos; __generate rotates by it
      const scalar_type cosG2 = sa.cosGamma[2];
      const scalar_type cosG3 = sa.cosGamma[3];
      const scalar_type sinG2 = hlsl::sqrt(hlsl::max<scalar_type>(_static_cast<scalar_type>(1.0) - cosG2 * cosG2, _static_cast<scalar_type>(0.0)));
      const scalar_type sinG3 = hlsl::sqrt(hlsl::max<scalar_type>(_static_cast<scalar_type>(1.0) - cosG3 * cosG3, _static_cast<scalar_type>(0.0)));
      retval.cosK             = cosG2 * cosG3 - sinG2 * sinG3;
      retval.sinK             = -(sinG2 * cosG3 + cosG2 * sinG3);

      // per-draw constants, stored so a sampler reused for many draws doesn't recompute them each time
      retval.b0SqMinus1 = retval.b0 * retval.b0 - _static_cast<scalar_type>(1.0);
      retval.r0zSq      = sa.r0.z * sa.r0.z;
      retval.r1         = sa.r0.xy + _extents;
      retval.rySq       = vector2_type(sa.r0.y * sa.r0.y, retval.r1.y * retval.r1.y);

      return retval;
   }

   // Create directly from a local-frame corner position and rectangle extents.
   // Use when you already know r0 (e.g. from a gnomonic projection) and don't
   // need the shapes::SphericalRectangle + solidAngle(observer) roundtrip.
   static this_t create(const matrix3x3_type _basis, const vector3_type _r0, const vector2_type _extents)
   {
      return create(_basis, shapes::SphericalRectangle<T>::solidAngleFromLocal(_r0, _extents), _extents);
   }

   // shared core of generate and generateSurfaceOffset
   // returns (xu, hv, d) packed into a vector3; caller derives either 2D offset or 3D direction
   struct SCommonGen
   {
      scalar_type xu;
      scalar_type d2;
      scalar_type hv;
      scalar_type cosElevation2;
   };
   SCommonGen __generate(const domain_type u) NBL_CONST_MEMBER_FUNC
   {
      SCommonGen retval;

      // algorithm needs r0.z < 0; use -abs(r0.z) without storing the flip
      const scalar_type negAbsR0z = -hlsl::abs(r0.z);

      // au = theta + k, with theta in [0, 2*pi] since solidAngle <= 2*pi; sin/cos of au come from rotating theta's by k.
      // The sqrt path in math::sincos recovers sin sign via sign(theta), which only holds for theta in [-pi,pi].
      // Real sin/cos handle any range, so only wrap on the sqrt path (compile-time branch folds away).
      scalar_type theta = u.x * solidAngle;
      NBL_IF_CONSTEXPR(!UseRealSinCos)
      {
         theta = hlsl::select(theta > numbers::pi<scalar_type>, theta - _static_cast<scalar_type>(2.0) * numbers::pi<scalar_type>, theta);
      }
      scalar_type sinTheta, cosTheta;
      math::sincos<scalar_type, UseRealSinCos>(theta, sinTheta, cosTheta);
      const scalar_type sin_au    = sinTheta * cosK + cosTheta * sinK;
      const scalar_type cos_au    = cosTheta * cosK - sinTheta * sinK;
      const scalar_type numerator = b1 - cos_au * b0;
      // Urena's xu = -|z| * sign(fu) / sqrt(fu^2 + b0^2 - 1) with fu = numerator / sin_au, multiplied through by |sin_au| so no division is left
      const scalar_type xuDenSq = hlsl::max<scalar_type>(numerator * numerator + b0SqMinus1 * sin_au * sin_au, _static_cast<scalar_type>(0.0));
      retval.xu                 = negAbsR0z * sin_au * hlsl::sign(numerator) * hlsl::rsqrt<scalar_type>(xuDenSq);
      retval.xu = hlsl::clamp<scalar_type>(retval.xu, r0.x, r1.x); // avoid Infs
      retval.d2 = retval.xu * retval.xu + r0zSq;

      const scalar_type h0 = r0.y * hlsl::rsqrt<scalar_type>(retval.d2 + rySq.x);
      const scalar_type h1 = r1.y * hlsl::rsqrt<scalar_type>(retval.d2 + rySq.y);
      retval.hv            = h0 + u.y * (h1 - h0);
      retval.cosElevation2 = _static_cast<scalar_type>(1.0) - hlsl::min<scalar_type>(retval.hv * retval.hv, 1);

      return retval;
   }

   // returns a normalized 3D direction in the local frame with correct r0.z sign
   vector3_type generateNormalizedLocal(const domain_type u, NBL_REF_ARG(cache_type) cache, NBL_REF_ARG(scalar_type) hitDist) NBL_CONST_MEMBER_FUNC
   {
      if (AreaFallback && areaFallback)
      {
         const vector3_type p      = vector3_type(r0.x + u.x * extents.x, r0.y + u.y * extents.y, r0.z);
         const scalar_type  lenSq  = hlsl::dot(p, p);
         const scalar_type  rcpLen = hlsl::rsqrt(lenSq);
         hitDist                   = lenSq * rcpLen;
         // backwardPdf's formula with its lz = |L.n| = |z|/|p|, so the two pdfs differ only by how lz rounds
         cache.pdf                 = areaFallbackPdf(hlsl::abs(r0.z) * rcpLen);
         return p * rcpLen;
      }
      cache.pdf                     = rcpSolidAngle;
      const SCommonGen core         = __generate(u);
      scalar_type cosElevationOverD = hlsl::rsqrt(core.d2 / core.cosElevation2);
      // TODO: or shall we do some other more sophisticated clamp or correction? Is this even the right one to use?
      cosElevationOverD = hlsl::select(hlsl::isnan(cosElevationOverD), 1.f, cosElevationOverD);

      // TODO: investigate if due to precision we need to compute this as a `sqrt` then the quantity being computed is `core.cosElevation2/core.d2`
      // which what alss `generateLocalBasisXY` needs, in which case `__generate` can already compute it and return it as `hitDist2`
      hitDist = 1.f / cosElevationOverD;

      // x/hitDist == x * cosElevationOverD; saves two divs vs the obvious form.
      const vector3_type retval = vector3_type(core.xu * cosElevationOverD, core.hv, r0.z * cosElevationOverD);
      return retval;
   }

   codomain_type generate(const domain_type u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
   {
      scalar_type dummy;
      const vector3_type localL = generateNormalizedLocal(u, cache, dummy);
      // could return `hlsl::mul(hlsl::tranpose(basis),localL)` or just this
      const codomain_type retval = basis[0] * localL[0] + basis[1] * localL[1] + basis[2] * localL[2];
      assert(!hlsl::isnan(computeHitT(retval)));
      return retval;
   }

   // utility to determine maxT for a ray from L shot from the origin which we're sure intersects the rectangle
   scalar_type computeHitT(const vector3_type L) NBL_CONST_MEMBER_FUNC
   {
      const scalar_type retval = hlsl::abs(r0.z / hlsl::dot(L, basis[2]));
      {
         const vector3_type hitPointRelative = L * retval;
         const vector2_type uv               = mul(basis, hitPointRelative).xy - r0.xy;
         const vector2_type tol              = hlsl::max<vector2_type>(hlsl::abs(extents), hlsl::promote<vector2_type>(_static_cast<scalar_type>(1.0))) * _static_cast<scalar_type>(1e-5);
         assert(uv[0] >= -tol[0] && uv[0] <= extents[0] + tol[0]);
         assert(uv[1] >= -tol[1] && uv[1] <= extents[1] + tol[1]);
      }
      return retval;
   }

   // returns a 2D offset on the rectangle surface including the r0 corner -useful for generating unnormalized worldspace L
   vector2_type generateLocalBasisXY(const domain_type u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
   {
      if (AreaFallback && areaFallback)
      {
         const vector2_type xy    = vector2_type(r0.x, r0.y) + u * extents;
         const scalar_type  lenSq = hlsl::dot(xy, xy) + r0zSq;
         cache.pdf                = areaFallbackPdf(hlsl::abs(r0.z) * hlsl::rsqrt(lenSq));
         return xy;
      }
      cache.pdf             = rcpSolidAngle;
      const SCommonGen core = __generate(u);
      // TODO: see if we can compute this direct from definition of `d_2` ignoring the clamp on `xu`  and `cosElevation2`
      const scalar_type yv = core.hv * hlsl::rsqrt(core.cosElevation2 / core.d2);

      // fun fact, when one of the operands to min or max is NaN, the SPIR-V builtin will select the other one
      // TODO: maybe try just `min(yv,ry1)`
      const vector2_type retval = vector2_type(core.xu, hlsl::clamp(yv, r0.y, r1.y));
      assert(retval[0] >= r0.x && retval[1] >= r0.y);
      assert(retval[0] <= r0.x + extents[0] && retval[1] <= r0.y + extents[1]);
      return retval;
   }

    domain_type generateInverse(const codomain_type L) NBL_CONST_MEMBER_FUNC
    {
        const scalar_type xu = L.x * r0.z / L.z;
        if (AreaFallback && areaFallback)
            return (vector2_type(xu, L.y * r0.z / L.z) - r0.xy) / extents;
        const scalar_type subSolidAngle = shapes::SphericalRectangle<T>::solidAngleFromLocal(r0, vector2_type(xu - r0.x, extents.y)).value;
        const scalar_type d_2 = xu * xu + r0zSq;
        const scalar_type h0 = r0.y * hlsl::rsqrt<scalar_type>(d_2 + rySq.x);
        const scalar_type h1 = r1.y * hlsl::rsqrt<scalar_type>(d_2 + rySq.y);
        return domain_type(subSolidAngle * rcpSolidAngle, (L.y - h0) / (h1 - h0));
    }

   // its basically the hitpoint minus the observer origin
   codomain_type generateUnnormalized(const domain_type u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
   {
      const vector2_type localXY = generateLocalBasisXY(u, cache);
      // the `localXY` already contains r0.xy
      return basis[0] * localXY[0] + basis[1] * localXY[1] + basis[2] * r0.z;
   }

   density_type forwardPdf(const domain_type u, const cache_type cache) NBL_CONST_MEMBER_FUNC
   {
      return cache.pdf;
   }

   weight_type forwardWeight(const domain_type u, const cache_type cache) NBL_CONST_MEMBER_FUNC
   {
      return forwardPdf(u, cache);
   }

   // area sampling's solid-angle pdf for a direction whose cosine to the rect's normal is lz: |p|^2 / (A lz) with |p| = |z| / lz,
   // so z^2 / (A lz^3); lz == 0 never hits the rect, inf there is fine. One expression for the forward and the backward pdf.
   density_type areaFallbackPdf(const scalar_type lz) NBL_CONST_MEMBER_FUNC
   {
      return r0zSq / (extents.x * extents.y * lz * lz * lz);
   }

   // L is a unit world direction that hits the rectangle
   density_type backwardPdf(const codomain_type L) NBL_CONST_MEMBER_FUNC
   {
      return hlsl::select(AreaFallback && areaFallback, areaFallbackPdf(hlsl::abs(hlsl::dot(L, basis[2]))), rcpSolidAngle);
   }

   weight_type backwardWeight(const codomain_type L) NBL_CONST_MEMBER_FUNC
   {
      return backwardPdf(L);
   }

   matrix3x3_type basis;
   vector3_type r0;
   vector2_type extents;
   scalar_type solidAngle;
   scalar_type rcpSolidAngle;
   scalar_type cosK;
   scalar_type sinK;
   scalar_type b0;
   scalar_type b1;
   scalar_type b0SqMinus1;
   scalar_type r0zSq;
   vector2_type r1;
   vector2_type rySq;
   bool        areaFallback;
};

} // namespace sampling
} // namespace hlsl
} // namespace nbl

#endif
