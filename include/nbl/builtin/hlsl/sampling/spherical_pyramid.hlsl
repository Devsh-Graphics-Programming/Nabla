// Copyright (C) 2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#ifndef _NBL_BUILTIN_HLSL_SAMPLING_SPHERICAL_PYRAMID_HLSL_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_SPHERICAL_PYRAMID_HLSL_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/shapes/obb.hlsl>
#include <nbl/builtin/hlsl/shapes/obb_silhouette.hlsl>
#include <nbl/builtin/hlsl/shapes/spherical_rectangle.hlsl>
#include <nbl/builtin/hlsl/sampling/spherical_rectangle.hlsl>
#include <nbl/builtin/hlsl/sampling/projected_spherical_rectangle.hlsl>

namespace nbl
{
namespace hlsl
{
namespace sampling
{

// Tag-dispatched inner sampler factory: overload selected by the type of the
// default-constructed `tag` arg. Avoids the per-inner adapter struct.
// `horizon` is the receiver normal in the vertices' frame; the projected inner importance-samples cos against it.
template<bool UseRealSinCos, bool AreaFallback>
inline SphericalRectangle<float32_t, UseRealSinCos, AreaFallback> buildInner(float32_t3x3 basis, float32_t2 r0, float32_t2 ext, float32_t3 horizon, SphericalRectangle<float32_t, UseRealSinCos, AreaFallback> /*tag*/)
{
   return SphericalRectangle<float32_t, UseRealSinCos, AreaFallback>::create(basis, float32_t3(r0, 1.0f), ext);
}

template<bool UsePdfAsWeight>
inline ProjectedSphericalRectangle<float32_t, UsePdfAsWeight> buildInner(float32_t3x3 basis, float32_t2 r0, float32_t2 ext, float32_t3 horizon, ProjectedSphericalRectangle<float32_t, UsePdfAsWeight> /*tag*/)
{
   return ProjectedSphericalRectangle<float32_t, UsePdfAsWeight>::create(basis, float32_t3(r0, 1.0f), ext, horizon, false);
}

// Spherical Pyramid: gnomonic bounding rectangle for silhouette sampling.
//
// UseCaliper=false: axis1 picks the longest silhouette edge as an angular chord, between the vertices' unit directions
//   (one compare per edge, no inner loop, blind to perpendicular spread).
// UseCaliper=true: rotating calipers in the gnomonic plane at axis3. The projected silhouette is
//   convex, so its minimum-area enclosing rectangle has a side on one of its edges (Freeman and
//   Shapira); axis1 is the projected direction of that edge, which also puts the edge on a bound.
//   Every edge is tried against every vertex, O(N^2): the same rectangle as Toussaint's O(N) pointer
//   walk, but at N <= 7 the unrolled, compile-time-indexed search is much faster on the GPU.
//
// Pipeline: axis3 = normalize(-unnormCentroid); axis1 = project bestEdge3d
// onto plane(axis3); axis2 = cross(axis3, axis1); computeBound3D yields
// (rectR0, rectExtents). axis3 is not stored, reconstructed via getAxis3().
//
// rectR0/rectExtents are returned out-params from createFromVertices and not
// stored on the pyramid (the inner sampler keeps its own copy). The local
// vertex array dies at end-of-create-scope; only the inner sampler persists.
//
// SilhouetteTest=false: no per-sample polygon test (7 float3 fewer live), the caller's shadow ray rejects misses.
template<bool UseCaliper, typename InnerSampler, bool SilhouetteTest = true>
struct SphericalPyramid
{
   using scalar_type   = float32_t;
   using vector2_type  = float32_t2;
   using vector3_type  = float32_t3;
   using domain_type   = vector2_type;
   using codomain_type = vector3_type;
   using density_type  = scalar_type;
   using weight_type   = density_type;

   // Caches the inner sampler's cache plus a pre-computed `pdf` that bakes in
   // the silhouette/horizon validity test from generate().
   struct cache_type
   {
      typename InnerSampler::cache_type inner;
      density_type                      pdf;
   };

   float32_t3 axis1;
   float32_t3 axis2; // axis3 reconstructed via getAxis3() = cross(axis1, axis2)
   float32_t3 horizon; // shading-plane normal in the silhouette's frame, (0,0,1) for a tangent-frame silhouette

   // Silhouette edge normals in the pyramid's local frame, for the inside test in generate().
   shapes::SilEdgeNormals silEdgeNormals;

   // Constructed by create(silhouette, view) via tag-dispatched buildInner.
   // The synth-vertices path (createFromVertices direct) leaves it default-init.
   InnerSampler inner;

   float32_t3 getAxis3() NBL_CONST_MEMBER_FUNC { return cross(axis1, axis2); }

   // Pass 1: per-edge cross + Stokes centroid; UseCaliper=false also tracks
   // the longest world edge here. DCE drops the longest-edge body when UseCaliper=true.
   static void processEdge(const float32_t3 vI, const float32_t3 vJ, const uint32_t I, const bool real, NBL_REF_ARG(float32_t3) unnormCentroid, NBL_REF_ARG(float32_t) bestLenSq, NBL_REF_ARG(float32_t3) bestEdge3d, NBL_REF_ARG(uint32_t) bestEdge)
   {
      unnormCentroid += cross(vI, vJ);

      if (!UseCaliper)
      {
         // Explicit nbl::hlsl::select so DXC emits scalar-conditional OpSelect
         // for the vec3 update instead of a bool-broadcast v3bool.
         const float32_t3 edge3d = vJ - vI;
         const float32_t  lenSq  = hlsl::select(real, dot(edge3d, edge3d), 0.0f);
         const bool       isBest = lenSq > bestLenSq;
         bestLenSq               = max(lenSq, bestLenSq);
         bestEdge3d              = nbl::hlsl::select(isBest, edge3d, bestEdge3d);
         bestEdge                = nbl::hlsl::select(isBest, I, bestEdge);
      }
   }

   // Caliper-only (DCE'd when UseCaliper=false): the edge direction of the minimum-area rectangle around the
   // projected polygon p. Slots past the vertex count repeat p[0], so they add no extent and only zero-length
   // edges, which never win.
   static float32_t2 caliperDirection(float32_t2 p[shapes::MaxOBBSilhouetteVertices])
   {
      float32_t  bestArea = 1e30f;
      float32_t2 bestDir  = float32_t2(1.0f, 0.0f);
      NBL_UNROLL
      for (uint32_t i = 0u; i < shapes::MaxOBBSilhouetteVertices; ++i)
      {
         const float32_t2 d     = p[(i + 1u) % shapes::MaxOBBSilhouetteVertices] - p[i];
         const float32_t  lenSq = dot(d, d);
         const float32_t2 dir   = d * rsqrt(max(lenSq, 1e-20f));
         const float32_t2 perp  = float32_t2(-dir.y, dir.x);
         float32_t4       bound = float32_t4(1e30f, 1e30f, -1e30f, -1e30f);
         NBL_UNROLL
         for (uint32_t k = 0u; k < shapes::MaxOBBSilhouetteVertices; ++k)
         {
            const float32_t a = dot(p[k], dir);
            const float32_t b = dot(p[k], perp);
            bound             = float32_t4(min(bound.x, a), min(bound.y, b), max(bound.z, a), max(bound.w, b));
         }
         const float32_t area   = nbl::hlsl::select(lenSq > 1e-12f, (bound.z - bound.x) * (bound.w - bound.y), 1e30f);
         const bool      better = area < bestArea;
         bestArea               = min(area, bestArea);
         bestDir                = nbl::hlsl::select(better, dir, bestDir);
      }
      return bestDir;
   }

   // Gnomonic-project each silhouette vertex into the (axis1, axis2, axis3)
   // frame and accumulate the AABB.
   template<uint32_t I>
   static void boundOne3D(float32_t3 vertices[shapes::MaxOBBSilhouetteVertices], float32_t3 axis1, float32_t3 perp, float32_t3 axis3, NBL_REF_ARG(float32_t4) bound)
   {
      const float32_t3 vert  = vertices[I];
      const float32_t  rcpDp = rcp(dot(vert, axis3));
      const float32_t  x     = dot(vert, axis1) * rcpDp;
      const float32_t  y     = dot(vert, perp) * rcpDp;
      bound.x                = min(bound.x, x);
      bound.y                = min(bound.y, y);
      bound.z                = max(bound.z, x);
      bound.w                = max(bound.w, y);
   }

   static void computeBound3D(float32_t3 vertices[shapes::MaxOBBSilhouetteVertices], uint32_t count, float32_t3 axis1, float32_t3 perp, float32_t3 axis3, NBL_REF_ARG(float32_t4) bound)
   {
      bound = float32_t4(1e10f, 1e10f, -1e10f, -1e10f);
      boundOne3D<0>(vertices, axis1, perp, axis3, bound);
      boundOne3D<1>(vertices, axis1, perp, axis3, bound);
      boundOne3D<2>(vertices, axis1, perp, axis3, bound);
      if (count > 3)
      {
         boundOne3D<3>(vertices, axis1, perp, axis3, bound);
         if (count > 4)
         {
            boundOne3D<4>(vertices, axis1, perp, axis3, bound);
            if (count > 5)
            {
               boundOne3D<5>(vertices, axis1, perp, axis3, bound);
               if (count > 6)
                  boundOne3D<6>(vertices, axis1, perp, axis3, bound);
            }
         }
      }
   }

   // Pyramid from pre-materialized verts; (rectR0, rectExtents) returned as
   // out-params (not stored on the pyramid). _horizon = shading-plane normal in the vertices' frame.
   static SphericalPyramid<UseCaliper, InnerSampler, SilhouetteTest> createFromVertices(const float32_t3 rawVertices[shapes::MaxOBBSilhouetteVertices], uint32_t count, const float32_t3 _horizon, NBL_REF_ARG(float32_t2) outRectR0, NBL_REF_ARG(float32_t2) outRectExtents)
   {
      SphericalPyramid<UseCaliper, InnerSampler, SilhouetteTest> self;
      self.horizon = _horizon;
      // Unit directions: the cross sum below only points at the polygon on the sphere; on raw positions it is the area vector.
      // Normalized into a local copy, the caller's array is a copy in HLSL but its own storage in C++.
      float32_t3 vertices[shapes::MaxOBBSilhouetteVertices];
      NBL_UNROLL
      for (uint32_t v = 0u; v < shapes::MaxOBBSilhouetteVertices; ++v)
      {
         const float32_t lenSq = dot(rawVertices[v], rawVertices[v]);
         vertices[v]           = nbl::hlsl::select(lenSq > 0.0f, rawVertices[v] * rsqrt(lenSq), rawVertices[v]);
      }
      // Tiny z-bias seed so symmetric shapes don't normalize(0) to NaN; the
      // cross sum dominates for any non-degenerate silhouette.
      // verts past count are zero-init by materialize, so their crosses add nothing.
      float32_t3 unnormCentroid = float32_t3(0.0f, 0.0f, 1e-6f);
      float32_t  bestLenSq      = 0.0f;
      float32_t3 bestEdge3d     = float32_t3(1.0f, 0.0f, 0.0f);
      uint32_t   bestEdge       = 0;

      NBL_UNROLL
      for (uint32_t i = 0u; i < shapes::MaxOBBSilhouetteVertices; ++i)
         processEdge(vertices[i], nbl::hlsl::select(i + 1u >= count, vertices[0], vertices[(i + 1u) % shapes::MaxOBBSilhouetteVertices]), i, i < count, unnormCentroid, bestLenSq, bestEdge3d, bestEdge);

      const float32_t3 axis3 = normalize(-unnormCentroid);

      // Pass 2: rotating calipers overwrite bestEdge3d with an in-plane direction. Skipped under
      // UseCaliper=false (keeps Pass 1's longest edge).
      if (UseCaliper)
      {
         const float32_t3 seed = nbl::hlsl::select(abs(axis3.x) >= 0.9f, float32_t3(0.0f, 1.0f, 0.0f), float32_t3(1.0f, 0.0f, 0.0f));
         const float32_t3 u    = normalize(seed - axis3 * dot(seed, axis3));
         const float32_t3 w    = cross(axis3, u);
         float32_t2       p[shapes::MaxOBBSilhouetteVertices];
         NBL_UNROLL
         for (uint32_t k = 0u; k < shapes::MaxOBBSilhouetteVertices; ++k)
         {
            const float32_t3 vK = nbl::hlsl::select(k < count, vertices[k], vertices[0]);
            p[k]                = float32_t2(dot(vK, u), dot(vK, w)) * rcp(dot(vK, axis3));
         }
         const float32_t2 dir = caliperDirection(p);
         bestEdge3d           = dir.x * u + dir.y * w;
      }

      // axis1 = winning chord projected onto plane(axis3) and normalized.
      // max(lenSq, 1e-12) keeps rsqrt finite; degenerate select picks a stable
      // axis perpendicular to axis3.
      const float32_t3 inPlaneEdge  = bestEdge3d - axis3 * dot(bestEdge3d, axis3);
      const float32_t  inPlaneLenSq = dot(inPlaneEdge, inPlaneEdge);
      const bool       useY         = abs(axis3.x) >= 0.9f;
      const float32_t  scale        = rsqrt(max(inPlaneLenSq, 1e-12f));

      const bool       degenerate    = inPlaneLenSq <= 1e-12f;
      const float32_t3 fallbackAxis1 = nbl::hlsl::select(useY, float32_t3(0.0f, 1.0f, 0.0f), float32_t3(1.0f, 0.0f, 0.0f));
      self.axis1                     = nbl::hlsl::select(degenerate, fallbackAxis1, inPlaneEdge * scale);
      self.axis2                     = cross(axis3, self.axis1);

      float32_t4 bestBound;
      computeBound3D(vertices, count, self.axis1, self.axis2, axis3, bestBound);

      // Per-axis degenerate clamp: each upper bound at least 1e-6 above lower.
      // Independent per axis so a single collapsed axis doesn't kill the other.
      bestBound.zw = max(bestBound.zw, bestBound.xy + 1e-6f);

      outRectR0      = bestBound.xy;
      outRectExtents = float32_t2(bestBound.zw - bestBound.xy);

      // Edge normals in the local frame so the per-sample inside test uses the cheaper 2D form.
      // Unused slots (count..6) hold -horizon, so their dot with any accepted direction stays negative.
      if (SilhouetteTest)
         self.silEdgeNormals = shapes::SilEdgeNormals::createLocal(vertices, count, -_horizon, self.axis1, self.axis2, axis3);

      return self;
   }

   // Tangent-frame vertices: the horizon is +z.
   static SphericalPyramid<UseCaliper, InnerSampler, SilhouetteTest> createFromVertices(float32_t3 vertices[shapes::MaxOBBSilhouetteVertices], uint32_t count, NBL_REF_ARG(float32_t2) outRectR0, NBL_REF_ARG(float32_t2) outRectExtents)
   {
      return createFromVertices(vertices, count, float32_t3(0.0f, 0.0f, 1.0f), outRectR0, outRectExtents);
   }

   // Materialize verts (in shading-point-relative coords baked into silhouette)
   // from the silhouette, build the pyramid, then construct the InnerSampler
   // via tag-dispatched buildInner. Local rect data dies at end-of-scope; only
   // the inner sampler retains a copy.
   // _horizon = shading-plane normal in the view's frame, as passed to ClippedSilhouette::create(view, planeN)
   static SphericalPyramid<UseCaliper, InnerSampler, SilhouetteTest> create(NBL_CONST_REF_ARG(shapes::ClippedSilhouette) silhouette, NBL_CONST_REF_ARG(shapes::OBBView<float32_t>) view, const float32_t3 _horizon)
   {
      float32_t3 vertices[shapes::MaxOBBSilhouetteVertices];
      silhouette.materialize(view, _horizon, vertices);

      float32_t2 rectR0, rectExtents;
      SphericalPyramid<UseCaliper, InnerSampler, SilhouetteTest> self = createFromVertices(vertices, silhouette.count, _horizon, rectR0, rectExtents);

      // tag's value is unread; only its type selects the overload.
      const float32_t3x3 basis = float32_t3x3(self.axis1, self.axis2, self.getAxis3());
      InnerSampler tag;
      self.inner = buildInner(basis, rectR0, rectExtents, _horizon, tag);
      return self;
   }

   static SphericalPyramid<UseCaliper, InnerSampler, SilhouetteTest> create(NBL_CONST_REF_ARG(shapes::ClippedSilhouette) silhouette, NBL_CONST_REF_ARG(shapes::OBBView<float32_t>) view)
   {
      return create(silhouette, view, float32_t3(0.0f, 0.0f, 1.0f));
   }

   // Generate via inner.generateNormalizedLocal so we can recover gnomonic
   // (localX, localY) for the 2D inside test. With rectR0.z == 1, localDir.z =
   // 1/hitDist, so localDir.{x,y} * hitDist == gnomonic coords. Bake
   // silhouette/horizon validity into cache.pdf so forwardPdf is O(1).
   codomain_type generate(domain_type u, NBL_REF_ARG(cache_type) cache)
   {
      scalar_type          hitDist;
      const codomain_type  localDir = inner.generateNormalizedLocal(u, cache.inner, hitDist);
      const codomain_type  dir      = localDir.x * axis1 + localDir.y * axis2 + localDir.z * getAxis3();
      const scalar_type    localX   = localDir.x * hitDist;
      const scalar_type    localY   = localDir.y * hitDist;
      const bool           valid    = dot(dir, horizon) > 0.0f && (!SilhouetteTest || silEdgeNormals.isInsideLocal(localX, localY));
      cache.pdf                     = hlsl::select(valid, inner.forwardPdf(u, cache.inner), 0.0f);
      return dir;
   }

   density_type forwardPdf(domain_type u, cache_type cache) NBL_CONST_MEMBER_FUNC { return cache.pdf; }
   // The MIS weight at the generated sample. Mirrors backwardWeight (the inner sampler's weight, e.g.
   // cos/projSolidAngle for ProjectedSphericalRectangle<.,false>), NOT cache.pdf -- those differ when
   // the inner's weight != its pdf. Gated by the same silhouette/horizon validity generate() baked
   // into cache.pdf, so an out-of-support sample weighs 0.
   weight_type forwardWeight(domain_type u, cache_type cache) NBL_CONST_MEMBER_FUNC { return cache.pdf > scalar_type(0) ? inner.forwardWeight(u, cache.inner) : scalar_type(0); }
   uint32_t    selectedIdx(cache_type cache) NBL_CONST_MEMBER_FUNC { return 0u; }

   // Horizon + silhouette-polygon test shared by the backward queries: `dir` lies
   // inside the support generate() can produce iff it is above the pyramid horizon
   // (pz > 0) and inside the silhouette polygon. `dir` is in the same frame as the
   // OBBView/silhouette the pyramid was created from (typically the shading tangent frame).
   bool __backwardValid(codomain_type dir) NBL_CONST_MEMBER_FUNC
   {
      const codomain_type axis3 = cross(axis1, axis2);
      const scalar_type   pz    = dot(dir, axis3);
      if (!(pz > scalar_type(0)))
         return false;
      if (!SilhouetteTest)
         return true;
      const scalar_type rcpZ   = scalar_type(1) / pz;
      const scalar_type localX = dot(dir, axis1) * rcpZ;
      const scalar_type localY = dot(dir, axis2) * rcpZ;
      return silEdgeNormals.isInsideLocal(localX, localY);
   }

   // backwardPdf(dir): pdf this pyramid would assign to an arbitrary direction (no cache, no rng),
   // for MIS where the BSDF technique sampled `dir`. Matches generate(): the inner pdf inside the
   // silhouette polygon (and above the horizon), 0 elsewhere. Only meaningful when the inner sampler
   // is invertible (uniform SphericalRectangle, where it equals 1/solidAngle); the projected inner has
   // no invertible warp, so its inner.backwardPdf is a NaN sentinel that propagates here -- use
   // backwardWeight (analytic cos/projSolidAngle) for projected MIS instead.
   density_type backwardPdf(codomain_type dir) NBL_CONST_MEMBER_FUNC
   {
      return __backwardValid(dir) ? inner.backwardPdf(dir) : scalar_type(0);
   }

   // backwardWeight(dir): the inner sampler's backward weight, clipped to the same
   // support as backwardPdf. For ProjectedSphericalRectangle<.,false> this is the
   // analytic projected density cos/projSolidAngle, the only closed form available
   // without an inverse warp; for the uniform SphericalRectangle it equals backwardPdf.
   weight_type backwardWeight(codomain_type dir) NBL_CONST_MEMBER_FUNC
   {
      return __backwardValid(dir) ? inner.backwardWeight(dir) : scalar_type(0);
   }
};

}
}
}

#endif
