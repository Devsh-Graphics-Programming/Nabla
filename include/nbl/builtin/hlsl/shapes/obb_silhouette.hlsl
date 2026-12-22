// Copyright (C) 2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#ifndef _NBL_BUILTIN_HLSL_SHAPES_OBB_SILHOUETTE_HLSL_INCLUDED_
#define _NBL_BUILTIN_HLSL_SHAPES_OBB_SILHOUETTE_HLSL_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/cpp_compat/intrinsics.hlsl>
#include <nbl/builtin/hlsl/bit.hlsl>
#include <nbl/builtin/hlsl/limits.hlsl>
#include <nbl/builtin/hlsl/numbers.hlsl>
#include <nbl/builtin/hlsl/tgmath.hlsl>
#include <nbl/builtin/hlsl/math/angle_adding.hlsl>
#include <nbl/builtin/hlsl/math/octahedral.hlsl>
#include <nbl/builtin/hlsl/shapes/obb.hlsl>

namespace nbl
{
namespace hlsl
{
namespace shapes
{

// Max vertices in an OBB silhouette after horizon clipping: a 6-vertex
// silhouette can gain at most one extra vertex from the partial clip endpoints.
NBL_CONSTEXPR uint32_t MaxOBBSilhouetteVertices = 7;

#ifndef NBL_SIL_SIGNBIT_INSIDE
#define NBL_SIL_SIGNBIT_INSIDE 1
#endif // NBL_SIL_SIGNBIT_INSIDE

// ============================================================================
// 27-config silhouette table for an axis-aligned cube viewed from any of the
// 27 region cells (3 per axis). Each entry: {count, v0, v1, v2, v3, v4, v5}
// with vertices in CCW order relative to the viewer.
// ============================================================================
// Human-readable LUT kept for reference / debugging. The hot path uses the
// packed binSilhouettes form below.
static const uint32_t silhouettes[27][7] = {
   { 6, 1, 3, 2, 6, 4, 5 }, // 0: Black
   { 6, 2, 6, 4, 5, 7, 3 }, // 1: White
   { 6, 0, 4, 5, 7, 3, 2 }, // 2: Gray
   { 6, 1, 3, 7, 6, 4, 5 }, // 3: Red
   { 4, 4, 5, 7, 6, 0, 0 }, // 4: Green
   { 6, 0, 4, 5, 7, 6, 2 }, // 5: Blue
   { 6, 0, 1, 3, 7, 6, 4 }, // 6: Yellow
   { 6, 0, 1, 5, 7, 6, 4 }, // 7: Magenta
   { 6, 0, 1, 5, 7, 6, 2 }, // 8: Cyan
   { 6, 1, 3, 2, 6, 7, 5 }, // 9: Orange
   { 4, 2, 6, 7, 3, 0, 0 }, // 10: Light Orange
   { 6, 0, 4, 6, 7, 3, 2 }, // 11: Dark Orange
   { 4, 1, 3, 7, 5, 0, 0 }, // 12: Pink
   { 4, 0, 4, 6, 7, 3, 2 }, // 13: Light Pink
   { 4, 0, 4, 6, 2, 0, 0 }, // 14: Deep Rose
   { 6, 0, 1, 3, 7, 5, 4 }, // 15: Purple
   { 4, 0, 1, 5, 4, 0, 0 }, // 16: Light Purple
   { 6, 0, 1, 5, 4, 6, 2 }, // 17: Indigo
   { 6, 0, 2, 6, 7, 5, 1 }, // 18: Dark Green
   { 6, 0, 2, 6, 7, 3, 1 }, // 19: Lime
   { 6, 0, 4, 6, 7, 3, 1 }, // 20: Forest Green
   { 6, 0, 2, 3, 7, 5, 1 }, // 21: Navy
   { 4, 0, 2, 3, 1, 0, 0 }, // 22: Sky Blue
   { 6, 0, 4, 6, 2, 3, 1 }, // 23: Teal
   { 6, 0, 2, 3, 7, 5, 4 }, // 24: Brown
   { 6, 0, 2, 3, 1, 5, 4 }, // 25: Tan/Beige
   { 6, 1, 5, 4, 6, 2, 3 }, // 26: Dark Brown
};

// Binary packed silhouettes: bits 0-17 hold 6 corner indices (3 bits each),
// bits 29-31 hold the vertex count. Hot-path uses this; LUT (silhouettes[27][7])
// above is reference.
//
// A switch, not a `static const` array: DXC lowers a runtime-indexed array to per-thread Function memory.
inline uint32_t binSilhouette(const uint32_t configIndex)
{
   switch (configIndex)
   {
      case 0u: return 0b11000000000000101100110010011001u;
      case 1u: return 0b11000000000000011111101100110010u;
      case 2u: return 0b11000000000000010011111101100000u;
      case 3u: return 0b11000000000000101100110111011001u;
      case 4u: return 0b10000000000000000000110111101100u;
      case 5u: return 0b11000000000000010110111101100000u;
      case 6u: return 0b11000000000000100110111011001000u;
      case 7u: return 0b11000000000000100110111101001000u;
      case 8u: return 0b11000000000000010110111101001000u;
      case 9u: return 0b11000000000000101111110010011001u;
      case 10u: return 0b10000000000000000000011111110010u;
      case 11u: return 0b11000000000000010011111110100000u;
      case 12u: return 0b10000000000000000000101111011001u;
      case 13u: return 0b11000000000000010011111110100000u;
      case 14u: return 0b10000000000000000000010110100000u;
      case 15u: return 0b11000000000000100101111011001000u;
      case 16u: return 0b10000000000000000000100101001000u;
      case 17u: return 0b11000000000000010110100101001000u;
      case 18u: return 0b11000000000000001101111110010000u;
      case 19u: return 0b11000000000000001011111110010000u;
      case 20u: return 0b11000000000000001011111110100000u;
      case 21u: return 0b11000000000000001101111011010000u;
      case 22u: return 0b10000000000000000000001011010000u;
      case 23u: return 0b11000000000000001011010110100000u;
      case 24u: return 0b11000000000000100101111011010000u;
      case 25u: return 0b11000000000000100101001011010000u;
      default: return 0b11000000000000011010110100101001u; // case 26
   }
}

struct BinSilhouette
{
   static BinSilhouette create(uint32_t configIndex)
   {
      BinSilhouette s;
      s.data = binSilhouette(configIndex);
      return s;
   }

   uint32_t getVertexIndex(uint32_t index) NBL_CONST_MEMBER_FUNC { return (data >> (3u * index)) & 0x7u; }

   uint32_t getVertexCount() NBL_CONST_MEMBER_FUNC { return (data >> 29u) & 0x7u; }

   void rotr(uint32_t shift, uint32_t size) { data = nbl::hlsl::rotr(data, shift, size); }

   void rotl(uint32_t shift, uint32_t size) { data = nbl::hlsl::rotl(data, shift, size); }

   uint32_t data;
};

// Metadata-only descriptor of a clipped OBB silhouette (12 bytes). Vertex
// positions are NOT stored, consumers call materialize(view, verts) to
// fill a local array on demand, keeping vec3 storage out of struct-passing.
//
// silData: bits 0-17 rotated 3-bit corner indices (positive-z corners first
// in CCW order, then negative-z), bits 24-28 configIndex, bits 29-31 silhouette size.
// positiveCount: positive-z corners surviving the clip.
// count: emitted vertex count (positiveCount + 2 on partial clip, 0 if fully clipped).
struct ClippedSilhouette
{
   uint32_t   silData; // rotated BinSilhouette data + size
   uint32_t   positiveCount; // # of positive-z OBB corners after rotation
   uint32_t   count; // total emitted vertex count consumers cascade on

   // Corner i's height above the clip plane from (hMin, hCol0, hCol1, hCol2); selects, since i is runtime.
   static float32_t cornerHeight(const float32_t4 heights, const uint32_t i)
   {
      float32_t h = heights.x;
      h += hlsl::select((i & 1u) != 0u, heights.y, 0.0f);
      h += hlsl::select((i & 2u) != 0u, heights.z, 0.0f);
      h += hlsl::select((i & 4u) != 0u, heights.w, 0.0f);
      return h;
   }

   // planeN = clip-plane normal in the view's frame, (0,0,1) for a tangent-frame view
   static ClippedSilhouette create(NBL_CONST_REF_ARG(shapes::OBBView<float32_t>) view, const float32_t3 planeN)
   {
      // compare against [0, |col_i|^2] for branchless 27-config classify.
      const float32_t3 toMin    = view.minCorner;
      float32_t3       sqScales = float32_t3(dot(view.columns[0], view.columns[0]), dot(view.columns[1], view.columns[1]), dot(view.columns[2], view.columns[2]));

      const float32_t3 proj = -float32_t3(dot(view.columns[0], toMin), dot(view.columns[1], toMin), dot(view.columns[2], toMin));
      // A point resting on a face plane ties these to within rounding; the enclosing slab wins because
      // its silhouette drops the coplanar face instead of building degenerate vertices on it.
      const float32_t  slabTieUlps = 64.0f * numeric_limits<float32_t>::epsilon;
      const float32_t3 tol         = slabTieUlps * float32_t3(hlsl::max(sqScales.x, hlsl::abs(proj.x)), hlsl::max(sqScales.y, hlsl::abs(proj.y)), hlsl::max(sqScales.z, hlsl::abs(proj.z)));
      const uint32_t3  below       = uint32_t3(proj < -tol);
      const uint32_t3  above       = uint32_t3(proj > sqScales + tol);
      const uint32_t3  region      = uint32_t3(uint32_t3(1u, 1u, 1u) + below - above);

      // Collapsed col0 pins region.x to 1, so the classify can't resolve the visible face by itself.
      const bool     flatX      = sqScales.x <= 1e-8f * hlsl::max(sqScales.y, sqScales.z);
      const uint32_t flatConfig = hlsl::select(hlsl::dot(hlsl::cross(view.columns[1], view.columns[2]), toMin) > 0.0f, 14u, 12u);
      const uint32_t configIndex = hlsl::select(flatX, flatConfig, region.x + region.y * 3u + region.z * 9u);

      // Region (1,1,1): observer is inside the OBB along all axes, no silhouette
      // exists (every face is visible from inside). Signal degeneracy via count=0
      // so callers route to an appropriate sampler instead of building on garbage data.
      if (configIndex == 13u)
      {
         ClippedSilhouette self;
         self.silData       = 0u;
         self.positiveCount = 0u;
         self.count         = 0u;
         return self;
      }

      BinSilhouette sil         = BinSilhouette::create(configIndex);
      uint32_t      vertexCount = sil.getVertexCount();

      // Always evaluate all 6 slots so the loop unrolls without a runtime
      // branch on vertexCount; high bits are masked off below.
      const float32_t4 heights = float32_t4(dot(view.minCorner, planeN), dot(view.columns[0], planeN), dot(view.columns[1], planeN), dot(view.columns[2], planeN));
      uint32_t validMask = (1u << vertexCount) - 1u;
      uint32_t clipMask  = 0u;
      NBL_UNROLL
      for (uint32_t i = 0; i < 6; i++)
         clipMask |= (hlsl::select(cornerHeight(heights, sil.getVertexIndex(i)) < 0.0f, 1u, 0u)) << i;
      clipMask &= validMask;

      uint32_t clipCount    = countbits(clipMask);
      uint32_t invertedMask = ~clipMask & validMask;

      // clipMask is masked to validMask, so the shift can't pull garbage into bit 0.
      bool wrapAround = (clipMask & (clipMask >> (vertexCount - 1))) != 0u;

      uint32_t rotateAmount = nbl::hlsl::select(wrapAround,
         firstbitlow(invertedMask), // first positive
         firstbithigh(clipMask) + 1); // first vertex after last negative

      sil.rotr(rotateAmount * 3, vertexCount * 3);

      ClippedSilhouette self;
      // rotr wipes bits above width, so re-inject vertexCount and pack configIndex.
      self.silData            = sil.data | (configIndex << 24u) | (vertexCount << 29u);
      self.positiveCount      = vertexCount - clipCount;
      const bool fullyClipped = (clipCount == vertexCount);
      const bool partialClip  = (clipCount > 0) && !fullyClipped;
      self.count              = nbl::hlsl::select(fullyClipped, 0u, self.positiveCount + (partialClip ? 2u : 0u));

      return self;
   }

   static ClippedSilhouette create(NBL_CONST_REF_ARG(shapes::OBBView<float32_t>) view) { return create(view, float32_t3(0.0f, 0.0f, 1.0f)); }

   uint32_t cornerIndex(uint32_t k) NBL_CONST_MEMBER_FUNC { return (silData >> (3u * k)) & 0x7u; }

   uint32_t  getVertexCount() NBL_CONST_MEMBER_FUNC { return (silData >> 29u) & 0x7u; }
   uint32_t  getConfigIndex() NBL_CONST_MEMBER_FUNC { return (silData >> 24u) & 0x1Fu; }
   uint32_t3 getRegion() NBL_CONST_MEMBER_FUNC
   {
      const uint32_t ci = getConfigIndex();
      return uint32_t3(ci % 3u, (ci / 3u) % 3u, ci / 9u);
   }
   BinSilhouette getOriginalBinSilhouette() NBL_CONST_MEMBER_FUNC { return BinSilhouette::create(getConfigIndex()); }

   // Fill `count` vertices into the caller's local array. Each vertex is
   // view.getVertex(cornerIndex(K)), columns[0/1/2] indexed by literal so
   // SROA keeps them in registers and the 3 conditional adds run in parallel.
   // Cascade on count rather than for+break so every vertices[K] write uses
   // a literal slot index, otherwise the array demotes to Function memory.
   // Vertices are returned in shading-point-relative coordinates (i.e.
   // view.getVertex(...) - shadingPoint), so direction-from-shading-point
   // reductions in consumers (cross/dot, gnomonic projection, horizon clip
   // to z=0) are correct.
   void materialize(NBL_CONST_REF_ARG(shapes::OBBView<float32_t>) view, const float32_t3 planeN, NBL_REF_ARG(float32_t3) vertices[MaxOBBSilhouetteVertices]) NBL_CONST_MEMBER_FUNC
   {
      // Zero the unused tail; some consumers (DCE sinks) read
      // the full 7-wide array.
      NBL_UNROLL
      for (uint32_t init = 0; init < MaxOBBSilhouetteVertices; init++)
         vertices[init] = float32_t3(0.0f, 0.0f, 0.0f);
      if (count == 0)
         return;

      vertices[0] = view.getVertex(cornerIndex(0));
      if (positiveCount > 1)
      {
         vertices[1] = view.getVertex(cornerIndex(1));
         if (positiveCount > 2)
         {
            vertices[2] = view.getVertex(cornerIndex(2));
            if (positiveCount > 3)
            {
               vertices[3] = view.getVertex(cornerIndex(3));
               if (positiveCount > 4)
               {
                  vertices[4] = view.getVertex(cornerIndex(4));
                  if (positiveCount > 5)
                  {
                     vertices[5] = view.getVertex(cornerIndex(5));
                     if (positiveCount > 6)
                        vertices[6] = view.getVertex(cornerIndex(6));
                  }
               }
            }
         }
      }

      // Partial-clip: two extra getVertex calls for the negative-z endpoints
      // around the positive run, lerped to z=0 (in shading-point-relative
      // frame). Cascaded for literal slot indices.
      if (count > positiveCount)
      {
         const uint32_t   silSize   = (silData >> 29u) & 0x7u;
         const float32_t3 vFirstNeg = view.getVertex(cornerIndex(positiveCount));
         const float32_t3 vLastNeg  = view.getVertex(cornerIndex(silSize - 1u));
         const float32_t3 vFirstPos = vertices[0];
         const float32_t  hFirstNeg = dot(vFirstNeg, planeN);
         const float32_t  hLastNeg  = dot(vLastNeg, planeN);
         const float32_t  tB        = hLastNeg / (hLastNeg - dot(vFirstPos, planeN));

         if (positiveCount == 1)
         {
            const float32_t3 vLastPos = vertices[0];
            const float32_t  hLastPos = dot(vLastPos, planeN);
            vertices[1]               = lerp(vLastPos, vFirstNeg, hLastPos / (hLastPos - hFirstNeg));
            vertices[2]               = lerp(vLastNeg, vFirstPos, tB);
         }
         else if (positiveCount == 2)
         {
            const float32_t3 vLastPos = vertices[1];
            const float32_t  hLastPos = dot(vLastPos, planeN);
            vertices[2]               = lerp(vLastPos, vFirstNeg, hLastPos / (hLastPos - hFirstNeg));
            vertices[3]               = lerp(vLastNeg, vFirstPos, tB);
         }
         else if (positiveCount == 3)
         {
            const float32_t3 vLastPos = vertices[2];
            const float32_t  hLastPos = dot(vLastPos, planeN);
            vertices[3]               = lerp(vLastPos, vFirstNeg, hLastPos / (hLastPos - hFirstNeg));
            vertices[4]               = lerp(vLastNeg, vFirstPos, tB);
         }
         else if (positiveCount == 4)
         {
            const float32_t3 vLastPos = vertices[3];
            const float32_t  hLastPos = dot(vLastPos, planeN);
            vertices[4]               = lerp(vLastPos, vFirstNeg, hLastPos / (hLastPos - hFirstNeg));
            vertices[5]               = lerp(vLastNeg, vFirstPos, tB);
         }
         else // positiveCount == 5; positiveCount == 6 -> count == 8 > 7, impossible
         {
            const float32_t3 vLastPos = vertices[4];
            const float32_t  hLastPos = dot(vLastPos, planeN);
            vertices[5]               = lerp(vLastPos, vFirstNeg, hLastPos / (hLastPos - hFirstNeg));
            vertices[6]               = lerp(vLastNeg, vFirstPos, tB);
         }
      }
   }

   void materialize(NBL_CONST_REF_ARG(shapes::OBBView<float32_t>) view, out float32_t3 vertices[MaxOBBSilhouetteVertices]) NBL_CONST_MEMBER_FUNC { materialize(view, float32_t3(0.0f, 0.0f, 1.0f), vertices); }

   // materialize + per-vertex normalize. Cascaded for literal slot indices.
   void materializeNormalized(NBL_CONST_REF_ARG(shapes::OBBView<float32_t>) view, out float32_t3 vertices[MaxOBBSilhouetteVertices]) NBL_CONST_MEMBER_FUNC
   {
      materialize(view, vertices);
      vertices[0] = nbl::hlsl::normalize(vertices[0]);
      if (count > 1)
      {
         vertices[1] = nbl::hlsl::normalize(vertices[1]);
         if (count > 2)
         {
            vertices[2] = nbl::hlsl::normalize(vertices[2]);
            if (count > 3)
            {
               vertices[3] = nbl::hlsl::normalize(vertices[3]);
               if (count > 4)
               {
                  vertices[4] = nbl::hlsl::normalize(vertices[4]);
                  if (count > 5)
                  {
                     vertices[5] = nbl::hlsl::normalize(vertices[5]);
                     if (count > 6)
                        vertices[6] = nbl::hlsl::normalize(vertices[6]);
                  }
               }
            }
         }
      }
   }
};

struct SilEdgeNormals
{
   // unused edge slots hold the negated horizon, negative against every accepted direction so the real edges decide
   static SilEdgeNormals initSentinel(const float32_t3 sentinel)
   {
      SilEdgeNormals result;
      NBL_UNROLL
      for (uint32_t i = 0; i < MaxOBBSilhouetteVertices; i++)
         result.edgeNormals[i] = sentinel;
      result.rcpLocalScale = 1.0f;
      return result;
   }

   // Tangent-frame silhouette: the horizon is +z.
   static SilEdgeNormals initSentinel() { return initSentinel(float32_t3(0.0f, 0.0f, -1.0f)); }

   // Build per-edge cross products from a materialized vertex array.
   static SilEdgeNormals create(float32_t3 vertices[MaxOBBSilhouetteVertices], uint32_t count)
   {
      SilEdgeNormals result = initSentinel();

      float32_t3 v0 = vertices[0];
      float32_t3 v1 = vertices[1];
      float32_t3 v2 = vertices[2];

      result.edgeNormals[0] = cross(v0, v1);
      result.edgeNormals[1] = cross(v1, v2);

      if (count > 3)
      {
         float32_t3 v3         = vertices[3];
         result.edgeNormals[2] = cross(v2, v3);

         if (count > 4)
         {
            float32_t3 v4         = vertices[4];
            result.edgeNormals[3] = cross(v3, v4);

            if (count > 5)
            {
               float32_t3 v5         = vertices[5];
               result.edgeNormals[4] = cross(v4, v5);

               if (count > 6)
               {
                  float32_t3 v6         = vertices[6];
                  result.edgeNormals[5] = cross(v5, v6);
                  result.edgeNormals[6] = cross(v6, v0);
               }
               else
               {
                  result.edgeNormals[5] = cross(v5, v0);
               }
            }
            else
            {
               result.edgeNormals[4] = cross(v4, v0);
            }
         }
         else
         {
            result.edgeNormals[3] = cross(v3, v0);
         }
      }
      else
      {
         result.edgeNormals[2] = cross(v2, v0);
      }

      return result;
   }

   // Sign-bit AND reduction: dot <= 0 iff asuint(dot) sign bit set (modulo +0.0
   // exact-boundary samples, which never hit in practice). 6 ANDs on the INT
   // pipe instead of 6 fmaxes on the FP pipe; lets the FP pipe stay busy with
   // the 7 dot products on Ampere's split FP/INT scheduler.
   bool isInside(float32_t3 dir)
   {
      const float32_t d0     = hlsl::dot(dir, edgeNormals[0]);
      const float32_t d1     = hlsl::dot(dir, edgeNormals[1]);
      const float32_t d2     = hlsl::dot(dir, edgeNormals[2]);
      const float32_t d3     = hlsl::dot(dir, edgeNormals[3]);
      const float32_t d4     = hlsl::dot(dir, edgeNormals[4]);
      const float32_t d5     = hlsl::dot(dir, edgeNormals[5]);
      const float32_t d6     = hlsl::dot(dir, edgeNormals[6]);
      const uint32_t  allNeg = asuint(d0) & asuint(d1) & asuint(d2) & asuint(d3) & asuint(d4) & asuint(d5) & asuint(d6);
      return (allNeg & 0x80000000u) != 0u;
   }

   // Transform edge normals from world-space to the pyramid's local frame in-place.
   // After this, edgeNormals[i] = (dot(n, axis1), dot(n, axis2), dot(n, axis3))
   // and isInsideLocal() can do 2-FMA half-plane tests.
   // NOTE: destroys world-space normals, isInside() will no longer work correctly.
   // Without a vertex count every slot, sentinels included, sets the packing scale; createLocal() excludes them.
   void transformToLocal(float32_t3 axis1, float32_t3 axis2, float32_t3 axis3)
   {
      NBL_UNROLL
      for (uint32_t i = 0; i < MaxOBBSilhouetteVertices; i++)
      {
         float32_t3 n   = edgeNormals[i];
         edgeNormals[i] = float32_t3(dot(n, axis1), dot(n, axis2), dot(n, axis3));
      }
      __packLocal(MaxOBBSilhouetteVertices);
   }

   // rebuilt from the vertices once the local frame is known, so 7 world-space normals never stay live through a build
   static SilEdgeNormals createLocal(float32_t3 vertices[MaxOBBSilhouetteVertices], const uint32_t count, const float32_t3 sentinel, const float32_t3 axis1, const float32_t3 axis2, const float32_t3 axis3)
   {
      SilEdgeNormals result;
      NBL_UNROLL
      for (uint32_t i = 0; i < MaxOBBSilhouetteVertices; i++)
      {
         const float32_t3 next = hlsl::select(i + 1u >= count, vertices[0], vertices[(i + 1u) % MaxOBBSilhouetteVertices]);
         const float32_t3 n    = hlsl::select(i < count, cross(vertices[i], next), sentinel);
         result.edgeNormals[i] = float32_t3(dot(n, axis1), dot(n, axis2), dot(n, axis3));
      }
      result.__packLocal(count);
      return result;
   }

   // The test value localX * n.x + localY * n.y + n.z is unchanged for (localX / s, localY / s) against (s * n.x, s * n.y, n.z).
   // An edge's line lies |n.z| / |n.xy| from the pyramid axis, and a small or distant light's silhouette can be narrower than
   // the ~3e-5 the 16-bit octahedral code moves an unscaled line by. With s the farthest real edge's distance every packed
   // normal is O(1) in all components, so the quantization moves each edge by a fraction of the silhouette instead.
   void __packLocal(const uint32_t count)
   {
      float32_t sSq = 0.0f;
      NBL_UNROLL
      for (uint32_t i = 0; i < MaxOBBSilhouetteVertices; i++)
      {
         const float32_t3 n      = edgeNormals[i];
         const float32_t  xyLenSq = n.x * n.x + n.y * n.y;
         const float32_t  distSq  = n.z * n.z / xyLenSq;
         const bool       real    = hlsl::select(i < count, xyLenSq > 0.0f, false);
         sSq                      = hlsl::select(real, hlsl::max(sSq, distSq), sSq);
      }
      // no real edge off the axis (or an inf/NaN distance) keeps the unscaled code
      const float32_t s = hlsl::select(hlsl::select(sSq > 0.0f, sSq < numeric_limits<float32_t>::max, false), hlsl::sqrt(sSq), 1.0f);
      rcpLocalScale     = 1.0f / s;
      packedLocal0123   = uint32_t4(__packOct16(__scaleXY(edgeNormals[0], s)), __packOct16(__scaleXY(edgeNormals[1], s)), __packOct16(__scaleXY(edgeNormals[2], s)), __packOct16(__scaleXY(edgeNormals[3], s)));
      packedLocal456    = uint32_t3(__packOct16(__scaleXY(edgeNormals[4], s)), __packOct16(__scaleXY(edgeNormals[5], s)), __packOct16(__scaleXY(edgeNormals[6], s)));
   }
   static float32_t3 __scaleXY(const float32_t3 n, const float32_t s) { return float32_t3(n.x * s, n.y * s, n.z); }

   // the half-plane test only needs the normal's direction, 16+16 bit octahedral keeps 7 registers live instead of 21
   static uint32_t __packOct16(float32_t3 n)
   {
      // a zero normal (degenerate edge) dotted to 0 before; -z dots negative with every accepted direction, same verdict
      const float32_t l1  = hlsl::abs(n.x) + hlsl::abs(n.y) + hlsl::abs(n.z);
      n                   = hlsl::select(l1 > 0.0f, n, float32_t3(0.0f, 0.0f, -1.0f));
      const float32_t2 nd = hlsl::clamp(math::OctahedralTransform<float32_t>::dirToNDC(n), float32_t2(-1.0f, -1.0f), float32_t2(1.0f, 1.0f));
      const int32_t2   q  = int32_t2(hlsl::floor(nd * 32767.0f + float32_t2(0.5f, 0.5f)));
      const uint32_t2 u   = hlsl::bit_cast<uint32_t2>(q);
      return (u.x & 0xFFFFu) | (u.y << 16);
   }
   // unnormalized, the sign test does not need a unit vector
   static float32_t3 __unpackOct16(const uint32_t packed)
   {
      const float32_t2 nd = float32_t2(int32_t2(hlsl::bit_cast<int32_t>(packed << 16) >> 16, hlsl::bit_cast<int32_t>(packed) >> 16)) * (1.0f / 32767.0f);
      const float32_t  z  = 1.0f - hlsl::abs(nd.x) - hlsl::abs(nd.y);
      return float32_t3(hlsl::select(z < 0.0f, math::OctahedralTransform<float32_t>::__foldToUpperHemisphere(nd), nd), z);
   }
   static float32_t __localDot(const uint32_t packed, const float32_t localX, const float32_t localY)
   {
      const float32_t3 n = __unpackOct16(packed);
      return localX * n.x + localY * n.y + n.z;
   }

   // 2D gnomonic containment test after transformToLocal(): dot(dir_unnorm, n_local) = localX * n.x + localY * n.y + n.z,
   // in the coordinates the normals were packed for (see __packLocal)
   bool isInsideLocal(float32_t localX, float32_t localY)
   {
      localX *= rcpLocalScale;
      localY *= rcpLocalScale;
#if NBL_SIL_SIGNBIT_INSIDE
      // sign-bit AND reduction, as in isInside(): integer ANDs instead of fmaxes
      const uint32_t allNeg = asuint(__localDot(packedLocal0123.x, localX, localY)) & asuint(__localDot(packedLocal0123.y, localX, localY)) &
                              asuint(__localDot(packedLocal0123.z, localX, localY)) & asuint(__localDot(packedLocal0123.w, localX, localY)) &
                              asuint(__localDot(packedLocal456.x, localX, localY)) & asuint(__localDot(packedLocal456.y, localX, localY)) &
                              asuint(__localDot(packedLocal456.z, localX, localY));
      return (allNeg & 0x80000000u) != 0u;
#else
      float32_t maxDot = __localDot(packedLocal0123.x, localX, localY);
      maxDot           = hlsl::max(maxDot, __localDot(packedLocal0123.y, localX, localY));
      maxDot           = hlsl::max(maxDot, __localDot(packedLocal0123.z, localX, localY));
      maxDot           = hlsl::max(maxDot, __localDot(packedLocal0123.w, localX, localY));
      maxDot           = hlsl::max(maxDot, __localDot(packedLocal456.x, localX, localY));
      maxDot           = hlsl::max(maxDot, __localDot(packedLocal456.y, localX, localY));
      maxDot           = hlsl::max(maxDot, __localDot(packedLocal456.z, localX, localY));
      return maxDot <= 0.0f;
#endif // NBL_SIL_SIGNBIT_INSIDE
   }

   float32_t3 edgeNormals[MaxOBBSilhouetteVertices];
   // local-frame octahedral copies as vectors, an array would be indexed through local memory
   uint32_t4  packedLocal0123;
   uint32_t3  packedLocal456;
   // 1 / the gnomonic scale the packed normals were built for
   float32_t  rcpLocalScale;
};

} // namespace shapes
} // namespace hlsl
} // namespace nbl

#endif
