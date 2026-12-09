// Copyright (C) 2018-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_LIGHTCUT_TREE_SAMPLER_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_LIGHTCUT_TREE_SAMPLER_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/cpp_compat/intrinsics.hlsl>
#include <nbl/builtin/hlsl/bit.hlsl>
#include <nbl/builtin/hlsl/concepts/core.hlsl>
#include <nbl/builtin/hlsl/sampling/lightcut_tree/node.hlsl>
#include <nbl/builtin/hlsl/sampling/lightcut_tree/weight.hlsl>

// internal levels that must remain below a node for the early stop to fire there; 0 lets it fire anywhere
#ifndef NBL_LIGHTCUT_TREE_STOP_MIN_LEVELS_BELOW
#define NBL_LIGHTCUT_TREE_STOP_MIN_LEVELS_BELOW 0
#endif // NBL_LIGHTCUT_TREE_STOP_MIN_LEVELS_BELOW
// 1: the early stop also needs every live child far for its size, radius^2 < FAR_RATIO_SQ * distance^2 from the shading point
#ifndef NBL_LIGHTCUT_TREE_STOP_FAR_GATE
#define NBL_LIGHTCUT_TREE_STOP_FAR_GATE 0
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATE
#ifndef NBL_LIGHTCUT_TREE_STOP_FAR_RATIO_SQ
#define NBL_LIGHTCUT_TREE_STOP_FAR_RATIO_SQ 0.1
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_RATIO_SQ
#define NBL_LIGHTCUT_TREE_STOP_FAR_GATED (NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED && NBL_LIGHTCUT_TREE_STOP_FAR_GATE)

namespace nbl
{
namespace hlsl
{
namespace sampling
{

// no-op SubtreeAliasAccessor for samplers without an early-stop criterion, which never call it
template<typename T, typename Codomain>
struct NoSubtreeAliasAccessor
{
   static NoSubtreeAliasAccessor create()
   {
      NoSubtreeAliasAccessor r;
      return r;
   }

   void sample(Codomain subtreeRoot, T u, NBL_REF_ARG(Codomain) outLeafArrayIdx, NBL_REF_ARG(T) outPdf) NBL_CONST_MEMBER_FUNC
   {
      outLeafArrayIdx = Codomain(0);
      outPdf          = T(0);
   }

   T backwardPdf(Codomain subtreeRoot, Codomain leafArrayIdx) NBL_CONST_MEMBER_FUNC { return T(0); }
};

template<typename Codomain, typename Cache, uint32_t K>
struct LightcutTreeBatch
{
   Codomain heapIndex[K];
   Cache    cache[K];
};

// Arity is the heap's branching factor, 2, 4 or 8: children of node sit at Arity*node+1 .. Arity*node+Arity.
template<typename T, typename Codomain, typename NodeAccessor, typename LeafAccessor, typename SubtreeAliasAccessor, uint32_t Mode, uint32_t Arity = NBL_LIGHTCUT_TREE_ARITY NBL_PRIMARY_REQUIRES(concepts::FloatingPointScalar<T>&& concepts::UnsignedIntegralScalar<Codomain>)
struct StochasticLightcutTreeSampler
{
   using scalar_type   = T;
   using domain_type   = T;
   using codomain_type = Codomain; // leaf HEAP index
   using density_type  = scalar_type;
   using weight_type   = density_type;
   using point_type    = vector<T, 3>;
   using wide_node_t   = LightcutTreeWideNode<T, Arity>;
   using leaf_t        = LightcutTreeLeaf<T>;

   // Log2Arity below and the 8-bit childLeafMask only cover these
   static_assert(Arity == 2u || Arity == 4u || Arity == 8u, "the light tree's Arity must be 2, 4 or 8");
   NBL_CONSTEXPR_STATIC_INLINE uint32_t Log2Arity = (Arity == 8u) ? 3u : ((Arity == 4u) ? 2u : 1u);
   // an Arity-ary heap over a 32-bit index is at most this deep: 32 levels at Arity 2, 16 at 4, 11 at 8
   NBL_CONSTEXPR_STATIC_INLINE uint32_t MaxDepth = (32u + Log2Arity - 1u) / Log2Arity;
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
   // the largest of Arity weights is never below their mean, so a ratio <= 1/Arity can never stop
   static_assert(NBL_LIGHTCUT_TREE_STOP_MAX_RATIO * Arity > 1.0, "NBL_LIGHTCUT_TREE_STOP_MAX_RATIO must exceed 1/Arity or the early stop never fires");

   // the heap is complete, so the internal node count fixes the depth of the leaf level
   uint32_t leafDepth() NBL_CONST_MEMBER_FUNC
   {
      return _static_cast<uint32_t>(hlsl::findMSB(firstLeafIdx * codomain_type(Arity - 1u) + codomain_type(1))) / Log2Arity;
   }

   // a stop with fewer internal levels left below it than this skips fewer node fetches than the alias pick costs
   static bool stopAllowedAt(const uint32_t depth, const uint32_t leafLevel)
   {
      return depth + 1u + uint32_t(NBL_LIGHTCUT_TREE_STOP_MIN_LEVELS_BELOW) <= leafLevel;
   }
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
   // Near the shading point the child bounds saturate to power only and look even, though the leaves below differ a lot,
   // so the power-only subtree alias may only take over clusters that are small in angle. A dead padding child does not block.
   static bool childIsFar(NBL_CONST_REF_ARG(LightcutTreeChild<T>) c, const point_type x)
   {
      const point_type d = c.center - x;
      return hlsl::select(c.power > T(0), hlsl::dot(c.halfExtent, c.halfExtent) < T(NBL_LIGHTCUT_TREE_STOP_FAR_RATIO_SQ) * hlsl::dot(d, d), true);
   }
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED

   struct cache_type
   {
      density_type pdf; // pdf of the picked leaf
      leaf_t       leaf; // precise bbox + emitter id, so callers don't re-tap
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      uint32_t stopDepth; // level that handed off to the subtree alias, ~0u when the descent reached a leaf
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
   };

   static StochasticLightcutTreeSampler create(
      NBL_CONST_REF_ARG(NodeAccessor) _nodeAcc, NBL_CONST_REF_ARG(LeafAccessor) _leafAcc, NBL_CONST_REF_ARG(SubtreeAliasAccessor) _subtreeAcc, const codomain_type _firstLeafIdx, const point_type _shadingPoint, const point_type _shadingNormal)
   {
      StochasticLightcutTreeSampler retval;
      retval.nodeAcc       = _nodeAcc;
      retval.leafAcc       = _leafAcc;
      retval.subtreeAcc    = _subtreeAcc;
      retval.firstLeafIdx  = _firstLeafIdx;
      retval.shadingPoint  = _shadingPoint;
      retval.shadingNormal = _shadingNormal;
      return retval;
   }

   codomain_type generate(const domain_type u_in) NBL_CONST_MEMBER_FUNC
   {
      cache_type cache;
      return generate(u_in, cache);
   }

   // a node's child weights and leaf mask, evaluated once when several draws start at the same node
   struct level_type
   {
      density_type ws[Arity];
      density_type wSum;
      uint32_t     childLeafMask;
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
      bool allChildrenFar;
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED
   };

   level_type evaluateLevel(const codomain_type node) NBL_CONST_MEMBER_FUNC
   {
      wide_node_t w;
      nodeAcc.template get<wide_node_t, codomain_type>(node, w);
      level_type level;
      level.wSum = density_type(0);
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
      level.allChildrenFar = true;
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED
      const point_type x = shadingPoint - w.origin;
      // Unrolled so ws[] scalarises into registers.
      NBL_UNROLL
      for (uint32_t s = 0u; s < Arity; ++s)
      {
         level.ws[s] = LightcutTreeChildWeight<T, Mode>::compute(w.children[s], x, shadingNormal);
         level.wSum += level.ws[s];
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         level.allChildrenFar = hlsl::select(childIsFar(w.children[s], x), level.allChildrenFar, false);
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED
      }
      level.childLeafMask = w.childLeafMask;
      return level;
   }

   // the root level every draw starts from, shared by stratified draws of one shading point; a single-leaf tree has none
   level_type evaluateRoot() NBL_CONST_MEMBER_FUNC
   {
      if (firstLeafIdx == codomain_type(0))
      {
         level_type none;
         NBL_UNROLL
         for (uint32_t s = 0u; s < Arity; ++s)
            none.ws[s] = density_type(0);
         none.wSum          = density_type(0);
         none.childLeafMask = 0u;
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         none.allChildrenFar = false;
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         return none;
      }
      return evaluateLevel(codomain_type(0));
   }

   codomain_type pickChild(NBL_CONST_REF_ARG(level_type) level, const codomain_type node, NBL_REF_ARG(domain_type) xi, NBL_REF_ARG(density_type) pdf, NBL_REF_ARG(bool) childIsLeaf) NBL_CONST_MEMBER_FUNC
   {
      // slot = prefix sums <= t: zero-weight children repeat a prefix so are never picked, the clamp covers t past wSum
      density_type c[Arity];
      c[0] = level.ws[0];
      NBL_UNROLL
      for (uint32_t s = 1u; s < Arity; ++s)
         c[s] = c[s - 1u] + level.ws[s];
      const density_type t       = xi * level.wSum;
      uint32_t           slot    = 0u;
      uint32_t           lastPos = 0u;
      NBL_UNROLL
      for (uint32_t s = 0u; s < Arity - 1u; ++s)
         slot += hlsl::select(t >= c[s], 1u, 0u);
      NBL_UNROLL
      for (uint32_t s = 0u; s < Arity; ++s)
         lastPos = hlsl::select(level.ws[s] > density_type(0), s, lastPos);
      slot = hlsl::min(slot, lastPos);

      density_type wPick = level.ws[0];
      density_type cPrev = density_type(0);
      NBL_UNROLL
      for (uint32_t s = 1u; s < Arity; ++s)
      {
         const bool isSlot = slot == s;
         wPick = hlsl::select(isSlot, level.ws[s], wPick);
         cPrev = hlsl::select(isSlot, c[s - 1u], cPrev);
      }

      // clamp: t - cPrev overshoots wPick on the fallback.
      xi = hlsl::select(wPick > density_type(0), hlsl::clamp((t - cPrev) / wPick, domain_type(0), domain_type(1)), domain_type(0));
      pdf *= wPick / level.wSum;

      childIsLeaf = (level.childLeafMask & (1u << slot)) != 0u;
      return codomain_type(Arity) * node + codomain_type(1u) + codomain_type(slot);
   }

   codomain_type generate(const domain_type u_in, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
   {
      return generate(u_in, evaluateRoot(), cache);
   }

   // K draws from one shading point descended level by level together, so each level's K node loads are in flight at once
   template<uint32_t K>
   LightcutTreeBatch<codomain_type, cache_type, K> generateBatch(const domain_type u[K], NBL_CONST_REF_ARG(level_type) root) NBL_CONST_MEMBER_FUNC
   {
      LightcutTreeBatch<codomain_type, cache_type, K> batch;
#if NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED
      NBL_UNROLL
      for (uint32_t k = 0u; k < K; ++k)
         batch.heapIndex[k] = generate(u[k], root, batch.cache[k]);
#else
      if (firstLeafIdx == codomain_type(0))
      {
         leaf_t leaf;
         leafAcc.template get<leaf_t, codomain_type>(codomain_type(0), leaf);
         NBL_UNROLL
         for (uint32_t k = 0u; k < K; ++k)
         {
            batch.cache[k].leaf = leaf;
            batch.cache[k].pdf  = density_type(1);
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
            batch.cache[k].stopDepth = ~0u;
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
            batch.heapIndex[k] = codomain_type(0);
         }
         return batch;
      }

      codomain_type node[K];
      domain_type   xi[K];
      density_type  pdf[K];
      bool          live[K];
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      uint32_t stopDepth[K];
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      NBL_UNROLL
      for (uint32_t k = 0u; k < K; ++k)
      {
         node[k] = codomain_type(0);
         xi[k]   = u[k];
         pdf[k]  = density_type(1);
         live[k] = root.wSum > density_type(0);
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
         stopDepth[k] = ~0u;
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      }

#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      const uint32_t leafLevel = leafDepth();
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      // the heap is complete, so every draw still descending reaches the leaf level at the same step
      NBL_HLSL_LOOP
      for (uint32_t step = 0u; step < MaxDepth; ++step)
      {
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
         const bool canStop = stopAllowedAt(step, leafLevel);
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
         level_type level[K];
         NBL_UNROLL
         for (uint32_t k = 0u; k < K; ++k)
         {
            if (step == 0u)
               level[k] = root;
            else
               level[k] = evaluateLevel(node[k]);
         }

         bool atLeaf    = false;
         bool anyActive = false;
         NBL_UNROLL
         for (uint32_t k = 0u; k < K; ++k)
         {
            live[k] = hlsl::select(live[k], level[k].wSum > density_type(0), false);
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
            // generate()'s "no clear winner" test; a stopped draw keeps its node, xi and pdf for the alias pick after the loop
            density_type wMax = level[k].ws[0];
            NBL_UNROLL
            for (uint32_t s = 1u; s < Arity; ++s)
               wMax = hlsl::max(wMax, level[k].ws[s]);
            const bool descending = hlsl::select(live[k], stopDepth[k] == ~0u, false);
            bool       fires      = hlsl::select(canStop, wMax < density_type(NBL_LIGHTCUT_TREE_STOP_MAX_RATIO) * level[k].wSum, false);
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
            fires = hlsl::select(level[k].allChildrenFar, fires, false);
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED
            stopDepth[k]          = hlsl::select(descending, hlsl::select(fires, step, ~0u), stopDepth[k]);
            const bool active     = hlsl::select(descending, stopDepth[k] == ~0u, false);
#else
            const bool active = live[k];
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
            domain_type         xiNext  = xi[k];
            density_type        pdfNext = pdf[k];
            bool                childIsLeaf;
            const codomain_type child = pickChild(level[k], node[k], xiNext, pdfNext, childIsLeaf);
            node[k]   = hlsl::select(active, child, node[k]);
            xi[k]     = hlsl::select(active, xiNext, xi[k]);
            pdf[k]    = hlsl::select(active, pdfNext, pdf[k]);
            atLeaf    = hlsl::select(active, childIsLeaf, atLeaf);
            anyActive = hlsl::select(active, true, anyActive);
         }
         if (atLeaf || !anyActive)
            break;
      }

      NBL_UNROLL
      for (uint32_t k = 0u; k < K; ++k)
      {
         codomain_type leafArr = node[k] - firstLeafIdx;
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
         if (hlsl::select(live[k], stopDepth[k] != ~0u, false))
         {
            codomain_type aliasLeafArr;
            density_type  aliasPdf;
            subtreeAcc.sample(node[k], xi[k], aliasLeafArr, aliasPdf);
            live[k] = aliasPdf > density_type(0);
            leafArr = aliasLeafArr;
            pdf[k] *= aliasPdf;
         }
         batch.cache[k].stopDepth = stopDepth[k];
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
         leaf_t leaf;
         leafAcc.template get<leaf_t, codomain_type>(hlsl::select(live[k], leafArr, codomain_type(0)), leaf);
         batch.cache[k].leaf = leaf;
         batch.cache[k].pdf  = hlsl::select(live[k], pdf[k], density_type(0));
         batch.heapIndex[k]  = hlsl::select(live[k], firstLeafIdx + leafArr, ~codomain_type(0));
      }
#endif // NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED
      return batch;
   }

   // generate from an already evaluated root level
   codomain_type generate(const domain_type u_in, NBL_CONST_REF_ARG(level_type) root, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
   {
      cache.pdf = density_type(0);
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      cache.stopDepth = ~0u;
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      // Single-leaf tree: no internal nodes, leaf sits at heap 0.
      if (firstLeafIdx == codomain_type(0))
      {
         leaf_t leaf;
         leafAcc.template get<leaf_t, codomain_type>(codomain_type(0), leaf);
         cache.leaf = leaf;
         cache.pdf  = density_type(1);
         return codomain_type(0);
      }

      codomain_type node  = codomain_type(0);
      density_type  pdf   = density_type(1);
      domain_type   xi    = u_in;
      level_type    level = root;
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      const uint32_t leafLevel = leafDepth();
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
      // the fallback return handles malformed trees that never set a leaf bit
      NBL_HLSL_LOOP
      for (uint32_t step = 0u; step < MaxDepth; ++step)
      {
#if NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED
         // pdf low enough that 1/pdf variance dominates: pick from node's subtree alias table instead
         if (step > 0u && pdf < density_type(NBL_LIGHTCUT_TREE_PDF_FLOOR))
         {
            codomain_type aliasLeafArr;
            density_type  aliasPdf;
            subtreeAcc.sample(node, xi, aliasLeafArr, aliasPdf);
            if (!(aliasPdf > density_type(0)))
               return ~codomain_type(0);
            leaf_t leaf;
            leafAcc.template get<leaf_t, codomain_type>(aliasLeafArr, leaf);
            cache.leaf = leaf;
            cache.pdf  = pdf * aliasPdf;
            return firstLeafIdx + aliasLeafArr;
         }
#endif
         // the root level comes in evaluated
         if (step > 0u)
            level = evaluateLevel(node);
         const density_type wSum = level.wSum;
         if (!(wSum > density_type(0)))
            return ~codomain_type(0);

#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
         // no child dominates, so pick from node's subtree alias table
         density_type wMax = level.ws[0];
         NBL_UNROLL
         for (uint32_t s = 1u; s < Arity; ++s)
            wMax = hlsl::max(wMax, level.ws[s]);
         bool fires = hlsl::select(stopAllowedAt(step, leafLevel), wMax < density_type(NBL_LIGHTCUT_TREE_STOP_MAX_RATIO) * wSum, false);
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         fires = hlsl::select(level.allChildrenFar, fires, false);
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         if (fires)
         {
            cache.stopDepth = step;
            codomain_type aliasLeafArr;
            density_type  aliasPdf;
            subtreeAcc.sample(node, xi, aliasLeafArr, aliasPdf);
            if (!(aliasPdf > density_type(0)))
               return ~codomain_type(0);
            leaf_t leaf;
            leafAcc.template get<leaf_t, codomain_type>(aliasLeafArr, leaf);
            cache.leaf = leaf;
            cache.pdf  = pdf * aliasPdf;
            return firstLeafIdx + aliasLeafArr;
         }
#endif // NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED

         bool                childIsLeaf;
         const codomain_type childHeap = pickChild(level, node, xi, pdf, childIsLeaf);
         if (childIsLeaf)
         {
            leaf_t leaf;
            leafAcc.template get<leaf_t, codomain_type>(childHeap - firstLeafIdx, leaf);
            cache.leaf = leaf;
            cache.pdf  = pdf;
            return childHeap;
         }
         node = childHeap;
      }
      return ~codomain_type(0);
   }

   density_type forwardPdf(const domain_type u_in, NBL_CONST_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC { return cache.pdf; }

   weight_type forwardWeight(const domain_type u_in, NBL_CONST_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC { return cache.pdf; }

   density_type backwardPdf(const codomain_type leafHeapIdx) NBL_CONST_MEMBER_FUNC
   {
      if (leafHeapIdx == codomain_type(0))
         return density_type(1);
      if (firstLeafIdx == codomain_type(0))
         return density_type(0);

#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED || NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED
      // The scored leaf's array index, what the subtree alias indexes by.
      const codomain_type leafArrayIdx = leafHeapIdx - firstLeafIdx;
#endif

      // leaf->root slot sequence, root's slot in the low bits; 64 bits hold every level up to MaxDepth
      const uint32_t log2Arity = Log2Arity;
      uint64_t       pathBits  = 0ull;
      uint32_t       depth     = 0u;
      NBL_HLSL_LOOP
      for (codomain_type t = leafHeapIdx; t != codomain_type(0); t = (t - codomain_type(1)) / codomain_type(Arity))
      {
         pathBits = (pathBits << log2Arity) | uint64_t((t - codomain_type(1)) & codomain_type(Arity - 1u));
         ++depth;
      }

      density_type  pdf  = density_type(1);
      codomain_type node = codomain_type(0); // root
      NBL_HLSL_LOOP
      for (uint32_t level = 0u; level < depth; ++level)
      {
#if NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED
         // generate()'s floor, tested at the same point (before node is evaluated): once the running pdf, accumulated
         // with the same wSelf/wSum products as pickChild, drops below it the draw came from node's subtree alias
         if (hlsl::select(level > 0u, pdf < density_type(NBL_LIGHTCUT_TREE_PDF_FLOOR), false))
         {
            const density_type aliasPdf = subtreeAcc.backwardPdf(node, leafArrayIdx);
            return hlsl::select(aliasPdf > density_type(0), pdf * aliasPdf, density_type(0));
         }
#endif // NBL_LIGHTCUT_TREE_PDF_FLOOR_ENABLED
         // Root's slot is the low group (packed last); walk up the groups as we descend.
         const uint32_t slot = hlsl::bit_cast<uint32_t2>(pathBits >> (log2Arity * level)).x & (Arity - 1u);

         wide_node_t w;
         nodeAcc.template get<wide_node_t, codomain_type>(node, w);

         density_type wSum  = density_type(0);
         density_type wSelf = density_type(0);
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
         density_type wMax = density_type(0);
#endif
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         bool allChildrenFar = true;
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         const point_type x = shadingPoint - w.origin;
         // Must unroll, same reason as the decode in packing.hlsl.
         NBL_UNROLL
         for (uint32_t s = 0u; s < Arity; ++s)
         {
            const density_type ws = LightcutTreeChildWeight<T, Mode>::compute(w.children[s], x, shadingNormal);
            wSum += ws;
            wSelf = hlsl::select(s == slot, ws, wSelf);
#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
            wMax = hlsl::max(wMax, ws);
#endif
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
            allChildrenFar = hlsl::select(childIsFar(w.children[s], x), allChildrenFar, false);
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         }
         if (!(wSum > density_type(0)))
            return density_type(0);

#if NBL_LIGHTCUT_TREE_STOP_MAX_RATIO_ENABLED
         // generate()'s "no clear winner" test: the first node that fires is where it handed off to the subtree alias;
         // the leaf's path length is the leaf level of the complete heap, so the depth gate matches generate()'s
         bool fires = hlsl::select(stopAllowedAt(level, depth), wMax < density_type(NBL_LIGHTCUT_TREE_STOP_MAX_RATIO) * wSum, false);
#if NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         fires = hlsl::select(allChildrenFar, fires, false);
#endif // NBL_LIGHTCUT_TREE_STOP_FAR_GATED
         if (fires)
         {
            const density_type aliasPdf = subtreeAcc.backwardPdf(node, leafArrayIdx);
            if (!(aliasPdf > density_type(0)))
               return density_type(0);
            return pdf * aliasPdf;
         }
#endif

         pdf *= wSelf / wSum;
         node = codomain_type(Arity) * node + codomain_type(1u) + codomain_type(slot); // descend to the followed child
      }
      return pdf;
   }

   weight_type backwardWeight(const codomain_type leafHeapIdx) NBL_CONST_MEMBER_FUNC { return backwardPdf(leafHeapIdx); }

   NodeAccessor         nodeAcc;
   LeafAccessor         leafAcc;
   SubtreeAliasAccessor subtreeAcc;
   codomain_type        firstLeafIdx;
   point_type           shadingPoint;
   point_type           shadingNormal;
};

} // namespace sampling
} // namespace hlsl
} // namespace nbl

#endif
