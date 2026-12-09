// Copyright (C) 2018-2025 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_CUMULATIVE_PROBABILITY_BUILDER_H_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_CUMULATIVE_PROBABILITY_BUILDER_H_INCLUDED_

#include <numeric>
#include <functional>
#include <algorithm>
#include <span>
#include <bit>
#include <cstdint>

namespace nbl
{
namespace hlsl
{
namespace sampling
{

// Builds a normalized cumulative histogram from an array of non-negative weights.
// Output has N-1 entries (last bucket implicitly 1.0).
template<typename T>
void computeNormalizedCumulativeHistogram(std::span<const T> weights, T* outCumProb)
{
	const auto N = weights.size();
	if (N < 2)
		return;
	// double accumulator, a float running sum stops absorbing typical weights once it is ~2^24 times larger
	std::inclusive_scan(weights.begin(), weights.end() - 1, outCumProb, std::plus<double>(), 0.0);
	const double normalizationFactor = 1.0 / std::accumulate(weights.begin(), weights.end(), 0.0);
	std::for_each(outCumProb, outCumProb + N - 1, [normalizationFactor](T& v) { v = static_cast<T>(static_cast<double>(v) * normalizationFactor); });
}

// Returns the next power of two >= x (and 1 for x <= 1). Matches the P the
// Eytzinger builder pads to, which is also its entry count.
inline uint32_t eytzingerLeafCount(uint32_t N)
{
	uint32_t P = 1u;
	while (P < N) P <<= 1u;
	return P;
}

// Builds an Eytzinger-layout CDF for cache-friendly binary search on the GPU.
//
// Layout (1-indexed, size P where P = eytzingerLeafCount(N)):
//   tree[0]        unused (keeps parent/child arithmetic branch-free)
//   tree[1 .. P-1] split keys in level order; the key of rank r = k+1 is C_k, the
//                  normalized inclusive scan up to k, stored at (r + P) >> (ctz(r) + 1)
// C_{N-1} and the padded boundaries are exactly 1.0, so any u < 1.0 routes away from them.
//
// The sampler walks the tree as index = (index << 1) | goRight for ceil(log2(N))
// iterations. Successive taps within one search land on adjacent memory, so every
// cache line pulled is fully used and the first log2(subgroupSize) iterations are
// served by a single memory transaction per subgroup.
template<typename T>
void buildEytzinger(std::span<const T> weights, T* outTree)
{
	const uint32_t N = static_cast<uint32_t>(weights.size());
	if (N == 0)
		return;

	const uint32_t P = eytzingerLeafCount(N);

	double total = 0.0;
	for (uint32_t i = 0; i < N; ++i)
		total += static_cast<double>(weights[i]);
	const double rcpTotal = 1.0 / total;

	outTree[0] = T(0);
	double acc = 0.0;
	for (uint32_t rank = 1u; rank < P; ++rank)
	{
		T cdf = T(1);
		if (rank < N)
		{
			acc += static_cast<double>(weights[rank - 1u]);
			cdf = static_cast<T>(acc * rcpTotal);
		}
		outTree[(rank + P) >> (std::countr_zero(rank) + 1u)] = cdf;
	}
}

} // namespace sampling
} // namespace hlsl
} // namespace nbl

#endif
