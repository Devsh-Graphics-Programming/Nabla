// Copyright (C) 2018-2020 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef __NBL_CORE_GLSL_FUNCTIONS_H_INCLUDED__
#define __NBL_CORE_GLSL_FUNCTIONS_H_INCLUDED__

#include <cstdint>
#include <type_traits>

#include "nbl/macros.h"
#include "nbl/builtin/hlsl/tgmath.hlsl"

namespace nbl
{
namespace core
{

template <typename T>
NBL_FORCE_INLINE constexpr std::enable_if_t<std::is_integral_v<T> && !std::is_signed_v<T>, T> bitfieldExtract(T value, int32_t offset, int32_t bits)
{
	constexpr T one = static_cast<T>(1);

	T retval = value;
	retval >>= offset;
	return retval & ((one<<bits) - one);
}
template <typename T>
NBL_FORCE_INLINE constexpr std::enable_if_t<std::is_integral_v<T> && std::is_signed_v<T>, T> bitfieldExtract(T value, int32_t offset, int32_t bits)
{
	constexpr T one = static_cast<T>(1);
	constexpr T all_set = static_cast<T>(~0ull);

	T retval = value;
	retval >>= offset;
	retval &= ((one<<bits) - one);
	if (retval & (one << (bits-1)))//sign extension
		retval |= (all_set << bits);

	return retval;
}

template <typename T>
NBL_FORCE_INLINE constexpr T bitfieldInsert(T base, T insert, int32_t offset, int32_t bits)
{
	constexpr T one = static_cast<T>(1);
	const T mask = (one << bits) - one;
	const T shifted_mask = mask << offset;

	insert &= mask;
	base &= (~shifted_mask);
	base |= (insert << offset);

	return base;
}

template<typename T>
NBL_FORCE_INLINE T sinc(const T& x)
{
	// TODO: do a direct series/computation in the future
	return hlsl::mix<T>(	hlsl::sin<T>(x)/x,
					T(1.0)+x*x*(x*x*T(1.0/120.0)-T(1.0/6.0)),
					hlsl::abs<T>(x)<T(0.0001)
				);
}
template<typename T>
NBL_FORCE_INLINE T d_sinc(const T& x)
{
	// TODO: do a direct series/computation in the future
	return hlsl::mix<T>(	(hlsl::cos<T>(x)-hlsl::sin<T>(x)/x)/x,
					x*(x*x*T(4.0/120.0)-T(2.0/6.0)),
					hlsl::abs<T>(x)<T(0.0001)
				);
}

template<typename T>
NBL_FORCE_INLINE T cyl_bessel_i(const T& v, const T& x);
template<typename T>
NBL_FORCE_INLINE T d_cyl_bessel_i(const T& v, const T& x);

template<typename T>
NBL_FORCE_INLINE T KaiserWindow(const T& x, const T& alpha, const T& width)
{
	auto p = x/width;
	return cyl_bessel_i<T>(T(0.0),hlsl::sqrt<T>(T(1.0)-p*p)*alpha)/cyl_bessel_i<T>(T(0.0),alpha);
}
template<typename T>
NBL_FORCE_INLINE T d_KaiserWindow(const T& x, const T& alpha, const T& width)
{
	auto p = x/width;
	T s = hlsl::sqrt<T>(T(1.0)-p*p);
	T u = s*alpha;
	T du = -p*alpha/(width*s);
	return du*d_cyl_bessel_i<T>(T(0.0),u)/cyl_bessel_i<T>(T(0.0),alpha);
}


} // end namespace core
} // end namespace nbl

#endif

