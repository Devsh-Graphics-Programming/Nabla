// Copyright (C) 2018-2020 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#ifndef _NBL_CORE_FLOAT_UTIL_H_INCLUDED_
#define _NBL_CORE_FLOAT_UTIL_H_INCLUDED_


#include <float.h>
#include <stdint.h>
#include <cmath>
#include <algorithm>

#include "BuildConfigOptions.h"
#include "nbl/macros.h"


#ifndef FLT_MAX
#define FLT_MAX 3.402823466E+38F
#endif

#ifndef FLT_MIN
#define FLT_MIN 1.17549435e-38F
#endif

namespace nbl::core
{

//! Rounding error constant often used when comparing values. (TODO: remove)
template<typename T>
NBL_FORCE_INLINE T ROUNDING_ERROR();
template<>
NBL_FORCE_INLINE float ROUNDING_ERROR<float>();
template<>
NBL_FORCE_INLINE double ROUNDING_ERROR<double>();

namespace impl
{
	constexpr uint16_t NAN_U16		= 0x7FFFu;
    constexpr uint32_t NAN_U32      = 0x7FFFFFFFu;
	constexpr uint64_t NAN_U64		= 0x7fffffffFFFFFFFFull;
    constexpr uint32_t INFINITY_U32 = 0x7F800000u;
}

//! don't get rid of these, -ffast-math breaks inf and NaN handling on GCC
template<typename T>
T nan();

//TODO (?) we could have some core::half typedef or something..
template<>
NBL_FORCE_INLINE uint16_t nan<uint16_t>() { return impl::NAN_U16; }

template<>
NBL_FORCE_INLINE float nan<float>() { return reinterpret_cast<const float&>(impl::NAN_U32); }

template<>
NBL_FORCE_INLINE double nan<double>() { return reinterpret_cast<const double&>(impl::NAN_U64); }

template<typename T>
T infinity();

template<>
NBL_FORCE_INLINE float infinity<float>() {return reinterpret_cast<const float&>(impl::INFINITY_U32);}


template<typename T>
bool isnan(T val);

template<>
NBL_FORCE_INLINE bool isnan<double>(double val) 
{
    //all exponent bits set, at least one mantissa bit set
    return (reinterpret_cast<uint64_t&>(val)&0x7fffffffFFFFFFFFull) > 0x7ff0000000000000ull;
}

template<>
NBL_FORCE_INLINE bool isnan<float>(float val) 
{
    //all exponent bits set, at least one mantissa bit set
    return (reinterpret_cast<uint32_t&>(val)&0x7fffffffu) > 0x7f800000u;
}

template<>
NBL_FORCE_INLINE bool isnan<uint16_t>(uint16_t val)
{
	//all exponent bits set, at least one mantissa bit set
	return (val & 0x7fffu) > 0x7c00u;
}

template<typename T>
bool isinf(T val);

template<>
NBL_FORCE_INLINE bool isinf<float>(float val)
{
    //all exponent bits set, none mantissa bit set
    return (reinterpret_cast<uint32_t&>(val)&0x7fffffffu) == 0x7f800000u;
}

/** Floating point number in unsigned 11-bit floating point format shall be on eleven youngest bits of _fp. Used for ECT_UNSIGNED_INT_10F_11F_11F_REV attribute type (OpenGL's GL_UNSIGNED_INT_10F_11F_11F_REV). */
inline float unpack11bitFloat(uint32_t _fp)
{
	const uint32_t mask = 0x7ffu;
	const uint32_t mantissaMask = 0x3fu;
	const uint32_t expMask = 0x7c0u;

	_fp &= mask;

	if (!_fp)
		return 0.f;

	const uint32_t mant = _fp & mantissaMask;
	const uint32_t exp = (_fp & expMask) >> 6;
	if (exp < 31 && mant)
	{
		float f32 = 0.f;
		uint32_t& if32 = *((uint32_t*)& f32);

		if32 |= (mant << (23 - 6));
		if32 |= ((exp + (127 - 15)) << 23);
		return f32;
	}
	else if (exp == 31 && !mant)
		return core::infinity<float>();
	else if (exp == 31 && mant)
		return core::nan<float>();

	return -1.f;
}

/** Conversion to 11bit unsigned floating point format. Result is located on 11 youngest bits of returned variable. Used for ECT_UNSIGNED_INT_10F_11F_11F_REV attribute type (OpenGL's GL_UNSIGNED_INT_10F_11F_11F_REV). */
inline uint32_t to11bitFloat(float _f32)
{
	const uint32_t& f32 = *((uint32_t*)& _f32);

	if (f32 & 0x80000000u) // negative numbers converts to 0 (represented by all zeroes in 11bit format)
		return 0;

	const uint32_t f11MantissaMask = 0x3fu;
	const uint32_t f11ExpMask = 0x1fu << 6;

	const int32_t exp = ((f32 >> 23) & 0xffu) - 127;
	const uint32_t mantissa = f32 & 0x7fffffu;

	uint32_t f11 = 0u;
	if (exp == 128) // inf / NaN
	{
		f11 = f11ExpMask;
		if (mantissa)
			f11 |= (mantissa & f11MantissaMask);
	}
	else if (exp > 15) // overflow converts to infinity
		f11 = f11ExpMask;
	else if (exp > -15)
	{
		const int32_t e = exp + 15;
		const uint32_t m = mantissa >> (23 - 6);
		f11 = (e << 6) | m;
	}

	return f11;
}

/** Floating point number in unsigned 10-bit floating point format shall be on ten youngest bits of _fp. Used for ECT_UNSIGNED_INT_10F_11F_11F_REV attribute type (OpenGL's GL_UNSIGNED_INT_10F_11F_11F_REV). */
inline float unpack10bitFloat(uint32_t _fp)
{
	const uint32_t mask = 0x3ffu;
	const uint32_t mantissaMask = 0x1fu;
	const uint32_t expMask = 0x3e0u;

	_fp &= mask;

	if (!_fp)
		return 0.f;

	const uint32_t mant = _fp & mantissaMask;
	const uint32_t exp = (_fp & expMask) >> 5;
	if (exp < 31)
	{
		float f32 = 0.f;
		uint32_t& if32 = *((uint32_t*)& f32);

		if32 |= (mant << (23 - 5));
		if32 |= ((exp + (127 - 15)) << 23);
		return f32;
	}
	else if (exp == 31 && !mant)
		return core::infinity<float>();
	else if (exp == 31 && mant)
		return core::nan<float>();
	return -1.f;
}

/** Conversion to 10bit unsigned floating point format. Result is located on 10 youngest bits of returned variable. Used for ECT_UNSIGNED_INT_10F_11F_11F_REV attribute type (OpenGL's GL_UNSIGNED_INT_10F_11F_11F_REV). */
inline uint32_t to10bitFloat(float _f32)
{
	const uint32_t& f32 = *((uint32_t*)& _f32);

	if (f32 & 0x80000000u) // negative numbers converts to 0 (represented by all zeroes in 10bit format)
		return 0;

	const uint32_t f10MantissaMask = 0x1fu;
	const uint32_t f10ExpMask = 0x1fu << 5;

	const int32_t exp = ((f32 >> 23) & 0xffu) - 127;
	const uint32_t mantissa = f32 & 0x7fffffu;

	uint32_t f10 = 0u;
	if (exp == 128) // inf / NaN
	{
		f10 = f10ExpMask;
		if (mantissa)
			f10 |= (mantissa & f10MantissaMask);
	}
	else if (exp > 15) // overflow, converts to infinity
		f10 = f10ExpMask;
	else if (exp > -15)
	{
		const int32_t e = exp + 15;
		const uint32_t m = mantissa >> (23 - 5);
		f10 = (e << 5) | m;
	}

	return f10;
}

}

#endif
