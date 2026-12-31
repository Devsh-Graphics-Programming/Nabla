#ifndef _NBL_BUILTIN_HLSL_MATH_FLOATUTIL_INCLUDED_
#define _NBL_BUILTIN_HLSL_MATH_FLOATUTIL_INCLUDED_

#include "nbl/builtin/hlsl/cpp_compat.hlsl"
#include "nbl/builtin/hlsl/bit.hlsl"
#include "nbl/builtin/hlsl/limits.hlsl"

namespace nbl
{
namespace hlsl
{

inline float32_t unpack11bitFloat(uint32_t _fp)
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
		const uint32_t if32 = (mant << (23 - 6)) | ((exp + (127 - 15)) << 23);
		return bit_cast<float32_t>(if32);
	}
	else if (exp == 31 && !mant)
		return bit_cast<float32_t>(numeric_limits<float32_t>::infinity);
	else if (exp == 31 && mant)
		return bit_cast<float32_t>(numeric_limits<float32_t>::quiet_NaN);

	return -1.f;
}

inline uint32_t to11bitFloat(float32_t _f32)
{
	const uint32_t f32 = bit_cast<uint32_t>(_f32);

	if (f32 & 0x80000000u)
		return 0u;

	const uint32_t f11MantissaMask = 0x3fu;
	const uint32_t f11ExpMask = 0x1fu << 6;

	const int32_t exp = int32_t((f32 >> 23) & 0xffu) - 127;
	const uint32_t mantissa = f32 & 0x7fffffu;

	uint32_t f11 = 0u;
	if (exp == 128)
	{
		f11 = f11ExpMask;
		if (mantissa)
			f11 |= (mantissa & f11MantissaMask);
	}
	else if (exp > 15)
		f11 = f11ExpMask;
	else if (exp > -15)
	{
		const uint32_t e = uint32_t(exp + 15);
		const uint32_t m = mantissa >> (23 - 6);
		f11 = (e << 6) | m;
	}

	return f11;
}

inline float32_t unpack10bitFloat(uint32_t _fp)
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
		const uint32_t if32 = (mant << (23 - 5)) | ((exp + (127 - 15)) << 23);
		return bit_cast<float32_t>(if32);
	}
	else if (exp == 31 && !mant)
		return bit_cast<float32_t>(numeric_limits<float32_t>::infinity);
	else if (exp == 31 && mant)
		return bit_cast<float32_t>(numeric_limits<float32_t>::quiet_NaN);

	return -1.f;
}

inline uint32_t to10bitFloat(float32_t _f32)
{
	const uint32_t f32 = bit_cast<uint32_t>(_f32);

	if (f32 & 0x80000000u)
		return 0u;

	const uint32_t f10MantissaMask = 0x1fu;
	const uint32_t f10ExpMask = 0x1fu << 5;

	const int32_t exp = int32_t((f32 >> 23) & 0xffu) - 127;
	const uint32_t mantissa = f32 & 0x7fffffu;

	uint32_t f10 = 0u;
	if (exp == 128)
	{
		f10 = f10ExpMask;
		if (mantissa)
			f10 |= (mantissa & f10MantissaMask);
	}
	else if (exp > 15)
		f10 = f10ExpMask;
	else if (exp > -15)
	{
		const uint32_t e = uint32_t(exp + 15);
		const uint32_t m = mantissa >> (23 - 5);
		f10 = (e << 5) | m;
	}

	return f10;
}

}
}

#endif
