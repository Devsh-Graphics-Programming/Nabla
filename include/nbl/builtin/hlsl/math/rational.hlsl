// Copyright (C) 2018-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#ifndef _NBL_BUILTIN_HLSL_MATH_RATIONAL_INCLUDED_
#define _NBL_BUILTIN_HLSL_MATH_RATIONAL_INCLUDED_

#include "nbl/builtin/hlsl/cpp_compat.hlsl"
#include "nbl/builtin/hlsl/type_traits.hlsl"
#include "nbl/builtin/hlsl/concepts.hlsl"

namespace nbl
{
namespace hlsl
{

template<typename NumeratorType = int32_t, typename DenominatorType = typename make_unsigned<NumeratorType>::type>
struct rational
{
	// TODO: detect the usage of an atomic as the type and strip it to its normal variable
	using non_atomic_numerator = NumeratorType;
	using non_atomic_denominator = DenominatorType;
	using this_type = rational<NumeratorType, DenominatorType>;
	// I'm lazy
	using comparison_promoted_type = int64_t;

	static this_type create(non_atomic_numerator units)
	{
		return create(units, non_atomic_denominator(1u));
	}
	static this_type create(non_atomic_numerator _numerator, non_atomic_denominator _denominator)
	{
		this_type retval;
		retval.numerator = _numerator;
		retval.denominator = _denominator;
		retval.normalize();
		return retval;
	}

#ifndef __HLSL_VERSION
	template<typename OtherNumType, typename OtherDenType>
	friend struct rational;

	rational() : rational(NumeratorType(0u)) {}
	rational(non_atomic_numerator units) : rational(units, non_atomic_denominator(1u)) {}
	rational(non_atomic_numerator _numerator, non_atomic_denominator _denominator) : numerator(_numerator), denominator(_denominator)
	{
		normalize();
	}

	template<typename OtherNumType, typename OtherDenType>
	rational(const rational<OtherNumType, OtherDenType>& other) : rational(static_cast<non_atomic_numerator>(other.numerator), static_cast<non_atomic_denominator>(other.denominator)) {}
#endif

	template<typename N = NumeratorType, typename D = DenominatorType NBL_FUNC_REQUIRES(sizeof(N) + sizeof(D) <= sizeof(comparison_promoted_type))
	inline bool operator==(NBL_CONST_REF_ARG(this_type) other) NBL_CONST_MEMBER_FUNC
	{
		return comparison_promoted_type(numerator) * other.denominator == comparison_promoted_type(other.numerator) * denominator;
	}
	template<typename N = NumeratorType, typename D = DenominatorType NBL_FUNC_REQUIRES(sizeof(N) + sizeof(D) <= sizeof(comparison_promoted_type))
	inline bool operator!=(NBL_CONST_REF_ARG(this_type) other) NBL_CONST_MEMBER_FUNC
	{
		return !operator==(other);
	}

	inline this_type operator*(NBL_CONST_REF_ARG(this_type) other) NBL_CONST_MEMBER_FUNC
	{
		return create(numerator * other.numerator, denominator * other.denominator);
	}
	inline this_type operator*(non_atomic_numerator val) NBL_CONST_MEMBER_FUNC
	{
		return operator*(create(val));
	}

	inline non_atomic_numerator getIntegerApprox() NBL_CONST_MEMBER_FUNC
	{
		return numerator / non_atomic_numerator(denominator);
	}
	inline non_atomic_numerator getRoundedUpInteger() NBL_CONST_MEMBER_FUNC
	{
		return (numerator + non_atomic_numerator(denominator) - non_atomic_numerator(1u)) / non_atomic_numerator(denominator);
	}
	template<typename FloatType = float32_t>
	inline FloatType getFloatApprox() NBL_CONST_MEMBER_FUNC
	{
		return FloatType(numerator) / FloatType(denominator);
	}

	inline void normalize()
	{
		// nothing for now, would do gcd
	}

	NumeratorType numerator;
	DenominatorType denominator;
};

#ifndef __HLSL_VERSION
template<typename NumeratorType = int32_t, typename DenominatorType = typename make_unsigned<NumeratorType>::type>
rational<NumeratorType, DenominatorType> operator*(const NumeratorType& val, rational<NumeratorType, DenominatorType> const& _this)
{
	return _this * val;
}
#endif

}
}

#endif
