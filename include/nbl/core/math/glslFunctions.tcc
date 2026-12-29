// Copyright (C) 2018-2020 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef __NBL_CORE_GLSL_FUNCTIONS_TCC_INCLUDED__
#define __NBL_CORE_GLSL_FUNCTIONS_TCC_INCLUDED__

#include "nbl/core/declarations.h"
#include "vector3d.h"

#include "nbl/core/math/floatutil.tcc"

#include <cmath>
#include <numeric>

namespace nbl
{
namespace core
{

template<typename T>
NBL_FORCE_INLINE T abs(const T& a)
{
	auto isneg = a < T(0);
	using bool_type = std::remove_reference_t<decltype(isneg)>;
	return core::mix<T,bool_type>(a,-a,isneg);
}


template<>
NBL_FORCE_INLINE float sqrt<float>(const float& x)
{
	return std::sqrt(x); // can't use sqrtf on sqrt
}
template<>
NBL_FORCE_INLINE double sqrt<double>(const double& x)
{
	return std::sqrt(x);
}

template<typename T>
NBL_FORCE_INLINE T inversesqrt(const T& x)
{
	return core::reciprocal<T>(core::sqrt<T>(x));
}

template<>
NBL_FORCE_INLINE float reciprocal_approxim<float>(const float& x)
{
#if defined (__NBL_FAST_MATH) && defined ( __NBL_COMPILE_WITH_X86_SIMD_ )
    float result;
    _mm_store_ss(&result,_mm_rcp_ps(_mm_load_ss(&x)));
    return result;
#else // no fast math
	return reciprocal<float>(x);
#endif
}
template<typename T>
NBL_FORCE_INLINE T reciprocal_approxim(const T& x)
{
    return reciprocal<T>(x);
}

template<>
NBL_FORCE_INLINE float exp2<float>(const float& x)
{
	return std::exp2f(x);
}
template<>
NBL_FORCE_INLINE double exp2<double>(const double& x)
{
	return std::exp2(x);
}



template<>
NBL_FORCE_INLINE float floor<float>(const float& x)
{
	return std::floor(x); // can't use the f-suffix on GCC, doesn't compile
}
template<>
NBL_FORCE_INLINE double floor<double>(const double& x)
{
	return std::floor(x);
}

/*
//! round towards zero
template<typename T>
NBL_FORCE_INLINE T trunc(const T& x);


//! No idea how this shit works, unimplemented
template<typename T>
NBL_FORCE_INLINE T roundEven(const T& x);
*/

template<>
NBL_FORCE_INLINE float ceil<float>(const float& x)
{
	return std::ceil(x); // can't use the f-suffix on GCC, doesn't compile
}
template<>
NBL_FORCE_INLINE double ceil<double>(const double& x)
{
	return std::ceil(x);
}

template<class T>
NBL_FORCE_INLINE T min(const T& a, const T& b)
{
	T vb = T(b);
	auto asmaller = a<vb;
	using bool_type = std::remove_reference_t<decltype(asmaller)>;
	return core::mix<T,bool_type>(vb,a,asmaller);
}

template<class T>
NBL_FORCE_INLINE T max(const T& a, const T& b)
{
	T vb = T(b);
	auto asmaller = a < vb;
	using bool_type = std::remove_reference_t<decltype(asmaller)>;
	return core::mix<T,bool_type>(a,vb,asmaller);
}




template<>
NBL_FORCE_INLINE bool equals(const core::vector3df& a, const core::vector3df& b, const core::vector3df& tolerance)
{
	auto ha = a+tolerance;
	auto la = a-tolerance;
	return ha.X>=b.X&&ha.Y>=b.Y&&ha.Z>=b.Z && la.X<=b.X&&la.Y<=b.Y&&la.Z<=b.Z;
}
template<typename T>
NBL_FORCE_INLINE bool equals(const T& a, const T& b, const T& tolerance)
{
	return (a + tolerance >= b) && (a - tolerance <= b);
}


template<typename T>
NBL_FORCE_INLINE T sin(const T& a)
{
	return std::sin(a);
}



// extras


template<typename T>
NBL_FORCE_INLINE T gcd(const T& a, const T& b)
{
	return std::gcd(a,b);
}

// https://libcxx.llvm.org/docs/Cxx1zStatus.html "Mathematical Special Functions for C++17"
#ifndef _NBL_PLATFORM_ANDROID_
template<typename T>
NBL_FORCE_INLINE T cyl_bessel_i(const T& v, const T& x)
{
	return std::cyl_bessel_i(double(v),double(x));
}

template<typename T>
NBL_FORCE_INLINE T d_cyl_bessel_i(const T& v, const T& x)
{
	return 0.5*(std::cyl_bessel_i(double(v)-1.0,double(x))+std::cyl_bessel_i(double(v)+1.0,double(x)));
}
#endif


} // end namespace core
} // end namespace nbl

#endif

