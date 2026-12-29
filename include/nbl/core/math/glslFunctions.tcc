// Copyright (C) 2018-2020 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef __NBL_CORE_GLSL_FUNCTIONS_TCC_INCLUDED__
#define __NBL_CORE_GLSL_FUNCTIONS_TCC_INCLUDED__

#include "nbl/core/math/glslFunctions.h"

#include <cmath>

namespace nbl
{
namespace core
{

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

