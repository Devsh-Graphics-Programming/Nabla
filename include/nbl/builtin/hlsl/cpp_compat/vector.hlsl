#ifndef _NBL_BUILTIN_HLSL_CPP_COMPAT_VECTOR_INCLUDED_
#define _NBL_BUILTIN_HLSL_CPP_COMPAT_VECTOR_INCLUDED_

// stuff for C++
#ifndef __HLSL_VERSION 
#include <stdint.h>
#include <type_traits>
#define IMATH_HALF_NO_LOOKUP_TABLE
#include <Imath/half.h>

#define GLM_FORCE_SWIZZLE
#include <glm/glm.hpp>
#include <glm/ext/matrix_relational.hpp>
#include <glm/detail/_swizzle.hpp>

#include "nbl/core/hash/blake.h"
#include "nbl/core/algorithm/utility.h"

// GLM's operator templates fix the vector width but accept any qualifier.
// Also fix the default qualifier so Nabla's overloads are more specialized.
namespace nbl::hlsl::vector_comparison
{
using glm::length_t;
using glm::mat;
using glm::vec;

// Preserve IEEE equality for NaNs even with MSVC /fp:fast.
#ifdef _MSC_VER
#pragma float_control(precise, on, push)
#endif

#define NBL_HLSL_VECTOR_COMPARISON(N, OP) \
    template<typename T> \
    constexpr vec<N, bool> operator OP(const vec<N, T>& lhs, const vec<N, T>& rhs) \
    { \
        vec<N, bool> result; \
        for (length_t i = 0; i < N; ++i) \
            result[i] = lhs[i] OP rhs[i]; \
        return result; \
    }

NBL_HLSL_VECTOR_COMPARISON(1, ==)
NBL_HLSL_VECTOR_COMPARISON(1, !=)
NBL_HLSL_VECTOR_COMPARISON(2, ==)
NBL_HLSL_VECTOR_COMPARISON(2, !=)
NBL_HLSL_VECTOR_COMPARISON(3, ==)
NBL_HLSL_VECTOR_COMPARISON(3, !=)
NBL_HLSL_VECTOR_COMPARISON(4, ==)
NBL_HLSL_VECTOR_COMPARISON(4, !=)
#undef NBL_HLSL_VECTOR_COMPARISON

// HLSL broadcasts scalar operands. Compare without narrowing the scalar to T.
template<typename T>
concept Scalar = std::is_arithmetic_v<T> || std::is_same_v<T, half>;

#define NBL_HLSL_VECTOR_SCALAR_COMPARISON(OP) \
    template<length_t N, typename T, Scalar S> \
    constexpr vec<N, bool> operator OP(const vec<N, T>& lhs, S rhs) \
    { \
        vec<N, bool> result; \
        for (length_t i = 0; i < N; ++i) \
            result[i] = lhs[i] OP rhs; \
        return result; \
    } \
    template<length_t N, typename T, Scalar S> \
    constexpr vec<N, bool> operator OP(S lhs, const vec<N, T>& rhs) \
    { \
        return rhs OP lhs; \
    }

NBL_HLSL_VECTOR_SCALAR_COMPARISON(==)
NBL_HLSL_VECTOR_SCALAR_COMPARISON(!=)
#undef NBL_HLSL_VECTOR_SCALAR_COMPARISON

#ifdef _MSC_VER
#pragma float_control(pop)
#endif

// GLM compares matrix columns with == and != and expects scalar results.
// Keep matrix comparisons scalar when those columns produce masks.
#define NBL_GLM_MATRIX_EQUALITY(C, R) \
    template<typename T> \
    constexpr bool operator==(const mat<C, R, T>& lhs, const mat<C, R, T>& rhs) \
    { \
        return glm::all(glm::equal(lhs, rhs)); \
    } \
    template<typename T> \
    constexpr bool operator!=(const mat<C, R, T>& lhs, const mat<C, R, T>& rhs) \
    { \
        return !(lhs == rhs); \
    }

NBL_GLM_MATRIX_EQUALITY(2, 2)
NBL_GLM_MATRIX_EQUALITY(2, 3)
NBL_GLM_MATRIX_EQUALITY(2, 4)
NBL_GLM_MATRIX_EQUALITY(3, 2)
NBL_GLM_MATRIX_EQUALITY(3, 3)
NBL_GLM_MATRIX_EQUALITY(3, 4)
NBL_GLM_MATRIX_EQUALITY(4, 2)
NBL_GLM_MATRIX_EQUALITY(4, 3)
NBL_GLM_MATRIX_EQUALITY(4, 4)
#undef NBL_GLM_MATRIX_EQUALITY
}

// The C++ vector aliases are GLM types. Make the overloads visible to ADL
// even when the caller is outside nbl::hlsl.
namespace glm
{
using nbl::hlsl::vector_comparison::operator==;
using nbl::hlsl::vector_comparison::operator!=;
}

namespace nbl::hlsl
{
template<typename T, uint16_t N>
using vector = glm::vec<N, T>;

template<typename T, uint16_t N>
glm::vec<N, bool> operator<(const glm::vec<N, T>& lhs, const glm::vec<N, T>& rhs)
{
    return glm::lessThan<N, T>(lhs, rhs);
}

template<typename T, uint16_t N>
glm::vec<N, bool> operator>(const glm::vec<N, T>& lhs, const glm::vec<N, T>& rhs)
{
    return glm::greaterThan<N, T>(lhs, rhs);
}

template<typename T, uint16_t N>
glm::vec<N, bool> operator<=(const glm::vec<N, T>& lhs, const glm::vec<N, T>& rhs)
{
    return glm::lessThanEqual<N, T>(lhs, rhs);
}

template<typename T, uint16_t N>
glm::vec<N, bool> operator>=(const glm::vec<N, T>& lhs, const glm::vec<N, T>& rhs)
{
    return glm::greaterThanEqual<N, T>(lhs, rhs);
}

}
#endif

// general typedefs for both langs
namespace nbl
{
namespace hlsl
{
typedef half float16_t;
typedef float float32_t;
typedef double float64_t;

#define NBL_TYPEDEF_VECTORS(T) \
typedef vector<T,4> T ## 4; \
typedef vector<T,3> T ## 3; \
typedef vector<T,2> T ## 2; \
typedef vector<T,1> T ## 1

// ideally we should have sized bools, but no idea what they'd be
NBL_TYPEDEF_VECTORS(bool);

NBL_TYPEDEF_VECTORS(int16_t);
NBL_TYPEDEF_VECTORS(int32_t);
NBL_TYPEDEF_VECTORS(int64_t);

NBL_TYPEDEF_VECTORS(uint16_t);
NBL_TYPEDEF_VECTORS(uint32_t);
NBL_TYPEDEF_VECTORS(uint64_t);

NBL_TYPEDEF_VECTORS(float16_t);
NBL_TYPEDEF_VECTORS(float32_t);
NBL_TYPEDEF_VECTORS(float64_t);

#undef NBL_TYPEDEF_VECTORS
}

#ifndef __HLSL_VERSION 
namespace core
{
template<typename T, uint16_t N, typename Dummy>
struct blake3_hasher::update_impl<hlsl::vector<T,N>,Dummy>
{
    static inline void __call(blake3_hasher& hasher, const hlsl::vector<T,N>& input)
    {
        hasher.update(&input, sizeof(input));
    }
};
}
#endif
}
#endif