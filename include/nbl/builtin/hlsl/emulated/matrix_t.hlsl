#ifndef _NBL_BUILTIN_HLSL_EMULATED_MATRIX_T_HLSL_INCLUDED_
#define _NBL_BUILTIN_HLSL_EMULATED_MATRIX_T_HLSL_INCLUDED_

#include <nbl/builtin/hlsl/portable/float64_t.hlsl>
#include <nbl/builtin/hlsl/emulated/vector_t.hlsl>
#include <nbl/builtin/hlsl/matrix_utils/matrix_traits.hlsl>
#include <nbl/builtin/hlsl/array_accessors.hlsl>

namespace nbl
{
namespace hlsl
{

template<typename T, uint32_t RowCount, uint32_t ColumnCount>
struct emulated_matrix
{
    using vec_t = emulated_vector_t<T, ColumnCount>;
    using this_t = emulated_matrix<T, RowCount, ColumnCount>;
    using transposed_t = emulated_matrix<T, ColumnCount, RowCount>;

    NBL_CONSTEXPR_STATIC_INLINE uint32_t getRowCount() { return RowCount; }
    NBL_CONSTEXPR_STATIC_INLINE uint32_t getColumnCount() { return RowCount; }

    vec_t rows[RowCount];

    transposed_t getTransposed() NBL_CONST_MEMBER_FUNC
    {
        static nbl::hlsl::array_get<typename this_t::vec_t, T> getter;
        static nbl::hlsl::array_set<typename transposed_t::vec_t, T> setter;

        transposed_t output;
        for (int i = 0; i < RowCount; ++i)
        {
            for (int j = 0; j < ColumnCount; ++j)
                setter(output.rows[i], j, getter(rows[j], i));
        }

        return output;
    }

    inline vec_t operator[](uint32_t idx) { return rows[idx]; }
};

template<typename EmulatedType>
using emulated_matrix_t2x2 = emulated_matrix<EmulatedType, 2, 2>;
template<typename EmulatedType>
using emulated_matrix_t3x3 = emulated_matrix<EmulatedType, 3, 3>;
template<typename EmulatedType>
using emulated_matrix_t4x4 = emulated_matrix<EmulatedType, 4, 4>;
template<typename EmulatedType>
using emulated_matrix_t3x4 = emulated_matrix<EmulatedType, 3, 4>;

template<typename T, uint32_t N, uint32_t M>
struct matrix_traits<emulated_matrix<T, N, M> >
{
    using scalar_type = T;
    using row_type = emulated_vector_t<T, M>;
    using transposed_type = emulated_matrix<T, M, N>;
    NBL_CONSTEXPR_STATIC_INLINE uint32_t RowCount = N;
    NBL_CONSTEXPR_STATIC_INLINE uint32_t ColumnCount = M;
    NBL_CONSTEXPR_STATIC_INLINE bool Square = RowCount == ColumnCount;
    NBL_CONSTEXPR_STATIC_INLINE bool IsMatrix = true;
};

namespace cpp_compat_intrinsics_impl
{
template<typename T, int N, int M>
struct transpose_helper<emulated_matrix<T, N, M> >
{
    using transposed_t = typename matrix_traits<emulated_matrix<T, N, M> >::transposed_type;

	static transposed_t __call(NBL_CONST_REF_ARG(emulated_matrix<T, N, M>) m)
	{
        return m.getTransposed();
	}
};

template<typename ComponentT, int N, int M, int O>
struct mul_helper<emulated_matrix<ComponentT, N, M>, emulated_matrix<ComponentT, M, O> >
{
    using LhsT = emulated_matrix<ComponentT, N, M>;
    using RhsT = emulated_matrix<ComponentT, M, O>;
    using return_t = emulated_matrix<ComponentT, N, O>;

    static inline return_t __call(LhsT lhs, RhsT rhs)
    {
        using OutputVecType = typename matrix_traits<return_t>::row_type;
        const uint32_t outputRowCount = vector_traits<OutputVecType>::Dimension;

        nbl::hlsl::array_get<typename matrix_traits<LhsT>::row_type, typename vector_traits<typename matrix_traits<LhsT>::row_type>::scalar_type> getter;

        return_t output;
        const uint32_t RHSRowCount = matrix_traits<RhsT>::RowCount;
        for (uint32_t rO = 0; rO < outputRowCount; ++rO)
        {
            output.rows[rO] = rhs.rows[0] * getter(lhs.rows[rO], 0);
            for (uint32_t rI = 1; rI < RHSRowCount; ++rI) // its also the LHS column count
                output.rows[rO] = output.rows[rO] + rhs.rows[rI] * getter(lhs.rows[rO], rI);
        }

        return output;
    }
};

template<typename ComponentT, uint16_t RowCount, uint16_t ColumnCount>
struct mul_helper<emulated_matrix<ComponentT, RowCount, ColumnCount>, emulated_vector_t<ComponentT, ColumnCount> >
{
    using MatT = emulated_matrix<ComponentT, RowCount, ColumnCount>;
    using VecT = emulated_vector_t<ComponentT, ColumnCount>;
    using return_t = emulated_vector_t<ComponentT, RowCount>;

    static inline return_t __call(MatT mat, VecT vec)
    {
        nbl::hlsl::array_get<VecT, typename vector_traits<VecT>::scalar_type> getter;
        nbl::hlsl::array_set<VecT, typename vector_traits<VecT>::scalar_type> setter;

        return_t output;
        for (int i = 0; i < RowCount; ++i)
            setter(output, i, nbl::hlsl::dot<VecT>(mat.rows[i], vec));

        return output;
    }
};
}

namespace impl
{

// this concept will check whether MatrixType is a matrix and whether its component is not a native type scalar, should work only for emulated matrices
#define MATRIX_COMPONENT_IS_EMULATED nbl::hlsl::matrix_traits<MatrixType>::IsMatrix && !nbl::hlsl::is_scalar_v<typename nbl::hlsl::matrix_traits<MatrixType>::scalar_type> && (nbl::hlsl::concepts::FloatingPointLikeScalar<typename nbl::hlsl::matrix_traits<MatrixType>::scalar_type> || nbl::hlsl::concepts::IntegralLikeScalar<typename nbl::hlsl::matrix_traits<MatrixType>::scalar_type>)

template<typename MatrixType>
NBL_PARTIAL_REQ_TOP(MATRIX_COMPONENT_IS_EMULATED)
struct MatrixComponentSetterHelper<MatrixType NBL_PARTIAL_REQ_BOT(MATRIX_COMPONENT_IS_EMULATED) >
{
    using ComponentType = typename nbl::hlsl::matrix_traits<MatrixType>::scalar_type;
    static void __call(NBL_REF_ARG(MatrixType) mat, uint16_t row, uint16_t column, ComponentType value)
    {
       mat.rows[row].setComponent(column, value);
    }
};

template<typename MatrixType>
NBL_PARTIAL_REQ_TOP(MATRIX_COMPONENT_IS_EMULATED)
struct MatrixComponentGetterHelper<MatrixType NBL_PARTIAL_REQ_BOT(MATRIX_COMPONENT_IS_EMULATED) >
{
    using ComponentType = typename nbl::hlsl::matrix_traits<MatrixType>::scalar_type;
    static ComponentType __call(NBL_CONST_REF_ARG(MatrixType) mat, uint16_t row, uint16_t column)
    {
        return mat.rows[row].getComponent(column);
    }
};

#undef MATRIX_COMPONENT_IS_EMULATED

}


}
}
#endif
