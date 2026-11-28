// Copyright (C) 2018-2023 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_LTC_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_LTC_INCLUDED_

#include <nbl/builtin/hlsl/tgmath.hlsl>
#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/math/functions.hlsl>
#include <nbl/builtin/hlsl/shapes/spherical_triangle.hlsl>
#include <nbl/builtin/hlsl/sampling/concepts.hlsl>
#include <nbl/builtin/hlsl/utility.hlsl>

namespace nbl
{
namespace hlsl
{
namespace sampling
{

// Ask(kevin): Should I move this to sampling/concepts.hlsl?
// clang-format off
#define NBL_CONCEPT_NAME SphericalPolygonSampler
#define NBL_CONCEPT_TPLT_PRM_KINDS (typename)
#define NBL_CONCEPT_TPLT_PRM_NAMES (T)
#define NBL_CONCEPT_PARAM_0 (origin, typename T::codomain_type)
NBL_CONCEPT_BEGIN(1)
#define origin NBL_CONCEPT_PARAM_T NBL_CONCEPT_PARAM_0
NBL_CONCEPT_END(
  ((NBL_CONCEPT_REQ_TYPE_ALIAS_CONCEPT)(concepts::BijectiveSampler, T))
  ((NBL_CONCEPT_REQ_TYPE)(T::scalar_type))
  ((NBL_CONCEPT_REQ_EXPR_RET_TYPE)((uint32_t(T::VertexCount)), ::nbl::hlsl::is_same_v, uint32_t))
  // TODO(kevin): I want create to accept vector<typename T::scalar_type, 3>[3], but haven't figure it out yet how to make array works with nabla concept 
  // ((NBL_CONCEPT_REQ_EXPR_RET_TYPE)((T::create(vertices, origin)), ::nbl::hlsl::is_same_v, T))
);
#undef origin

#include <nbl/builtin/hlsl/concepts/__end.hlsl>
// clang-format on

template<typename T, typename SphericalSamplerT NBL_PRIMARY_REQUIRES(SphericalPolygonSampler<SphericalSamplerT>)
struct LTCMapping
{
    using scalar_type = T;
    using this_type = LTCMapping<scalar_type, SphericalSamplerT>;
    using vector2_type = vector<scalar_type, 2>;
    using vector3_type = vector<scalar_type, 3>;
    using vector4_type = vector<scalar_type, 4>;
    using matrix3x3_type = matrix<scalar_type, 3, 3>;
    using triangle_sampler = SphericalSamplerT;
    using domain_type = typename triangle_sampler::domain_type;
    using codomain_type = typename triangle_sampler::codomain_type;
    using density_type = typename triangle_sampler::density_type;
    using weight_type = typename triangle_sampler::weight_type;

    NBL_CONSTEXPR_STATIC_INLINE uint32_t VertexCount = SphericalSamplerT::VertexCount;

    struct cache_type
    {
        typename triangle_sampler::cache_type solid_angle_sampler_cache;
        scalar_type jacobian;
    };
    
    static matrix3x3_type createLtcMatrixInv(vector4_type ltcCoeffs)
    {
      const matrix3x3_type Minv = {
        1, 0, ltcCoeffs.w,
        0, ltcCoeffs.z, 0,
        ltcCoeffs.y, 0, ltcCoeffs.x
      };
      return Minv;
    }

    static this_type create(const vector4_type ltcCoeffs, const vector3_type vertices[VertexCount], const vector3_type origin, const vector3_type N, const vector3_type V)
    {
        this_type retval;

        vector3_type T1 = V - N * hlsl::dot<vector3_type>(V, N);
        vector3_type T2;
        const scalar_type T1LenSq = hlsl::dot<vector3_type>(T1, T1);
        if (T1LenSq > scalar_type(1e-10))
        {
            T1 *= hlsl::rsqrt<scalar_type>(T1LenSq);
            T2 = hlsl::cross<vector3_type>(N, T1);
        }
        else           
            math::frisvad<vector3_type>(N, T1, T2);

        matrix3x3_type worldToTangent;
        worldToTangent[0] = T1;
        worldToTangent[1] = T2;
        worldToTangent[2] = N;

        const matrix3x3_type Minv = createLtcMatrixInv(ltcCoeffs);
        retval.worldToLtc = hlsl::mul(Minv, worldToTangent);
        retval.ltcToWorld = hlsl::mul(hlsl::transpose(worldToTangent), hlsl::inverse(Minv));
        retval.absDetMinv = hlsl::abs<scalar_type>(hlsl::determinant(Minv));

        vector3_type ltcVertices[VertexCount];
        for (uint32_t i = 0; i < VertexCount; i++)
            ltcVertices[i] = hlsl::mul(retval.worldToLtc, vertices[i] - origin);
        retval.sphericalSampler = triangle_sampler::create(ltcVertices, hlsl::promote<vector3_type>(
        0.0));
        return retval;
    }

    vector3_type dirToLtc(const vector3_type worldDir, NBL_REF_ARG(scalar_type) jacobian) NBL_CONST_MEMBER_FUNC
    {
        const vector3_type w = hlsl::mul(worldToLtc, worldDir);
        const scalar_type len = hlsl::length(w);
        jacobian = absDetMinv / (len * len * len);
        return w / len;
    }

    vector3_type dirToWorld(const vector3_type ltcDir, NBL_REF_ARG(scalar_type) jacobian) NBL_CONST_MEMBER_FUNC
    {
        const vector3_type w = hlsl::mul(ltcToWorld, ltcDir);
        const scalar_type len = hlsl::length(w);
        jacobian = absDetMinv * len * len * len;
        return w / len;
    }

    codomain_type generate(const domain_type u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
    {
        const vector3_type ltcDir = sphericalSampler.generate(u, cache.solid_angle_sampler_cache);
        if (ltcDir.z < 0)
        {
          return vector3_type(0, 0, 0);
        }
        return dirToWorld(ltcDir, cache.jacobian);
    }

    density_type forwardPdf(const domain_type xi, const cache_type cache) NBL_CONST_MEMBER_FUNC
    {
        return sphericalSampler.forwardPdf(xi, cache.solid_angle_sampler_cache) * cache.jacobian;
    }

    weight_type forwardWeight(const domain_type xi, const cache_type cache) NBL_CONST_MEMBER_FUNC
    {
        return sphericalSampler.forwardWeight(xi, cache.solid_angle_sampler_cache) * cache.jacobian;
    }

    density_type backwardPdf(const codomain_type L) NBL_CONST_MEMBER_FUNC
    {
        scalar_type jacobian;
        const vector3_type ltcDir = dirToLtc(L, jacobian);
        if (ltcDir.z < 0) return 0;
        return sphericalSampler.backwardPdf(ltcDir) * jacobian;
    }

    weight_type backwardWeight(const codomain_type L) NBL_CONST_MEMBER_FUNC
    {
        scalar_type jacobian;
        const vector3_type ltcDir = dirToLtc(L, jacobian);
        if (ltcDir.z < 0) return 0;
        return sphericalSampler.backwardWeight(ltcDir) * jacobian;
    }

    matrix3x3_type worldToLtc;
    matrix3x3_type ltcToWorld;
    scalar_type absDetMinv;

    SphericalSamplerT sphericalSampler;
};

}
}
}

#endif
