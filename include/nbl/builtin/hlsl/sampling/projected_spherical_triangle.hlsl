// Copyright (C) 2018-2023 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_PROJECTED_SPHERICAL_TRIANGLE_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_PROJECTED_SPHERICAL_TRIANGLE_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/limits.hlsl>
#include <nbl/builtin/hlsl/math/functions.hlsl>
#include <nbl/builtin/hlsl/sampling/bilinear.hlsl>
#include <nbl/builtin/hlsl/sampling/spherical_triangle.hlsl>

namespace nbl
{
namespace hlsl
{
namespace sampling
{

enum SphericalWeightMethod : uint16_t
{
    SWM_PDF,
    SWM_PROJECTED_SOLID_ANGLE,
    SWM_SOLID_ANGLE
};

namespace impl
{

// "Practical Warps" projected solid angle sampler for spherical triangles.
//
// How it works:
//   1. Build a bilinear patch from NdotL at each vertex direction
//   2. Warp uniform [0,1]^2 through the bilinear to importance-sample NdotL
//   3. Feed the warped UV into the solid angle sampler to get a direction
//   4. PDF = (1/SolidAngle) * bilinearPdf
//
// Template parameter `UsePdfAsWeight`: when true (default), forwardWeight/backwardWeight
// return the PDF instead of the projected-solid-angle MIS weight.
// TODO: the projected-solid-angle MIS weight (UsePdfAsWeight=false) has been shown to be
// poor in practice. Once confirmed by testing, remove the false path and stop storing
// receiverNormal, receiverWasBSDF, and rcpProjSolidAngle as members.
// Template parameter `AreaFallback`: forwarded to the inner SphericalTriangle, used when created with the vertices.
template<typename T, bool AreaFallback, typename Sampler>
struct ProjectedSphericalTriangleBase
{
    using sphtri_type = SphericalTriangle<T, STA_ARVO, AreaFallback>;
    using scalar_type = T;
    using vector2_type = vector<T, 2>;
    using vector3_type = vector<T, 3>;
    using vector4_type = vector<T, 4>;

    // BackwardTractableSampler concept types
    using domain_type = vector2_type;
    using codomain_type = vector3_type;
    using density_type = scalar_type;
    using weight_type = density_type;

    NBL_CONSTEXPR_STATIC_INLINE uint32_t VertexCount = 3;

    struct cache_type
    {
        typename Bilinear<scalar_type>::cache_type bilinearCache;
        typename sphtri_type::cache_type sphtriCache;
    };

    static Sampler create(NBL_REF_ARG(shapes::SphericalTriangle<T>) shape, const vector3_type _receiverNormal, const bool _receiverWasBSDF)
    {
        return createAround(sphtri_type::create(shape), shape, _receiverNormal, _receiverWasBSDF);
    }

    // the world-space vertices let small triangles fall back to area sampling under the warp
    static Sampler create(NBL_REF_ARG(shapes::SphericalTriangle<T>) shape, const vector3_type vertices[3], const vector3_type origin, const vector3_type _receiverNormal, const bool _receiverWasBSDF)
    {
        return createAround(sphtri_type::create(shape, vertices, origin), shape, _receiverNormal, _receiverWasBSDF);
    }

    // Shouldn't produce NAN if all corners have 0 proj solid angle due to min density adds/clamps in the linear sampler
    static Sampler createAround(NBL_CONST_REF_ARG(sphtri_type) _sphtri, NBL_REF_ARG(shapes::SphericalTriangle<T>) shape, const vector3_type _receiverNormal, const bool _receiverWasBSDF)
    {
        Sampler retval;
        retval.initialize(_sphtri, shape, _receiverNormal, _receiverWasBSDF);
        return retval;
    }

    void initialize(NBL_CONST_REF_ARG(sphtri_type) _sphtri, NBL_REF_ARG(shapes::SphericalTriangle<T>) shape, const vector3_type _receiverNormal, const bool _receiverWasBSDF)
    {
        sphtri = _sphtri;

        const scalar_type minimumProjSolidAngle = 0.0;
        matrix<T, 3, 3> m = matrix<T, 3, 3>(shape.vertices[0], shape.vertices[1], shape.vertices[2]);
        const vector3_type bxdfPdfAtVertex = math::conditionalAbsOrMax(_receiverWasBSDF, hlsl::mul(m, _receiverNormal), hlsl::promote<vector3_type>(minimumProjSolidAngle));
        bilinearPatch = Bilinear<scalar_type>::create(bxdfPdfAtVertex.yyxz);
    }

    static Sampler createInTangentSpace(const vector3_type vertices[VertexCount])
    {
        const vector3_type origin = vector3_type(0, 0, 0);
        const vector3_type normal = vector3_type(0, 0, 1);
        shapes::SphericalTriangle<scalar_type> tri = shapes::SphericalTriangle<scalar_type>::create(vertices, origin);
        return create(tri, normal, false);
    }

    codomain_type generate(const domain_type u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
    {
        const vector2_type warped = bilinearPatch.generate(u, cache.bilinearCache);
        return sphtri.generate(warped, cache.sphtriCache);
    }

    density_type forwardPdf(const domain_type u, const cache_type cache) NBL_CONST_MEMBER_FUNC
    {
        return sphtri.forwardPdf(u,cache.sphtriCache) * bilinearPatch.forwardPdf(u,cache.bilinearCache);
    }

    density_type backwardPdf(const codomain_type L) NBL_CONST_MEMBER_FUNC
    {
        const vector2_type u = sphtri.generateInverse(L);
        return sphtri.rcpSolidAngle * bilinearPatch.backwardPdf(u);
    }


    sphtri_type sphtri;
    Bilinear<scalar_type> bilinearPatch;
};

}

template<typename T, SphericalWeightMethod WeightMethod = SWM_PDF, bool AreaFallback = true>
struct ProjectedSphericalTriangle;

template<typename T, bool AreaFallback>
struct ProjectedSphericalTriangle<T, SWM_PDF, AreaFallback>
    : impl::ProjectedSphericalTriangleBase<T, AreaFallback, ProjectedSphericalTriangle<T, SWM_PDF, AreaFallback> >
{
    using this_t = ProjectedSphericalTriangle<T, SWM_PDF, AreaFallback>;
    using base_t = impl::ProjectedSphericalTriangleBase<T, AreaFallback, this_t>;

    T forwardWeight(const vector<T, 2> u, const typename base_t::cache_type cache) NBL_CONST_MEMBER_FUNC
    {
        return base_t::forwardPdf(u, cache);
    }

    T backwardWeight(const vector<T, 3> L) NBL_CONST_MEMBER_FUNC
    {
        return base_t::backwardPdf(L);
    }
};

template<typename T, bool AreaFallback>
struct ProjectedSphericalTriangle<T, SWM_SOLID_ANGLE, AreaFallback>
    : impl::ProjectedSphericalTriangleBase<T, AreaFallback, ProjectedSphericalTriangle<T, SWM_SOLID_ANGLE, AreaFallback> >
{
    using this_t = ProjectedSphericalTriangle<T, SWM_SOLID_ANGLE, AreaFallback>;
    using base_t = impl::ProjectedSphericalTriangleBase<T, AreaFallback, this_t>;

    T forwardWeight(const vector<T, 2> u, const typename base_t::cache_type cache) NBL_CONST_MEMBER_FUNC
    {
        return (NBL_DEREF_THIS).sphtri.rcpSolidAngle;
    }

    T backwardWeight(const vector<T, 3> L) NBL_CONST_MEMBER_FUNC
    {
        return (NBL_DEREF_THIS).sphtri.rcpSolidAngle;
    }
};

template<typename T, bool AreaFallback>
struct ProjectedSphericalTriangle<T, SWM_PROJECTED_SOLID_ANGLE, AreaFallback>
    : impl::ProjectedSphericalTriangleBase<T, AreaFallback, ProjectedSphericalTriangle<T, SWM_PROJECTED_SOLID_ANGLE, AreaFallback> >
{
    using this_t = ProjectedSphericalTriangle<T, SWM_PROJECTED_SOLID_ANGLE, AreaFallback>;
    using base_t = impl::ProjectedSphericalTriangleBase<T, AreaFallback, this_t>;
    using sphtri_type = typename base_t::sphtri_type;
    using vector3_type = vector<T, 3>;

    struct cache_type
    {
        typename base_t::cache_type samplingCache;
        vector3_type L; // TODO: erase when UsePdfAsWeight==false
    };

    void initialize(NBL_CONST_REF_ARG(sphtri_type) sphtri, NBL_REF_ARG(shapes::SphericalTriangle<T>) shape, const vector3_type normal, const bool wasBSDF)
    {
        base_t::initialize(sphtri, shape, normal, wasBSDF);
        receiverNormal = normal;
        receiverWasBSDF = wasBSDF;
        const T projSA = shape.projectedSolidAngle(normal);
        rcpProjSolidAngle = projSA > T(0.0) ? T(1.0) / projSA : T(0.0);
    }

    vector3_type generate(const vector<T, 2> u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
    {
        cache.L = base_t::generate(u, cache.samplingCache);
        return cache.L;
    }

    T forwardPdf(const vector<T, 2> u, const cache_type cache) NBL_CONST_MEMBER_FUNC
    {
        return base_t::forwardPdf(u, cache.samplingCache);
    }

    T forwardWeight(const vector<T, 2> u, const cache_type cache) NBL_CONST_MEMBER_FUNC
    {
        return backwardWeight(cache.L);
    }

    T backwardWeight(const vector3_type L) NBL_CONST_MEMBER_FUNC
    {
        const T abs_cos_theta = math::conditionalAbsOrMax(receiverWasBSDF, hlsl::dot(receiverNormal, L), T(0.0));
        return abs_cos_theta * rcpProjSolidAngle;
    }

    T rcpProjSolidAngle;
    vector3_type receiverNormal;
    bool receiverWasBSDF;
};

} // namespace sampling
} // namespace hlsl
} // namespace nbl

#endif
