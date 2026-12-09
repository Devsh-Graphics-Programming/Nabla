// Copyright (C) 2018-2023 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h

#ifndef _NBL_BUILTIN_HLSL_SAMPLING_PROJECTED_SPHERICAL_QUAD_INCLUDED_
#define _NBL_BUILTIN_HLSL_SAMPLING_PROJECTED_SPHERICAL_QUAD_INCLUDED_

#include <nbl/builtin/hlsl/cpp_compat.hlsl>
#include <nbl/builtin/hlsl/limits.hlsl>
#include <nbl/builtin/hlsl/math/functions.hlsl>
#include <nbl/builtin/hlsl/sampling/basic.hlsl>
#include <nbl/builtin/hlsl/sampling/bilinear.hlsl>
#include <nbl/builtin/hlsl/sampling/projected_spherical_rectangle.hlsl>
#include <nbl/builtin/hlsl/shapes/spherical_rectangle.hlsl>
#include <nbl/builtin/hlsl/math/geometry.hlsl>

namespace nbl
{
namespace hlsl
{
namespace sampling
{

template<typename T, bool UsePdfAsWeight = true>
struct ProjectedSphericalQuad
{
    using scalar_type = T;
    using vector2_type = vector<T, 2>;
    using vector3_type = vector<T, 3>;
    using vector4_type = vector<T, 4>;

    // BackwardTractableSampler concept types
    using domain_type = vector2_type;
    using codomain_type = vector3_type;
    using density_type = scalar_type;
    using weight_type = density_type;
    using matrix3x3_type = matrix<scalar_type, 3, 3>;

    using this_type = ProjectedSphericalQuad<T, UsePdfAsWeight>;
    using rectangle_sampler_type = ProjectedSphericalRectangle<T, UsePdfAsWeight>;

    NBL_CONSTEXPR_STATIC_INLINE uint32_t VertexCount = 4;

    struct cache_type
    {
        bool valid;
        typename rectangle_sampler_type::cache_type rectangleSamplerCache;
    };

    static this_type create(const vector3_type vertices[VertexCount], vector3_type origin, vector3_type _receiverNormal, bool _receiverWasBsdf)
    {
        this_type retval;

        const vector3_type planeNormal =
            hlsl::normalize(hlsl::cross(vertices[1] - vertices[0], vertices[3] - vertices[0]));
        scalar_type obbArea = scalar_type(hlsl::numeric_limits<scalar_type>::max);
        shapes::CompressedSphericalRectangle<scalar_type> obb;
        for (uint32_t edge_i = 0; edge_i < VertexCount; edge_i++)
        {
            const vector3_type xAxis = hlsl::normalize(vertices[(edge_i + 1) % VertexCount] - vertices[edge_i]);
            const vector3_type yAxis = hlsl::normalize(hlsl::cross(planeNormal, xAxis));

            scalar_type minX = scalar_type(0.0);
            scalar_type maxX = scalar_type(0.0);
            scalar_type minY = scalar_type(0.0);
            scalar_type maxY = scalar_type(0.0);

            for (uint32_t vertex_i = 1u; vertex_i < VertexCount; ++vertex_i)
            {
                const vector3_type delta = vertices[(edge_i + vertex_i) % VertexCount] - vertices[edge_i];
                const scalar_type x = hlsl::dot(delta, xAxis);
                const scalar_type y = hlsl::dot(delta, yAxis);

                minX = hlsl::min(minX, x);
                maxX = hlsl::max(maxX, x);
                minY = hlsl::min(minY, y);
                maxY = hlsl::max(maxY, y);
            }

            const scalar_type area = (maxX - minX) * (maxY - minY);
            
            if (obbArea > area)
            {
                obb.origin = vertices[edge_i] + minX * xAxis + minY * yAxis;
                obb.right = xAxis * (maxX - minX);
                obb.up = yAxis * (maxY - minY);
                obbArea = area;
            }
        }
        shapes::SphericalRectangle<scalar_type> sphRect = shapes::SphericalRectangle<scalar_type>::create(obb);
        retval.rectangleSampler = rectangle_sampler_type::create(sphRect, origin, _receiverNormal, _receiverWasBsdf);

        vector2_type q[VertexCount];
        for (uint32_t i = 0; i < VertexCount; i++)
        {
            const vector3_type d = vertices[i] - obb.origin;
            q[i] = vector2_type(hlsl::dot(d, sphRect.basis[0]), hlsl::dot(d, sphRect.basis[1]));
        }
        const scalar_type winding = hlsl::sign(hlsl::cross2D(q[1]-q[0], q[2]-q[0]));
        for (uint32_t i = 0; i < VertexCount; i++)
        {
            const vector2_type e = q[(i+1) % VertexCount] - q[i];
            const vector2_type n = winding * vector2_type(-e.y, e.x);
            retval.edges[i] = vector3_type(n, -hlsl::dot(n, q[i]));
        }
        retval.basis = sphRect.basis;

        return retval;
    }

    static this_type createInTangentSpace(const vector3_type vertices[VertexCount])
    {
        return create(vertices, vector3_type(0, 0, 0), vector3_type(0, 0, 1), false);
    }
    
    bool insideQuad(const vector2_type offset) NBL_CONST_MEMBER_FUNC
    {
        bool inside = true;
        for (uint32_t i = 0; i < VertexCount; i++)
            inside = inside && (hlsl::dot(edges[i].xy, offset) + edges[i].z >= scalar_type(0));
        return inside;
    }

    bool intersectQuad(const vector3_type L) NBL_CONST_MEMBER_FUNC
    {
        const vector3_type Ll = hlsl::mul(basis, L);        
        const vector3_type r0 = rectangleSampler.sphrect.r0;
        const scalar_type t = r0.z / Ll.z;
        if (t <= scalar_type(0)) return false;
        const vector2_type offset = t * Ll.xy - r0.xy;
        if (!insideQuad(offset)) return false;
        return true;
    }

    codomain_type generate(const domain_type u, NBL_REF_ARG(cache_type) cache) NBL_CONST_MEMBER_FUNC
    {
        const vector2_type localXY = rectangleSampler.generateLocalBasisXY(u, cache.rectangleSamplerCache);
        // edges are relative to the r0 corner
        cache.valid = insideQuad(localXY - rectangleSampler.sphrect.r0.xy);
        const vector3_type local = vector3_type(localXY, rectangleSampler.sphrect.r0.z);
        return hlsl::mul(hlsl::transpose(basis), hlsl::normalize(local)); 
    }

    density_type forwardPdf(const domain_type u, const cache_type cache) NBL_CONST_MEMBER_FUNC
    {
        if (!cache.valid) return density_type(0);
        return rectangleSampler.forwardPdf(u, cache.rectangleSamplerCache);
    }

    weight_type forwardWeight(const domain_type u, const cache_type cache) NBL_CONST_MEMBER_FUNC
    {
        if (!cache.valid) return density_type(0);
        if (UsePdfAsWeight) return rectangleSampler.forwardPdf(u, cache.rectangleSamplerCache);
        return rectangleSampler.sphrect.rcpSolidAngle;
    }

    density_type backwardPdf(const codomain_type L) NBL_CONST_MEMBER_FUNC
    {
        if (!intersectQuad(L)) return scalar_type(0);
        return rectangleSampler.backwardPdf(L);
    }

    template<typename C = bool_constant<UsePdfAsWeight> NBL_FUNC_REQUIRES(C::value&& UsePdfAsWeight)
      weight_type backwardWeight(const codomain_type L) NBL_CONST_MEMBER_FUNC
    {
        return backwardPdf(L);
    }

    template<typename C = bool_constant<!UsePdfAsWeight> NBL_FUNC_REQUIRES(C::value && !UsePdfAsWeight)
      weight_type backwardWeight(const codomain_type L) NBL_CONST_MEMBER_FUNC
    {
        if (!intersectQuad(L)) return scalar_type(0);
        return rectangleSampler.sphrect.rcpSolidAngle;
    }

    rectangle_sampler_type rectangleSampler;
    vector3_type edges[VertexCount];
    matrix<scalar_type, 3, 3> basis;
};

} // namespace sampling
} // namespace hlsl
} // namespace nbl

#endif
