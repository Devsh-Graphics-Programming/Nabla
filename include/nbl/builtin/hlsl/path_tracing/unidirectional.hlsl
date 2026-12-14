// Copyright (C) 2018-2026 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#ifndef _NBL_BUILTIN_HLSL_PATH_TRACING_UNIDIRECTIONAL_INCLUDED_
#define _NBL_BUILTIN_HLSL_PATH_TRACING_UNIDIRECTIONAL_INCLUDED_

#include <nbl/builtin/hlsl/colorspace/EOTF.hlsl>
#include <nbl/builtin/hlsl/ieee754.hlsl>
#include <nbl/builtin/hlsl/math/functions.hlsl>
#include <nbl/builtin/hlsl/sampling/basic.hlsl>
#include <nbl/builtin/hlsl/path_tracing/concepts.hlsl>
#include <nbl/builtin/hlsl/sampling/uniform_spheres.hlsl>

namespace nbl
{
namespace hlsl
{
namespace path_tracing
{

template<class RandGen, class Ray, class Intersector, class MaterialSystem, /* class PathGuider, */ class NextEventEstimator, class Accumulator, class Scene
NBL_PRIMARY_REQUIRES(concepts::RandGenerator<RandGen> && concepts::Ray<Ray> &&
    concepts::Intersector<Intersector> && concepts::MaterialSystem<MaterialSystem> &&
    concepts::UnidirectionalInteractionContract<Ray, Intersector, MaterialSystem> &&
    concepts::NextEventEstimator<NextEventEstimator> && concepts::Accumulator<Accumulator> &&
    concepts::Scene<Scene>)
struct Unidirectional
{
    using this_t = Unidirectional<RandGen, Ray, Intersector, MaterialSystem, NextEventEstimator, Accumulator, Scene>;
    using randgen_type = RandGen;
    using intersector_type = Intersector;
    using material_system_type = MaterialSystem;
    using nee_type = NextEventEstimator;
    using scene_type = Scene;

    using scalar_type = typename MaterialSystem::scalar_type;
    using vector3_type = vector<scalar_type, 3>;
    using monochrome_type = vector<scalar_type, 1>;
    using measure_type = typename MaterialSystem::measure_type;
    using spectral_type = typename NextEventEstimator::spectral_type;
    using sample_type = typename NextEventEstimator::sample_type;
    using ray_dir_info_type = typename sample_type::ray_dir_info_type;
    using ray_type = Ray;
    using object_handle_type = typename Intersector::object_handle_type;
    using closest_hit_type = typename Intersector::closest_hit_type;
    using bxdfnode_type = typename MaterialSystem::bxdfnode_type;
    using anisotropic_interaction_type = typename MaterialSystem::anisotropic_interaction_type;
    using cache_type = typename MaterialSystem::cache_type;
    using quotient_weight_type = typename MaterialSystem::quotient_weight_type;
    using value_weight_type = typename MaterialSystem::value_weight_type;
    using tolerance_method_type = typename NextEventEstimator::tolerance_method_type;

    scalar_type getLuma(NBL_CONST_REF_ARG(vector3_type) col)
    {
        return hlsl::dot(spectralTypeToLumaCoeffs, col);
    }

    bool closestHitProgram(const bool lastBounce, uint16_t depth, uint32_t _sample, NBL_REF_ARG(ray_type) ray, NBL_CONST_REF_ARG(closest_hit_type) intersectData)
    {
        anisotropic_interaction_type interaction = intersectData.getInteraction();

        // emissive
        typename scene_type::mat_light_id_type matLightID = scene.getMatLightIDs(intersectData.getObjectID());
        const typename material_system_type::material_id_type matID = matLightID.getMaterialID();
        if (materialSystem.hasEmission(matID))
        {
            measure_type emissive = materialSystem.getEmission(matID, interaction);

            const typename nee_type::light_id_type lightID = matLightID.getLightID();
            if (ray.shouldDoMIS() && matLightID.isLight())
            {
                const scalar_type weight = nee.backwardWeight(scene, lightID, ray);
                assert(!hlsl::isinf(weight));
                emissive *= ray.foundEmissiveMIS(weight * weight);
            }
            emissive *= ray.getPayloadThroughput();
            ray.addPayloadContribution(emissive);
        }

        if (lastBounce || !matLightID.canContinuePath())
            return false;

        bxdfnode_type bxdf = materialSystem.getBxDFNode(matID, interaction);

        vector3_type eps0 = randGen(depth * 2u, _sample);
        vector3_type eps1 = randGen(depth * 2u + 1u, _sample);

        const vector3_type intersectP = intersectData.getPosition();

        // sample lights
        const scalar_type neeProbability = useNEE ? bxdf.getNEEProb() : scalar_type(0);
        scalar_type rcpChoiceProb;
        sampling::PartitionRandVariable<scalar_type> partitionRandVariable;
        partitionRandVariable.leftProb = neeProbability;
        assert(neeProbability >= 0.0 && neeProbability <= 1.0);
        if (!partitionRandVariable(eps0.z, rcpChoiceProb))
        {
            // Describe THIS shading point to the light sampler, not the incoming `ray` (whose origin, normal and material
            // belong to the previous vertex). BxDF-aware light sampling (e.g. LTC) must see the same origin, N, V and material
            // as the BxDF-sampled ray built below, whose `backwardWeight` has to reproduce this sample's pdf for MIS.
            // Its direction is unused by the light sampler.
            ray_type neeOriginRay;
            neeOriginRay.init(intersectP, interaction.getN());
            neeOriginRay.template setInteraction<anisotropic_interaction_type>(interaction);
            neeOriginRay.template setBxdf<bxdfnode_type>(bxdf);
            neeOriginRay.setDepth(depth);

            const typename nee_type::sample_quotient_return_type ret = nee.template generateAndQuotientAndWeight<material_system_type>(
                scene, materialSystem, intersectP,
                interaction, eps0, neeOriginRay
            );
            const quotient_weight_type neeContrib = ret.getQuotientWeight();

            // While NEE or other generators are not supposed to pick up Delta lobes by accident, we need the MIS weights to add up to 1 for the non-delta lobes.
            // So we need to weigh the Delta lobes as if the MIS weight is always 1, but other areas regularly.
            // Meaning that eval's weight should equal quotient's weight, this way even the diffuse contributions coming from within a specular lobe get a MIS weight near 0 for NEE.
            // This stops a discrepancy in MIS weights and NEE mistakenly trying to add non-delta lobe contributions with a MIS weight > 0 and creating energy from thin air.
            const scalar_type neeWeight = hlsl::max(neeContrib.weight() - krivanekCoeff, scalar_type(0));
            if (neeWeight > scalar_type(0.0))
            {
                const sample_type nee_sample = ret.getSample();
                value_weight_type bsdfContrib = materialSystem.evalAndWeight(matID, nee_sample, interaction);

                spectral_type neeQuotient = neeContrib.quotient();
                neeQuotient *= bsdfContrib.value() * rcpChoiceProb;
                if (neeWeight < bit_cast<scalar_type>(numeric_limits<scalar_type>::infinity))
                {
                    const scalar_type otherGenOverLightAndChoice = bsdfContrib.weight() * rcpChoiceProb / neeWeight;
                    neeQuotient /= 1.f + otherGenOverLightAndChoice * otherGenOverLightAndChoice;   // balance heuristic
                }

                const vector3_type origin = intersectP;
                const vector3_type direction = nee_sample.getL().getDirection();
                ray_type nee_ray;
                nee_ray.init(origin, direction);
                nee_ray.template setInteraction<anisotropic_interaction_type>(interaction);
                nee_ray.template setBxdf<bxdfnode_type>(bxdf);
                nee_ray.setT(ret.getT()-0.00001f); // avoid self-intersect
                const vector3_type geomN = intersectData.getGeometricNormal();
                const vector3_type neeGeomN = ieee754::flipSignIfRHSNegative<vector3_type>(geomN, hlsl::promote<vector3_type>(hlsl::dot<vector3_type>(geomN, direction)));
                tolerance_method_type::template adjust<ray_type>(nee_ray, neeGeomN, depth);
                neeQuotient *= ray.getPayloadThroughput();
                if (getLuma(neeQuotient) > lumaContributionThreshold)
                    ray.addPayloadContribution(neeQuotient * intersector_type::traceShadowRay(scene, nee_ray, ret.getLightObjectID()));
            }
        }

        // sample BSDF
        scalar_type bxdfWeight;
        vector3_type bxdfSample;
        vector3_type throughput = ray.getPayloadThroughput();
        {
            cache_type _cache;
            sample_type bsdf_sample = materialSystem.generate(matID, interaction, eps1, _cache);

            // ray_dir_info_type L;
            // L.setDirection(sampling::UniformSphere<scalar_type>::generate(eps1.xy));
            // sample_type bsdf_sample = sample_type::createFromTangentSpace(L, interaction.getFromTangentSpace());

            if (!bsdf_sample.isValid())
                return false;


            // the value of the bsdf divided by the probability of the sample being generated
            quotient_weight_type bsdf_quotient_weight = materialSystem.quotientAndWeight(matID, bsdf_sample, interaction, _cache);
            // value_weight_type bsdf_eval_weight = materialSystem.evalAndWeight(matID, bsdf_sample, interaction);
            // quotient_weight_type bsdf_quotient_weight = quotient_weight_type::create(bsdf_eval_weight.value() / sampling::UniformSphere<scalar_type>::backwardPdf(L.getDirection()),
            //   sampling::UniformSphere<scalar_type>::backwardWeight(L.getDirection()));
            throughput *= bsdf_quotient_weight.quotient();
            bxdfWeight = bsdf_quotient_weight.weight();
            bxdfSample = bsdf_sample.getL().getDirection();
        }

        // additional threshold
        const float lumaThroughputThreshold = lumaContributionThreshold;
        if (bxdfWeight > bxdfWeightThreshold && getLuma(throughput) > lumaThroughputThreshold)
        {
            scalar_type otherTechniqueHeuristic = neeProbability / bxdfWeight; // numerically stable, don't touch
            assert(!hlsl::isinf(otherTechniqueHeuristic));
            ray.updateThroughputAndMISWeights(throughput, otherTechniqueHeuristic * otherTechniqueHeuristic);

            // trace new ray
            vector3_type origin = intersectP;
            vector3_type direction = bxdfSample;
            ray.init(origin, direction);
            ray.template setInteraction<anisotropic_interaction_type>(interaction);
            ray.template setBxdf<bxdfnode_type>(bxdf);
            const vector3_type geomN = intersectData.getGeometricNormal();
            const vector3_type bsdfGeomN = ieee754::flipSignIfRHSNegative<vector3_type>(geomN, hlsl::promote<vector3_type>(hlsl::dot<vector3_type>(geomN, direction)));
            tolerance_method_type::template adjust<ray_type>(ray, bsdfGeomN, depth);

            return true;
        }

        return false;
    }

    void missProgram(NBL_REF_ARG(ray_type) ray)
    {
        if (!useEnvmap) return;

        measure_type finalContribution = nee.getEnvRadiance(ray);
        const scalar_type weight = hlsl::max(nee.backwardWeight(scene, nee.getEnvLightId(), ray) - krivanekCoeff, scalar_type(0));
        if (ray.shouldDoMIS())
          finalContribution *= ray.foundEmissiveMIS(weight * weight);

        finalContribution *= ray.getPayloadThroughput();
        if (getLuma(finalContribution) > lumaContributionThreshold)
          ray.addPayloadContribution(finalContribution);
    }

    // Li
    void sampleMeasure(NBL_REF_ARG(ray_type) ray, uint32_t sampleIndex, uint32_t maxDepth, NBL_REF_ARG(Accumulator) accumulator)
    {
        // bounces
        // note do 1-based indexing because we expect first dimension was consumed to generate the ray
        bool continuePath = true;
        bool notMissed = true;
        for (uint16_t d = 1; (d <= maxDepth) && continuePath; d++)
        {
            ray.setT(numeric_limits<scalar_type>::max);
            ray.setDepth(d);
            closest_hit_type intersection = intersector_type::traceClosestHit(scene, ray);

            notMissed = intersection.foundHit();
            if (notMissed)
              continuePath = closestHitProgram(d == maxDepth, d, sampleIndex, ray, intersection);
            else
              continuePath = false;
        }
        if (!notMissed)
            missProgram(ray);

        const uint32_t sampleCount = sampleIndex + 1;
        accumulator.addSample(sampleCount, ray.getPayloadAccumulatiion());

        // TODO: russian roulette early exit?
    }

    randgen_type randGen;
    material_system_type materialSystem;
    nee_type nee;
    scene_type scene;

    scalar_type bxdfWeightThreshold;
    scalar_type lumaContributionThreshold; // OETF smallest perceptible value
    spectral_type spectralTypeToLumaCoeffs;
    scalar_type krivanekCoeff;
    bool useNEE;
    bool useEnvmap;
};

}
}
}

#endif
