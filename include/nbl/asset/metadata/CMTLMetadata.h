// Copyright (C) 2018-2025 - DevSH Graphics Programming Sp. z O.O.
// This file is part of the "Nabla Engine".
// For conditions of distribution and use, see copyright notice in nabla.h
#ifndef _NBL_ASSET_C_MTL_METADATA_H_INCLUDED_
#define _NBL_ASSET_C_MTL_METADATA_H_INCLUDED_


#include "nbl/asset/metadata/IAssetMetadata.h"


namespace nbl::asset
{

class CMTLMetadata final : public IAssetMetadata
{
    public:
#if 0
        class CRenderpassIndependentPipeline : public IRenderpassIndependentPipelineMetadata
        {
                friend class COBJMetadata;
            public:
                enum E_MAP_TYPE : uint32_t
                {
                    EMP_AMBIENT,
                    EMP_DIFFUSE,
                    EMP_SPECULAR,
                    EMP_EMISSIVE,
                    EMP_SHININESS,
                    EMP_OPACITY,
                    EMP_BUMP,
                    EMP_NORMAL,
                    EMP_DISPLACEMENT,
                    EMP_ROUGHNESS,
                    EMP_METALLIC,
                    EMP_SHEEN,
                    EMP_REFL_POSX,
                    EMP_REFL_NEGX,
                    EMP_REFL_POSY,
                    EMP_REFL_NEGY,
                    EMP_REFL_POSZ,
                    EMP_REFL_NEGZ,

                    EMP_COUNT
                };
                //! This struct is compliant with GLSL's std140 and std430 layouts, must match `nbl_glsl_MTLMaterialParameters`
                //! not packed, because `#pragma pack` can cap the member `alignas` which the layout depends on
                struct alignas(16) SMaterialParameters
                {
                    //Ka
                    alignas(16) hlsl::float32_t3 ambient = hlsl::float32_t3(1.f);
                    //Kd
                    alignas(16) hlsl::float32_t3 diffuse = hlsl::float32_t3(1.f);
                    //Ks
                    alignas(16) hlsl::float32_t3 specular = hlsl::float32_t3(1.f);
                    //Ke
                    alignas(16) hlsl::float32_t3 emissive = hlsl::float32_t3(1.f);
                    //Tf
                    alignas(16) hlsl::float32_t3 transmissionFilter = hlsl::float32_t3(1.f);
                    //Ns, specular exponent in phong model (aligned because Tf is a vec4 in GLSL)
                    alignas(16) float shininess = 32.f;
                    //d
                    float opacity = 1.f;
                    //-bm
                    float bumpFactor = 1.f;

                    //PBR
                    //Ni, index of refraction
                    float IoR = 1.6f;
                    //Pr
                    float roughness = 0.f;
                    //Pm
                    float metallic = 0.f;
                    //Ps
                    float sheen = 0.f;
                    //Pc
                    float clearcoatThickness = 0.f;
                    //Pcr
                    float clearcoatRoughness = 0.f;
                    //aniso
                    float anisotropy = 0.f;
                    //anisor
                    float anisoRotation = 0.f;
                    //illum - bits [0;3]
                    //map presence: bits [4;16], order in accordance with E_MAP_TYPE
                    uint32_t extra = 0u;
                };
                static_assert(offsetof(SMaterialParameters,diffuse) == 16ull);
                static_assert(offsetof(SMaterialParameters,specular) == 32ull);
                static_assert(offsetof(SMaterialParameters,emissive) == 48ull);
                static_assert(offsetof(SMaterialParameters,transmissionFilter) == 64ull);
                static_assert(offsetof(SMaterialParameters,shininess) == 80ull);
                static_assert(offsetof(SMaterialParameters,extra) == 124ull);
                static_assert(sizeof(SMaterialParameters) == 128ull);

                CRenderpassIndependentPipeline() : IRenderpassIndependentPipelineMetadata(), m_descriptorSet3(), m_materialParams(), m_name(), m_hash(0xdeadbeefu) {}
                CRenderpassIndependentPipeline(CRenderpassIndependentPipeline&& other)
                {
                    operator=(std::move(other));
                }
                CRenderpassIndependentPipeline(
                    core::SRange<const ShaderInputSemantic>&& _inputSemantics,
                    core::smart_refctd_ptr<ICPUDescriptorSet>&& _descriptorSet3,
                    const SMaterialParameters& _materialParams,
                    std::string&& _name, const uint32_t _hash) :
                    IRenderpassIndependentPipelineMetadata(std::move(_inputSemantics)),
                    m_descriptorSet3(std::move(_descriptorSet3)), m_materialParams(_materialParams),
                    m_name(std::move(_name)), m_hash(_hash)
                {
                }

                inline CRenderpassIndependentPipeline& operator=(CRenderpassIndependentPipeline&& other)
                {
                    IRenderpassIndependentPipelineMetadata::operator=(std::move(other));
                    std::swap(m_descriptorSet3,other.m_descriptorSet3);
                    std::swap(m_materialParams,other.m_materialParams);
                    std::swap(m_name,other.m_name);
                    std::swap(m_hash,other.m_hash);
                    return *this;
                }

                inline bool usesShaderWithUVs() const { return m_hash & 0x1u; }


                core::smart_refctd_ptr<ICPUDescriptorSet> m_descriptorSet3;
                SMaterialParameters m_materialParams;
                std::string m_name;
                //for permutations of pipeline representing same material but with different factors impossible to know from MTL file (like whether submesh using the material contains UVs)
                uint32_t m_hash;
        };
#endif

        CMTLMetadata() : IAssetMetadata() {}

        _NBL_STATIC_INLINE_CONSTEXPR const char* LoaderName = "CGraphicsPipelineLoaderMTL";
        const char* getLoaderName() const override { return LoaderName; }
};

}
#endif
