#ifndef _NABLA_IMCONFIG_H_
#define _NABLA_IMCONFIG_H_
#include <cstdint>

struct SImResourceInfo
{
    uint32_t textureID : 26;
    uint32_t samplerIx : 6;

    SImResourceInfo() : textureID(0u), samplerIx(0u) {}
    SImResourceInfo(uint32_t texID) : textureID(texID), samplerIx(0u) {}
    explicit operator intptr_t() const { return static_cast<intptr_t>(textureID); }
    bool operator==(const SImResourceInfo& other) const { return textureID == other.textureID; }
    bool operator!=(const SImResourceInfo& other) const { return textureID != other.textureID; }
    bool operator<(const SImResourceInfo& other) const { return textureID < other.textureID; }
    bool operator>(const SImResourceInfo& other) const { return textureID > other.textureID; }
    bool operator<=(const SImResourceInfo& other) const { return textureID <= other.textureID; }
    bool operator>=(const SImResourceInfo& other) const { return textureID >= other.textureID; }
};

#define ImTextureID SImResourceInfo
#define IMGUI_ENABLE_FREETYPE
#define IMGUI_DISABLE_OBSOLETE_KEYIO
#undef IMGUI_DISABLE_OBSOLETE_FUNCTIONS
#endif
