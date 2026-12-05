#include "nsc_keys.hpp"
#include "nbl/smoke/builtin/CArchive.h"

#include <cstdint>
#include <cstring>

int main()
{
    const nbl::video::SPhysicalDeviceLimits limits = {};
    const nbl::video::SPhysicalDeviceFeatures features = {};
    const auto key = nbl::smoke::builtin::get_spirv_key<"nsc.hlsl">(limits, features);
    const auto& resource = nbl::smoke::builtin::get_resource_runtime(key.c_str());
    if (resource.size < 5 * sizeof(uint32_t))
        return 1;
    uint32_t magic = 0;
    std::memcpy(&magic, resource.contents, sizeof(magic));
    return magic == 0x07230203u ? 0 : 2;
}
