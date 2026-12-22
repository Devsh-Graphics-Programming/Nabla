#include "nsc_common.hlsl"
#include <nbl/builtin/hlsl/limits.hlsl>

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> outputBuffer;

[numthreads(1, 1, 1)]
void main()
{
    outputBuffer[0] = SmokeValue;
}
