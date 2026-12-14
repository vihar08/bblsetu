// Finishing pass for every frame: shutter blur from Cycles motion vectors,
// depth-based atmosphere and colour grade. Mirrors tools/finish_cpu.py.
#include <metal_stdlib>
using namespace metal;

struct Grade {
    float  shutter;        // fraction of a frame the shutter is open (0.5 = 180 deg)
    int    taps;
    float  exposure;       // stops
    float3 white_balance;
    float3 haze_color;
    float  haze_density;   // per metre
    float  haze_max_depth;
    float  haze_sky;       // max haze amount over sky pixels
    float  saturation;
    float3 shadow_tint;
    float3 highlight_tint;
    float  vignette;
    float  grain;
    uint   frame;
};

static float3 aces(float3 x) {             // Narkowicz fitted ACES curve
    return saturate((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f));
}
static float hash(uint2 p, uint f) {
    uint h = p.x * 1973u + p.y * 9277u + f * 26699u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return float(h ^ (h >> 16)) / 4294967295.0f;
}
static float3 srgb(float3 c) {
    return select(1.055f * pow(c, 1.0f / 2.4f) - 0.055f, 12.92f * c, c <= 0.0031308f);
}

kernel void finish(texture2d<float, access::sample> beauty [[texture(0)]],
                   texture2d<float, access::read>   depth  [[texture(1)]],
                   texture2d<float, access::read>   motion [[texture(2)]],   // xy = to previous, zw = to next (px, y up)
                   texture2d<float, access::write>  out    [[texture(3)]],
                   constant Grade& g [[buffer(0)]],
                   uint2 gid [[thread_position_in_grid]])
{
    uint W = out.get_width(), H = out.get_height();
    if (gid.x >= W || gid.y >= H) return;
    constexpr sampler s(address::clamp_to_edge, filter::linear, coord::pixel);
    float2 p = float2(gid) + 0.5f;

    // 1. shutter blur: integrate along the pixel's motion across the open shutter
    float4 mv = motion.read(gid);
    float2 prev = float2(mv.x, -mv.y), next = float2(mv.z, -mv.w);
    float3 acc = 0.0f;
    for (int i = 0; i < g.taps; ++i) {
        float t = ((float(i) + 0.5f) / float(g.taps) - 0.5f) * g.shutter;   // [-s/2, s/2]
        float2 o = t < 0.0f ? (-t) * prev : t * next;
        acc += beauty.sample(s, p + o).rgb;
    }
    float3 c = acc / float(g.taps);

    // 2. atmosphere: Beer-Lambert haze by camera distance
    float d = depth.read(gid).r;
    float amount = d > 1e5f ? g.haze_sky : (1.0f - exp(-min(d, g.haze_max_depth) * g.haze_density));
    c = mix(c, g.haze_color * dot(c, float3(0.2126f, 0.7152f, 0.0722f)) * 0.6f + g.haze_color * 0.25f, amount);

    // 3. grade
    c *= exp2(g.exposure) * g.white_balance;
    c = aces(c);
    float l = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
    c = mix(float3(l), c, g.saturation);
    c *= mix(g.shadow_tint, g.highlight_tint, smoothstep(0.1f, 0.8f, l));
    float2 uv = p / float2(W, H) - 0.5f;
    c *= 1.0f - g.vignette * dot(uv, uv) * 2.0f;
    c = srgb(saturate(c));
    c += (hash(gid, g.frame) - 0.5f) * g.grain;
    out.write(float4(saturate(c), 1.0f), gid);
}
