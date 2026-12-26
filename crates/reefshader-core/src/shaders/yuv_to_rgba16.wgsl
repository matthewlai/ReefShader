// ITU-R BT.709 YUV 4:2:0 (YUV420P, YUV420P10LE, NV12, P010LE) -> full-range RGBA16 compute shader.
//
// Two entry points:
// - `yuv_to_texture`: writes directly into a `rgba16uint` storage texture for zero-copy Gyroflow
//   `BufferSource::WgpuTexture` input (`texture_copy: false`).
// - `yuv_to_buffer`: writes packed `u16x4` (`array<u32>`) directly into `ColourPipeline`'s
//   `in_pixels` storage buffer when stabilization is disabled.

struct YuvParams {
    width: u32,
    height: u32,
    cw: u32,
    ch: u32,
    semi_planar: u32,
    shift: u32,
    _pad0: u32,
    _pad1: u32,
    y_off: f32,
    y_scale: f32,
    uv_mid: f32,
    uv_scale: f32,
}

@group(0) @binding(0) var<uniform> params: YuvParams;
@group(0) @binding(1) var y_tex: texture_2d<u32>;
@group(0) @binding(2) var u_tex: texture_2d<u32>;
@group(0) @binding(3) var v_tex: texture_2d<u32>;

@group(1) @binding(0) var dst_tex: texture_storage_2d<rgba16uint, write>;
@group(1) @binding(0) var<storage, read_write> dst_buf: array<u32>;

const BT709_VR: f32 = 1.5748;
const BT709_UG: f32 = -0.18732427;
const BT709_VG: f32 = -0.46812427;
const BT709_UB: f32 = 1.8556;

fn sample_uv(coord: vec2<i32>) -> vec2<f32> {
    if (params.semi_planar != 0u) {
        let uv = textureLoad(u_tex, coord, 0);
        return vec2<f32>(f32(uv.x >> params.shift), f32(uv.y >> params.shift));
    } else {
        let u = textureLoad(u_tex, coord, 0).x >> params.shift;
        let v = textureLoad(v_tex, coord, 0).x >> params.shift;
        return vec2<f32>(f32(u), f32(v));
    }
}

fn convert_pixel(x: u32, y: u32) -> vec4<u32> {
    let y_raw = textureLoad(y_tex, vec2<i32>(i32(x), i32(y)), 0).x >> params.shift;
    let y_norm = (f32(y_raw) - params.y_off) * params.y_scale;

    let max_cx = i32(params.cw) - 1;
    let max_cy = i32(params.ch) - 1;

    let cx = (f32(x) + 0.5) * 0.5 - 0.5;
    let cy = (f32(y) + 0.5) * 0.5 - 0.5;

    let cx0 = clamp(i32(floor(cx)), 0, max_cx);
    let cx1 = min(cx0 + 1, max_cx);
    let cy0 = clamp(i32(floor(cy)), 0, max_cy);
    let cy1 = min(cy0 + 1, max_cy);

    let wx = clamp(cx - f32(cx0), 0.0, 1.0);
    let wy = clamp(cy - f32(cy0), 0.0, 1.0);

    let uv00 = sample_uv(vec2<i32>(cx0, cy0));
    let uv10 = sample_uv(vec2<i32>(cx1, cy0));
    let uv01 = sample_uv(vec2<i32>(cx0, cy1));
    let uv11 = sample_uv(vec2<i32>(cx1, cy1));

    let uv0 = mix(uv00, uv10, wx);
    let uv1 = mix(uv01, uv11, wx);
    let uv_raw = mix(uv0, uv1, wy);

    let u = (uv_raw.x - params.uv_mid) * params.uv_scale;
    let v = (uv_raw.y - params.uv_mid) * params.uv_scale;

    let r = u32(clamp((y_norm + BT709_VR * v) * 65535.0, 0.0, 65535.0));
    let g = u32(clamp((y_norm + BT709_UG * u + BT709_VG * v) * 65535.0, 0.0, 65535.0));
    let b = u32(clamp((y_norm + BT709_UB * u) * 65535.0, 0.0, 65535.0));
    return vec4<u32>(r, g, b, 65535u);
}

@compute @workgroup_size(16, 16)
fn yuv_to_texture(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let px = convert_pixel(gid.x, gid.y);
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), px);
}

@compute @workgroup_size(16, 16)
fn yuv_to_buffer(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let px = convert_pixel(gid.x, gid.y);
    let base = (gid.y * params.width + gid.x) * 2u;
    dst_buf[base] = px.x | (px.y << 16u);
    dst_buf[base + 1u] = px.z | (px.w << 16u);
}
