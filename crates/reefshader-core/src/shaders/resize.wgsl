// Separable antialiased Catmull-Rom crop + resize on packed RGBA16 (2 x u32 per pixel),
// plus a 1-pass direct copy for integer-aligned pure crops.

struct ResizeParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    crop_x0_px: f32,
    crop_y0_px: f32,
    crop_w_px: f32,
    crop_h_px: f32,
    scale_x: f32,
    scale_y: f32,
    band_y0: u32,
    band_h: u32,
    copy_x0: u32,
    copy_y0: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> p: ResizeParams;
@group(0) @binding(1) var<storage, read> src_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_buf: array<u32>;

fn unpack_rgba16(idx: u32) -> vec4<f32> {
    let off = idx * 2u;
    let rg = unpack2x16unorm(src_buf[off]);
    let ba = unpack2x16unorm(src_buf[off + 1u]);
    return vec4<f32>(rg.x, rg.y, ba.x, ba.y);
}

fn pack_rgba16(idx: u32, v: vec4<f32>) {
    let off = idx * 2u;
    let c = clamp(v, vec4<f32>(0.0), vec4<f32>(1.0));
    dst_buf[off] = pack2x16unorm(c.xy);
    dst_buf[off + 1u] = pack2x16unorm(c.zw);
}

// Catmull-Rom cubic kernel (Mitchell-Netravali B=0, C=0.5), support radius 2.0.
fn catmull_rom(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1.0) {
        return (1.5 * ax - 2.5) * ax * ax + 1.0;
    } else if (ax < 2.0) {
        return ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0;
    }
    return 0.0;
}

// Fast 1-pass copy for integer-aligned pure crops (no resampling).
@compute @workgroup_size(16, 16, 1)
fn crop_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) {
        return;
    }
    let sx = p.copy_x0 + gid.x;
    let sy = p.copy_y0 + gid.y;
    let src_off = (sy * p.src_w + sx) * 2u;
    let dst_off = (gid.y * p.dst_w + gid.x) * 2u;
    dst_buf[dst_off] = src_buf[src_off];
    dst_buf[dst_off + 1u] = src_buf[src_off + 1u];
}

// Pass 1: Horizontal separable antialiased Catmull-Rom over vertical band [band_y0 .. band_y0 + band_h).
@compute @workgroup_size(16, 16, 1)
fn resize_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.dst_w || gid.y >= p.band_h) {
        return;
    }
    let src_y = p.band_y0 + gid.y;
    let u = (f32(gid.x) + 0.5) / f32(p.dst_w);
    let cx = p.crop_x0_px + u * p.crop_w_px - 0.5;
    let inv_s = min(1.0, 1.0 / p.scale_x);
    let radius = 2.0 / inv_s;
    let x_min = max(0, i32(floor(cx - radius)));
    let x_max = min(i32(p.src_w) - 1, i32(ceil(cx + radius)));

    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    let row_off = src_y * p.src_w;
    for (var x = x_min; x <= x_max; x = x + 1) {
        let w = catmull_rom((f32(x) - cx) * inv_s);
        acc += unpack_rgba16(row_off + u32(x)) * w;
        wsum += w;
    }
    let out_val = select(vec4<f32>(0.0), acc / wsum, wsum > 1e-6);
    pack_rgba16(gid.y * p.dst_w + gid.x, out_val);
}

// Pass 2: Vertical separable antialiased Catmull-Rom reading from tmp_buf (dst_w x band_h).
@compute @workgroup_size(16, 16, 1)
fn resize_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) {
        return;
    }
    let v = (f32(gid.y) + 0.5) / f32(p.dst_h);
    let cy = p.crop_y0_px + v * p.crop_h_px - 0.5;
    let inv_s = min(1.0, 1.0 / p.scale_y);
    let radius = 2.0 / inv_s;
    let y_min = max(i32(p.band_y0), i32(floor(cy - radius)));
    let y_max = min(i32(p.band_y0 + p.band_h) - 1, i32(ceil(cy + radius)));

    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var y = y_min; y <= y_max; y = y + 1) {
        let w = catmull_rom((f32(y) - cy) * inv_s);
        let local_y = u32(y) - p.band_y0;
        acc += unpack_rgba16(local_y * p.dst_w + gid.x) * w;
        wsum += w;
    }
    let out_val = select(vec4<f32>(0.0), acc / wsum, wsum > 1e-6);
    pack_rgba16(gid.y * p.dst_w + gid.x, out_val);
}
