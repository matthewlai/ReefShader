//! Fast `rayon`-parallel ITU-R BT.709 YUV <-> RGBA16 conversion for common 4:2:0 pixel formats
//! (`YUV420P`, `YUV420P10LE`, `NV12`, `P010LE`), replacing single-threaded `libswscale` on the
//! hot transcode path.

#[cfg(feature = "ffmpeg")]
use ffmpeg_next::format::Pixel;
#[cfg(feature = "ffmpeg")]
use ffmpeg_next::frame;
use rayon::prelude::*;

// ITU-R BT.709 YUV -> RGB matrix coefficients (for y in [0, 1], u/v in [-0.5, 0.5]).
const BT709_VR: f32 = 1.5748;
const BT709_UG: f32 = -0.18732427;
const BT709_VG: f32 = -0.46812427;
const BT709_UB: f32 = 1.8556;

// ITU-R BT.709 RGB -> YUV coefficients (for r/g/b in [0, 1]).
const BT709_KR: f32 = 0.2126;
const BT709_KG: f32 = 0.7152;
const BT709_KB: f32 = 0.0722;

#[inline]
fn yuv_norm_to_rgba16(y: f32, u: f32, v: f32) -> [u16; 4] {
    let r = ((y + BT709_VR * v) * 65535.0).clamp(0.0, 65535.0) as u16;
    let g = ((y + BT709_UG * u + BT709_VG * v) * 65535.0).clamp(0.0, 65535.0) as u16;
    let b = ((y + BT709_UB * u) * 65535.0).clamp(0.0, 65535.0) as u16;
    [r, g, b, 65535]
}

/// Converts a decoded FFmpeg video frame in `YUV420P`, `YUV420P10LE`, `NV12`, or `P010LE`
/// directly into tightly-packed full-range BT.709 `RGBA16` (`dst`, `w * h * 4` `u16`s).
///
/// Returns `true` if converted via the fast `rayon` path, or `false` if the pixel format
/// is unsupported and the caller should fall back to `libswscale`.
#[cfg(feature = "ffmpeg")]
pub(crate) fn yuv_frame_to_rgba16(frame: &frame::Video, dst: &mut Vec<u16>) -> bool {
    let fmt = frame.format();
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    if w < 2 || h < 2 || (w & 1) != 0 || (h & 1) != 0 {
        return false;
    }
    let full_range = frame.color_range() == ffmpeg_next::color::Range::JPEG;

    match fmt {
        Pixel::YUV420P10LE => {
            convert_yuv420p10le_to_rgba16(
                frame.data(0),
                frame.stride(0),
                frame.data(1),
                frame.stride(1),
                frame.data(2),
                frame.stride(2),
                w,
                h,
                full_range,
                dst,
            );
            true
        }
        Pixel::YUV420P => {
            convert_yuv420p8_to_rgba16(
                frame.data(0),
                frame.stride(0),
                frame.data(1),
                frame.stride(1),
                frame.data(2),
                frame.stride(2),
                w,
                h,
                full_range,
                dst,
            );
            true
        }
        Pixel::NV12 => {
            convert_nv12_to_rgba16(
                frame.data(0),
                frame.stride(0),
                frame.data(1),
                frame.stride(1),
                w,
                h,
                full_range,
                dst,
            );
            true
        }
        Pixel::P010LE => {
            convert_p010le_to_rgba16(
                frame.data(0),
                frame.stride(0),
                frame.data(1),
                frame.stride(1),
                w,
                h,
                full_range,
                dst,
            );
            true
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn convert_yuv420p10le_to_rgba16(
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    u_stride: usize,
    v_plane: &[u8],
    v_stride: usize,
    w: usize,
    h: usize,
    full_range: bool,
    dst: &mut Vec<u16>,
) {
    dst.resize(w * h * 4, 0);
    let cw = w / 2;
    let ch = h / 2;

    let (y_off, y_scale, uv_scale) = if full_range {
        (0.0f32, 1.0 / 1023.0f32, 1.0 / 1023.0f32)
    } else {
        (64.0f32, 1.0 / 876.0f32, 1.0 / 896.0f32)
    };

    #[inline]
    fn read_u16_le(plane: &[u8], byte_off: usize) -> f32 {
        u16::from_le_bytes([plane[byte_off], plane[byte_off + 1]]) as f32
    }

    dst.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y_row_off = y * y_stride;
            // Bilinear vertical chroma coordinates (center-aligned 4:2:0).
            let cy = (y as f32 + 0.5) * 0.5 - 0.5;
            let cy0 = (cy.floor().max(0.0) as usize).min(ch - 1);
            let cy1 = (cy0 + 1).min(ch - 1);
            let wy = (cy - cy0 as f32).clamp(0.0, 1.0);
            let wy0 = 1.0 - wy;

            let u_row0 = cy0 * u_stride;
            let u_row1 = cy1 * u_stride;
            let v_row0 = cy0 * v_stride;
            let v_row1 = cy1 * v_stride;

            for cx in 0..cw {
                let cx_l = cx.saturating_sub(1);
                let cx_r = (cx + 1).min(cw - 1);

                let u_c = read_u16_le(u_plane, u_row0 + cx * 2) * wy0
                    + read_u16_le(u_plane, u_row1 + cx * 2) * wy;
                let u_l = read_u16_le(u_plane, u_row0 + cx_l * 2) * wy0
                    + read_u16_le(u_plane, u_row1 + cx_l * 2) * wy;
                let u_r = read_u16_le(u_plane, u_row0 + cx_r * 2) * wy0
                    + read_u16_le(u_plane, u_row1 + cx_r * 2) * wy;

                let v_c = read_u16_le(v_plane, v_row0 + cx * 2) * wy0
                    + read_u16_le(v_plane, v_row1 + cx * 2) * wy;
                let v_l = read_u16_le(v_plane, v_row0 + cx_l * 2) * wy0
                    + read_u16_le(v_plane, v_row1 + cx_l * 2) * wy;
                let v_r = read_u16_le(v_plane, v_row0 + cx_r * 2) * wy0
                    + read_u16_le(v_plane, v_row1 + cx_r * 2) * wy;

                let x0 = cx * 2;
                let u0 = ((0.75 * u_c + 0.25 * u_l) - 512.0) * uv_scale;
                let v0 = ((0.75 * v_c + 0.25 * v_l) - 512.0) * uv_scale;
                let y0 = (read_u16_le(y_plane, y_row_off + x0 * 2) - y_off) * y_scale;
                let px0 = yuv_norm_to_rgba16(y0, u0, v0);
                let d0 = x0 * 4;
                dst_row[d0..d0 + 4].copy_from_slice(&px0);

                let x1 = x0 + 1;
                let u1 = ((0.75 * u_c + 0.25 * u_r) - 512.0) * uv_scale;
                let v1 = ((0.75 * v_c + 0.25 * v_r) - 512.0) * uv_scale;
                let y1 = (read_u16_le(y_plane, y_row_off + x1 * 2) - y_off) * y_scale;
                let px1 = yuv_norm_to_rgba16(y1, u1, v1);
                let d1 = x1 * 4;
                dst_row[d1..d1 + 4].copy_from_slice(&px1);
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn convert_yuv420p8_to_rgba16(
    y_plane: &[u8],
    y_stride: usize,
    u_plane: &[u8],
    u_stride: usize,
    v_plane: &[u8],
    v_stride: usize,
    w: usize,
    h: usize,
    full_range: bool,
    dst: &mut Vec<u16>,
) {
    dst.resize(w * h * 4, 0);
    let cw = w / 2;
    let ch = h / 2;

    let (y_off, y_scale, uv_scale) = if full_range {
        (0.0f32, 1.0 / 255.0f32, 1.0 / 255.0f32)
    } else {
        (16.0f32, 1.0 / 219.0f32, 1.0 / 224.0f32)
    };

    dst.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y_row = &y_plane[y * y_stride..y * y_stride + w];
            let cy = (y as f32 + 0.5) * 0.5 - 0.5;
            let cy0 = (cy.floor().max(0.0) as usize).min(ch - 1);
            let cy1 = (cy0 + 1).min(ch - 1);
            let wy = (cy - cy0 as f32).clamp(0.0, 1.0);
            let wy0 = 1.0 - wy;

            let u0_row = &u_plane[cy0 * u_stride..cy0 * u_stride + cw];
            let u1_row = &u_plane[cy1 * u_stride..cy1 * u_stride + cw];
            let v0_row = &v_plane[cy0 * v_stride..cy0 * v_stride + cw];
            let v1_row = &v_plane[cy1 * v_stride..cy1 * v_stride + cw];

            for cx in 0..cw {
                let cx_l = cx.saturating_sub(1);
                let cx_r = (cx + 1).min(cw - 1);

                let u_c = u0_row[cx] as f32 * wy0 + u1_row[cx] as f32 * wy;
                let u_l = u0_row[cx_l] as f32 * wy0 + u1_row[cx_l] as f32 * wy;
                let u_r = u0_row[cx_r] as f32 * wy0 + u1_row[cx_r] as f32 * wy;

                let v_c = v0_row[cx] as f32 * wy0 + v1_row[cx] as f32 * wy;
                let v_l = v0_row[cx_l] as f32 * wy0 + v1_row[cx_l] as f32 * wy;
                let v_r = v0_row[cx_r] as f32 * wy0 + v1_row[cx_r] as f32 * wy;

                let x0 = cx * 2;
                let u0 = ((0.75 * u_c + 0.25 * u_l) - 128.0) * uv_scale;
                let v0 = ((0.75 * v_c + 0.25 * v_l) - 128.0) * uv_scale;
                let y0 = (y_row[x0] as f32 - y_off) * y_scale;
                let px0 = yuv_norm_to_rgba16(y0, u0, v0);
                let d0 = x0 * 4;
                dst_row[d0..d0 + 4].copy_from_slice(&px0);

                let x1 = x0 + 1;
                let u1 = ((0.75 * u_c + 0.25 * u_r) - 128.0) * uv_scale;
                let v1 = ((0.75 * v_c + 0.25 * v_r) - 128.0) * uv_scale;
                let y1 = (y_row[x1] as f32 - y_off) * y_scale;
                let px1 = yuv_norm_to_rgba16(y1, u1, v1);
                let d1 = x1 * 4;
                dst_row[d1..d1 + 4].copy_from_slice(&px1);
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn convert_nv12_to_rgba16(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    w: usize,
    h: usize,
    full_range: bool,
    dst: &mut Vec<u16>,
) {
    dst.resize(w * h * 4, 0);
    let cw = w / 2;
    let ch = h / 2;

    let (y_off, y_scale, uv_scale) = if full_range {
        (0.0f32, 1.0 / 255.0f32, 1.0 / 255.0f32)
    } else {
        (16.0f32, 1.0 / 219.0f32, 1.0 / 224.0f32)
    };

    dst.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y_row = &y_plane[y * y_stride..y * y_stride + w];
            let cy = (y as f32 + 0.5) * 0.5 - 0.5;
            let cy0 = (cy.floor().max(0.0) as usize).min(ch - 1);
            let cy1 = (cy0 + 1).min(ch - 1);
            let wy = (cy - cy0 as f32).clamp(0.0, 1.0);
            let wy0 = 1.0 - wy;

            let uv0_row = &uv_plane[cy0 * uv_stride..cy0 * uv_stride + cw * 2];
            let uv1_row = &uv_plane[cy1 * uv_stride..cy1 * uv_stride + cw * 2];

            for cx in 0..cw {
                let cx_l = cx.saturating_sub(1);
                let cx_r = (cx + 1).min(cw - 1);

                let u_c = uv0_row[cx * 2] as f32 * wy0 + uv1_row[cx * 2] as f32 * wy;
                let u_l = uv0_row[cx_l * 2] as f32 * wy0 + uv1_row[cx_l * 2] as f32 * wy;
                let u_r = uv0_row[cx_r * 2] as f32 * wy0 + uv1_row[cx_r * 2] as f32 * wy;

                let v_c = uv0_row[cx * 2 + 1] as f32 * wy0 + uv1_row[cx * 2 + 1] as f32 * wy;
                let v_l = uv0_row[cx_l * 2 + 1] as f32 * wy0 + uv1_row[cx_l * 2 + 1] as f32 * wy;
                let v_r = uv0_row[cx_r * 2 + 1] as f32 * wy0 + uv1_row[cx_r * 2 + 1] as f32 * wy;

                let x0 = cx * 2;
                let u0 = ((0.75 * u_c + 0.25 * u_l) - 128.0) * uv_scale;
                let v0 = ((0.75 * v_c + 0.25 * v_l) - 128.0) * uv_scale;
                let y0 = (y_row[x0] as f32 - y_off) * y_scale;
                let px0 = yuv_norm_to_rgba16(y0, u0, v0);
                let d0 = x0 * 4;
                dst_row[d0..d0 + 4].copy_from_slice(&px0);

                let x1 = x0 + 1;
                let u1 = ((0.75 * u_c + 0.25 * u_r) - 128.0) * uv_scale;
                let v1 = ((0.75 * v_c + 0.25 * v_r) - 128.0) * uv_scale;
                let y1 = (y_row[x1] as f32 - y_off) * y_scale;
                let px1 = yuv_norm_to_rgba16(y1, u1, v1);
                let d1 = x1 * 4;
                dst_row[d1..d1 + 4].copy_from_slice(&px1);
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn convert_p010le_to_rgba16(
    y_plane: &[u8],
    y_stride: usize,
    uv_plane: &[u8],
    uv_stride: usize,
    w: usize,
    h: usize,
    full_range: bool,
    dst: &mut Vec<u16>,
) {
    dst.resize(w * h * 4, 0);
    let cw = w / 2;
    let ch = h / 2;

    // P010LE stores 10-bit values in the MSB of u16 (value >> 6 is in 0..=1023).
    let (y_off, y_scale, uv_scale) = if full_range {
        (0.0f32, 1.0 / 1023.0f32, 1.0 / 1023.0f32)
    } else {
        (64.0f32, 1.0 / 876.0f32, 1.0 / 896.0f32)
    };

    #[inline]
    fn read_p010(plane: &[u8], byte_off: usize) -> f32 {
        (u16::from_le_bytes([plane[byte_off], plane[byte_off + 1]]) >> 6) as f32
    }

    dst.par_chunks_exact_mut(w * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y_row_off = y * y_stride;
            let cy = (y as f32 + 0.5) * 0.5 - 0.5;
            let cy0 = (cy.floor().max(0.0) as usize).min(ch - 1);
            let cy1 = (cy0 + 1).min(ch - 1);
            let wy = (cy - cy0 as f32).clamp(0.0, 1.0);
            let wy0 = 1.0 - wy;

            let uv_row0 = cy0 * uv_stride;
            let uv_row1 = cy1 * uv_stride;

            for cx in 0..cw {
                let cx_l = cx.saturating_sub(1);
                let cx_r = (cx + 1).min(cw - 1);

                let u_c = read_p010(uv_plane, uv_row0 + cx * 4) * wy0
                    + read_p010(uv_plane, uv_row1 + cx * 4) * wy;
                let u_l = read_p010(uv_plane, uv_row0 + cx_l * 4) * wy0
                    + read_p010(uv_plane, uv_row1 + cx_l * 4) * wy;
                let u_r = read_p010(uv_plane, uv_row0 + cx_r * 4) * wy0
                    + read_p010(uv_plane, uv_row1 + cx_r * 4) * wy;

                let v_c = read_p010(uv_plane, uv_row0 + cx * 4 + 2) * wy0
                    + read_p010(uv_plane, uv_row1 + cx * 4 + 2) * wy;
                let v_l = read_p010(uv_plane, uv_row0 + cx_l * 4 + 2) * wy0
                    + read_p010(uv_plane, uv_row1 + cx_l * 4 + 2) * wy;
                let v_r = read_p010(uv_plane, uv_row0 + cx_r * 4 + 2) * wy0
                    + read_p010(uv_plane, uv_row1 + cx_r * 4 + 2) * wy;

                let x0 = cx * 2;
                let u0 = ((0.75 * u_c + 0.25 * u_l) - 512.0) * uv_scale;
                let v0 = ((0.75 * v_c + 0.25 * v_l) - 512.0) * uv_scale;
                let y0 = (read_p010(y_plane, y_row_off + x0 * 2) - y_off) * y_scale;
                let px0 = yuv_norm_to_rgba16(y0, u0, v0);
                let d0 = x0 * 4;
                dst_row[d0..d0 + 4].copy_from_slice(&px0);

                let x1 = x0 + 1;
                let u1 = ((0.75 * u_c + 0.25 * u_r) - 512.0) * uv_scale;
                let v1 = ((0.75 * v_c + 0.25 * v_r) - 512.0) * uv_scale;
                let y1 = (read_p010(y_plane, y_row_off + x1 * 2) - y_off) * y_scale;
                let px1 = yuv_norm_to_rgba16(y1, u1, v1);
                let d1 = x1 * 4;
                dst_row[d1..d1 + 4].copy_from_slice(&px1);
            }
        });
}

/// Converts tightly-packed full-range BT.709 `RGBA16` (`src`, `w * h * 4` `u16`s) directly into
/// an FFmpeg `YUV420P` limited-range (MPEG) BT.709 frame using `rayon`.
#[cfg(feature = "ffmpeg")]
pub(crate) fn rgba16_to_yuv420p_frame(src: &[u16], w: u32, h: u32, dst: &mut frame::Video) {
    let w = w as usize;
    let h = h as usize;
    let cw = w / 2;
    let ch = h / 2;

    let y_stride = dst.stride(0);
    let u_stride = dst.stride(1);
    let v_stride = dst.stride(2);

    // Split mutable access to the 3 disjoint planes via raw pointers (safe because each `by`
    // writes strictly disjoint rows: `2*by` & `2*by+1` in Y, `by` in U, `by` in V).
    let y_addr = dst.data_mut(0).as_mut_ptr() as usize;
    let u_addr = dst.data_mut(1).as_mut_ptr() as usize;
    let v_addr = dst.data_mut(2).as_mut_ptr() as usize;

    let y_scale = 219.0f32 / 65535.0;
    let uv_scale = 224.0f32 / (4.0 * 65535.0);

    // U = -0.1145721 * R - 0.3854279 * G + 0.5 * B
    // V =  0.5 * R - 0.4541529 * G - 0.0458471 * B
    let ur = -0.1145721f32;
    let ug = -0.3854279f32;
    let ub = 0.5f32;
    let vr = 0.5f32;
    let vg = -0.4541529f32;
    let vb = -0.0458471f32;

    (0..ch).into_par_iter().for_each(|by| {
        let row0 = &src[(by * 2) * w * 4..(by * 2 + 1) * w * 4];
        let row1 = &src[(by * 2 + 1) * w * 4..(by * 2 + 2) * w * 4];

        let (y_row0, y_row1, u_row, v_row) = unsafe {
            (
                std::slice::from_raw_parts_mut((y_addr as *mut u8).add((by * 2) * y_stride), w),
                std::slice::from_raw_parts_mut(
                    (y_addr as *mut u8).add((by * 2 + 1) * y_stride),
                    w,
                ),
                std::slice::from_raw_parts_mut((u_addr as *mut u8).add(by * u_stride), cw),
                std::slice::from_raw_parts_mut((v_addr as *mut u8).add(by * v_stride), cw),
            )
        };

        for bx in 0..cw {
            let x0 = bx * 2;
            let x1 = x0 + 1;
            let o0 = x0 * 4;
            let o1 = x1 * 4;

            let r00 = row0[o0] as f32;
            let g00 = row0[o0 + 1] as f32;
            let b00 = row0[o0 + 2] as f32;

            let r01 = row0[o1] as f32;
            let g01 = row0[o1 + 1] as f32;
            let b01 = row0[o1 + 2] as f32;

            let r10 = row1[o0] as f32;
            let g10 = row1[o0 + 1] as f32;
            let b10 = row1[o0 + 2] as f32;

            let r11 = row1[o1] as f32;
            let g11 = row1[o1 + 1] as f32;
            let b11 = row1[o1 + 2] as f32;

            y_row0[x0] = (16.5 + y_scale * (BT709_KR * r00 + BT709_KG * g00 + BT709_KB * b00))
                .clamp(16.0, 235.0) as u8;
            y_row0[x1] = (16.5 + y_scale * (BT709_KR * r01 + BT709_KG * g01 + BT709_KB * b01))
                .clamp(16.0, 235.0) as u8;
            y_row1[x0] = (16.5 + y_scale * (BT709_KR * r10 + BT709_KG * g10 + BT709_KB * b10))
                .clamp(16.0, 235.0) as u8;
            y_row1[x1] = (16.5 + y_scale * (BT709_KR * r11 + BT709_KG * g11 + BT709_KB * b11))
                .clamp(16.0, 235.0) as u8;

            let r_sum = r00 + r01 + r10 + r11;
            let g_sum = g00 + g01 + g10 + g11;
            let b_sum = b00 + b01 + b10 + b11;

            u_row[bx] = (128.5 + uv_scale * (ur * r_sum + ug * g_sum + ub * b_sum))
                .clamp(16.0, 240.0) as u8;
            v_row[bx] = (128.5 + uv_scale * (vr * r_sum + vg * g_sum + vb * b_sum))
                .clamp(16.0, 240.0) as u8;
        }
    });
}

/// Dispatches `RGBA16` -> limited-range BT.709 YUV conversion into `dst` based on `dst.format()`
/// (`YUV420P`, `P010LE`, or `YUV420P10LE`).
#[cfg(feature = "ffmpeg")]
pub(crate) fn rgba16_to_yuv_frame(src: &[u16], w: u32, h: u32, dst: &mut frame::Video) {
    match dst.format() {
        Pixel::YUV420P => rgba16_to_yuv420p_frame(src, w, h, dst),
        Pixel::P010LE => rgba16_to_p010le_frame(src, w, h, dst),
        Pixel::YUV420P10LE => rgba16_to_yuv420p10le_frame(src, w, h, dst),
        other => panic!("Unsupported encoder output pixel format: {other:?}"),
    }
}

/// Converts tightly-packed full-range BT.709 `RGBA16` (`src`, `w * h * 4` `u16`s) directly into
/// an FFmpeg `P010LE` limited-range (MPEG) BT.709 10-bit frame (values in upper 10 bits of `u16`).
#[cfg(feature = "ffmpeg")]
pub(crate) fn rgba16_to_p010le_frame(src: &[u16], w: u32, h: u32, dst: &mut frame::Video) {
    let w = w as usize;
    let h = h as usize;
    let cw = w / 2;
    let ch = h / 2;

    let y_stride = dst.stride(0);
    let uv_stride = dst.stride(1);

    let y_addr = dst.data_mut(0).as_mut_ptr() as usize;
    let uv_addr = dst.data_mut(1).as_mut_ptr() as usize;

    let y_scale = 876.0f32 / 65535.0;
    let uv_scale = 896.0f32 / (4.0 * 65535.0);

    let ur = -0.1145721f32;
    let ug = -0.3854279f32;
    let ub = 0.5f32;
    let vr = 0.5f32;
    let vg = -0.4541529f32;
    let vb = -0.0458471f32;

    (0..ch).into_par_iter().for_each(|by| {
        let row0 = &src[(by * 2) * w * 4..(by * 2 + 1) * w * 4];
        let row1 = &src[(by * 2 + 1) * w * 4..(by * 2 + 2) * w * 4];

        let (y_row0, y_row1, uv_row) = unsafe {
            (
                std::slice::from_raw_parts_mut((y_addr as *mut u8).add((by * 2) * y_stride), w * 2),
                std::slice::from_raw_parts_mut(
                    (y_addr as *mut u8).add((by * 2 + 1) * y_stride),
                    w * 2,
                ),
                std::slice::from_raw_parts_mut((uv_addr as *mut u8).add(by * uv_stride), cw * 4),
            )
        };

        for bx in 0..cw {
            let x0 = bx * 2;
            let x1 = x0 + 1;
            let o0 = x0 * 4;
            let o1 = x1 * 4;

            let r00 = row0[o0] as f32;
            let g00 = row0[o0 + 1] as f32;
            let b00 = row0[o0 + 2] as f32;

            let r01 = row0[o1] as f32;
            let g01 = row0[o1 + 1] as f32;
            let b01 = row0[o1 + 2] as f32;

            let r10 = row1[o0] as f32;
            let g10 = row1[o0 + 1] as f32;
            let b10 = row1[o0 + 2] as f32;

            let r11 = row1[o1] as f32;
            let g11 = row1[o1 + 1] as f32;
            let b11 = row1[o1 + 2] as f32;

            let y00 = ((64.5 + y_scale * (BT709_KR * r00 + BT709_KG * g00 + BT709_KB * b00))
                .clamp(64.0, 940.0) as u16)
                << 6;
            let y01 = ((64.5 + y_scale * (BT709_KR * r01 + BT709_KG * g01 + BT709_KB * b01))
                .clamp(64.0, 940.0) as u16)
                << 6;
            let y10 = ((64.5 + y_scale * (BT709_KR * r10 + BT709_KG * g10 + BT709_KB * b10))
                .clamp(64.0, 940.0) as u16)
                << 6;
            let y11 = ((64.5 + y_scale * (BT709_KR * r11 + BT709_KG * g11 + BT709_KB * b11))
                .clamp(64.0, 940.0) as u16)
                << 6;

            y_row0[x0 * 2..x0 * 2 + 2].copy_from_slice(&y00.to_le_bytes());
            y_row0[x1 * 2..x1 * 2 + 2].copy_from_slice(&y01.to_le_bytes());
            y_row1[x0 * 2..x0 * 2 + 2].copy_from_slice(&y10.to_le_bytes());
            y_row1[x1 * 2..x1 * 2 + 2].copy_from_slice(&y11.to_le_bytes());

            let r_sum = r00 + r01 + r10 + r11;
            let g_sum = g00 + g01 + g10 + g11;
            let b_sum = b00 + b01 + b10 + b11;

            let u = ((512.5 + uv_scale * (ur * r_sum + ug * g_sum + ub * b_sum))
                .clamp(64.0, 960.0) as u16)
                << 6;
            let v = ((512.5 + uv_scale * (vr * r_sum + vg * g_sum + vb * b_sum))
                .clamp(64.0, 960.0) as u16)
                << 6;

            uv_row[bx * 4..bx * 4 + 2].copy_from_slice(&u.to_le_bytes());
            uv_row[bx * 4 + 2..bx * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    });
}

/// Converts tightly-packed full-range BT.709 `RGBA16` (`src`, `w * h * 4` `u16`s) directly into
/// an FFmpeg `YUV420P10LE` limited-range (MPEG) BT.709 10-bit frame (values in lower 10 bits of `u16`).
#[cfg(feature = "ffmpeg")]
pub(crate) fn rgba16_to_yuv420p10le_frame(src: &[u16], w: u32, h: u32, dst: &mut frame::Video) {
    let w = w as usize;
    let h = h as usize;
    let cw = w / 2;
    let ch = h / 2;

    let y_stride = dst.stride(0);
    let u_stride = dst.stride(1);
    let v_stride = dst.stride(2);

    let y_addr = dst.data_mut(0).as_mut_ptr() as usize;
    let u_addr = dst.data_mut(1).as_mut_ptr() as usize;
    let v_addr = dst.data_mut(2).as_mut_ptr() as usize;

    let y_scale = 876.0f32 / 65535.0;
    let uv_scale = 896.0f32 / (4.0 * 65535.0);

    let ur = -0.1145721f32;
    let ug = -0.3854279f32;
    let ub = 0.5f32;
    let vr = 0.5f32;
    let vg = -0.4541529f32;
    let vb = -0.0458471f32;

    (0..ch).into_par_iter().for_each(|by| {
        let row0 = &src[(by * 2) * w * 4..(by * 2 + 1) * w * 4];
        let row1 = &src[(by * 2 + 1) * w * 4..(by * 2 + 2) * w * 4];

        let (y_row0, y_row1, u_row, v_row) = unsafe {
            (
                std::slice::from_raw_parts_mut((y_addr as *mut u8).add((by * 2) * y_stride), w * 2),
                std::slice::from_raw_parts_mut(
                    (y_addr as *mut u8).add((by * 2 + 1) * y_stride),
                    w * 2,
                ),
                std::slice::from_raw_parts_mut((u_addr as *mut u8).add(by * u_stride), cw * 2),
                std::slice::from_raw_parts_mut((v_addr as *mut u8).add(by * v_stride), cw * 2),
            )
        };

        for bx in 0..cw {
            let x0 = bx * 2;
            let x1 = x0 + 1;
            let o0 = x0 * 4;
            let o1 = x1 * 4;

            let r00 = row0[o0] as f32;
            let g00 = row0[o0 + 1] as f32;
            let b00 = row0[o0 + 2] as f32;

            let r01 = row0[o1] as f32;
            let g01 = row0[o1 + 1] as f32;
            let b01 = row0[o1 + 2] as f32;

            let r10 = row1[o0] as f32;
            let g10 = row1[o0 + 1] as f32;
            let b10 = row1[o0 + 2] as f32;

            let r11 = row1[o1] as f32;
            let g11 = row1[o1 + 1] as f32;
            let b11 = row1[o1 + 2] as f32;

            let y00 = (64.5 + y_scale * (BT709_KR * r00 + BT709_KG * g00 + BT709_KB * b00))
                .clamp(64.0, 940.0) as u16;
            let y01 = (64.5 + y_scale * (BT709_KR * r01 + BT709_KG * g01 + BT709_KB * b01))
                .clamp(64.0, 940.0) as u16;
            let y10 = (64.5 + y_scale * (BT709_KR * r10 + BT709_KG * g10 + BT709_KB * b10))
                .clamp(64.0, 940.0) as u16;
            let y11 = (64.5 + y_scale * (BT709_KR * r11 + BT709_KG * g11 + BT709_KB * b11))
                .clamp(64.0, 940.0) as u16;

            y_row0[x0 * 2..x0 * 2 + 2].copy_from_slice(&y00.to_le_bytes());
            y_row0[x1 * 2..x1 * 2 + 2].copy_from_slice(&y01.to_le_bytes());
            y_row1[x0 * 2..x0 * 2 + 2].copy_from_slice(&y10.to_le_bytes());
            y_row1[x1 * 2..x1 * 2 + 2].copy_from_slice(&y11.to_le_bytes());

            let r_sum = r00 + r01 + r10 + r11;
            let g_sum = g00 + g01 + g10 + g11;
            let b_sum = b00 + b01 + b10 + b11;

            let u = (512.5 + uv_scale * (ur * r_sum + ug * g_sum + ub * b_sum))
                .clamp(64.0, 960.0) as u16;
            let v = (512.5 + uv_scale * (vr * r_sum + vg * g_sum + vb * b_sum))
                .clamp(64.0, 960.0) as u16;

            u_row[bx * 2..bx * 2 + 2].copy_from_slice(&u.to_le_bytes());
            v_row[bx * 2..bx * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
    });
}

#[cfg(all(test, feature = "ffmpeg"))]
mod tests {
    use super::*;

    #[test]
    fn bt709_rgba16_10bit_roundtrips_match_solid_colours() {
        let (w, h) = (16u32, 16u32);
        let mut src = vec![0u16; (w * h * 4) as usize];
        let orig = [28000u16, 42000u16, 51000u16, 65535u16];
        for px in src.chunks_exact_mut(4) {
            px.copy_from_slice(&orig);
        }

        for fmt in [Pixel::P010LE, Pixel::YUV420P10LE] {
            let mut yuv = frame::Video::new(fmt, w, h);
            yuv.set_color_range(ffmpeg_next::color::Range::MPEG);
            rgba16_to_yuv_frame(&src, w, h, &mut yuv);

            let mut back = Vec::new();
            assert!(yuv_frame_to_rgba16(&yuv, &mut back));
            for px in back.chunks_exact(4) {
                for c in 0..3 {
                    assert!(
                        px[c].abs_diff(orig[c]) < 120,
                        "{fmt:?} channel {c} roundtrip mismatch: got {}, expected {}",
                        px[c],
                        orig[c]
                    );
                }
                assert_eq!(px[3], 65535);
            }
        }
    }

    #[test]
    fn bt709_rgba16_yuv420p_roundtrip_matches_solid_colours() {
        let (w, h) = (16u32, 16u32);
        let mut src = vec![0u16; (w * h * 4) as usize];
        // Mid-tone teal/coral pixel
        let orig = [28000u16, 42000u16, 51000u16, 65535u16];
        for px in src.chunks_exact_mut(4) {
            px.copy_from_slice(&orig);
        }

        let mut yuv = frame::Video::new(Pixel::YUV420P, w, h);
        yuv.set_color_range(ffmpeg_next::color::Range::MPEG);
        rgba16_to_yuv420p_frame(&src, w, h, &mut yuv);

        let mut back = Vec::new();
        assert!(yuv_frame_to_rgba16(&yuv, &mut back));
        for px in back.chunks_exact(4) {
            for c in 0..3 {
                assert!(
                    px[c].abs_diff(orig[c]) < 400,
                    "channel {c} roundtrip mismatch: got {}, expected {}",
                    px[c],
                    orig[c]
                );
            }
            assert_eq!(px[3], 65535);
        }
    }
}
