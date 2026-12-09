//! Mip levels made on the CPU, for images of 8-bit unsigned normalised
//! channels (1 to 4).
//!
//! Each level comes from the one above it: a 2×2 box where a side is even,
//! a ¼ ½ ¼ kernel across three texels where it is odd, so every texel of
//! the level above counts. sRGB colour is averaged as light (decoded by a
//! table, encoded by a finer one), alpha always as it is stored. With
//! straight alpha, colour is weighted by it (a transparent texel's colour
//! doesn't bleed into its neighbours'); a cut-out's alpha can be scaled per
//! level so the share of texels past its threshold stays as in mip 0.

use std::sync::OnceLock;

use super::data::ImageBuf;
use crate::desc::{Dimension, Format, PixelFormat};

/// What alpha (channel 4 of 4) means for averaging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Alpha {
    /// Colour as is, alpha apart: colour is weighted by it.
    #[default]
    Straight,
    /// Colour already multiplied by alpha: all channels averaged alike.
    Premultiplied,
    /// Not alpha: a channel like the others (but never sRGB).
    Ignore,
}

/// How [`ImageBuf::generate_mips`] averages.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct MipOptions {
    /// Whether colour is sRGB: `None` by the format.
    pub srgb: Option<bool>,
    pub alpha: Alpha,
    /// For a cut-out: the alpha threshold (0 to 1) whose coverage each
    /// level keeps.
    pub coverage: Option<f32>,
}

impl Default for MipOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl MipOptions {
    /// By the format, straight alpha, no coverage.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            srgb: None,
            alpha: Alpha::Straight,
            coverage: None,
        }
    }

    #[must_use]
    pub const fn srgb(mut self, srgb: bool) -> Self {
        self.srgb = Some(srgb);
        self
    }

    #[must_use]
    pub const fn alpha(mut self, alpha: Alpha) -> Self {
        self.alpha = alpha;
        self
    }

    /// Keeps the share of texels with alpha past `threshold` per level.
    #[must_use]
    pub const fn coverage(mut self, threshold: f32) -> Self {
        self.coverage = Some(threshold);
        self
    }
}

/// Why mips weren't made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MipError {
    /// A block-compressed image: make its mips before compressing.
    Compressed,
    /// A format other than 8-bit unsigned normalised channels.
    Format(Format),
    /// A volume, whose levels shrink in depth too.
    Volume,
}

impl std::fmt::Display for MipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compressed => f.write_str("mips of a compressed image"),
            Self::Format(format) => write!(f, "mips of {format:?}, not 8-bit unorm"),
            Self::Volume => f.write_str("mips of a volume"),
        }
    }
}

impl std::error::Error for MipError {}

/// The tables between sRGB bytes and linear light.
struct Tables {
    decode: [f32; 256],
    /// Linear light at `i / (ENCODE - 1)` to the nearest byte.
    encode: Box<[u8; ENCODE]>,
}

/// Steps of the encode table: fine enough that a level is within one
/// step of an exact `powf` encode (the steepest slope, 12.92 at black,
/// puts a step at 0.8 of a byte).
const ENCODE: usize = 4096;

fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(l: f64) -> f64 {
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "values in 0..=255 and table indices"
)]
fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut decode = [0.0; 256];
        for (i, d) in decode.iter_mut().enumerate() {
            *d = srgb_to_linear(i as f64 / 255.0) as f32;
        }
        let mut encode = Box::new([0u8; ENCODE]);
        for (i, e) in encode.iter_mut().enumerate() {
            let l = i as f64 / (ENCODE - 1) as f64;
            *e = (linear_to_srgb(l) * 255.0).round() as u8;
        }
        Tables { decode, encode }
    })
}

/// A byte from a value in 0..=1 (clamped).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to 0..=255"
)]
fn unorm(v: f32) -> u8 {
    (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "clamped to the table"
)]
fn encode(t: &Tables, l: f32) -> u8 {
    let i = (l * (ENCODE - 1) as f32 + 0.5).clamp(0.0, (ENCODE - 1) as f32) as usize;
    t.encode[i]
}

/// The taps along one side for each texel of the smaller level: up to 3
/// texels of the side above, with their weights.
fn taps(src: u32, dst: u32) -> Vec<([u32; 3], [f32; 3])> {
    (0..dst)
        .map(|i| {
            if src == 1 {
                ([0, 0, 0], [1.0, 0.0, 0.0])
            } else if src.is_multiple_of(2) {
                ([2 * i, 2 * i + 1, 0], [0.5, 0.5, 0.0])
            } else {
                ([2 * i, 2 * i + 1, 2 * i + 2], [0.25, 0.5, 0.25])
            }
        })
        .collect()
}

/// How a level's channels are read and written.
#[derive(Clone, Copy)]
struct Channels {
    count: usize,
    /// Which channels are sRGB colour.
    srgb: [bool; 4],
    /// Where alpha is, for straight weighting.
    straight: Option<usize>,
}

/// One row of the level above filtered across: per texel of the smaller
/// level, the weighted sums of each channel, of each channel times alpha,
/// and of alpha. The kernel is a product, so filtering rows across and
/// then down gives the same sums.
#[derive(Default)]
struct Across {
    sum: Vec<f32>,
    weighted: Vec<f32>,
    alpha: Vec<f32>,
}

/// One level made from the one above it.
struct Down<'a> {
    channels: Channels,
    tables: &'a Tables,
    across: Vec<([u32; 3], [f32; 3])>,
    /// A source row decoded: channel values and alphas.
    values: Vec<f32>,
    alphas: Vec<f32>,
    /// The last three source rows filtered across, by row modulo 3 (the
    /// rows a texel reads are consecutive).
    rows: [(Option<u32>, Across); 3],
}

impl Down<'_> {
    fn across(&mut self, src: &[u8], width: usize, row: u32) -> usize {
        let slot = (row % 3) as usize;
        if self.rows[slot].0 == Some(row) {
            return slot;
        }
        let count = self.channels.count;
        let line = &src[row as usize * width * count..][..width * count];
        for (i, &byte) in line.iter().enumerate() {
            let c = i % count;
            self.values[i] = if self.channels.srgb[c] {
                self.tables.decode[byte as usize]
            } else {
                f32::from(byte) / 255.0
            };
        }
        for (x, alpha) in self.alphas.iter_mut().enumerate() {
            *alpha = self
                .channels
                .straight
                .map_or(1.0, |a| self.values[x * count + a]);
        }
        let out = &mut self.rows[slot].1;
        out.sum.fill(0.0);
        out.weighted.fill(0.0);
        out.alpha.fill(0.0);
        for (x, (cols, weights)) in self.across.iter().enumerate() {
            for (&col, &weight) in cols.iter().zip(weights) {
                if weight == 0.0 {
                    continue;
                }
                let col = col as usize;
                let alpha = self.alphas[col];
                out.alpha[x] += weight * alpha;
                for c in 0..count {
                    let value = self.values[col * count + c];
                    out.sum[x * count + c] += weight * value;
                    out.weighted[x * count + c] += weight * alpha * value;
                }
            }
        }
        self.rows[slot].0 = Some(row);
        slot
    }
}

/// Makes `dst` (`dst_size`) from `src` (`src_size`), one level down.
fn downsample(
    src: &[u8],
    src_size: (u32, u32),
    dst: &mut [u8],
    dst_size: (u32, u32),
    channels: Channels,
    tables: &Tables,
) {
    let count = channels.count;
    let (width, dst_width) = (src_size.0 as usize, dst_size.0 as usize);
    let blank = || Across {
        sum: vec![0.0; dst_width * count],
        weighted: vec![0.0; dst_width * count],
        alpha: vec![0.0; dst_width],
    };
    let mut down = Down {
        channels,
        tables,
        across: taps(src_size.0, dst_size.0),
        values: vec![0.0; width * count],
        alphas: vec![0.0; width],
        rows: [(None, blank()), (None, blank()), (None, blank())],
    };
    let mut sum = vec![0.0f32; dst_width * count];
    let mut weighted = vec![0.0f32; dst_width * count];
    let mut alpha = vec![0.0f32; dst_width];
    for (y, (rows, weights)) in taps(src_size.1, dst_size.1).iter().enumerate() {
        sum.fill(0.0);
        weighted.fill(0.0);
        alpha.fill(0.0);
        for (&row, &weight) in rows.iter().zip(weights) {
            if weight == 0.0 {
                continue;
            }
            let slot = down.across(src, width, row);
            let line = &down.rows[slot].1;
            for (acc, v) in sum.iter_mut().zip(&line.sum) {
                *acc += weight * v;
            }
            for (acc, v) in weighted.iter_mut().zip(&line.weighted) {
                *acc += weight * v;
            }
            for (acc, v) in alpha.iter_mut().zip(&line.alpha) {
                *acc += weight * v;
            }
        }
        let out = &mut dst[y * dst_width * count..][..dst_width * count];
        for (i, byte) in out.iter_mut().enumerate() {
            let (x, c) = (i / count, i % count);
            let value = match channels.straight {
                Some(a) if c != a && alpha[x] > 0.0 => weighted[i] / alpha[x],
                _ => sum[i],
            };
            *byte = if channels.srgb[c] {
                encode(tables, value)
            } else {
                unorm(value)
            };
        }
    }
}

/// How many of `alpha` (every `stride`th byte) lie past `threshold` (0 to
/// 255) once scaled by `scale`, from their histogram.
fn covered(histogram: &[u32; 256], threshold: f32, scale: f32) -> u64 {
    histogram
        .iter()
        .enumerate()
        .filter(|&(a, _)| {
            #[expect(clippy::cast_precision_loss, reason = "0..=255")]
            let v = (a as f32 * scale).min(255.0);
            v > threshold
        })
        .map(|(_, &n)| u64::from(n))
        .sum()
}

fn histogram(bytes: &[u8], stride: usize, at: usize) -> [u32; 256] {
    let mut h = [0u32; 256];
    for a in bytes.iter().skip(at).step_by(stride) {
        h[*a as usize] += 1;
    }
    h
}

/// Scales the alpha of `level` (every `stride`th byte from `at`) so that
/// `target` of its `texels` lie past `threshold` (0 to 255), as near as a
/// search finds.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "texel counts as ratios, bytes clamped"
)]
fn keep_coverage(level: &mut [u8], stride: usize, at: usize, threshold: f32, target: f64) {
    let h = histogram(level, stride, at);
    let texels = level.len() / stride;
    let share = |scale| covered(&h, threshold, scale) as f64 / texels as f64;
    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    while share(hi) < target && hi < 256.0 {
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..24 {
        let mid = lo.midpoint(hi);
        if share(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // The nearer of the two bounds.
    let scale = if (share(lo) - target).abs() < (share(hi) - target).abs() {
        lo
    } else {
        hi
    };
    for a in level.iter_mut().skip(at).step_by(stride) {
        *a = (f32::from(*a) * scale + 0.5).min(255.0) as u8;
    }
}

impl ImageBuf {
    /// Makes mips 1 and down of every layer from mip 0.
    ///
    /// # Errors
    ///
    /// [`MipError`] for a compressed image, a volume, or channels other
    /// than 8-bit unsigned normalised.
    pub fn generate_mips(&mut self, options: &MipOptions) -> Result<(), MipError> {
        let layout = self.layout();
        let format = match layout.format() {
            PixelFormat::Texel(f) => f,
            PixelFormat::Block(_) => return Err(MipError::Compressed),
        };
        if layout.dimension() == Dimension::D3 {
            return Err(MipError::Volume);
        }
        let count = match format {
            Format::R8Unorm => 1,
            Format::Rg8Unorm => 2,
            Format::Rgb8Unorm => 3,
            Format::Rgba8Unorm
            | Format::Rgba8Srgb
            | Format::Bgra8Unorm
            | Format::Bgra8Srgb
            | Format::A8b8g8r8Unorm
            | Format::A8b8g8r8Srgb => 4,
            other => return Err(MipError::Format(other)),
        };
        let srgb = options.srgb.unwrap_or(format.is_srgb());
        let alpha = (count == 4 && options.alpha != Alpha::Ignore).then_some(3);
        let mut ch = Channels {
            count,
            srgb: [false; 4],
            straight: if options.alpha == Alpha::Straight {
                alpha
            } else {
                None
            },
        };
        for (c, is_srgb) in ch.srgb.iter_mut().enumerate().take(count) {
            *is_srgb = srgb && Some(c) != alpha;
        }
        let t = tables();
        let threshold = options
            .coverage
            .filter(|_| alpha.is_some())
            .map(|v| v.clamp(0.0, 1.0) * 255.0);
        for layer in 0..layout.layers() {
            let target = threshold.zip(self.subresource(0, layer)).map(|(th, top)| {
                #[expect(clippy::cast_precision_loss, reason = "a ratio")]
                let share =
                    covered(&histogram(top, count, 3), th, 1.0) as f64 / (top.len() / count) as f64;
                share
            });
            for mip in 1..layout.mips() {
                let s = layout.extent().mip(mip - 1);
                let d = layout.extent().mip(mip);
                let (src, dst) = self.subresource_pair((mip - 1, layer), (mip, layer));
                downsample(src, (s.width, s.height), dst, (d.width, d.height), ch, t);
                if let (Some(th), Some(target)) = (threshold, target) {
                    keep_coverage(dst, count, 3, th, target);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    reason = "the reference's arithmetic on small values"
)]
mod tests {
    use super::*;
    use crate::desc::{BlockFormat, Extent};
    use crate::image::Layout;

    /// A small PRNG of our own (xorshift) for test images.
    struct Rng(u64);
    impl Rng {
        fn byte(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 56) as u8
        }
    }

    /// The reference: the same kernel in f64 with exact transfer
    /// functions.
    fn reference(src: &[u8], sw: u32, sh: u32, n: usize, srgb: bool, straight: bool) -> Vec<u8> {
        let (dw, dh) = ((sw / 2).max(1), (sh / 2).max(1));
        let w = |side: u32, i: u32| -> Vec<(u32, f64)> {
            if side == 1 {
                vec![(0, 1.0)]
            } else if side.is_multiple_of(2) {
                vec![(2 * i, 0.5), (2 * i + 1, 0.5)]
            } else {
                vec![(2 * i, 0.25), (2 * i + 1, 0.5), (2 * i + 2, 0.25)]
            }
        };
        let lin = |c: usize, b: u8| {
            let v = f64::from(b) / 255.0;
            if srgb && !(straight && c == 3) && !(n == 4 && c == 3) {
                srgb_to_linear(v)
            } else {
                v
            }
        };
        let mut out = vec![0u8; (dw * dh) as usize * n];
        for y in 0..dh {
            for x in 0..dw {
                let mut sum = [0.0f64; 4];
                let mut weighted = [0.0f64; 4];
                let mut alpha = 0.0;
                for (r, wr) in w(sh, y) {
                    for (c, wc) in w(sw, x) {
                        let i = (r * sw + c) as usize * n;
                        let a = if straight {
                            f64::from(src[i + 3]) / 255.0
                        } else {
                            1.0
                        };
                        alpha += wr * wc * a;
                        for k in 0..n {
                            let v = lin(k, src[i + k]);
                            sum[k] += wr * wc * v;
                            weighted[k] += wr * wc * a * v;
                        }
                    }
                }
                for k in 0..n {
                    let v = if straight && k != 3 && alpha > 0.0 {
                        weighted[k] / alpha
                    } else {
                        sum[k]
                    };
                    let v = if srgb && !(n == 4 && k == 3) {
                        linear_to_srgb(v)
                    } else {
                        v
                    };
                    out[(y * dw + x) as usize * n + k] =
                        (v * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        out
    }

    fn check(format: Format, w: u32, h: u32, options: MipOptions, srgb: bool, straight: bool) {
        let layout = Layout::d2(format, w, h, Layout::full_mips(Extent::new(w, h))).unwrap();
        let mut buf = ImageBuf::zeroed(layout);
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ u64::from(w * 31 + h));
        buf.subresource_mut(0, 0).unwrap().fill_with(|| rng.byte());
        buf.generate_mips(&options).unwrap();
        let n = format.bytes() as usize;
        for mip in 1..layout.mips() {
            let s = layout.extent().mip(mip - 1);
            let want = reference(
                buf.subresource(mip - 1, 0).unwrap(),
                s.width,
                s.height,
                n,
                srgb,
                straight,
            );
            let got = buf.subresource(mip, 0).unwrap();
            for (i, (&g, &r)) in got.iter().zip(&want).enumerate() {
                assert!(
                    g.abs_diff(r) <= 1,
                    "{format:?} {w}×{h} mip {mip} byte {i}: {g} for {r}"
                );
            }
        }
    }

    #[test]
    fn levels_match_the_reference() {
        for (w, h) in [(16, 16), (7, 5), (9, 1), (1, 6), (33, 17)] {
            check(Format::R8Unorm, w, h, MipOptions::new(), false, false);
            check(Format::Rg8Unorm, w, h, MipOptions::new(), false, false);
            check(
                Format::Rgb8Unorm,
                w,
                h,
                MipOptions::new().srgb(true),
                true,
                false,
            );
            check(Format::Rgba8Unorm, w, h, MipOptions::new(), false, true);
            check(Format::Rgba8Srgb, w, h, MipOptions::new(), true, true);
            check(
                Format::Bgra8Srgb,
                w,
                h,
                MipOptions::new().alpha(Alpha::Premultiplied),
                true,
                false,
            );
        }
    }

    #[test]
    fn odd_sides_count_every_texel() {
        // A 3×1 line, one bright texel at the end: the ¼ tap keeps it.
        let layout = Layout::d2(Format::R8Unorm, 3, 1, 2).unwrap();
        let mut buf = ImageBuf::zeroed(layout);
        buf.subresource_mut(0, 0)
            .unwrap()
            .copy_from_slice(&[0, 0, 200]);
        buf.generate_mips(&MipOptions::new()).unwrap();
        assert_eq!(buf.subresource(1, 0).unwrap(), &[50]);
    }

    #[test]
    fn transparent_colour_does_not_bleed() {
        // Red opaque beside green transparent: straight keeps red.
        let layout = Layout::d2(Format::Rgba8Unorm, 2, 1, 2).unwrap();
        let mut buf = ImageBuf::zeroed(layout);
        buf.subresource_mut(0, 0)
            .unwrap()
            .copy_from_slice(&[255, 0, 0, 255, 0, 255, 0, 0]);
        let mut ignore = buf.clone();
        buf.generate_mips(&MipOptions::new()).unwrap();
        assert_eq!(buf.subresource(1, 0).unwrap(), &[255, 0, 0, 128]);
        ignore
            .generate_mips(&MipOptions::new().alpha(Alpha::Ignore))
            .unwrap();
        assert_eq!(ignore.subresource(1, 0).unwrap(), &[128, 128, 0, 128]);
    }

    #[test]
    fn coverage_holds_per_level() {
        // A cut-out: thin blades, opaque at their middle and falling off
        // to the sides, over faint noise (what foliage looks like).
        let side = 64u32;
        let layout = Layout::d2(Format::Rgba8Unorm, side, side, 6).unwrap();
        let mut buf = ImageBuf::zeroed(layout);
        let top = buf.subresource_mut(0, 0).unwrap();
        let mut rng = Rng(7);
        for y in 0..side {
            for x in 0..side {
                let i = (y * side + x) as usize * 4;
                // Blades lean: a fraction of a texel per row.
                let c = (x as f32 + y as f32 * 0.37) % 7.0;
                let blade = 255.0 - 70.0 * c.min(7.0 - c);
                top[i + 3] = unorm(blade.max(f32::from(rng.byte() / 8)) / 255.0);
            }
        }
        let share = |b: &ImageBuf, mip| {
            let s = b.subresource(mip, 0).unwrap();
            let n = s.chunks(4).filter(|p| p[3] > 127).count();
            n as f64 / (s.len() / 4) as f64
        };
        let mut plain = buf.clone();
        buf.generate_mips(&MipOptions::new().coverage(0.5)).unwrap();
        plain.generate_mips(&MipOptions::new()).unwrap();
        let want = share(&buf, 0);
        for mip in 1..4 {
            let got = share(&buf, mip);
            assert!(
                (got - want).abs() <= 0.01 + 1.0 / f64::from((side >> mip).pow(2)),
                "mip {mip}: {got} for {want}"
            );
        }
        assert!(
            (share(&plain, 3) - want).abs() > 0.05,
            "the test shows a loss"
        );
    }

    #[test]
    fn refuses_what_it_cannot_average() {
        let bc = Layout::d2(BlockFormat::Bc7Unorm, 8, 8, 2).unwrap();
        assert_eq!(
            ImageBuf::zeroed(bc).generate_mips(&MipOptions::new()),
            Err(MipError::Compressed)
        );
        let f = Layout::d2(Format::Rgba16Sfloat, 8, 8, 2).unwrap();
        assert_eq!(
            ImageBuf::zeroed(f).generate_mips(&MipOptions::new()),
            Err(MipError::Format(Format::Rgba16Sfloat))
        );
        let v = Layout::new(
            Format::R8Unorm,
            Extent {
                width: 4,
                height: 4,
                depth: 4,
            },
            2,
            1,
            Dimension::D3,
        )
        .unwrap();
        assert_eq!(
            ImageBuf::zeroed(v).generate_mips(&MipOptions::new()),
            Err(MipError::Volume)
        );
    }
}
