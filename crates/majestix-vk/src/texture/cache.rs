//! Textures kept in the device's own memory layout, beside their portable
//! files: built once from the portable bytes, later copied straight into a
//! new image by the CPU (`VK_EXT_host_image_copy`, core in Vulkan 1.4,
//! with `VK_HOST_IMAGE_COPY_MEMCPY`), without staging, queue or swizzle.
//!
//! Those bytes are the driver's: tiling, maybe compression metadata. They
//! are only ever given back to a device that lays images out the same way
//! (`optimalTilingLayoutUUID`), of the same driver build, for an image
//! made the same way (format, size, usage, flags) from the same asset (the
//! host's fingerprint), and only when every byte checks out: the header
//! against what this device and image ask now, each subresource's size
//! against what the driver says now, and a CRC-32C over all of them. Any
//! difference rebuilds the entry from the portable bytes.
//!
//! The cache is used where it pays: the format takes host transfers, the
//! driver says such an image is as fast for the GPU as any
//! (`optimalDeviceAccess`), and taking host transfers costs no memory type
//! (`identicalMemoryTypeRequirements`) or the CPU reaches VRAM anyway (a
//! GPU sharing system RAM, resizable BAR). Elsewhere it loads the portable
//! way, with a staged upload.
//!
//! # File
//!
//! All fields least significant byte first:
//!
//! | at | size | |
//! |---|---|---|
//! | 0 | 8 | `89 'M' 'J' 'X' 'C' 0D 0A 1A` |
//! | 8 | 4 | version, 1 |
//! | 12 | 4 | subresource count |
//! | 16 | 84 | the device's key |
//! | 100 | 52 | the entry's key |
//! | 152 | 8 | payload bytes |
//! | 160 | 4 | payload CRC-32C |
//! | 164 | 4 | CRC-32C of bytes 0..164 and the size table |
//! | 168 | 8 each | size table: each subresource's bytes |
//! | | | payload: the subresources, mip by mip from 0, layers in turn |

use std::ffi::{CString, c_void};
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use ash::vk;
use majestix_core::desc::{Access, Dimension, PixelFormat, Priority, TextureUsage};
use majestix_core::image::upload::{self, UploadError};
use majestix_core::image::{Crc32c, FileError, ImageBuf, Layout, crc32c};
use numerobis::vulkan::{ApiVersion, Capability};

use crate::backend::Vulkan;
use crate::device::route::Via;
use crate::{Device, Error, Submission, Texture};

const MAGIC: [u8; 8] = [0x89, b'M', b'J', b'X', b'C', 0x0D, 0x0A, 0x1A];
const VERSION: u32 = 1;
const DEVICE_KEY: usize = 84;
const ENTRY_KEY: usize = 52;
/// The fixed part of the header, before the size table.
const HEAD: usize = 168;
/// What the texture is left in: sampled.
const LAYOUT: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

/// How [`TextureCache::load_or_build`] came by its texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Outcome {
    /// Copied from the cache.
    Hit,
    /// Built from the portable bytes and stored: no entry yet.
    Built,
    /// Built and stored over an entry that didn't check out (another
    /// device or driver, another asset, damaged).
    Rebuilt,
    /// Built, but the entry couldn't be written: it is built again next
    /// time.
    Unstored,
    /// Uploaded the portable way: the cache doesn't pay (or work) for this
    /// format and use on this device.
    Portable,
}

/// A texture [`TextureCache::load_or_build`] made, in
/// [`Access::SAMPLED_READ`].
#[derive(Debug)]
pub struct Loaded {
    pub texture: Texture,
    pub outcome: Outcome,
    /// The upload to wait for: `Some` for [`Outcome::Portable`] only (the
    /// CPU's copies are done when the call returns).
    pub submission: Option<Submission>,
}

/// The entry points of `VK_EXT_host_image_copy`, by their core names where
/// the device has them as core.
struct HostCopy {
    fp: ash::ext::host_image_copy::DeviceFn,
    device: vk::Device,
}

/// A directory of textures in a device's own layout. See the
/// [module](self).
pub struct TextureCache {
    device: Device,
    dir: PathBuf,
    copy: HostCopy,
    key: [u8; DEVICE_KEY],
    identical_memory: bool,
    always: bool,
}

impl std::fmt::Debug for TextureCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextureCache")
            .field("dir", &self.dir)
            .field("identical_memory", &self.identical_memory)
            .field("always", &self.always)
            .finish_non_exhaustive()
    }
}

/// What the device says of host copies.
struct Properties {
    key: [u8; DEVICE_KEY],
    identical_memory: bool,
    /// Copies take [`LAYOUT`] both ways.
    layout_ok: bool,
}

/// Reads this device's identity and host copy layouts.
///
/// # Safety
///
/// `physical` is of `instance`, which speaks Vulkan 1.1 or later, and the
/// device made of it has host image copies on.
unsafe fn properties(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Properties {
    let mut ids = vk::PhysicalDeviceIDProperties::default();
    let mut host = vk::PhysicalDeviceHostImageCopyPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut ids)
        .push_next(&mut host);
    // SAFETY: the caller's promise; the layout lists are left null, so
    // only their counts come back.
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    let base = props.properties;
    let mut src = vec![vk::ImageLayout::UNDEFINED; host.copy_src_layout_count as usize];
    let mut dst = vec![vk::ImageLayout::UNDEFINED; host.copy_dst_layout_count as usize];
    let mut host = vk::PhysicalDeviceHostImageCopyPropertiesEXT {
        copy_src_layout_count: host.copy_src_layout_count,
        p_copy_src_layouts: src.as_mut_ptr(),
        copy_dst_layout_count: host.copy_dst_layout_count,
        p_copy_dst_layouts: dst.as_mut_ptr(),
        ..Default::default()
    };
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
    // SAFETY: as above, with room for the counts the driver gave.
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    src.truncate(host.copy_src_layout_count as usize);
    dst.truncate(host.copy_dst_layout_count as usize);
    let list = |l: &[vk::ImageLayout]| {
        let mut crc = Crc32c::new();
        for layout in l {
            crc.update(&layout.as_raw().to_le_bytes());
        }
        crc.finish()
    };
    let mut key = [0u8; DEVICE_KEY];
    let mut at = 0;
    let mut put = |bytes: &[u8]| {
        key[at..at + bytes.len()].copy_from_slice(bytes);
        at += bytes.len();
    };
    put(&host.optimal_tiling_layout_uuid);
    put(&ids.device_uuid);
    put(&ids.driver_uuid);
    put(&base.pipeline_cache_uuid);
    put(&base.driver_version.to_le_bytes());
    put(&base.vendor_id.to_le_bytes());
    put(&base.device_id.to_le_bytes());
    put(&list(&src).to_le_bytes());
    put(&list(&dst).to_le_bytes());
    Properties {
        key,
        identical_memory: host.identical_memory_type_requirements == vk::TRUE,
        layout_ok: src.contains(&LAYOUT) && dst.contains(&LAYOUT),
    }
}

impl Device {
    /// A cache of textures in this device's layout under `dir` (made when
    /// the first entry is written). `None` without
    /// [`Capability::HostImageCopy`] (in
    /// [`CAPABILITIES`](super::CAPABILITIES)), below Vulkan 1.3, or where
    /// host copies don't take sampled layouts.
    #[must_use]
    pub fn texture_cache(&self, dir: impl Into<PathBuf>) -> Option<TextureCache> {
        let s = &*self.shared;
        let plan = &s.plan;
        if plan.app < ApiVersion::V1_3 || plan.api < ApiVersion::V1_3 {
            return None;
        }
        let core = matches!(Via::of(plan, Capability::HostImageCopy, || ())?, Via::Core);
        let device = s.raw.handle();
        let mut missing = false;
        let fp = ash::ext::host_image_copy::DeviceFn::load(|name| {
            let bytes = name.to_bytes();
            let bytes = if core {
                bytes.strip_suffix(b"EXT").unwrap_or(bytes)
            } else {
                bytes
            };
            let Ok(name) = CString::new(bytes) else {
                missing = true;
                return std::ptr::null();
            };
            // SAFETY: the device is of this instance, the name a C
            // string.
            let f = unsafe { s.instance.get_device_proc_addr(device, name.as_ptr()) };
            f.map_or_else(
                || {
                    missing = true;
                    std::ptr::null()
                },
                |f| f as *const c_void,
            )
        });
        if missing {
            return None;
        }
        // SAFETY: a 1.3 instance (checked), its physical device, host
        // copies granted.
        let props = unsafe { properties(&s.instance, s.physical) };
        if !props.layout_ok {
            return None;
        }
        Some(TextureCache {
            device: self.clone(),
            dir: dir.into(),
            copy: HostCopy { fp, device },
            key: props.key,
            identical_memory: props.identical_memory,
            always: false,
        })
    }
}

/// How an image of the cache is made.
struct Shape {
    format: vk::Format,
    ty: vk::ImageType,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
}

impl TextureCache {
    /// Uses the cache for every format that takes host transfers, paying
    /// or not: for tests, and to measure.
    #[must_use]
    pub const fn always(mut self) -> Self {
        self.always = true;
        self
    }

    /// The directory entries go in.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// This device's key: what an entry has to name to be its.
    #[must_use]
    pub const fn device_key(&self) -> &[u8; DEVICE_KEY] {
        &self.key
    }

    /// A sampled texture of `layout` (`usage` and [`TextureUsage::SAMPLED`])
    /// for the asset `fingerprint` names: copied from its entry where one
    /// checks out, else built from `source` (the asset's portable bytes,
    /// read only then) and stored. Left in [`Access::SAMPLED_READ`].
    ///
    /// `fingerprint` names the asset's bytes: a hash of its portable file,
    /// say. Two assets of one fingerprint get each other's texels.
    ///
    /// # Errors
    ///
    /// [`UploadError::Unsupported`] where the device makes no texture of
    /// `layout` and `usage`, the source's error, [`FileError::Invalid`] for
    /// a source of another layout, or the device's.
    pub fn load_or_build(
        &self,
        fingerprint: [u8; 16],
        layout: &Layout,
        usage: TextureUsage,
        priority: Priority,
        source: impl FnOnce() -> Result<ImageBuf, FileError>,
    ) -> Result<Loaded, UploadError<Error>> {
        let usage = usage | TextureUsage::SAMPLED;
        let Some(shape) = self.shape(layout, usage) else {
            return self.portable(layout, usage, priority, source);
        };
        let texture = self
            .device
            .texture_of_layout(
                layout,
                usage,
                priority,
                vk::ImageUsageFlags::HOST_TRANSFER_EXT,
            )?
            .ok_or(UploadError::Unsupported)?;
        let made = self.fill(texture, &shape, fingerprint, layout, source);
        if made.is_err() {
            self.device.retire_texture(texture);
        }
        made.map(|outcome| Loaded {
            texture,
            outcome,
            submission: None,
        })
    }

    /// The image the cache would make for `layout` and `usage`; `None`
    /// where it doesn't pay or work.
    fn shape(&self, layout: &Layout, usage: TextureUsage) -> Option<Shape> {
        let format = match layout.format() {
            PixelFormat::Texel(f) if self.device.supports(f, usage) => crate::format::from_desc(f),
            PixelFormat::Block(b) if self.device.supports_block(b, usage) => {
                crate::format::from_block(b)
            }
            _ => return None,
        };
        let s = &*self.device.shared;
        let mut three = vk::FormatProperties3::default();
        let mut two = vk::FormatProperties2::default().push_next(&mut three);
        // SAFETY: a 1.3 instance (as the cache was made), its device.
        unsafe {
            s.instance
                .get_physical_device_format_properties2(s.physical, format, &mut two);
        };
        if !three
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags2::HOST_IMAGE_TRANSFER_EXT)
        {
            return None;
        }
        let shape = Shape {
            format,
            ty: if layout.dimension() == Dimension::D3 {
                vk::ImageType::TYPE_3D
            } else {
                vk::ImageType::TYPE_2D
            },
            usage: crate::backend::convert::texture_usage(usage)
                | vk::ImageUsageFlags::HOST_TRANSFER_EXT,
            flags: if layout.dimension() == Dimension::Cube {
                vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                vk::ImageCreateFlags::empty()
            },
        };
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(shape.format)
            .ty(shape.ty)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(shape.usage)
            .flags(shape.flags);
        let mut query = vk::HostImageCopyDevicePerformanceQueryEXT::default();
        let mut props = vk::ImageFormatProperties2::default().push_next(&mut query);
        // SAFETY: as above; the chain holds a struct of host image copy,
        // which the device has on.
        let ok = unsafe {
            s.instance
                .get_physical_device_image_format_properties2(s.physical, &info, &mut props)
        };
        let limits = props.image_format_properties;
        let e = layout.extent();
        let fits = ok.is_ok()
            && e.width <= limits.max_extent.width
            && e.height <= limits.max_extent.height
            && e.depth <= limits.max_extent.depth
            && layout.mips() <= limits.max_mip_levels
            && layout.layers() <= limits.max_array_layers;
        let pays = query.optimal_device_access == vk::TRUE
            && (self.identical_memory
                || self.device.upload_path() != numerobis::pci::bar::UploadPath::Staging);
        (fits && (pays || self.always)).then_some(shape)
    }

    /// The portable way: a texture filled by a staged upload.
    fn portable(
        &self,
        layout: &Layout,
        usage: TextureUsage,
        priority: Priority,
        source: impl FnOnce() -> Result<ImageBuf, FileError>,
    ) -> Result<Loaded, UploadError<Error>> {
        let image = source().map_err(UploadError::File)?;
        if image.layout() != *layout {
            return Err(UploadError::File(FileError::Invalid(
                "the source's layout isn't the one asked for",
            )));
        }
        let texture = self
            .device
            .create_texture_for(layout, usage | TextureUsage::COPY_DST, priority)?
            .ok_or(UploadError::Unsupported)?;
        match upload::upload_image::<Vulkan>(
            &self.device,
            &[],
            texture,
            &image.data(),
            Access::SAMPLED_READ,
        ) {
            Ok(submission) => Ok(Loaded {
                texture,
                outcome: Outcome::Portable,
                submission: Some(submission),
            }),
            Err(e) => {
                self.device.retire_texture(texture);
                Err(UploadError::Backend(e))
            }
        }
    }

    /// Fills `texture` (fresh, taking host transfers) from its entry or its
    /// source.
    fn fill(
        &self,
        texture: Texture,
        shape: &Shape,
        fingerprint: [u8; 16],
        layout: &Layout,
        source: impl FnOnce() -> Result<ImageBuf, FileError>,
    ) -> Result<Outcome, UploadError<Error>> {
        let image = texture.image;
        self.transition(image.raw(), image.whole())?;
        let sizes = self.sizes(image.raw(), layout);
        let key = entry_key(shape, layout, fingerprint);
        let path = self.path(&key);
        let had = match fs::File::open(&path) {
            Ok(mut file) => {
                if let Some(payload) = self.check(&mut file, &key, &sizes) {
                    self.copy_in(image.raw(), layout, &sizes, &payload, true)?;
                    return Ok(Outcome::Hit);
                }
                // A failed removal is overwritten below.
                let _ = fs::remove_file(&path);
                true
            }
            Err(_) => false,
        };
        let portable = source().map_err(UploadError::File)?;
        if portable.layout() != *layout {
            return Err(UploadError::File(FileError::Invalid(
                "the source's layout isn't the one asked for",
            )));
        }
        let offsets: Vec<u64> = subresources(layout)
            .map(|(mip, layer)| layout.subresource(mip, layer).map_or(0, |s| s.offset))
            .collect();
        let bytes = portable.bytes();
        let starts: Vec<usize> = offsets
            .iter()
            .map(|&o| usize::try_from(o).unwrap_or(usize::MAX))
            .collect();
        self.copy_regions(image.raw(), layout, bytes, &starts, false)?;
        let payload = self.copy_out(image.raw(), layout, &sizes)?;
        let stored = self.store(&path, &key, &sizes, &payload).is_ok();
        Ok(match (stored, had) {
            (false, _) => Outcome::Unstored,
            (true, true) => Outcome::Rebuilt,
            (true, false) => Outcome::Built,
        })
    }

    fn path(&self, key: &[u8; ENTRY_KEY]) -> PathBuf {
        let fingerprint = &key[ENTRY_KEY - 16..];
        let mut name = String::with_capacity(52);
        for b in fingerprint {
            let _ = write!(name, "{b:02x}");
        }
        let mut crc = Crc32c::new();
        crc.update(&self.key);
        crc.update(key);
        let _ = write!(name, "-{:08x}.mjxc", crc.finish());
        self.dir.join(name)
    }

    /// The whole image from `UNDEFINED` into [`LAYOUT`], on the CPU.
    fn transition(
        &self,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
    ) -> Result<(), UploadError<Error>> {
        let info = vk::HostImageLayoutTransitionInfoEXT::default()
            .image(image)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(LAYOUT)
            .subresource_range(range);
        // SAFETY: entry points of this device; a fresh image of it, taking
        // host transfers, which nothing else uses yet; LAYOUT is among
        // the copy layouts (checked when the cache was made).
        let r = unsafe {
            (self.copy.fp.transition_image_layout_ext)(self.copy.device, 1, &raw const info)
        };
        self.result(r)
    }

    fn result(&self, r: vk::Result) -> Result<(), UploadError<Error>> {
        self.device
            .shared
            .vk(r.result())
            .map_err(UploadError::Backend)
    }

    /// Each subresource's bytes in the driver's layout, in [`subresources`]
    /// order.
    fn sizes(&self, image: vk::Image, layout: &Layout) -> Vec<u64> {
        subresources(layout)
            .map(|(mip, layer)| {
                let mut size = vk::SubresourceHostMemcpySizeEXT::default();
                let mut out = vk::SubresourceLayout2KHR::default().push_next(&mut size);
                let sub =
                    vk::ImageSubresource2KHR::default().image_subresource(vk::ImageSubresource {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mip,
                        array_layer: layer,
                    });
                // SAFETY: entry points of this device, an image of it
                // taking host transfers, a subresource inside it.
                unsafe {
                    (self.copy.fp.get_image_subresource_layout2_ext)(
                        self.copy.device,
                        image,
                        &raw const sub,
                        &raw mut out,
                    );
                };
                size.size
            })
            .collect()
    }

    /// The payload of the entry in `file`, if every byte of it checks out
    /// for `key` and `sizes`.
    fn check(&self, file: &mut fs::File, key: &[u8; ENTRY_KEY], sizes: &[u64]) -> Option<Vec<u8>> {
        let mut head = [0u8; HEAD];
        file.read_exact(&mut head).ok()?;
        let expected = header(&self.key, key, sizes, 0);
        // Everything but the payload's CRC and the header's.
        if head[..160] != expected[..160] {
            return None;
        }
        let mut table = vec![0u8; sizes.len() * 8];
        file.read_exact(&mut table).ok()?;
        if table != size_table(sizes) {
            return None;
        }
        let word =
            |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
        let mut crc = Crc32c::new();
        crc.update(&head[..164]);
        crc.update(&table);
        if crc.finish() != word(164) {
            return None;
        }
        let total: u64 = sizes.iter().sum();
        let len = file.metadata().ok()?.len();
        if len != (HEAD + table.len()) as u64 + total {
            return None;
        }
        let mut payload = vec![0u8; usize::try_from(total).ok()?];
        file.read_exact(&mut payload).ok()?;
        (crc32c(&payload) == word(160)).then_some(payload)
    }

    /// Copies `payload` (each subresource's bytes in turn: the driver's
    /// layout for `memcpy`, else tight rows) into `image`.
    fn copy_in(
        &self,
        image: vk::Image,
        layout: &Layout,
        sizes: &[u64],
        payload: &[u8],
        memcpy: bool,
    ) -> Result<(), UploadError<Error>> {
        let mut at = 0usize;
        let starts: Vec<usize> = sizes
            .iter()
            .map(|&s| {
                let start = at;
                at += usize::try_from(s).unwrap_or(usize::MAX);
                start
            })
            .collect();
        assert!(at <= payload.len(), "the payload holds every subresource");
        self.copy_regions(image, layout, payload, &starts, memcpy)
    }

    fn copy_regions(
        &self,
        image: vk::Image,
        layout: &Layout,
        bytes: &[u8],
        starts: &[usize],
        memcpy: bool,
    ) -> Result<(), UploadError<Error>> {
        let regions: Vec<vk::MemoryToImageCopyEXT<'_>> = subresources(layout)
            .zip(starts)
            .map(|((mip, layer), &start)| vk::MemoryToImageCopyEXT {
                p_host_pointer: bytes[start..].as_ptr().cast(),
                memory_row_length: 0,
                memory_image_height: 0,
                image_subresource: layers(mip, layer),
                image_offset: vk::Offset3D::default(),
                image_extent: extent(layout, mip),
                ..Default::default()
            })
            .collect();
        let info = vk::CopyMemoryToImageInfoEXT {
            flags: if memcpy {
                vk::HostImageCopyFlagsEXT::MEMCPY
            } else {
                vk::HostImageCopyFlagsEXT::empty()
            },
            dst_image: image,
            dst_image_layout: LAYOUT,
            region_count: u32::try_from(regions.len()).expect("subresources fit u32"),
            p_regions: regions.as_ptr(),
            ..Default::default()
        };
        // SAFETY: entry points of this device; the image of it takes host
        // transfers, is in LAYOUT (a copy destination layout) and used by
        // nothing else; each region is a whole subresource, its bytes
        // inside `bytes`: the driver's size of it for `memcpy` (sizes
        // asked of this image), else its tight rows (the layout's).
        let r =
            unsafe { (self.copy.fp.copy_memory_to_image_ext)(self.copy.device, &raw const info) };
        self.result(r)
    }

    /// Every subresource of `image` in the driver's layout, in turn.
    fn copy_out(
        &self,
        image: vk::Image,
        layout: &Layout,
        sizes: &[u64],
    ) -> Result<Vec<u8>, UploadError<Error>> {
        let total = usize::try_from(sizes.iter().sum::<u64>()).map_err(|_| {
            UploadError::Backend(Error::Invalid("a cache entry larger than memory"))
        })?;
        let mut payload = vec![0u8; total];
        let base = payload.as_mut_ptr();
        let mut at = 0usize;
        let regions: Vec<vk::ImageToMemoryCopyEXT<'_>> = subresources(layout)
            .zip(sizes)
            .map(|((mip, layer), &size)| {
                // SAFETY: `at` stays within the payload: the sizes sum to
                // its length.
                let p = unsafe { base.add(at) };
                at += usize::try_from(size).unwrap_or(0);
                vk::ImageToMemoryCopyEXT {
                    p_host_pointer: p.cast(),
                    memory_row_length: 0,
                    memory_image_height: 0,
                    image_subresource: layers(mip, layer),
                    image_offset: vk::Offset3D::default(),
                    image_extent: extent(layout, mip),
                    ..Default::default()
                }
            })
            .collect();
        let info = vk::CopyImageToMemoryInfoEXT {
            flags: vk::HostImageCopyFlagsEXT::MEMCPY,
            src_image: image,
            src_image_layout: LAYOUT,
            region_count: u32::try_from(regions.len()).expect("subresources fit u32"),
            p_regions: regions.as_ptr(),
            ..Default::default()
        };
        // SAFETY: as for the copy in; LAYOUT is a copy source layout too,
        // and each region's room is the driver's size of its subresource.
        let r =
            unsafe { (self.copy.fp.copy_image_to_memory_ext)(self.copy.device, &raw const info) };
        self.result(r)?;
        Ok(payload)
    }

    /// Writes the entry beside its place and renames it there, so a
    /// reader sees all of it or none.
    fn store(
        &self,
        path: &Path,
        key: &[u8; ENTRY_KEY],
        sizes: &[u64],
        payload: &[u8],
    ) -> io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        let head = header(&self.key, key, sizes, crc32c(payload));
        let table = size_table(sizes);
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        let written = (|| {
            let mut file = fs::File::create(&tmp)?;
            file.write_all(&head)?;
            file.write_all(&table)?;
            file.write_all(payload)?;
            file.sync_all()
        })();
        let renamed = written.and_then(|()| fs::rename(&tmp, path));
        if renamed.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        renamed
    }
}

/// The (mip, layer) of every subresource, mip by mip from 0.
fn subresources(layout: &Layout) -> impl Iterator<Item = (u32, u32)> {
    let layers = layout.layers();
    (0..layout.mips()).flat_map(move |mip| (0..layers).map(move |layer| (mip, layer)))
}

const fn layers(mip: u32, layer: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: mip,
        base_array_layer: layer,
        layer_count: 1,
    }
}

fn extent(layout: &Layout, mip: u32) -> vk::Extent3D {
    let e = layout.extent().mip(mip);
    vk::Extent3D {
        width: e.width,
        height: e.height,
        depth: e.depth,
    }
}

/// What names an entry: the image's shape and the asset.
fn entry_key(shape: &Shape, layout: &Layout, fingerprint: [u8; 16]) -> [u8; ENTRY_KEY] {
    let e = layout.extent();
    let dimension: u32 = match layout.dimension() {
        Dimension::D2 => 0,
        Dimension::D2Array => 1,
        Dimension::Cube => 2,
        Dimension::D3 => 3,
    };
    let words = [
        shape.format.as_raw().cast_unsigned(),
        e.width,
        e.height,
        e.depth,
        layout.mips(),
        layout.layers(),
        dimension,
        shape.usage.as_raw(),
        shape.flags.as_raw(),
    ];
    let mut key = [0u8; ENTRY_KEY];
    for (chunk, w) in key.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        chunk.copy_from_slice(&w.to_le_bytes());
    }
    key[ENTRY_KEY - 16..].copy_from_slice(&fingerprint);
    key
}

fn size_table(sizes: &[u64]) -> Vec<u8> {
    sizes.iter().flat_map(|s| s.to_le_bytes()).collect()
}

/// The fixed header, its own CRC over it and the size table filled in.
fn header(
    device: &[u8; DEVICE_KEY],
    entry: &[u8; ENTRY_KEY],
    sizes: &[u64],
    payload_crc: u32,
) -> [u8; HEAD] {
    let mut h = [0u8; HEAD];
    h[..8].copy_from_slice(&MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    let count = u32::try_from(sizes.len()).unwrap_or(u32::MAX);
    h[12..16].copy_from_slice(&count.to_le_bytes());
    h[16..16 + DEVICE_KEY].copy_from_slice(device);
    h[100..100 + ENTRY_KEY].copy_from_slice(entry);
    // The payload's size is the sizes' sum.
    let sum: u64 = sizes.iter().sum();
    h[152..160].copy_from_slice(&sum.to_le_bytes());
    h[160..164].copy_from_slice(&payload_crc.to_le_bytes());
    let mut crc = Crc32c::new();
    crc.update(&h[..164]);
    crc.update(&size_table(sizes));
    h[164..168].copy_from_slice(&crc.finish().to_le_bytes());
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_header_is_laid_out_as_documented() {
        let device = [7u8; DEVICE_KEY];
        let entry = [9u8; ENTRY_KEY];
        let sizes = [100, 28];
        let h = header(&device, &entry, &sizes, 0xDEAD_BEEF);
        assert_eq!(&h[..8], &MAGIC);
        assert_eq!(h[8..12], 1u32.to_le_bytes());
        assert_eq!(h[12..16], 2u32.to_le_bytes());
        assert_eq!(h[16..100], device);
        assert_eq!(h[100..152], entry);
        assert_eq!(h[152..160], 128u64.to_le_bytes());
        assert_eq!(h[160..164], 0xDEAD_BEEFu32.to_le_bytes());
        let mut crc = Crc32c::new();
        crc.update(&h[..164]);
        crc.update(&size_table(&sizes));
        assert_eq!(h[164..168], crc.finish().to_le_bytes());
    }
}
