//! The texture file: an image in its canonical [`Layout`], as a GPU takes
//! it (texels as the API defines them, blocks of a compressed format as
//! they are), so loading is one read straight into staging.
//!
//! Every number is little-endian:
//!
//! | at | bytes | what |
//! |---|---|---|
//! | 0 | 8 | magic `89 'M' 'J' 'X' 'T' 0D 0A 1A` |
//! | 8 | 2 + 2 | version major (1), minor: a reader refuses another major |
//! | 12 | 4 | header size (96 or more), where the level table starts |
//! | 16 | 4 | format: its `VkFormat` number |
//! | 20 | 1 + 1 + 2 | dimension (0 2D, 1 2D array, 2 3D, 3 cube), data alignment as a power of two (4 to 16), 0 |
//! | 24 | 5 × 4 | width, height, depth, mips, layers |
//! | 44 | 4 | flags a reader must know (none in 1.0: any set is refused) |
//! | 48 | 4 | flags a reader may ignore: level CRCs, premultiplied, coverage mips |
//! | 52 | 4 | levels in the table: the mips |
//! | 56 | 8 + 8 | metadata offset and length |
//! | 72 | 8 + 8 | data offset (aligned) and length (the layout's size) |
//! | 88 | 4 | CRC-32C of the level table, then the metadata |
//! | 92 | 4 | CRC-32C of bytes 0 to 92 |
//!
//! The level table has an entry of 32 bytes per mip, mip 0 first: offset
//! (from the data's start), length and layer stride (each as the layout
//! has them, 8 bytes), the level's CRC-32C (0 without the flag) and 4
//! zero bytes. Metadata is entries back to back: key length (2), 0 (2),
//! value length (4), the key (UTF-8), the value. The data is the layout's
//! bytes, smallest mip first, so the mips from any one down are one read.
//!
//! A reader believes nothing: the CRCs first, then every field against
//! [`Limits`] before anything is allocated, then the layout recomputed and
//! the table compared with it, every offset inside the file. The data's
//! CRCs are checked as it is read, where the file has them.

use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;

use super::crc::Crc32c;
use super::data::{ImageBuf, ImageData, Sink};
use super::layout::{Layout, LayoutError};
use crate::desc::{Dimension, Extent, PixelFormat, Region};

/// What every texture file starts with.
pub const MAGIC: [u8; 8] = [0x89, b'M', b'J', b'X', b'T', 0x0D, 0x0A, 0x1A];

/// The version written, `(major, minor)`.
pub const VERSION: (u16, u16) = (1, 0);

const HEADER: usize = 96;
const ENTRY: usize = 32;

mod optional {
    pub const LEVEL_CRCS: u32 = 1;
    pub const PREMULTIPLIED: u32 = 1 << 1;
    pub const COVERAGE_MIPS: u32 = 1 << 2;
}

/// The most a file may ask for, checked before anything is allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Limits {
    /// The largest side, texels.
    pub max_side: u32,
    pub max_layers: u32,
    /// The largest data.
    pub max_bytes: u64,
    /// The largest metadata.
    pub max_meta: u32,
}

impl Limits {
    /// 16384 texels a side, 2048 layers, 4 GiB of data, 64 KiB of
    /// metadata.
    pub const DEFAULT: Self = Self {
        max_side: 16384,
        max_layers: 2048,
        max_bytes: 4 << 30,
        max_meta: 64 << 10,
    };

    #[must_use]
    pub const fn new(max_side: u32, max_layers: u32, max_bytes: u64, max_meta: u32) -> Self {
        Self {
            max_side,
            max_layers,
            max_bytes,
            max_meta,
        }
    }
}

impl Default for Limits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Which CRC didn't match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Checked {
    Header,
    /// The level table and metadata.
    Table,
    /// A mip's data.
    Level(u32),
}

/// Why a texture file was refused.
#[derive(Debug)]
#[non_exhaustive]
pub enum FileError {
    Io(io::Error),
    /// Not a texture file.
    Magic,
    /// A major version this reader doesn't know.
    Version {
        major: u16,
        minor: u16,
    },
    /// A CRC didn't match: the file is damaged.
    Checksum(Checked),
    /// The file ends before what it says it holds.
    Truncated,
    /// A field past the [`Limits`].
    Limit(&'static str),
    /// A `VkFormat` that is neither a [`Format`](crate::desc::Format) nor
    /// a [`BlockFormat`](crate::desc::BlockFormat).
    Format(u32),
    /// Flags this reader must know but doesn't.
    Flags(u32),
    /// A field that contradicts the others.
    Invalid(&'static str),
    /// The image's shape, or mips asked of it, refused.
    Layout(LayoutError),
}

impl std::fmt::Display for FileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "reading a texture file: {e}"),
            Self::Magic => f.write_str("not a texture file"),
            Self::Version { major, minor } => {
                write!(f, "a texture file of version {major}.{minor}")
            }
            Self::Checksum(what) => write!(f, "a texture file damaged: {what:?}"),
            Self::Truncated => f.write_str("a texture file cut short"),
            Self::Limit(what) => write!(f, "a texture file past the limit on {what}"),
            Self::Format(code) => write!(f, "a texture file of unknown format {code}"),
            Self::Flags(bits) => write!(f, "a texture file needing flags {bits:#x}"),
            Self::Invalid(what) => write!(f, "a texture file with a bad {what}"),
            Self::Layout(e) => write!(f, "a texture file's image: {e}"),
        }
    }
}

impl std::error::Error for FileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Layout(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for FileError {
    fn from(e: io::Error) -> Self {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            Self::Truncated
        } else {
            Self::Io(e)
        }
    }
}

impl From<LayoutError> for FileError {
    fn from(e: LayoutError) -> Self {
        Self::Layout(e)
    }
}

/// What a file says about its image beyond its layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct FileFlags {
    /// Colour is multiplied by alpha.
    pub premultiplied: bool,
    /// Alpha of the mips was scaled to keep a cut-out's coverage.
    pub coverage_mips: bool,
}

/// A file's metadata: keys and values, in the order written.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Metadata {
    entries: Vec<(String, Vec<u8>)>,
}

impl Metadata {
    /// The first value under `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&[u8]> {
        self.entries
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_slice())
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v.as_slice()))
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn parse(mut bytes: &[u8]) -> Result<Self, FileError> {
        const BAD: FileError = FileError::Invalid("metadata");
        let mut entries = Vec::new();
        while !bytes.is_empty() {
            if bytes.len() < 8 || bytes[2] != 0 || bytes[3] != 0 {
                return Err(BAD);
            }
            let key_len = usize::from(u16_at(bytes, 0));
            let value_len = usize::try_from(u32_at(bytes, 4)).map_err(|_| BAD)?;
            let rest = &bytes[8..];
            let end = key_len.checked_add(value_len).ok_or(BAD)?;
            if rest.len() < end {
                return Err(BAD);
            }
            let key = std::str::from_utf8(&rest[..key_len])
                .map_err(|_| FileError::Invalid("metadata key"))?;
            entries.push((key.to_owned(), rest[key_len..end].to_vec()));
            bytes = &rest[end..];
        }
        Ok(Self { entries })
    }
}

/// The header's fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Header {
    minor: u16,
    size: u32,
    format: u32,
    dimension: u8,
    align_log2: u8,
    width: u32,
    height: u32,
    depth: u32,
    mips: u32,
    layers: u32,
    required: u32,
    optional: u32,
    levels: u32,
    meta_offset: u64,
    meta_len: u64,
    data_offset: u64,
    data_len: u64,
    table_crc: u32,
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut v = [0; 8];
    v.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(v)
}

fn crc(bytes: &[u8]) -> u32 {
    let mut c = Crc32c::new();
    c.update(bytes);
    c.finish()
}

impl Header {
    fn encode(&self) -> [u8; HEADER] {
        let mut b = [0u8; HEADER];
        b[..8].copy_from_slice(&MAGIC);
        b[8..10].copy_from_slice(&VERSION.0.to_le_bytes());
        b[10..12].copy_from_slice(&self.minor.to_le_bytes());
        let words = [
            (12, self.size),
            (16, self.format),
            (24, self.width),
            (28, self.height),
            (32, self.depth),
            (36, self.mips),
            (40, self.layers),
            (44, self.required),
            (48, self.optional),
            (52, self.levels),
            (88, self.table_crc),
        ];
        for (at, v) in words {
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        b[20] = self.dimension;
        b[21] = self.align_log2;
        for (at, v) in [
            (56, self.meta_offset),
            (64, self.meta_len),
            (72, self.data_offset),
            (80, self.data_len),
        ] {
            b[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        let c = crc(&b[..92]);
        b[92..].copy_from_slice(&c.to_le_bytes());
        b
    }

    fn decode(b: &[u8; HEADER]) -> Result<Self, FileError> {
        if b[..8] != MAGIC {
            return Err(FileError::Magic);
        }
        if crc(&b[..92]) != u32_at(b, 92) {
            return Err(FileError::Checksum(Checked::Header));
        }
        let (major, minor) = (u16_at(b, 8), u16_at(b, 10));
        if major != VERSION.0 {
            return Err(FileError::Version { major, minor });
        }
        if b[22] != 0 || b[23] != 0 {
            return Err(FileError::Invalid("reserved header bytes"));
        }
        Ok(Self {
            minor,
            size: u32_at(b, 12),
            format: u32_at(b, 16),
            dimension: b[20],
            align_log2: b[21],
            width: u32_at(b, 24),
            height: u32_at(b, 28),
            depth: u32_at(b, 32),
            mips: u32_at(b, 36),
            layers: u32_at(b, 40),
            required: u32_at(b, 44),
            optional: u32_at(b, 48),
            levels: u32_at(b, 52),
            meta_offset: u64_at(b, 56),
            meta_len: u64_at(b, 64),
            data_offset: u64_at(b, 72),
            data_len: u64_at(b, 80),
            table_crc: u32_at(b, 88),
        })
    }

    /// Every field against `limits` and the others, and every range inside
    /// `file_len` bytes: the layout, and where the table and metadata lie.
    fn check(&self, limits: &Limits, file_len: u64) -> Result<Found, FileError> {
        if self.required != 0 {
            return Err(FileError::Flags(self.required));
        }
        if self.width > limits.max_side
            || self.height > limits.max_side
            || self.depth > limits.max_side
        {
            return Err(FileError::Limit("sides"));
        }
        if self.layers > limits.max_layers {
            return Err(FileError::Limit("layers"));
        }
        if self.data_len > limits.max_bytes {
            return Err(FileError::Limit("bytes"));
        }
        if self.meta_len > u64::from(limits.max_meta) {
            return Err(FileError::Limit("metadata"));
        }
        if !(4..=16).contains(&self.align_log2) {
            return Err(FileError::Invalid("data alignment"));
        }
        let format =
            PixelFormat::from_vk_code(self.format).ok_or(FileError::Format(self.format))?;
        let dimension = match self.dimension {
            0 => Dimension::D2,
            1 => Dimension::D2Array,
            2 => Dimension::D3,
            3 => Dimension::Cube,
            _ => return Err(FileError::Invalid("dimension")),
        };
        let extent = Extent {
            width: self.width,
            height: self.height,
            depth: self.depth,
        };
        let layout = Layout::new(format, extent, self.mips, self.layers, dimension)?;
        if self.levels != self.mips {
            return Err(FileError::Invalid("level count"));
        }
        if self.data_len != layout.size() {
            return Err(FileError::Invalid("data length"));
        }
        let table =
            u64::from(self.size)..u64::from(self.size) + u64::from(self.levels) * ENTRY as u64;
        if (self.size as usize) < HEADER || self.size > 1 << 16 {
            return Err(FileError::Invalid("header size"));
        }
        let meta = self.meta_offset
            ..self
                .meta_offset
                .checked_add(self.meta_len)
                .ok_or(FileError::Invalid("metadata offset"))?;
        let data = self.data_offset
            ..self
                .data_offset
                .checked_add(self.data_len)
                .ok_or(FileError::Invalid("data offset"))?;
        if meta.start < table.end {
            return Err(FileError::Invalid("metadata offset"));
        }
        if data.start < meta.end || !self.data_offset.is_multiple_of(1 << self.align_log2) {
            return Err(FileError::Invalid("data offset"));
        }
        if data.end > file_len {
            return Err(FileError::Truncated);
        }
        Ok(Found {
            layout,
            table,
            meta,
        })
    }
}

/// What [`Header::check`] found: the layout, and the byte ranges of the
/// table and metadata.
struct Found {
    layout: Layout,
    table: Range<u64>,
    meta: Range<u64>,
}

/// Compares the level table with `layout`'s levels; the levels' CRCs.
fn check_table(layout: &Layout, table: &[u8]) -> Result<Vec<u32>, FileError> {
    let mut crcs = Vec::with_capacity(table.len() / ENTRY);
    for (mip, entry) in (0u32..).zip(table.as_chunks::<ENTRY>().0) {
        let level = layout.level(mip).ok_or(FileError::Invalid("level table"))?;
        if u64_at(entry, 0) != level.offset
            || u64_at(entry, 8) != level.size
            || u64_at(entry, 16) != level.layer_stride
            || u32_at(entry, 28) != 0
        {
            return Err(FileError::Invalid("level table"));
        }
        crcs.push(u32_at(entry, 24));
    }
    Ok(crcs)
}

/// The CRCs of the levels a run of bytes covers, as they pass.
struct LevelCheck {
    /// `(start, end)` from the run's start, expected CRC, mip.
    spans: Vec<(u64, u64, u32, u32)>,
    at: usize,
    pos: u64,
    crc: Crc32c,
    failed: Option<u32>,
}

impl LevelCheck {
    fn new(layout: &Layout, crcs: &[u32], mips: Range<u32>) -> Self {
        let start = layout.mips_bytes(mips.clone()).start;
        let spans = mips
            .rev()
            .filter_map(|mip| {
                let level = layout.level(mip)?;
                let from = level.offset - start;
                Some((from, from + level.size, crcs[mip as usize], mip))
            })
            .collect();
        Self {
            spans,
            at: 0,
            pos: 0,
            crc: Crc32c::new(),
            failed: None,
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "a part of a slice's length"
    )]
    fn feed(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let Some(&(start, end, want, mip)) = self.spans.get(self.at) else {
                return;
            };
            let len = bytes.len() as u64;
            if self.pos < start {
                let skip = (start - self.pos).min(len);
                bytes = &bytes[skip as usize..];
                self.pos += skip;
                continue;
            }
            let take = (end - self.pos).min(len);
            self.crc.update(&bytes[..take as usize]);
            bytes = &bytes[take as usize..];
            self.pos += take;
            if self.pos == end {
                if self.crc.finish() != want && self.failed.is_none() {
                    self.failed = Some(mip);
                }
                self.crc = Crc32c::new();
                self.at += 1;
            }
        }
    }

    fn result(&self) -> Result<(), FileError> {
        match self.failed {
            Some(mip) => Err(FileError::Checksum(Checked::Level(mip))),
            None => Ok(()),
        }
    }
}

fn mips_in(layout: &Layout, mips: &Range<u32>) -> Result<(), FileError> {
    if mips.start < mips.end && mips.end <= layout.mips() {
        Ok(())
    } else {
        Err(FileError::Layout(LayoutError::OutOfRange))
    }
}

/// A texture file opened from a reader: its header, table and metadata
/// read and checked, its data read on demand.
#[derive(Debug)]
pub struct TextureFile<R> {
    reader: R,
    /// Where the file starts in the reader.
    base: u64,
    layout: Layout,
    data_offset: u64,
    /// The levels' CRCs, if it has them.
    crcs: Option<Vec<u32>>,
    flags: FileFlags,
    metadata: Metadata,
    minor: u16,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "ranges inside the limits, which fit in memory"
)]
fn read_range<R: Read + Seek>(
    r: &mut R,
    base: u64,
    range: &Range<u64>,
) -> Result<Vec<u8>, FileError> {
    let mut bytes = vec![0; (range.end - range.start) as usize];
    r.seek(SeekFrom::Start(base + range.start))?;
    r.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn flags_of(bits: u32) -> FileFlags {
    FileFlags {
        premultiplied: bits & optional::PREMULTIPLIED != 0,
        coverage_mips: bits & optional::COVERAGE_MIPS != 0,
    }
}

impl<R: Read + Seek> TextureFile<R> {
    /// Opens the file starting at `reader`'s position: reads its header,
    /// level table and metadata, and checks them.
    ///
    /// # Errors
    ///
    /// [`FileError`]: what is wrong with the file, or reading it.
    pub fn open(mut reader: R, limits: &Limits) -> Result<Self, FileError> {
        let base = reader.stream_position()?;
        let end = reader.seek(SeekFrom::End(0))?;
        let file_len = end.checked_sub(base).ok_or(FileError::Truncated)?;
        reader.seek(SeekFrom::Start(base))?;
        let mut head = [0u8; HEADER];
        reader.read_exact(&mut head)?;
        let header = Header::decode(&head)?;
        let checked = header.check(limits, file_len)?;
        let table = read_range(&mut reader, base, &checked.table)?;
        let meta = read_range(&mut reader, base, &checked.meta)?;
        let mut c = Crc32c::new();
        c.update(&table);
        c.update(&meta);
        if c.finish() != header.table_crc {
            return Err(FileError::Checksum(Checked::Table));
        }
        let crcs = check_table(&checked.layout, &table)?;
        Ok(Self {
            reader,
            base,
            layout: checked.layout,
            data_offset: header.data_offset,
            crcs: (header.optional & optional::LEVEL_CRCS != 0).then_some(crcs),
            flags: flags_of(header.optional),
            metadata: Metadata::parse(&meta)?,
            minor: header.minor,
        })
    }

    #[must_use]
    pub const fn layout(&self) -> Layout {
        self.layout
    }

    #[must_use]
    pub const fn flags(&self) -> FileFlags {
        self.flags
    }

    #[must_use]
    pub const fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// The minor version it was written with.
    #[must_use]
    pub const fn minor_version(&self) -> u16 {
        self.minor
    }

    /// Whether its levels carry CRCs, checked as they are read.
    #[must_use]
    pub const fn has_level_crcs(&self) -> bool {
        self.crcs.is_some()
    }

    /// Reads mips `mips` (one run, [`Layout::mips_bytes`]) to `at` of
    /// `sink`, with one seek and one read; their texture copies are
    /// [`Layout::copies`]. On an error the sink's bytes are not the image.
    ///
    /// # Errors
    ///
    /// Mips past the image, reading, or a level's CRC.
    ///
    /// # Panics
    ///
    /// When the mips run past the sink.
    pub fn read_mips(
        &mut self,
        mips: Range<u32>,
        sink: &mut Sink<'_>,
        at: usize,
    ) -> Result<(), FileError> {
        mips_in(&self.layout, &mips)?;
        let run = self.layout.mips_bytes(mips.clone());
        let len = usize::try_from(run.end - run.start).map_err(|_| FileError::Limit("bytes"))?;
        self.reader
            .seek(SeekFrom::Start(self.base + self.data_offset + run.start))?;
        let mut check = self
            .crcs
            .as_ref()
            .map(|c| LevelCheck::new(&self.layout, c, mips));
        sink.read_from_with(at, len, &mut self.reader, |bytes| {
            if let Some(check) = &mut check {
                check.feed(bytes);
            }
        })?;
        check.map_or(Ok(()), |c| c.result())
    }

    /// Reads the box `region` (on whole blocks, as
    /// [`Layout::check_update`] takes it) to `at` of `sink`, tight: its
    /// rows of blocks one after another, a seek and a read each, as
    /// [`stage_rect`](super::upload::stage_rect) lays them out. Its bytes.
    /// A level's CRC covers all of the level, so a part isn't checked.
    ///
    /// # Errors
    ///
    /// The region outside the image or off the blocks, or reading.
    ///
    /// # Panics
    ///
    /// When the bytes run past the sink.
    pub fn read_rect(
        &mut self,
        region: Region,
        sink: &mut Sink<'_>,
        at: usize,
    ) -> Result<u64, FileError> {
        let bytes = self.layout.check_update(region)?;
        let sub = self
            .layout
            .subresource(region.mip, region.layer)
            .ok_or(FileError::Layout(LayoutError::OutOfRange))?;
        let block = self.layout.block();
        let (bx, by) = block.count(region.extent.width, region.extent.height);
        let row = u64::from(bx) * u64::from(block.bytes);
        let len = usize::try_from(row).map_err(|_| FileError::Limit("bytes"))?;
        let left = u64::from(region.x / block.width) * u64::from(block.bytes);
        let top = u64::from(region.y / block.height);
        let slice = sub.row_pitch * u64::from(sub.rows);
        let start = self.base + self.data_offset + sub.offset;
        let mut to = at;
        for z in region.z..region.z + region.extent.depth {
            for y in 0..u64::from(by) {
                let from = start + u64::from(z) * slice + (top + y) * sub.row_pitch + left;
                self.reader.seek(SeekFrom::Start(from))?;
                sink.read_from(to, len, &mut self.reader)?;
                to += len;
            }
        }
        Ok(bytes)
    }

    /// The whole image.
    ///
    /// # Errors
    ///
    /// As [`read_mips`](Self::read_mips).
    pub fn read_all(&mut self) -> Result<ImageBuf, FileError> {
        let mut buf = ImageBuf::zeroed(self.layout);
        let mips = self.layout.mips();
        self.read_mips(0..mips, &mut Sink::new(buf.bytes_mut()), 0)?;
        Ok(buf)
    }

    /// The reader back.
    pub fn into_inner(self) -> R {
        self.reader
    }
}

/// A texture file in memory (read whole, or mapped), checked as
/// [`TextureFile::open`] checks it; its image borrowed in place.
#[derive(Debug, Clone)]
pub struct FileView<'a> {
    image: ImageData<'a>,
    crcs: Option<Vec<u32>>,
    flags: FileFlags,
    metadata: Metadata,
}

impl<'a> FileView<'a> {
    /// Checks `bytes` as a texture file.
    ///
    /// # Errors
    ///
    /// As [`TextureFile::open`].
    #[expect(
        clippy::cast_possible_truncation,
        reason = "ranges checked against the slice's length"
    )]
    pub fn parse(bytes: &'a [u8], limits: &Limits) -> Result<Self, FileError> {
        let head: &[u8; HEADER] = bytes
            .get(..HEADER)
            .and_then(|h| h.try_into().ok())
            .ok_or(FileError::Truncated)?;
        let header = Header::decode(head)?;
        let checked = header.check(limits, bytes.len() as u64)?;
        let slice = |r: &Range<u64>| &bytes[r.start as usize..r.end as usize];
        let (table, meta) = (slice(&checked.table), slice(&checked.meta));
        let mut c = Crc32c::new();
        c.update(table);
        c.update(meta);
        if c.finish() != header.table_crc {
            return Err(FileError::Checksum(Checked::Table));
        }
        let crcs = check_table(&checked.layout, table)?;
        let data = header.data_offset..header.data_offset + header.data_len;
        Ok(Self {
            image: ImageData::new(checked.layout, slice(&data))?,
            crcs: (header.optional & optional::LEVEL_CRCS != 0).then_some(crcs),
            flags: flags_of(header.optional),
            metadata: Metadata::parse(meta)?,
        })
    }

    /// The image, in place.
    #[must_use]
    pub const fn image(&self) -> ImageData<'a> {
        self.image
    }

    #[must_use]
    pub const fn flags(&self) -> FileFlags {
        self.flags
    }

    #[must_use]
    pub const fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Checks the levels' CRCs: `false` for a file without them.
    ///
    /// # Errors
    ///
    /// [`FileError::Checksum`] for the first level that doesn't match.
    pub fn verify(&self) -> Result<bool, FileError> {
        let Some(crcs) = &self.crcs else {
            return Ok(false);
        };
        let layout = self.image.layout();
        let mut check = LevelCheck::new(&layout, crcs, 0..layout.mips());
        check.feed(self.image.bytes());
        check.result().map(|()| true)
    }
}

/// How [`write()`] writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct WriteOptions<'a> {
    /// A CRC per level, checked as it is read (one more pass to write).
    pub level_crcs: bool,
    pub flags: FileFlags,
    /// The data's alignment in the file, as a power of two from 4 to 16
    /// (12 for page-aligned data, to map).
    pub align_log2: u8,
    pub metadata: &'a [(&'a str, &'a [u8])],
}

impl Default for WriteOptions<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> WriteOptions<'a> {
    /// Level CRCs, no flags, data 16-aligned, no metadata.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            level_crcs: true,
            flags: FileFlags {
                premultiplied: false,
                coverage_mips: false,
            },
            align_log2: 4,
            metadata: &[],
        }
    }

    #[must_use]
    pub const fn level_crcs(mut self, on: bool) -> Self {
        self.level_crcs = on;
        self
    }

    #[must_use]
    pub const fn flags(mut self, flags: FileFlags) -> Self {
        self.flags = flags;
        self
    }

    #[must_use]
    pub const fn align_log2(mut self, align_log2: u8) -> Self {
        self.align_log2 = align_log2;
        self
    }

    #[must_use]
    pub const fn metadata(mut self, metadata: &'a [(&'a str, &'a [u8])]) -> Self {
        self.metadata = metadata;
        self
    }
}

/// Writes `image` as a texture file. Its bytes.
///
/// # Errors
///
/// Writing, a key longer than 65535 bytes or a value longer than 4 GiB,
/// an alignment outside 4 to 16.
#[expect(
    clippy::cast_possible_truncation,
    reason = "mips ≤ 32, the alignment checked"
)]
pub fn write<W: Write>(
    w: &mut W,
    image: &ImageData<'_>,
    options: &WriteOptions<'_>,
) -> Result<u64, FileError> {
    if !(4..=16).contains(&options.align_log2) {
        return Err(FileError::Invalid("data alignment"));
    }
    let layout = image.layout();
    let mut meta = Vec::new();
    for (key, value) in options.metadata {
        let key_len = u16::try_from(key.len()).map_err(|_| FileError::Limit("metadata"))?;
        let value_len = u32::try_from(value.len()).map_err(|_| FileError::Limit("metadata"))?;
        meta.extend_from_slice(&key_len.to_le_bytes());
        meta.extend_from_slice(&[0, 0]);
        meta.extend_from_slice(&value_len.to_le_bytes());
        meta.extend_from_slice(key.as_bytes());
        meta.extend_from_slice(value);
    }
    let mut table = Vec::with_capacity(layout.mips() as usize * ENTRY);
    for mip in 0..layout.mips() {
        let level = layout.level(mip).ok_or(FileError::Invalid("level"))?;
        let bytes = &image.bytes()[level.offset as usize..(level.offset + level.size) as usize];
        let level_crc = if options.level_crcs { crc(bytes) } else { 0 };
        table.extend_from_slice(&level.offset.to_le_bytes());
        table.extend_from_slice(&level.size.to_le_bytes());
        table.extend_from_slice(&level.layer_stride.to_le_bytes());
        table.extend_from_slice(&level_crc.to_le_bytes());
        table.extend_from_slice(&[0; 4]);
    }
    let mut c = Crc32c::new();
    c.update(&table);
    c.update(&meta);
    let meta_offset = (HEADER + table.len()) as u64;
    let meta_end = meta_offset + meta.len() as u64;
    let data_offset = meta_end.next_multiple_of(1 << options.align_log2);
    let mut optional = 0;
    if options.level_crcs {
        optional |= optional::LEVEL_CRCS;
    }
    if options.flags.premultiplied {
        optional |= optional::PREMULTIPLIED;
    }
    if options.flags.coverage_mips {
        optional |= optional::COVERAGE_MIPS;
    }
    let e = layout.extent();
    let header = Header {
        minor: VERSION.1,
        size: HEADER as u32,
        format: layout.format().vk_code(),
        dimension: match layout.dimension() {
            Dimension::D2 => 0,
            Dimension::D2Array => 1,
            Dimension::D3 => 2,
            Dimension::Cube => 3,
        },
        align_log2: options.align_log2,
        width: e.width,
        height: e.height,
        depth: e.depth,
        mips: layout.mips(),
        layers: layout.layers(),
        required: 0,
        optional,
        levels: layout.mips(),
        meta_offset,
        meta_len: meta.len() as u64,
        data_offset,
        data_len: layout.size(),
        table_crc: c.finish(),
    };
    w.write_all(&header.encode())?;
    w.write_all(&table)?;
    w.write_all(&meta)?;
    io::copy(&mut io::repeat(0).take(data_offset - meta_end), w)?;
    w.write_all(image.bytes())?;
    Ok(data_offset + layout.size())
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "test bytes and offsets of small files"
)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::desc::{BlockFormat, Format};

    fn sample() -> ImageBuf {
        let layout = Layout::new(
            Format::Rgba8Unorm,
            Extent::new(13, 7),
            4,
            3,
            Dimension::D2Array,
        )
        .unwrap();
        let mut buf = ImageBuf::zeroed(layout);
        for (i, b) in buf.bytes_mut().iter_mut().enumerate() {
            *b = (i * 37 % 253) as u8;
        }
        buf
    }

    fn written(buf: &ImageBuf, options: &WriteOptions<'_>) -> Vec<u8> {
        let mut out = Vec::new();
        let n = write(&mut out, &buf.data(), options).unwrap();
        assert_eq!(n, out.len() as u64);
        out
    }

    #[test]
    fn round_trips() {
        let buf = sample();
        let meta: &[(&str, &[u8])] = &[("source", b"test.png"), ("", b"")];
        let flags = FileFlags {
            premultiplied: true,
            coverage_mips: false,
        };
        let bytes = written(
            &buf,
            &WriteOptions::new()
                .metadata(meta)
                .flags(flags)
                .align_log2(12),
        );
        let mut file = TextureFile::open(Cursor::new(&bytes), &Limits::DEFAULT).unwrap();
        assert_eq!(file.layout(), buf.layout());
        assert_eq!(file.flags(), flags);
        assert!(file.has_level_crcs());
        assert_eq!(file.metadata().get("source"), Some(&b"test.png"[..]));
        assert_eq!(file.metadata().iter().count(), 2);
        assert_eq!(file.read_all().unwrap(), buf);
        // The top mips alone, into the middle of a sink.
        let run = buf.layout().mips_bytes(0..2);
        let mut staging = vec![0u8; 64 + (run.end - run.start) as usize];
        file.read_mips(0..2, &mut Sink::new(&mut staging), 64)
            .unwrap();
        assert_eq!(&staging[64..], buf.data().mips(0..2));
        let view = FileView::parse(&bytes, &Limits::DEFAULT).unwrap();
        assert_eq!(view.image(), buf.data());
        assert!(view.verify().unwrap());
        assert_eq!(
            view.image().bytes().as_ptr() as usize % 4096,
            bytes.as_ptr() as usize % 4096
        );
        // Embedded after other bytes, without level CRCs.
        let plain = written(&buf, &WriteOptions::new().level_crcs(false));
        let mut pack = vec![0xAB; 100];
        pack.extend_from_slice(&plain);
        let mut cursor = Cursor::new(&pack);
        cursor.set_position(100);
        let mut file = TextureFile::open(cursor, &Limits::DEFAULT).unwrap();
        assert!(!file.has_level_crcs());
        assert_eq!(file.read_all().unwrap(), buf);
        assert!(
            !FileView::parse(&plain, &Limits::DEFAULT)
                .unwrap()
                .verify()
                .unwrap()
        );
    }

    #[test]
    fn compressed_and_cube() {
        let layout = Layout::new(
            BlockFormat::Bc7Srgb,
            Extent::new(20, 20),
            3,
            6,
            Dimension::Cube,
        )
        .unwrap();
        let mut buf = ImageBuf::zeroed(layout);
        buf.bytes_mut()
            .iter_mut()
            .enumerate()
            .for_each(|(i, b)| *b = i as u8);
        let bytes = written(&buf, &WriteOptions::new());
        let mut file = TextureFile::open(Cursor::new(&bytes), &Limits::DEFAULT).unwrap();
        assert_eq!(
            file.layout().format(),
            PixelFormat::Block(BlockFormat::Bc7Srgb)
        );
        assert_eq!(file.read_all().unwrap(), buf);
    }

    #[test]
    fn every_flipped_byte_is_caught() {
        let buf = sample();
        let bytes = written(&buf, &WriteOptions::new().metadata(&[("k", b"v")]));
        let layout = buf.layout();
        let data_offset = u64_at(&bytes, 72) as usize;
        let meta_end = (u64_at(&bytes, 56) + u64_at(&bytes, 64)) as usize;
        // Padding before the data and between levels is covered by
        // nothing, and changes nothing (padding between a level's layers
        // is in its CRC).
        let unread = |i: usize| {
            (meta_end..data_offset).contains(&i)
                || i >= data_offset
                    && (0..layout.mips()).all(|m| {
                        let l = layout.level(m).unwrap();
                        !(l.offset..l.offset + l.size).contains(&((i - data_offset) as u64))
                    })
        };
        let mut unread_count = 0;
        for i in 0..bytes.len() {
            let mut bad = bytes.clone();
            bad[i] ^= 0x10;
            let opened = TextureFile::open(Cursor::new(&bad), &Limits::DEFAULT)
                .and_then(|mut f| f.read_all());
            if unread(i) {
                unread_count += 1;
                assert!(opened.is_ok());
                continue;
            }
            // Padding between subresources is in the level CRCs.
            assert!(opened.is_err(), "byte {i} flipped unnoticed");
            assert!(
                FileView::parse(&bad, &Limits::DEFAULT)
                    .and_then(|v| v.verify())
                    .is_err(),
                "byte {i}"
            );
        }
        assert!(
            unread_count < bytes.len() / 10,
            "{unread_count} unread bytes"
        );
    }

    #[test]
    fn every_cut_is_caught() {
        let bytes = written(&sample(), &WriteOptions::new());
        for len in 0..bytes.len() {
            let cut = &bytes[..len];
            assert!(
                matches!(
                    TextureFile::open(Cursor::new(cut), &Limits::DEFAULT)
                        .and_then(|mut f| f.read_all()),
                    Err(FileError::Truncated)
                ),
                "{len}"
            );
            assert!(FileView::parse(cut, &Limits::DEFAULT).is_err());
        }
    }

    #[test]
    fn limits_come_before_allocations() {
        let bytes = written(
            &sample(),
            &WriteOptions::new().metadata(&[("k", &[0; 100])]),
        );
        let small = |side, layers, bytes, meta| Limits::new(side, layers, bytes, meta);
        let open = |l: Limits| TextureFile::open(Cursor::new(&bytes), &l).err();
        assert!(matches!(
            open(small(12, 8, 1 << 20, 1024)),
            Some(FileError::Limit("sides"))
        ));
        assert!(matches!(
            open(small(16, 2, 1 << 20, 1024)),
            Some(FileError::Limit("layers"))
        ));
        assert!(matches!(
            open(small(16, 8, 100, 1024)),
            Some(FileError::Limit("bytes"))
        ));
        assert!(matches!(
            open(small(16, 8, 1 << 20, 50)),
            Some(FileError::Limit("metadata"))
        ));
        assert!(open(small(16, 8, 1 << 20, 1024)).is_none());
        // A header that asks for 16384² × 2048 with a valid CRC: refused
        // by the limits, nothing allocated.
        let mut huge = bytes[..HEADER].to_vec();
        huge[24..28].copy_from_slice(&16384u32.to_le_bytes());
        huge[28..32].copy_from_slice(&16384u32.to_le_bytes());
        huge[40..44].copy_from_slice(&2048u32.to_le_bytes());
        let c = crc(&huge[..92]);
        huge[92..].copy_from_slice(&c.to_le_bytes());
        assert!(matches!(
            TextureFile::open(Cursor::new(&huge), &Limits::DEFAULT).err(),
            Some(FileError::Invalid("data length"))
        ));
    }

    #[test]
    fn headers_that_lie() {
        let bytes = written(&sample(), &WriteOptions::new());
        let edit = |at: usize, v: &[u8]| {
            let mut b = bytes.clone();
            b[at..at + v.len()].copy_from_slice(v);
            let c = crc(&b[..92]);
            b[92..96].copy_from_slice(&c.to_le_bytes());
            TextureFile::open(Cursor::new(b), &Limits::DEFAULT).err()
        };
        assert!(matches!(edit(0, b"\x89MJXU"), Some(FileError::Magic)));
        assert!(matches!(
            edit(8, &2u16.to_le_bytes()),
            Some(FileError::Version { major: 2, .. })
        ));
        assert!(
            edit(10, &7u16.to_le_bytes()).is_none(),
            "a newer minor is read"
        );
        assert!(matches!(
            edit(16, &999u32.to_le_bytes()),
            Some(FileError::Format(999))
        ));
        assert!(matches!(
            edit(44, &1u32.to_le_bytes()),
            Some(FileError::Flags(1))
        ));
        assert!(
            edit(48, &(1u32 | 1 << 20).to_le_bytes()).is_none(),
            "unknown optional flags"
        );
        assert!(matches!(
            edit(20, &[9]),
            Some(FileError::Invalid("dimension"))
        ));
        assert!(matches!(
            edit(21, &[3]),
            Some(FileError::Invalid("data alignment"))
        ));
        assert!(matches!(
            edit(36, &5u32.to_le_bytes()),
            Some(FileError::Layout(LayoutError::TooManyMips))
        ));
        assert!(matches!(
            edit(52, &3u32.to_le_bytes()),
            Some(FileError::Invalid("level count"))
        ));
        assert!(matches!(
            edit(72, &u64::MAX.to_le_bytes()),
            Some(FileError::Invalid("data offset"))
        ));
        assert!(matches!(
            edit(56, &10u64.to_le_bytes()),
            Some(FileError::Invalid("metadata offset"))
        ));
        assert!(matches!(
            edit(12, &50u32.to_le_bytes()),
            Some(FileError::Invalid("header size"))
        ));
    }

    #[test]
    fn random_mutations_never_panic() {
        let bytes = written(&sample(), &WriteOptions::new().metadata(&[("a", b"bc")]));
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..10_000 {
            let mut bad = bytes.clone();
            for _ in 0..=next() % 4 {
                let i = (next() % bad.len() as u64) as usize;
                bad[i] = next() as u8;
            }
            // Fix the header CRC half the time, to get past it.
            if next() % 2 == 0 {
                let c = crc(&bad[..92]);
                bad[92..96].copy_from_slice(&c.to_le_bytes());
            }
            if next() % 4 == 0 {
                bad.truncate((next() % bad.len() as u64) as usize);
            }
            let _ = TextureFile::open(Cursor::new(&bad), &Limits::DEFAULT)
                .and_then(|mut f| f.read_all());
            let _ = FileView::parse(&bad, &Limits::DEFAULT).and_then(|v| v.verify());
        }
    }

    #[test]
    fn mips_past_the_image_are_refused() {
        let bytes = written(&sample(), &WriteOptions::new());
        let mut file = TextureFile::open(Cursor::new(&bytes), &Limits::DEFAULT).unwrap();
        let mut mem = vec![0u8; 1 << 12];
        assert!(matches!(
            file.read_mips(2..5, &mut Sink::new(&mut mem), 0),
            Err(FileError::Layout(LayoutError::OutOfRange))
        ));
        assert!(matches!(
            file.read_mips(1..1, &mut Sink::new(&mut mem), 0),
            Err(FileError::Layout(LayoutError::OutOfRange))
        ));
    }

    #[test]
    fn boxes_read_as_the_image_gives_them() {
        let bc = Layout::new(
            BlockFormat::Bc1RgbaUnorm,
            Extent::new(30, 22),
            3,
            2,
            Dimension::D2Array,
        )
        .unwrap();
        let mut bc_buf = ImageBuf::zeroed(bc);
        for (i, b) in bc_buf.bytes_mut().iter_mut().enumerate() {
            *b = (i * 11 % 241) as u8;
        }
        let deep = Layout::new(
            Format::Rgb8Unorm,
            Extent {
                width: 9,
                height: 5,
                depth: 4,
            },
            2,
            1,
            Dimension::D3,
        )
        .unwrap();
        let mut deep_buf = ImageBuf::zeroed(deep);
        for (i, b) in deep_buf.bytes_mut().iter_mut().enumerate() {
            *b = (i * 7 % 239) as u8;
        }
        let r = |mip, layer, x, y, z, w, h, d| Region {
            mip,
            layer,
            x,
            y,
            z,
            extent: Extent {
                width: w,
                height: h,
                depth: d,
            },
        };
        let cases = [
            (sample(), r(0, 1, 3, 2, 0, 7, 4, 1)),
            (sample(), r(2, 2, 0, 0, 0, 3, 1, 1)),
            (bc_buf, r(0, 1, 8, 4, 0, 22, 18, 1)),
            (deep_buf, r(0, 0, 2, 1, 1, 5, 3, 2)),
        ];
        for (buf, region) in cases {
            let bytes = written(&buf, &WriteOptions::new());
            let mut file = TextureFile::open(Cursor::new(bytes), &Limits::DEFAULT).unwrap();
            let want_len = buf.layout().check_update(region).unwrap() as usize;
            let mut want = vec![0; want_len];
            let block = buf.layout().block();
            let pitch = block.count(region.extent.width, 1).0 as usize * block.bytes as usize;
            buf.data().read_rect(region, &mut want, pitch).unwrap();
            let mut got = vec![0; want_len + 4];
            let n = file.read_rect(region, &mut Sink::new(&mut got), 4).unwrap();
            assert_eq!(n as usize, want_len);
            assert_eq!(&got[4..], &want[..], "{region:?}");
        }
        let mut file = TextureFile::open(
            Cursor::new(written(&sample(), &WriteOptions::new())),
            &Limits::DEFAULT,
        )
        .unwrap();
        let mut mem = vec![0; 64];
        assert!(matches!(
            file.read_rect(r(0, 3, 0, 0, 0, 1, 1, 1), &mut Sink::new(&mut mem), 0),
            Err(FileError::Layout(LayoutError::OutOfRange))
        ));
    }
}
