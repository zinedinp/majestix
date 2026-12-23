//! The compositor's colour description of an output, as Wayland's
//! `wp_color_management_v1` gives it (`wp_image_description_info_v1`),
//! decoded from the protocol's integer units.

use keinbonus::cicp::ColourPrimaries;
use keinbonus::hdr::formats::MasteringDisplay;
use keinbonus::primaries::{Chromaticities, D65, xy};

/// How the compositor shows an output.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompositorColor {
    /// The output's transfer function.
    pub transfer: Option<Transfer>,
    /// The output's encoding primaries.
    pub primaries: Option<Chromaticities>,
    /// The encoding's black and peak, cd/m².
    pub luminance: Option<(f64, f64)>,
    /// Where the compositor puts SDR white, cd/m².
    pub reference_white: Option<f64>,
    /// The volume the compositor maps to (the display's own), with the
    /// encoding's where the compositor names none.
    pub target: Option<MasteringDisplay>,
    pub max_cll: Option<f64>,
    pub max_fall: Option<f64>,
    /// The transfer functions clients may hand the compositor.
    pub supported: Vec<Transfer>,
}

/// `wp_color_manager_v1.transfer_function`, or a power curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Transfer {
    Bt1886,
    Gamma22,
    Gamma28,
    St240,
    ExtLinear,
    Log100,
    Log316,
    Xvycc,
    Srgb,
    ExtSrgb,
    Pq,
    St428,
    Hlg,
    CompoundPower24,
    /// A pure power curve, exponent × 10 000 (`tf_power`).
    Power(u32),
    /// A named one newer than this crate.
    Unknown(u32),
}

impl Transfer {
    /// From the protocol's enum value.
    #[must_use]
    pub const fn named(value: u32) -> Self {
        match value {
            1 => Self::Bt1886,
            2 => Self::Gamma22,
            3 => Self::Gamma28,
            4 => Self::St240,
            5 => Self::ExtLinear,
            6 => Self::Log100,
            7 => Self::Log316,
            8 => Self::Xvycc,
            9 => Self::Srgb,
            10 => Self::ExtSrgb,
            11 => Self::Pq,
            12 => Self::St428,
            13 => Self::Hlg,
            14 => Self::CompoundPower24,
            v => Self::Unknown(v),
        }
    }

    /// Whether it carries light above SDR white.
    #[must_use]
    pub const fn is_hdr(self) -> bool {
        matches!(self, Self::Pq | Self::Hlg | Self::ExtLinear | Self::ExtSrgb)
    }

    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::Bt1886 => "BT.1886".to_owned(),
            Self::Gamma22 => "gamma 2.2".to_owned(),
            Self::Gamma28 => "gamma 2.8".to_owned(),
            Self::St240 => "ST 240".to_owned(),
            Self::ExtLinear => "linear (extended)".to_owned(),
            Self::Log100 => "log 100".to_owned(),
            Self::Log316 => "log 316".to_owned(),
            Self::Xvycc => "xvYCC".to_owned(),
            Self::Srgb => "sRGB".to_owned(),
            Self::ExtSrgb => "sRGB (extended)".to_owned(),
            Self::Pq => "PQ".to_owned(),
            Self::St428 => "ST 428".to_owned(),
            Self::Hlg => "HLG".to_owned(),
            Self::CompoundPower24 => "power 2.4 (compound)".to_owned(),
            Self::Power(e) => format!("power {:.2}", f64::from(e) / 10_000.0),
            Self::Unknown(v) => format!("transfer {v}"),
        }
    }
}

/// `wp_color_manager_v1.primaries`' chromaticities.
#[must_use]
pub fn named_primaries(value: u32) -> Option<Chromaticities> {
    let cicp = match value {
        1 => ColourPrimaries::Bt709,
        2 => ColourPrimaries::Bt470M,
        3 => ColourPrimaries::Bt470Bg,
        4 => ColourPrimaries::Bt601,
        5 => ColourPrimaries::Film,
        6 => ColourPrimaries::Bt2020,
        7 => ColourPrimaries::Smpte428,
        8 => ColourPrimaries::Smpte431,
        9 => ColourPrimaries::Smpte432,
        // Adobe RGB (1998), which H.273 has no code for.
        10 => {
            return Some(Chromaticities {
                red: xy(0.64, 0.33),
                green: xy(0.21, 0.71),
                blue: xy(0.15, 0.06),
                white: D65,
            });
        }
        _ => return None,
    };
    cicp.chromaticities().ok()
}

/// The protocol's primaries (`r_x … w_y`, × 1 000 000).
#[must_use]
pub fn primaries(raw: [i32; 8]) -> Chromaticities {
    let p = |i: usize| xy(f64::from(raw[i]) / 1e6, f64::from(raw[i + 1]) / 1e6);
    Chromaticities {
        red: p(0),
        green: p(2),
        blue: p(4),
        white: p(6),
    }
}

/// What `wp_image_description_info_v1` sent, before [`finish`](Self::finish).
#[derive(Debug, Clone, Default)]
pub struct Collect {
    pub color: CompositorColor,
    /// `target_primaries`.
    pub target_primaries: Option<Chromaticities>,
    /// `target_luminance`: black and peak, cd/m².
    pub target_luminance: Option<(f64, f64)>,
}

impl Collect {
    /// `luminances`: black in 0.0001 cd/m², peak and white in cd/m².
    pub fn luminances(&mut self, min: u32, max: u32, reference: u32) {
        self.color.luminance = Some((f64::from(min) / 10_000.0, f64::from(max)));
        self.color.reference_white = Some(f64::from(reference));
    }

    /// `target_luminance`: black in 0.0001 cd/m², peak in cd/m².
    pub fn target_luminance(&mut self, min: u32, max: u32) {
        self.target_luminance = Some((f64::from(min) / 10_000.0, f64::from(max)));
    }

    /// `max_cll` or `max_fall`; 0 means unknown.
    #[must_use]
    pub fn level(value: u32) -> Option<f64> {
        (value > 0).then(|| f64::from(value))
    }

    /// The description, the target volume filled in from the encoding's
    /// as the protocol says to.
    #[must_use]
    pub fn finish(mut self) -> CompositorColor {
        let primaries = self.target_primaries.or(self.color.primaries);
        let luminance = self.target_luminance.or(self.color.luminance);
        self.color.target =
            primaries
                .zip(luminance)
                .map(|(primaries, (min, max))| MasteringDisplay {
                    primaries,
                    max_luminance: max,
                    min_luminance: min,
                });
        self.color
    }
}

impl CompositorColor {
    /// One line for the log and the HDR screen.
    #[must_use]
    pub fn line(&self) -> String {
        let nits = |v: Option<f64>| v.map_or("?".to_owned(), |v| format!("{v:.0}"));
        format!(
            "compositor: {}, white {} cd/m2, target peak {} black {}, max cll {} fall {}, takes {}",
            self.transfer.map_or("?".to_owned(), Transfer::label),
            nits(self.reference_white),
            nits(self.target.map(|t| t.max_luminance)),
            self.target
                .map_or("?".to_owned(), |t| format!("{:.4}", t.min_luminance)),
            nits(self.max_cll),
            nits(self.max_fall),
            if self.supported.is_empty() {
                "nothing named".to_owned()
            } else {
                self.supported
                    .iter()
                    .map(|t| t.label())
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pq_output_takes_its_target_from_the_display() {
        let mut c = Collect::default();
        c.color.transfer = Some(Transfer::named(11));
        c.color.primaries = named_primaries(6);
        c.luminances(50, 10_000, 203);
        c.target_luminance(1, 650);
        c.color.max_cll = Collect::level(0);
        let color = c.finish();
        assert_eq!(color.transfer, Some(Transfer::Pq));
        assert!(color.transfer.is_some_and(Transfer::is_hdr));
        assert_eq!(color.reference_white, Some(203.0));
        let target = color.target.expect("filled in");
        assert_eq!(
            (target.max_luminance, target.min_luminance),
            (650.0, 0.0001)
        );
        assert!((target.primaries.red.x - 0.708).abs() < 1e-12);
        assert_eq!(color.max_cll, None);
    }

    #[test]
    fn raw_primaries_are_millionths_and_srgb_stays_sdr() {
        let p = primaries([
            640_000, 330_000, 300_000, 600_000, 150_000, 60_000, 312_700, 329_000,
        ]);
        assert_eq!(Some(p), named_primaries(1));
        assert!(!Transfer::Srgb.is_hdr());
        assert_eq!(Transfer::Power(22_000).label(), "power 2.20");
        let mut c = Collect::default();
        c.luminances(2000, 80, 80);
        assert_eq!(c.finish().target, None, "no primaries, no volume");
    }
}
