//! EDID base-block parsing and the LVDS panel-mode contract (issue #5).
//!
//! The panel mode the LVDS port programs is *derived*: the Intel Mobile 945
//! Express datasheet §10.5.4.2 says the LVDS pipe "is programmed with the
//! panel timing parameters that are determined by installed panel
//! specifications or read from an onboard EDID ROM", and §10.5.4.2.2 caps
//! each LVDS channel's transmit clock at 25–112 MHz ("The maximum pixel
//! rate is increased to 224 MP/s" in dual-channel mode). This module parses
//! the EDID 1.x base block (header, checksum, version, digital flag, first
//! detailed timing descriptor) into that panel-mode contract — timing, sync
//! polarity, preferred/native status and the single/dual-channel choice —
//! and refuses modes whose pixel rate exceeds the channel's datasheet
//! limit.
//!
//! No target EDID blob lives here: the MacBook2,1 panel descriptor is only
//! pinned after a real hardware readback (reemplazo#28). All test EDID
//! blocks in this file are hand-built synthetic fixtures, not captures.
//!
//! Layout and semantics follow the VESA EDID 1.4 detailed-timing
//! descriptor, cross-referenced against the Linux v2.6.39 parser
//! (`include/drm/drm_edid.h` struct lines 63-80/168-206, `drm_edid.c`
//! `drm_edid_block_valid` lines 146-172 and `drm_mode_detailed`
//! lines 826-885).

use crate::Mode;
use crate::{LVDS_DUAL_CHANNEL_MAX_DOT_KHZ, LVDS_SINGLE_CHANNEL_MAX_DOT_KHZ};

/// EDID 1.x base block length in bytes.
pub const EDID_BLOCK_LEN: usize = 128;

/// The mandatory 8-byte base-block header (EDID 1.4 §3.8.1; the v2.6.39
/// `drm_edid.c` block validator checks exactly these bytes).
const EDID_HEADER: [u8; 8] = [0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00];

/// Sync polarity of one sync signal, as declared by a detailed timing
/// descriptor (`DRM_EDID_PT_HSYNC_POSITIVE`/`DRM_EDID_PT_VSYNC_POSITIVE`,
/// v2.6.39 `drm_edid.h` lines 56-57).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncPolarity {
    Negative,
    Positive,
}

/// The sync polarities an LVDS panel mode programs into the LVDS register's
/// `LVDS_HSYNC_POLARITY` / `LVDS_VSYNC_POLARITY` bits (i915_reg.h lines
/// 1453-1454; Linux v2.6.39 `intel_display.c` line 4543 starts `lvds_sync`
/// at zero, lines 5005-5008 set a bit only for a negative-sync flag and
/// lines 5009-5020 always reconcile the live register against the derived
/// value — the port polarity is the adjusted mode's, never the firmware's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PanelSync {
    pub h: SyncPolarity,
    pub v: SyncPolarity,
}

/// LVDS channel mode (945 datasheet §10.5.4.2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LvdsChannel {
    /// One LVDS channel: pixel rate up to 112 MHz (per-channel transmit
    /// clock 25–112 MHz, datasheet §10.5.4.2.2).
    Single,
    /// Both channels, even/odd pixels: pixel rate up to 224 MHz (datasheet
    /// §10.5.4.2.2).
    Dual,
}

impl LvdsChannel {
    /// The datasheet pixel-rate ceiling for this channel mode.
    pub const fn max_dot_khz(self) -> u32 {
        match self {
            Self::Single => LVDS_SINGLE_CHANNEL_MAX_DOT_KHZ,
            Self::Dual => LVDS_DUAL_CHANNEL_MAX_DOT_KHZ,
        }
    }
}

/// Choose the LVDS channel mode for a pixel rate.
///
/// Mirrors the crate's own PLL rule ([`crate::solve_pll`]: LVDS p2 is 14 up
/// to 112 MHz, else 7): at or below 112 MHz a single channel suffices,
/// above it dual channel is required, and beyond the dual-channel ceiling
/// there is no legal choice (`None`).
pub const fn channel_for_dot_khz(dot_khz: u32) -> Option<LvdsChannel> {
    if dot_khz <= LVDS_SINGLE_CHANNEL_MAX_DOT_KHZ {
        Some(LvdsChannel::Single)
    } else if dot_khz <= LVDS_DUAL_CHANNEL_MAX_DOT_KHZ {
        Some(LvdsChannel::Dual)
    } else {
        None
    }
}

/// The panel-mode metadata contract (issue #5): timing, sync polarity,
/// preferred/native status and the LVDS channel choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PanelMode {
    /// The panel timing line, sync polarity included (`Mode::sync`).
    pub timing: Mode,
    /// Sync polarity to program into the LVDS port. Mirrors `timing.sync`
    /// (both come from the same decoded descriptor value).
    pub sync: PanelSync,
    /// `true` when this is the panel's preferred/native mode.
    pub preferred: bool,
    /// The LVDS channel mode this timing's pixel rate requires.
    pub channel: LvdsChannel,
}

/// Typed refusal for a panel mode outside the panel/datasheet limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelModeError {
    /// The pixel rate exceeds the channel mode's datasheet ceiling
    /// (945 datasheet §10.5.4.2.2: 112 MHz single, 224 MHz dual).
    PixelRateTooHigh {
        channel: LvdsChannel,
        dot_khz: u32,
        limit_khz: u32,
    },
}

impl PanelMode {
    /// Refuse a mode whose pixel rate/channel choice exceeds the datasheet
    /// limits (issue #5).
    pub fn validate(&self) -> Result<(), PanelModeError> {
        let limit = self.channel.max_dot_khz();
        if self.timing.dot_khz > limit {
            return Err(PanelModeError::PixelRateTooHigh {
                channel: self.channel,
                dot_khz: self.timing.dot_khz,
                limit_khz: limit,
            });
        }
        Ok(())
    }
}

/// EDID parse failures, all fail-closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdidError {
    /// The input is not exactly one base block of [`EDID_BLOCK_LEN`] bytes.
    InvalidLength { len: usize },
    /// The 8-byte header is not `00 FF FF FF FF FF FF 00`.
    InvalidHeader,
    /// The block's byte sum mod 256 is not zero (`drm_edid.c` lines
    /// 157-164).
    InvalidChecksum { remainder: u8 },
    /// The EDID major version is not 1 (`drm_edid.c` lines 170-172).
    UnsupportedVersion { version: u8 },
    /// No detailed-timing descriptor with a non-zero pixel clock exists in
    /// the descriptor pool (all four slots carry non-pixel/tag
    /// descriptors, which `do_detailed_mode` skips).
    NoDetailedTiming,
    /// The first timing descriptor declares stereo (`DRM_EDID_PT_STEREO`);
    /// the Linux parser refuses stereo modes too (`drm_mode_detailed`
    /// lines 840-843).
    StereoTiming,
    /// The first timing descriptor declares interlace
    /// (`DRM_EDID_PT_INTERLACED`); this crate's pipe encoding is
    /// progressive-only, so an interlaced panel timing is out of contract.
    InterlacedTiming,
}

/// The first detailed timing descriptor of a base block, decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetailedTiming {
    /// The timing line derived from the descriptor, sync polarity included
    /// (`Mode::sync` — the field the modeset's LVDS polarity derivation
    /// reads).
    pub timing: Mode,
    /// Sync polarity from the descriptor's `misc` byte. Mirrors
    /// `timing.sync` (both are set from the same decoded value).
    pub sync: PanelSync,
    /// Horizontal/vertical borders (descriptor bytes 15/16), reported for
    /// completeness — the Linux parser reads them but does not fold them
    /// into the totals.
    pub hborder: u32,
    pub vborder: u32,
}

/// The parsed EDID 1.x base block (fields relevant to an LVDS panel).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdidBase {
    /// Video-input-definition bit 7 (`DRM_EDID_INPUT_DIGITAL`,
    /// `drm_edid.h` line 158): an LVDS panel must be digital.
    pub digital: bool,
    /// The first detailed timing descriptor with a non-zero pixel clock.
    pub detailed: DetailedTiming,
    /// `true` when that descriptor is the preferred/native timing: EDID
    /// 1.4 (revision > 3) marks the first detailed timing preferred
    /// unconditionally; earlier revisions require the feature-support bit
    /// (`DRM_EDID_FEATURE_PREFERRED_TIMING`, `drm_edid.h` line 161;
    /// `drm_edid.c` `add_detailed_modes` lines 1283-1285).
    pub preferred: bool,
}

impl EdidBase {
    /// Derive the panel mode this EDID describes: the channel mode is
    /// chosen by the datasheet pixel-rate rule, and a rate beyond the
    /// dual-channel ceiling is refused.
    pub fn panel_mode(&self) -> Result<PanelMode, PanelModeError> {
        let dot_khz = self.detailed.timing.dot_khz;
        let channel = channel_for_dot_khz(dot_khz).ok_or(PanelModeError::PixelRateTooHigh {
            channel: LvdsChannel::Dual,
            dot_khz,
            limit_khz: LVDS_DUAL_CHANNEL_MAX_DOT_KHZ,
        })?;
        Ok(PanelMode {
            timing: self.detailed.timing,
            sync: self.detailed.timing.sync,
            preferred: self.preferred,
            channel,
        })
    }
}

/// Parse one EDID 1.x base block.
///
/// `data` must be exactly [`EDID_BLOCK_LEN`] bytes (one base block;
/// extension blocks are not parsed here). Validation order: length →
/// header → checksum → version, then the first pixel-timing descriptor is
/// decoded — every step fails closed.
pub fn parse_base_block(data: &[u8]) -> Result<EdidBase, EdidError> {
    if data.len() != EDID_BLOCK_LEN {
        return Err(EdidError::InvalidLength { len: data.len() });
    }
    if data[..8] != EDID_HEADER {
        return Err(EdidError::InvalidHeader);
    }
    let remainder = data.iter().fold(0u8, |acc, b| acc.wrapping_add(*b));
    if remainder != 0 {
        return Err(EdidError::InvalidChecksum { remainder });
    }
    if data[0x12] != 1 {
        return Err(EdidError::UnsupportedVersion {
            version: data[0x12],
        });
    }
    let digital = data[0x14] & 0x80 != 0;
    // Four 18-byte detailed timing descriptors at offset 54 (bytes
    // 54..108, `detailed_timings[4]` in the v2.6.39 struct). The first
    // slot carrying a non-zero pixel clock is a pixel-timing descriptor;
    // slots with a zero clock are tag descriptors (monitor name, range
    // limits, ...) and are skipped, exactly like Linux's
    // `do_detailed_mode`.
    for slot in 0..4 {
        let off = 54 + slot * 18;
        let d: &[u8; 18] = data[off..off + 18]
            .try_into()
            .expect("descriptor slice is 18 bytes");
        let pixel_clock_units = u16::from(d[0]) | (u16::from(d[1]) << 8);
        if pixel_clock_units == 0 {
            continue;
        }
        let detailed = decode_dtd(d)?;
        // Preferred/native status: Linux's add_detailed_modes (lines
        // 1283-1285) keeps the first detailed timing preferred only when
        // version_greater(edid, 1, 3) — i.e. revision > 3 — and otherwise
        // gates it on the feature-support bit 1
        // (DRM_EDID_FEATURE_PREFERRED_TIMING).
        let preferred = if data[0x13] > 3 {
            true
        } else {
            data[0x18] & 0x02 != 0
        };
        return Ok(EdidBase {
            digital,
            detailed,
            preferred,
        });
    }
    Err(EdidError::NoDetailedTiming)
}

/// Decode one 18-byte detailed-timing (pixel) descriptor.
///
/// Byte layout and decode per the VESA EDID detailed timing descriptor as
/// parsed by Linux v2.6.39 `drm_mode_detailed` (`drm_edid.h`
/// `detailed_pixel_timing` lines 63-80):
///
/// - d[0..2]: pixel clock, little-endian, in 10 kHz units;
/// - d[2]/d[3]/d[4]: hactive lo / hblank lo / high nibbles
///   (hactive[11:8] in 7:4, hblank[11:8] in 3:0);
/// - d[5]/d[6]/d[7]: vactive lo / vblank lo / high nibbles;
/// - d[8]: hsync offset (front porch) lo; d[9]: hsync width lo;
/// - d[10]: vsync offset 7:4 / vsync width 3:0;
/// - d[11]: 10-bit extensions (hsync offset 9:8 in 7:6, hsync width 9:8 in
///   5:4, vsync offset 9:8 in 3:2, vsync width 9:8 in 1:0);
/// - d[15]/d[16]: h/v border; d[17]: misc (polarity/stereo/interlace).
fn decode_dtd(d: &[u8; 18]) -> Result<DetailedTiming, EdidError> {
    let misc = d[17];
    if misc & 0x20 != 0 {
        return Err(EdidError::StereoTiming);
    }
    if misc & 0x80 != 0 {
        return Err(EdidError::InterlacedTiming);
    }
    let hactive = ((u32::from(d[4]) & 0xF0) << 4) | u32::from(d[2]);
    let hblank = ((u32::from(d[4]) & 0x0F) << 8) | u32::from(d[3]);
    let vactive = ((u32::from(d[7]) & 0xF0) << 4) | u32::from(d[5]);
    let vblank = ((u32::from(d[7]) & 0x0F) << 8) | u32::from(d[6]);
    let hsync_offset = ((u32::from(d[11]) & 0xC0) << 2) | u32::from(d[8]);
    let hsync_width = ((u32::from(d[11]) & 0x30) << 4) | u32::from(d[9]);
    let vsync_offset = ((u32::from(d[11]) & 0x0C) >> 2) | (u32::from(d[10]) >> 4);
    let vsync_width = ((u32::from(d[11]) & 0x03) << 4) | (u32::from(d[10]) & 0x0F);
    let pixel_clock_units = u16::from(d[0]) | (u16::from(d[1]) << 8);
    // Sync polarity from the misc byte (`DRM_EDID_PT_HSYNC_POSITIVE`/
    // `DRM_EDID_PT_VSYNC_POSITIVE`, `drm_edid.h` lines 56-57): the bit set
    // means positive. Computed once — it lives in the adjusted mode (the
    // modeset derives the LVDS port polarity from `Mode::sync`) and is
    // mirrored into [`DetailedTiming::sync`] for the flat view.
    let sync = PanelSync {
        h: if misc & 0x02 != 0 {
            SyncPolarity::Positive
        } else {
            SyncPolarity::Negative
        },
        v: if misc & 0x04 != 0 {
            SyncPolarity::Positive
        } else {
            SyncPolarity::Negative
        },
    };
    // Mode-line mapping per drm_mode_detailed: sync start = display +
    // offset (the offset is the front porch), end = start + width, total =
    // display + blank.
    let timing = Mode {
        hdisplay: hactive,
        hsync_start: hactive + hsync_offset,
        hsync_end: hactive + hsync_offset + hsync_width,
        htotal: hactive + hblank,
        vdisplay: vactive,
        vsync_start: vactive + vsync_offset,
        vsync_end: vactive + vsync_offset + vsync_width,
        vtotal: vactive + vblank,
        // The stored unit is 10 kHz (drm_edid.h line 145).
        dot_khz: u32::from(pixel_clock_units) * 10,
        sync,
    };
    Ok(DetailedTiming {
        timing,
        sync,
        hborder: u32::from(d[15]),
        vborder: u32::from(d[16]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solve_pll;

    /// Hand-build a detailed timing descriptor for 1280x800 with
    /// VESA-like porches (blank 160/32, sync offset 20/1, width 40/3,
    /// clock 7188 × 10 kHz = 71.88 MHz). A synthetic fixture — not a
    /// hardware capture.
    fn dtd_1280x800(misc: u8) -> [u8; 18] {
        let mut d = [0u8; 18];
        let pxl: u16 = 7188; // × 10 kHz
        d[0] = (pxl & 0xFF) as u8;
        d[1] = (pxl >> 8) as u8;
        d[2] = 0x00; // hactive lo (1280 = 0x500)
        d[3] = 160; // hblank lo
        d[4] = 0x50; // hactive 11:8 = 0x5, hblank 11:8 = 0x0
        d[5] = 0x20; // vactive lo (800 = 0x320)
        d[6] = 32; // vblank lo
        d[7] = 0x30; // vactive 11:8 = 0x3, vblank 11:8 = 0x0
        d[8] = 20; // hsync offset (front porch)
        d[9] = 40; // hsync width
        d[10] = (1 << 4) | 3; // vsync offset 1, width 3
        d[11] = 0; // no 10-bit extension
        d[15] = 0; // hborder
        d[16] = 0; // vborder
        d[17] = misc;
        d
    }

    /// Assemble a base block around the given descriptors (each 18 bytes,
    /// placed at slots 0..4), with version/revision, digital flag, feature
    /// bits and a correct checksum. Synthetic fixture, not a capture.
    fn fixture_block(
        descriptors: [&[u8; 18]; 4],
        revision: u8,
        features: u8,
        digital: bool,
    ) -> [u8; EDID_BLOCK_LEN] {
        let mut b = [0u8; EDID_BLOCK_LEN];
        b[..8].copy_from_slice(&EDID_HEADER);
        b[0x12] = 1;
        b[0x13] = revision;
        b[0x14] = if digital { 0x80 } else { 0x00 };
        b[0x18] = features;
        for (slot, d) in descriptors.iter().enumerate() {
            let off = 54 + slot * 18;
            b[off..off + 18].copy_from_slice(*d);
        }
        fix_checksum(&mut b);
        b
    }

    /// Recompute the checksum byte after a byte-level mutation.
    fn fix_checksum(b: &mut [u8; EDID_BLOCK_LEN]) {
        let sum = b[..127].iter().fold(0u8, |acc, x| acc.wrapping_add(*x));
        b[127] = sum.wrapping_neg();
    }

    const SEPARATE_SYNC: u8 = 0x18; // DRM_EDID_PT_SEPARATE_SYNC (3 << 3)

    #[test]
    fn parses_base_block_and_detailed_timing() {
        // misc: separate sync + HSYNC positive (bit 1), VSYNC negative.
        let block = fixture_block(
            [
                &dtd_1280x800(SEPARATE_SYNC | 0x02),
                &[0; 18],
                &[0; 18],
                &[0; 18],
            ],
            4,
            0x02,
            true,
        );
        let edid = parse_base_block(&block).expect("parses");
        assert!(edid.digital);
        assert!(edid.preferred);
        assert_eq!(
            edid.detailed.timing,
            Mode {
                hdisplay: 1280,
                hsync_start: 1300,
                hsync_end: 1340,
                htotal: 1440,
                vdisplay: 800,
                vsync_start: 801,
                vsync_end: 804,
                vtotal: 832,
                dot_khz: 71_880,
                sync: PanelSync {
                    h: SyncPolarity::Positive,
                    v: SyncPolarity::Negative,
                },
            }
        );
        assert_eq!(
            edid.detailed.sync,
            PanelSync {
                h: SyncPolarity::Positive,
                v: SyncPolarity::Negative,
            }
        );
        // The adjusted mode carries the polarity the modeset derives the
        // LVDS port bits from; the flat view is its mirror.
        assert_eq!(edid.detailed.timing.sync, edid.detailed.sync);
        assert_eq!(edid.detailed.hborder, 0);
        assert_eq!(edid.detailed.vborder, 0);
        // The derived panel mode: 71.88 MHz → single channel, valid.
        let panel = edid.panel_mode().expect("panel mode");
        assert_eq!(panel.channel, LvdsChannel::Single);
        assert!(panel.preferred);
        assert_eq!(panel.validate(), Ok(()));
    }

    #[test]
    fn rejects_invalid_length() {
        let block = fixture_block(
            [&dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18], &[0; 18]],
            4,
            0,
            true,
        );
        assert_eq!(
            parse_base_block(&block[..127]),
            Err(EdidError::InvalidLength { len: 127 })
        );
        let mut long = block.to_vec();
        long.push(0);
        assert_eq!(
            parse_base_block(&long),
            Err(EdidError::InvalidLength { len: 129 })
        );
    }

    #[test]
    fn rejects_bad_header() {
        let mut block = fixture_block(
            [&dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18], &[0; 18]],
            4,
            0,
            true,
        );
        block[1] = 0xFE;
        assert_eq!(parse_base_block(&block), Err(EdidError::InvalidHeader));
    }

    #[test]
    fn rejects_bad_checksum() {
        let mut block = fixture_block(
            [&dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18], &[0; 18]],
            4,
            0,
            true,
        );
        block[127] = block[127].wrapping_add(1);
        assert_eq!(
            parse_base_block(&block),
            Err(EdidError::InvalidChecksum { remainder: 1 })
        );
    }

    #[test]
    fn rejects_non_version_one_block() {
        let mut block = fixture_block(
            [&dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18], &[0; 18]],
            4,
            0,
            true,
        );
        block[0x12] = 2;
        fix_checksum(&mut block);
        assert_eq!(
            parse_base_block(&block),
            Err(EdidError::UnsupportedVersion { version: 2 })
        );
    }

    #[test]
    fn descriptor_pool_without_pixel_clock_is_refused() {
        // All four slots zeroed: pixel clock 0 marks them as tag
        // descriptors, so no timing exists to derive a panel mode from.
        let block = fixture_block([&[0; 18], &[0; 18], &[0; 18], &[0; 18]], 4, 0, true);
        assert_eq!(parse_base_block(&block), Err(EdidError::NoDetailedTiming));
    }

    #[test]
    fn first_pixel_timing_wins_and_skips_tag_descriptors() {
        // Slot 0: monitor-name tag descriptor (pixel clock 0, tag 0xFC);
        // slot 1: the real timing. The scan must skip the tag and decode
        // slot 1, still flagged preferred (Linux do_detailed_mode marks
        // the first pixel-clock descriptor preferred).
        let mut tag = [0u8; 18];
        tag[3] = 0xFC; // EDID_DETAIL_MONITOR_NAME
        tag[5..14].copy_from_slice(b"TESTPANEL"); // 13-byte string area
        let block = fixture_block(
            [&tag, &dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18]],
            4,
            0,
            true,
        );
        let edid = parse_base_block(&block).expect("parses");
        assert_eq!(edid.detailed.timing.hdisplay, 1280);
        assert_eq!(edid.detailed.timing.dot_khz, 71_880);
        assert!(edid.preferred);
    }

    #[test]
    fn rejects_stereo_descriptor() {
        // DRM_EDID_PT_STEREO = 1 << 5 (drm_edid.h line 59).
        let block = fixture_block(
            [
                &dtd_1280x800(SEPARATE_SYNC | 0x20),
                &[0; 18],
                &[0; 18],
                &[0; 18],
            ],
            4,
            0,
            true,
        );
        assert_eq!(parse_base_block(&block), Err(EdidError::StereoTiming));
    }

    #[test]
    fn rejects_interlaced_descriptor() {
        // DRM_EDID_PT_INTERLACED = 1 << 7 (drm_edid.h line 60); the
        // crate's pipe encoding is progressive-only.
        let block = fixture_block(
            [
                &dtd_1280x800(SEPARATE_SYNC | 0x80),
                &[0; 18],
                &[0; 18],
                &[0; 18],
            ],
            4,
            0,
            true,
        );
        assert_eq!(parse_base_block(&block), Err(EdidError::InterlacedTiming));
    }

    #[test]
    fn sync_polarity_decodes_both_ways() {
        // Both negative (misc bits 1/2 clear).
        let block = fixture_block(
            [&dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18], &[0; 18]],
            4,
            0,
            true,
        );
        let edid = parse_base_block(&block).expect("parses");
        assert_eq!(
            edid.detailed.sync,
            PanelSync {
                h: SyncPolarity::Negative,
                v: SyncPolarity::Negative,
            }
        );
        // Both positive (bits 1/2 set).
        let block = fixture_block(
            [
                &dtd_1280x800(SEPARATE_SYNC | 0x06),
                &[0; 18],
                &[0; 18],
                &[0; 18],
            ],
            4,
            0,
            true,
        );
        let edid = parse_base_block(&block).expect("parses");
        assert_eq!(
            edid.detailed.sync,
            PanelSync {
                h: SyncPolarity::Positive,
                v: SyncPolarity::Positive,
            }
        );
    }

    #[test]
    fn preferred_flag_gating_matches_linux() {
        // revision > 3 (1.4): first detailed timing preferred
        // unconditionally.
        let block = fixture_block(
            [&dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18], &[0; 18]],
            4,
            0x00,
            true,
        );
        assert!(parse_base_block(&block).expect("parses").preferred);
        // revision == 3 (1.3) is still gated on the feature bit
        // (version_greater(edid, 1, 3) is false for 1.3).
        let block = fixture_block(
            [&dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18], &[0; 18]],
            3,
            0x00,
            true,
        );
        assert!(!parse_base_block(&block).expect("parses").preferred);
        // EDID 1.2 without the feature bit: not preferred.
        let block = fixture_block(
            [&dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18], &[0; 18]],
            2,
            0x00,
            true,
        );
        assert!(!parse_base_block(&block).expect("parses").preferred);
        // EDID 1.2 with DRM_EDID_FEATURE_PREFERRED_TIMING (0x02): preferred.
        let block = fixture_block(
            [&dtd_1280x800(SEPARATE_SYNC), &[0; 18], &[0; 18], &[0; 18]],
            2,
            0x02,
            true,
        );
        assert!(parse_base_block(&block).expect("parses").preferred);
    }

    #[test]
    fn ten_bit_sync_extension_decodes() {
        // hsync width 0x140 = 320: lo byte 0x40 in d[9], bits 9:8 = 1 in
        // d[11] nibble 5:4 (drm_mode_detailed's
        // hsync_pulse_width decode).
        let mut d = dtd_1280x800(SEPARATE_SYNC);
        d[9] = 0x40;
        d[11] = 0x10;
        let block = fixture_block([&d, &[0; 18], &[0; 18], &[0; 18]], 4, 0, true);
        let edid = parse_base_block(&block).expect("parses");
        assert_eq!(edid.detailed.timing.hsync_start, 1300);
        assert_eq!(edid.detailed.timing.hsync_end, 1300 + 320);
    }

    #[test]
    fn channel_derivation_matches_the_pll_p2_rule() {
        // The channel choice must agree with solve_pll's LVDS p2 rule
        // (p2 = 14 iff dot ≤ 112 MHz): same boundary, same side.
        for dot in [25_000, 71_880, 112_000] {
            assert_eq!(channel_for_dot_khz(dot), Some(LvdsChannel::Single));
            assert_eq!(solve_pll(dot).expect("solvable").p2, 14, "dot={dot}");
        }
        for dot in [112_001, 150_000, 224_000] {
            assert_eq!(channel_for_dot_khz(dot), Some(LvdsChannel::Dual));
            assert_eq!(solve_pll(dot).expect("solvable").p2, 7, "dot={dot}");
        }
        assert_eq!(channel_for_dot_khz(224_001), None);
    }

    #[test]
    fn panel_mode_refuses_unsupported_channel_rates() {
        // Single channel over its 112 MHz ceiling.
        let single = PanelMode {
            timing: Mode {
                dot_khz: 150_000,
                ..crate::Mode::MODE_1280X800_60
            },
            sync: PanelSync {
                h: SyncPolarity::Negative,
                v: SyncPolarity::Negative,
            },
            preferred: true,
            channel: LvdsChannel::Single,
        };
        assert_eq!(
            single.validate(),
            Err(PanelModeError::PixelRateTooHigh {
                channel: LvdsChannel::Single,
                dot_khz: 150_000,
                limit_khz: 112_000,
            })
        );
        // Boundary: single at exactly 112 MHz is legal.
        let single = PanelMode {
            timing: Mode {
                dot_khz: 112_000,
                ..crate::Mode::MODE_1280X800_60
            },
            sync: single.sync,
            preferred: true,
            channel: LvdsChannel::Single,
        };
        assert_eq!(single.validate(), Ok(()));
        // Dual channel: 224 MHz is the ceiling, 224_001 is over.
        let dual = PanelMode {
            timing: Mode {
                dot_khz: 224_001,
                ..crate::Mode::MODE_1280X800_60
            },
            sync: single.sync,
            preferred: true,
            channel: LvdsChannel::Dual,
        };
        assert_eq!(
            dual.validate(),
            Err(PanelModeError::PixelRateTooHigh {
                channel: LvdsChannel::Dual,
                dot_khz: 224_001,
                limit_khz: 224_000,
            })
        );
        let dual = PanelMode {
            timing: Mode {
                dot_khz: 224_000,
                ..crate::Mode::MODE_1280X800_60
            },
            sync: single.sync,
            preferred: true,
            channel: LvdsChannel::Dual,
        };
        assert_eq!(dual.validate(), Ok(()));
        // An EDID pixel clock beyond the dual-channel ceiling (300 MHz)
        // is refused at the panel_mode() step.
        let mut d = dtd_1280x800(SEPARATE_SYNC);
        let pxl: u16 = 30_000; // × 10 kHz = 300_000 kHz
        d[0] = (pxl & 0xFF) as u8;
        d[1] = (pxl >> 8) as u8;
        let block = fixture_block([&d, &[0; 18], &[0; 18], &[0; 18]], 4, 0, true);
        let edid = parse_base_block(&block).expect("parses");
        assert_eq!(
            edid.panel_mode(),
            Err(PanelModeError::PixelRateTooHigh {
                channel: LvdsChannel::Dual,
                dot_khz: 300_000,
                limit_khz: 224_000,
            })
        );
    }
}
