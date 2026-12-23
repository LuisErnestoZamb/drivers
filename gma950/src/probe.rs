//! Read-only probe of the live pipe-B / plane-B display state (issue #2).
//!
//! Everything here is pure: the snapshot is read through the crate's [`Mmio`]
//! trait, every register offset comes from the one exported register map (the
//! `REG_*` constants in the crate root — the offset-list test pins the exact
//! set), and the framebuffer-consistency predicate is a pure function over the
//! snapshot. The kernel-side adapter, the corrected `0x6101c` constant and the
//! rev bump remain in the replacement repository (reemplazo#24/#28/#30); this
//! module is the crate-side API they consume.

use crate::{DISPPLANE_SEL_PIPE_B, DISPPLANE_TRICKLE_FEED_DISABLE, DSPBCNTR_GAMMA_ENABLE};
use crate::{DSPCNTR_32BPP_NO_ALPHA, DSPCNTR_ENABLE, MAX_DIMENSION_VALUE, MAX_TIMING_VALUE};
use crate::{
    Mmio, PIPECONF_ENABLE, PIPECONF_INTERLACE_W_FIELD_INDICATION, REG_DSPBADDR, REG_DSPBCNTR,
    REG_DSPBSIZE, REG_DSPBSTRIDE, REG_HBLANK_B, REG_HSYNC_B, REG_HTOTAL_B, REG_LVDS, REG_PIPEBCONF,
    REG_PIPEBSRC, REG_VBLANK_B, REG_VSYNC_B, REG_VTOTAL_B,
};

/// A decoded pipe-timing register pair (HTOTAL/HBLANK/HSYNC/VTOTAL/VBLANK/
/// VSYNC shape): two 13-bit halves, each holding `value - 1`.
///
/// Packing per Linux v2.6.39 `intel_display.c` lines 5099-5117; the 13-bit
/// field width is [`crate::MAX_TIMING_VALUE`]'s documented invariant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipeTiming {
    /// Active count (low half + 1): e.g. hdisplay from HTOTAL.
    pub active: u32,
    /// Total count (high half + 1): e.g. htotal from HTOTAL.
    pub total: u32,
}

impl PipeTiming {
    pub const fn new(active: u32, total: u32) -> Self {
        Self { active, total }
    }

    /// Decode a packed pipe-timing register.
    pub fn decode(raw: u32) -> Self {
        Self {
            active: (raw & 0x1FFF) + 1,
            total: ((raw >> 16) & 0x1FFF) + 1,
        }
    }

    /// Re-encode a timing pair; `None` when a half would exceed its 13-bit
    /// field (fail-closed, per the issue #3 invariant).
    pub fn encode(active: u32, total: u32) -> Option<u32> {
        if active == 0 || total == 0 || active > MAX_TIMING_VALUE || total > MAX_TIMING_VALUE {
            return None;
        }
        Some((total - 1) << 16 | (active - 1))
    }
}

/// A decoded source/plane size: PIPESRC and DSPSIZE pack two 12-bit halves
/// holding `value - 1`, in opposite orientations.
///
/// Write packing per Linux v2.6.39 `intel_display.c` lines 5122-5129:
/// `DSPSIZE` takes `(vdisplay-1) << 16 | (hdisplay-1)` while `PIPESRC` takes
/// `(hdisplay-1) << 16 | (vdisplay-1)`. The 12-bit half width is
/// [`crate::MAX_DIMENSION_VALUE`]'s documented invariant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceSize {
    pub width: u32,
    pub height: u32,
}

impl SourceSize {
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Decode a PIPESRC register: `(hdisplay-1) << 16 | (vdisplay-1)`.
    pub fn decode_pipesrc(raw: u32) -> Self {
        Self {
            width: ((raw >> 16) & 0x0FFF) + 1,
            height: (raw & 0x0FFF) + 1,
        }
    }

    /// Re-encode a PIPESRC value; `None` when a half would exceed its 12-bit
    /// field.
    pub fn encode_pipesrc(width: u32, height: u32) -> Option<u32> {
        if width == 0 || height == 0 || width > MAX_DIMENSION_VALUE || height > MAX_DIMENSION_VALUE
        {
            return None;
        }
        Some((width - 1) << 16 | (height - 1))
    }

    /// Decode a DSPSIZE register: `(vdisplay-1) << 16 | (hdisplay-1)`.
    pub fn decode_dspsize(raw: u32) -> Self {
        Self {
            width: (raw & 0x0FFF) + 1,
            height: ((raw >> 16) & 0x0FFF) + 1,
        }
    }

    /// Re-encode a DSPSIZE value; `None` when a half would exceed its
    /// 12-bit field.
    pub fn encode_dspsize(width: u32, height: u32) -> Option<u32> {
        if width == 0 || height == 0 || width > MAX_DIMENSION_VALUE || height > MAX_DIMENSION_VALUE
        {
            return None;
        }
        Some((height - 1) << 16 | (width - 1))
    }
}

/// Decoded PIPECONF state.
///
/// Field positions per Linux v2.6.39 `i915_reg.h` lines 2267-2282:
/// `PIPECONF_ENABLE (1<<31)`; the interlace field is bits 23:21 with
/// `PIPECONF_PROGRESSIVE (0 << 21)` and
/// `PIPECONF_INTERLACE_W_FIELD_INDICATION (6 << 21)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipeConf {
    pub enabled: bool,
    /// The 3-bit interlace field (bits 23:21) reads the
    /// `INTERLACE_W_FIELD_INDICATION` (6) pattern.
    pub interlace_w_field_indication: bool,
}

impl PipeConf {
    pub fn decode(raw: u32) -> Self {
        Self {
            enabled: raw & PIPECONF_ENABLE != 0,
            interlace_w_field_indication: (raw >> 21) & 0x7
                == PIPECONF_INTERLACE_W_FIELD_INDICATION >> 21,
        }
    }
}

/// Decoded display-plane control (DSPBCNTR).
///
/// Bit positions per Linux v2.6.39 `i915_reg.h` line 2557
/// (`DISPPLANE_32BPP_NO_ALPHA = 0x6 << 26`) and `intel_display.c`
/// lines 4890-4899 / 2155-2187.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneControl {
    pub enabled: bool,
    pub gamma: bool,
    /// The plane selects pipe B.
    pub pipe_b: bool,
    /// Pixel-format field (bits 29:26) is 32bpp-no-alpha.
    pub fmt_32bpp_no_alpha: bool,
    pub trickle_feed_disable: bool,
}

impl PlaneControl {
    pub fn decode(raw: u32) -> Self {
        Self {
            enabled: raw & DSPCNTR_ENABLE != 0,
            gamma: raw & DSPBCNTR_GAMMA_ENABLE != 0,
            pipe_b: raw & DISPPLANE_SEL_PIPE_B != 0,
            fmt_32bpp_no_alpha: raw & DSPCNTR_32BPP_NO_ALPHA == DSPCNTR_32BPP_NO_ALPHA,
            trickle_feed_disable: raw & DISPPLANE_TRICKLE_FEED_DISABLE != 0,
        }
    }
}

/// The pixel-format field value carried by [`PlaneControl`].
///
/// Only the formats this crate can decode are named; everything else is
/// `Other` (fail-closed for consumers that pattern-match).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispPlanePixelFormat {
    /// `DISPPLANE_32BPP_NO_ALPHA = 0x6 << 26` (i915_reg.h line 2557).
    Bpp32NoAlpha,
    /// Any other pixel-format field value.
    Other,
}

impl DispPlanePixelFormat {
    pub fn decode(raw: u32) -> Self {
        if raw & DSPCNTR_32BPP_NO_ALPHA == DSPCNTR_32BPP_NO_ALPHA {
            Self::Bpp32NoAlpha
        } else {
            Self::Other
        }
    }
}

/// A read-only snapshot of the live pipe-B / plane-B display state.
///
/// Decoded fields carry their typed shapes; the LVDS port value is kept raw
/// because its composition ([`crate::compose_lvds`]) is a modeset concern,
/// not a decode concern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveState {
    pub htotal: PipeTiming,
    pub hblank: PipeTiming,
    pub hsync: PipeTiming,
    pub vtotal: PipeTiming,
    pub vblank: PipeTiming,
    pub vsync: PipeTiming,
    /// PIPESRC decoded: the source size the pipe scales from.
    pub pipesrc: SourceSize,
    /// DSPSIZE decoded: the plane size.
    pub dspsize: SourceSize,
    pub pipeconf: PipeConf,
    pub plane: PlaneControl,
    /// DSPBADDR — the framebuffer base (Gen3 latches the plane on this
    /// write).
    pub fb_base: u32,
    /// DSPBSTRIDE — stride in bytes.
    pub stride_bytes: u32,
    /// LVDS port control, raw.
    pub lvds: u32,
}

/// Read a [`LiveState`] snapshot through the [`Mmio`] trait.
///
/// The reads happen in a fixed order — HTOTAL, HBLANK, HSYNC, VTOTAL,
/// VBLANK, VSYNC, PIPESRC, PIPECONF, DSPBCNTR, DSPBADDR, DSPBSTRIDE,
/// DSPSIZE, LVDS — and every offset is taken from the exported `REG_*`
/// register map, never from a literal (proved by
/// `probe_reads_the_exact_exported_offset_list`).
pub fn read_live_state<M: Mmio>(mmio: &mut M) -> LiveState {
    let htotal = PipeTiming::decode(mmio.read32(REG_HTOTAL_B));
    let hblank = PipeTiming::decode(mmio.read32(REG_HBLANK_B));
    let hsync = PipeTiming::decode(mmio.read32(REG_HSYNC_B));
    let vtotal = PipeTiming::decode(mmio.read32(REG_VTOTAL_B));
    let vblank = PipeTiming::decode(mmio.read32(REG_VBLANK_B));
    let vsync = PipeTiming::decode(mmio.read32(REG_VSYNC_B));
    let pipesrc = SourceSize::decode_pipesrc(mmio.read32(REG_PIPEBSRC));
    let pipeconf = PipeConf::decode(mmio.read32(REG_PIPEBCONF));
    let dspcntr_raw = mmio.read32(REG_DSPBCNTR);
    let fb_base = mmio.read32(REG_DSPBADDR);
    let stride_bytes = mmio.read32(REG_DSPBSTRIDE);
    let dspsize = SourceSize::decode_dspsize(mmio.read32(REG_DSPBSIZE));
    let lvds = mmio.read32(REG_LVDS);
    LiveState {
        htotal,
        hblank,
        hsync,
        vtotal,
        vblank,
        vsync,
        pipesrc,
        dspsize,
        pipeconf,
        plane: PlaneControl::decode(dspcntr_raw),
        fb_base,
        stride_bytes,
        lvds,
    }
}

/// The framebuffer configuration a caller expects to find live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FbExpectation {
    /// DSPBADDR value.
    pub fb_base: u32,
    /// DSPBSTRIDE value, in bytes.
    pub stride_bytes: u32,
    /// Active width in pixels (DSPSIZE and HTOTAL-active must agree).
    pub width: u32,
    /// Active height in pixels.
    pub height: u32,
}

/// A specific framebuffer inconsistency, in the fixed check order
/// base → stride → active size → HTOTAL active → VTOTAL active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FbMismatch {
    /// DSPBADDR differs from the expected framebuffer base.
    Base { expected: u32, actual: u32 },
    /// DSPBSTRIDE differs from the expected stride in bytes.
    Stride { expected: u32, actual: u32 },
    /// DSPSIZE decodes to a different plane size than expected.
    ActiveSize {
        expected_width: u32,
        expected_height: u32,
        actual_width: u32,
        actual_height: u32,
    },
    /// The HTOTAL active half (low 13 bits + 1) differs from the expected
    /// width.
    HTotalActive { expected: u32, actual: u32 },
    /// The VTOTAL active half (low 13 bits + 1) differs from the expected
    /// height.
    VTotalActive { expected: u32, actual: u32 },
}

/// Check a live state against the expected framebuffer configuration.
///
/// Fail-closed and order-stable: the first mismatch in the fixed order
/// (base → stride → active size → HTOTAL active → VTOTAL active) is
/// returned as its own typed error; a fully consistent state returns
/// `Ok(())`.
pub fn validate_framebuffer(state: &LiveState, want: &FbExpectation) -> Result<(), FbMismatch> {
    if state.fb_base != want.fb_base {
        return Err(FbMismatch::Base {
            expected: want.fb_base,
            actual: state.fb_base,
        });
    }
    if state.stride_bytes != want.stride_bytes {
        return Err(FbMismatch::Stride {
            expected: want.stride_bytes,
            actual: state.stride_bytes,
        });
    }
    if state.dspsize.width != want.width || state.dspsize.height != want.height {
        return Err(FbMismatch::ActiveSize {
            expected_width: want.width,
            expected_height: want.height,
            actual_width: state.dspsize.width,
            actual_height: state.dspsize.height,
        });
    }
    if state.htotal.active != want.width {
        return Err(FbMismatch::HTotalActive {
            expected: want.width,
            actual: state.htotal.active,
        });
    }
    if state.vtotal.active != want.height {
        return Err(FbMismatch::VTotalActive {
            expected: want.height,
            actual: state.vtotal.active,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FakeMmio, Mode, encode_mode, modeset_pipe_b};
    use alloc::vec::Vec;

    /// A minimal MMIO that records which registers were read, to prove the
    /// exact offset list the probe touches.
    struct RecordingMmio {
        reads: Vec<u32>,
    }

    impl RecordingMmio {
        fn new() -> Self {
            Self { reads: Vec::new() }
        }
    }

    impl Mmio for RecordingMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            self.reads.push(reg);
            0
        }
        fn write32(&mut self, _reg: u32, _value: u32) -> Result<(), crate::MmioError> {
            unreachable!("the probe must never write");
        }
        fn wait_vblank(&mut self) -> Result<(), crate::QuiesceTimeout> {
            unreachable!("the read-only probe must never wait");
        }
        fn wait_pipe_off(&mut self) -> Result<(), crate::QuiesceTimeout> {
            unreachable!("the read-only probe must never wait");
        }
    }

    #[test]
    fn probe_reads_the_exact_exported_offset_list() {
        // Every offset the probe reads must come from the exported REG_*
        // register map, in the documented read order — no literals, no
        // extras, no writes.
        let mut mmio = RecordingMmio::new();
        let _state = read_live_state(&mut mmio);
        assert_eq!(
            mmio.reads,
            [
                REG_HTOTAL_B,
                REG_HBLANK_B,
                REG_HSYNC_B,
                REG_VTOTAL_B,
                REG_VBLANK_B,
                REG_VSYNC_B,
                REG_PIPEBSRC,
                REG_PIPEBCONF,
                REG_DSPBCNTR,
                REG_DSPBADDR,
                REG_DSPBSTRIDE,
                REG_DSPBSIZE,
                REG_LVDS,
            ]
        );
    }

    #[test]
    fn probe_decodes_a_programmed_modeset_round_trip() {
        // encode_mode → modeset writes → read_live_state must decode back
        // to the original 1280x800 mode line, and the state must satisfy
        // the framebuffer predicate.
        let mut mmio = FakeMmio::new();
        let mode = Mode::MODE_1280X800_60;
        let fb = 0xC000_0000u32;
        let _regs = modeset_pipe_b(&mut mmio, &mode, fb, 32).expect("modeset");

        let state = read_live_state(&mut mmio);
        assert_eq!(state.htotal, PipeTiming::new(1280, 1440));
        assert_eq!(state.hblank, PipeTiming::new(1280, 1440));
        assert_eq!(state.hsync, PipeTiming::new(1300, 1340));
        assert_eq!(state.vtotal, PipeTiming::new(800, 832));
        assert_eq!(state.vblank, PipeTiming::new(800, 832));
        assert_eq!(state.vsync, PipeTiming::new(801, 804));
        // PIPESRC and DSPSIZE decode to the same size despite the swapped
        // half orientation.
        assert_eq!(state.pipesrc, SourceSize::new(1280, 800));
        assert_eq!(state.dspsize, SourceSize::new(1280, 800));
        assert!(state.pipeconf.enabled);
        assert!(!state.pipeconf.interlace_w_field_indication);
        assert!(state.plane.enabled);
        assert!(!state.plane.gamma);
        assert!(state.plane.pipe_b);
        assert!(state.plane.fmt_32bpp_no_alpha);
        // The typed pixel-format decode agrees with the actual written
        // DSPBCNTR value (read back through the fake's recorded writes).
        let dspcntr_raw = mmio
            .writes
            .iter()
            .rev()
            .find(|w| w.reg == crate::REG_DSPBCNTR)
            .map(|w| w.value)
            .expect("DSPBCNTR written");
        assert_eq!(
            DispPlanePixelFormat::decode(dspcntr_raw),
            DispPlanePixelFormat::Bpp32NoAlpha
        );
        // Trickle feed stays enabled: Linux v2.6.39 intel_display.c line 2184
        // sets DISPPLANE_TRICKLE_FEED_DISABLE only for `HAS_PCH_SPLIT(dev)`
        // (v4.4 narrows it to IS_G4X), and the 945GM is neither.
        assert!(!state.plane.trickle_feed_disable);
        assert_eq!(state.fb_base, fb);
        assert_eq!(state.stride_bytes, 1280 * 4);

        let want = FbExpectation {
            fb_base: fb,
            stride_bytes: 1280 * 4,
            width: 1280,
            height: 800,
        };
        assert_eq!(validate_framebuffer(&state, &want), Ok(()));
    }

    #[test]
    fn pipe_timing_decode_encode_round_trips() {
        // Every well-formed raw (both halves ≤ 0x1FFF) must survive
        // decode → encode byte-identical, including both boundaries.
        for raw in [
            0u32,
            0x1FFF,
            0x1FFF_0000,
            0x1FFF_1FFF,
            0x0002_0000 | 0x50,
            0x05A0_04FF,
            0x0000_1FFF,
        ] {
            let t = PipeTiming::decode(raw);
            assert_eq!(
                PipeTiming::encode(t.active, t.total),
                Some(raw),
                "raw={raw:#x}"
            );
        }
        // Sample decode: halves (0x50, 0x0200) → active 0x51, total 0x201.
        let t = PipeTiming::decode(0x0200_0050);
        assert_eq!(t.active, 0x51);
        assert_eq!(t.total, 0x201);
        // Out-of-range values refuse to re-encode (13-bit halves).
        assert_eq!(PipeTiming::encode(0, 1), None);
        assert_eq!(PipeTiming::encode(8193, 1), None);
        assert_eq!(PipeTiming::encode(1, 8193), None);
    }

    #[test]
    fn source_size_decode_encode_round_trips_and_orientation_is_pinned() {
        // PIPESRC packs (w-1)<<16 | (h-1); DSPSIZE packs (h-1)<<16 | (w-1).
        // The modeset's own encoded writes are the ground truth for the
        // swap: 0x04FF_031F vs 0x031F_04FF.
        let regs = encode_mode(&Mode::MODE_1280X800_60, 32).expect("encode");
        assert_eq!(regs.pipesrc, ((1280 - 1) << 16) | (800 - 1));
        assert_eq!(regs.dspsize, ((800 - 1) << 16) | (1280 - 1));
        assert_eq!(
            SourceSize::decode_pipesrc(regs.pipesrc),
            SourceSize::new(1280, 800)
        );
        assert_eq!(
            SourceSize::decode_dspsize(regs.dspsize),
            SourceSize::new(1280, 800)
        );

        // Round trips over well-formed raws (both halves ≤ 0x0FFF).
        for raw in [0u32, 0x0FFF, 0x0FFF_0000, 0x0FFF_0FFF, 0x031F_04FF] {
            let s = SourceSize::decode_pipesrc(raw);
            assert_eq!(
                SourceSize::encode_pipesrc(s.width, s.height),
                Some(raw),
                "pipesrc raw={raw:#x}"
            );
            let s = SourceSize::decode_dspsize(raw);
            assert_eq!(
                SourceSize::encode_dspsize(s.width, s.height),
                Some(raw),
                "dspsize raw={raw:#x}"
            );
        }
        // Out-of-range dimensions refuse to re-encode (12-bit halves).
        assert_eq!(SourceSize::encode_pipesrc(0, 1), None);
        assert_eq!(SourceSize::encode_pipesrc(4097, 1), None);
        assert_eq!(SourceSize::encode_dspsize(1, 4097), None);
    }

    #[test]
    fn framebuffer_mismatches_are_distinct_and_ordered() {
        // Start from a fully consistent state, then break exactly one
        // field per case: each mismatch must surface as its own typed
        // error, and with two mismatches present the earlier check (base)
        // wins.
        let mut mmio = FakeMmio::new();
        let fb = 0xC000_0000u32;
        let _regs = modeset_pipe_b(&mut mmio, &Mode::MODE_1280X800_60, fb, 32).expect("modeset");
        let mut state = read_live_state(&mut mmio);
        let want = FbExpectation {
            fb_base: fb,
            stride_bytes: 1280 * 4,
            width: 1280,
            height: 800,
        };
        assert_eq!(validate_framebuffer(&state, &want), Ok(()));

        // Base.
        state.fb_base = fb + 0x100;
        assert_eq!(
            validate_framebuffer(&state, &want),
            Err(FbMismatch::Base {
                expected: fb,
                actual: fb + 0x100
            })
        );
        state.fb_base = fb;

        // Stride.
        state.stride_bytes += 4;
        assert_eq!(
            validate_framebuffer(&state, &want),
            Err(FbMismatch::Stride {
                expected: 1280 * 4,
                actual: 1280 * 4 + 4
            })
        );
        state.stride_bytes = 1280 * 4;

        // Active size (DSPSIZE).
        state.dspsize = SourceSize::new(1281, 800);
        assert_eq!(
            validate_framebuffer(&state, &want),
            Err(FbMismatch::ActiveSize {
                expected_width: 1280,
                expected_height: 800,
                actual_width: 1281,
                actual_height: 800
            })
        );
        state.dspsize = SourceSize::new(1280, 800);

        // HTOTAL active half.
        state.htotal.active = 1279;
        assert_eq!(
            validate_framebuffer(&state, &want),
            Err(FbMismatch::HTotalActive {
                expected: 1280,
                actual: 1279
            })
        );
        state.htotal.active = 1280;

        // VTOTAL active half.
        state.vtotal.active = 799;
        assert_eq!(
            validate_framebuffer(&state, &want),
            Err(FbMismatch::VTotalActive {
                expected: 800,
                actual: 799
            })
        );
        state.vtotal.active = 800;

        // Two mismatches at once: the fixed order returns the first one.
        state.fb_base = fb + 0x100;
        state.stride_bytes += 4;
        assert_eq!(
            validate_framebuffer(&state, &want),
            Err(FbMismatch::Base {
                expected: fb,
                actual: fb + 0x100
            })
        );
    }
}
