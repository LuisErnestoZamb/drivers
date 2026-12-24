//! Intel GMA950 (945GM/Gen3) display driver wire logic for reemplazo.
//!
//! `#![no_std]`, host-testable. No hardware access here: MMIO is abstracted
//! behind the [`Mmio`] trait so the bring-up sequence can be proven against a
//! fake register file (issue #28 M1). The kernel-side consumption pattern is
//! the rev-pinned git dep decided in reemplazo#24.
//!
//! ## Modules
//!
//! - [`power`](crate::power): Panel power sequencing via PP_STATUS/PP_CONTROL
//!   (GMCH internal sequencer, pre-PCH; Intel 945 datasheets §10.5.4.2-10.5.4.3)
//! - [`backlight`](crate::backlight): Panel brightness via BLC_PWM_CTL
//! - [`edid`](crate::edid): EDID base-block parsing and LVDS panel-mode contract
//! - [`probe`](crate::probe): Read-only probe of live pipe-B/plane-B state
//! - [`transaction`](crate::transaction): Transactional modeset with rollback

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod backlight;
mod edid;
mod power;
mod probe;
mod transaction;

pub use backlight::{Backlight, BacklightError, REG_BLC_PWM_CTL, read_backlight, set_backlight};
pub use edid::{
    EDID_BLOCK_LEN, EdidBase, EdidError, LvdsChannel, PanelMode, PanelModeError, PanelSync,
    SyncPolarity, channel_for_dot_khz, parse_base_block,
};
pub use power::{
    PP_CONTROL_BACKLIGHT_ON, PP_CONTROL_UNLOCK_REGS, PP_CONTROL_UNLOCK_RETRY, PP_CONTROL_VDD_ON,
    PP_ON, PP_RUNNING, PanelPowerState, PanelTiming, PowerError, PowerRequest, PowerSnapshot,
    REG_PP_CONTROL, REG_PP_STATUS, is_panel_on, power_operation, read_power_state,
};
pub use probe::{
    DispPlanePixelFormat, FbExpectation, FbMismatch, LiveState, PipeConf, PipeTiming, PlaneControl,
    SourceSize, read_live_state, validate_framebuffer,
};
pub use transaction::{
    ModeSetResult, ModeSnapshot, PLL_IMMEDIATE_LEN, PllImmediate, READBACK_TABLE_LEN,
    ReadbackDivergence, ReadbackReport, RestoreError,
};
// The transactional entry point must be reachable by the kernel-side
// consumer (the module's own `dead_code` allowance anticipates it): the
// snapshot → write → readback → rollback sequence is the fail-closed
// modeset contract, so re-exporting only its result types would leave the
// consumer the bare write path instead.
pub use transaction::modeset_transactional;

use alloc::vec::Vec;

/// LVDS single-channel pixel-rate ceiling (945 datasheet §10.5.4.2.2: each
/// channel's transmit clock ranges 25–112 MHz; single-channel pixel rate =
/// channel clock).
pub const LVDS_SINGLE_CHANNEL_MAX_DOT_KHZ: u32 = 112_000;
/// LVDS dual-channel pixel-rate ceiling (945 datasheet §10.5.4.2.2: "The
/// maximum pixel rate is increased to 224 MP/s").
pub const LVDS_DUAL_CHANNEL_MAX_DOT_KHZ: u32 = 224_000;

/// PCI identity (Intel 945GM/GME display function = GMA950).
pub const VENDOR_INTEL: u16 = 0x8086;
pub const DEVICE_GMA950: u16 = 0x27A2;
pub const DEVICE_GMA950_MOBILE: u16 = 0x27A6;

pub const fn is_gma950(vendor: u16, device: u16) -> bool {
    vendor == VENDOR_INTEL && matches!(device, DEVICE_GMA950 | DEVICE_GMA950_MOBILE)
}

/// Error from a refused MMIO operation.
///
/// The wire logic is fail-closed: a backend that cannot perform an access
/// (fault handler, out-of-window address) must surface the refusal instead
/// of silently dropping it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmioError {
    /// The backend refused the 32-bit write to `reg`; no value was written.
    WriteRefused { reg: u32 },
}

/// Which bounded quiescence wait timed out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuiesceStage {
    /// [`Mmio::wait_vblank`] exhausted its iteration cap without a vertical
    /// blank arriving.
    Vblank,
    /// [`Mmio::wait_pipe_off`] exhausted its iteration cap without the pipe
    /// stopping its scanout.
    PipeOff,
}

/// A bounded quiescence wait failed: the iteration cap expired before the
/// hardware reached the waited state.
///
/// This is the error type of [`Mmio::wait_vblank`] and
/// [`Mmio::wait_pipe_off`]. A timeout means the scanout path may still be
/// running, so callers must treat it as a hard failure — the transactional
/// restore maps it to [`crate::RestoreError::Quiesce`] and STOPS instead of
/// touching scanned-out values. There is deliberately no "continue anyway"
/// path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuiesceTimeout {
    /// The wait that timed out.
    pub stage: QuiesceStage,
}

/// 32-bit MMIO register access (BAR0) plus the bounded quiescence waits.
/// Real impl does volatile read/write; tests supply a fake.
///
/// Writes are fallible BY CONTRACT: a backend that cannot perform the write
/// must return [`MmioError`] instead of silently dropping the value. A
/// dropped write can read back as stale-but-plausible state (e.g. an old
/// DPLL that already had the VCO bit set), which let the transactional
/// modeset report success over a register it never wrote — so the
/// transaction aborts and rolls back on the first refusal.
///
/// The quiescence waits are REQUIRED BY CONTRACT (no default bodies, no
/// no-op fallbacks): every implementor must provide
/// [`Mmio::wait_vblank`] and [`Mmio::wait_pipe_off`], because the
/// transactional restore cannot prove the scanout path stopped without
/// them. An implementor that returns `Ok` without the hardware condition
/// (or spins without a cap) breaks the fail-closed restore.
pub trait Mmio {
    fn read32(&mut self, reg: u32) -> u32;
    fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError>;

    /// Wait, bounded, for a vertical blank on pipe B, so a double-buffered
    /// plane change can be proven latched.
    ///
    /// Linux v2.6.39 `intel_display.c` `intel_wait_for_vblank` (lines
    /// 989-1009): clear the sticky vblank status first (`I915_WRITE(stat,
    /// I915_READ(stat) | PIPE_VBLANK_INTERRUPT_STATUS)` — write-1-to-clear,
    /// so a stale bit latched BEFORE the preceding disable write cannot
    /// satisfy the wait), then wait for the status to set again. The
    /// status register is PIPEBSTAT ([`REG_PIPEBSTAT`], 0x71024) bit 1
    /// ([`PIPEBSTAT_VBLANK_INTERRUPT_STATUS`] /
    /// [`pipebstat_vblank_pending`]).
    ///
    /// # Contract (fail-closed)
    ///
    /// - poll the REAL status register through this backend, with a
    ///   bounded iteration cap (upstream bounds the wait at 50 ms);
    /// - on cap expiry return
    ///   `Err(QuiesceTimeout { stage: QuiesceStage::Vblank })` — never
    ///   spin unbounded, never return `Ok` without the hardware condition;
    /// - the inter-poll delay (`udelay`) is owned by this backend: this
    ///   trait deliberately exposes no sleep primitive.
    fn wait_vblank(&mut self) -> Result<(), QuiesceTimeout>;

    /// Wait, bounded, for pipe B to stop scanning out.
    ///
    /// Linux v2.6.39 `intel_display.c` `intel_wait_for_pipe_off` (lines
    /// 1034-1062): on this pre-Gen4 part (945GM/Gen3) upstream does NOT
    /// spin on the vblank bit — "we can't wait for vblank in the usual
    /// way ... since we won't actually see an interrupt when the pipe is
    /// disabled" — it polls PIPEDSL ([`REG_PIPEBDSL`], 0x71000, decoded
    /// with [`pipedsl_line`] / [`DSL_LINEMASK`]) until the display line
    /// SETTLES, bounded at 100 ms with an inter-poll delay.
    ///
    /// Same bounded contract as [`Mmio::wait_vblank`], with
    /// `QuiesceStage::PipeOff` on expiry.
    fn wait_pipe_off(&mut self) -> Result<(), QuiesceTimeout>;
}

// --- Pipe B / plane B register offsets (Gen3, Intel PRM / i915_reg.h) ---
pub const REG_HTOTAL_B: u32 = 0x61000;
pub const REG_HBLANK_B: u32 = 0x61004;
pub const REG_HSYNC_B: u32 = 0x61008;
pub const REG_VTOTAL_B: u32 = 0x6100C;
pub const REG_VBLANK_B: u32 = 0x61010;
pub const REG_VSYNC_B: u32 = 0x61014;
pub const REG_PIPEBSRC: u32 = 0x6101C;
pub const REG_PIPEBCONF: u32 = 0x71008;
/// Pipe B status register: sticky vblank/underrun/etc. status bits.
/// Linux v2.6.39 `i915_reg.h` line 2607 (`_PIPEBSTAT 0x71024`); read by
/// [`Mmio::wait_vblank`]'s bounded poll.
pub const REG_PIPEBSTAT: u32 = 0x71024;
/// Pipe B display line (scanline) counter register. Linux v2.6.39
/// `i915_reg.h` line 2605 (`_PIPEBDSL 0x71000`); read by
/// [`Mmio::wait_pipe_off`]'s bounded poll until the line settles.
pub const REG_PIPEBDSL: u32 = 0x71000;
pub const REG_DSPBCNTR: u32 = 0x71180;
pub const REG_DSPBADDR: u32 = 0x71184;
pub const REG_DSPBSTRIDE: u32 = 0x71188;
pub const REG_DSPBSIZE: u32 = 0x71190;
pub const REG_DSPBPOS: u32 = 0x7118C;
pub const REG_FP0_B: u32 = 0x06048;
pub const REG_FP1_B: u32 = 0x0604C;
pub const REG_DPLL_B: u32 = 0x06018;
pub const REG_LVDS: u32 = 0x61180;
/// Panel-fitter control (Linux v2.6.39 `i915_reg.h`: `PFIT_CONTROL`). The
/// 945GM has one fitter, on pipe B. Firmware that shows a VBE mode smaller
/// than the panel leaves it enabled.
pub const REG_PFIT_CONTROL: u32 = 0x61230;
/// `PFIT_ENABLE` (Linux v2.6.39 `i915_reg.h`).
pub const PFIT_ENABLE: u32 = 1 << 31;
/// `PANEL_8TO6_DITHER_ENABLE` (Linux v2.6.39 `i915_reg.h`), Gen < 4 only.
pub const PFIT_8TO6_DITHER_ENABLE: u32 = 1 << 3;

/// PIPEBSTAT bit 1 — vertical blank status, latched each vblank,
/// write-1-to-clear. Linux v2.6.39 `i915_reg.h` line 2322
/// (`PIPE_VBLANK_INTERRUPT_STATUS (1UL<<1)`, shared by PIPEASTAT/PIPEBSTAT).
pub const PIPEBSTAT_VBLANK_INTERRUPT_STATUS: u32 = 1 << 1;
/// Active scanline field of a PIPEDSL read. Linux v2.6.39 `i915_reg.h`
/// line 2267 (`DSL_LINEMASK 0x00000fff`).
pub const DSL_LINEMASK: u32 = 0x0000_0fff;

/// Poll predicate for [`Mmio::wait_vblank`]: does a [`REG_PIPEBSTAT`] read
/// report a latched vertical blank? (Upstream first writes the bit back to
/// clear the sticky status, then waits for it to set again.)
pub const fn pipebstat_vblank_pending(stat: u32) -> bool {
    stat & PIPEBSTAT_VBLANK_INTERRUPT_STATUS != 0
}

/// Poll predicate for [`Mmio::wait_pipe_off`] on this pre-Gen4 part: the
/// active scanline of a [`REG_PIPEBDSL`] read. An implementor samples it
/// repeatedly and treats an unchanged line (a settled scanout) as pipe-off.
pub const fn pipedsl_line(dsl: u32) -> u32 {
    dsl & DSL_LINEMASK
}

/// DPLL bits (Gen3).
pub const DPLL_VCO_ENABLE: u32 = 1 << 31;
pub const DPLL_VGA_MODE_DIS: u32 = 1 << 28;
pub const DPLL_P2_POST_DIVIDE_7: u32 = 1 << 24; // 1 = divide by 7, 0 = divide by 14 (LVDS)
pub const DPLL_MODE_LVDS: u32 = 2 << 26; // DPLLB_MODE_LVDS
pub const DPLL_REFCLK_DEFAULT: u32 = 0 << 13; // 96 MHz default

/// LVDS port bits.
pub const LVDS_PORT_EN: u32 = 1 << 31;
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h lines 1448-1449:
///   LVDS_PIPEB_SELECT = (1 << 30), LVDS_PIPE_MASK = (1 << 30)
pub const LVDS_PIPE_B_SELECT: u32 = 1 << 30;
pub const LVDS_PIPE_MASK: u32 = 1 << 30;
/// LVDS A0-A2 + CLKA power bits (bits 9:8).
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h lines 1462-1464:
///   LVDS_A0A2_CLKA_POWER_MASK = (3 << 8)
///   LVDS_A0A2_CLKA_POWER_DOWN = (0 << 8)
///   LVDS_A0A2_CLKA_POWER_UP = (3 << 8)
pub const LVDS_A0A2_CLKA_POWER_MASK: u32 = 3 << 8;
pub const LVDS_A0A2_CLKA_POWER_DOWN: u32 = 0 << 8;
pub const LVDS_A0A2_CLKA_POWER_UP: u32 = 3 << 8;
/// LVDS A3 pair (24-bit mode) power bits (7:6). The modeset never touches
/// them: Linux v2.6.39 intel_display.c lines 4994-4996 deliberately leaves
/// A3 to the firmware ("we need to look more thoroughly into how panels
/// behave in the two modes").
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h lines 1470-1472:
///   LVDS_A3_POWER_MASK = (3 << 6), LVDS_A3_POWER_UP = (3 << 6)
pub const LVDS_A3_POWER_MASK: u32 = 3 << 6;
pub const LVDS_A3_POWER_UP: u32 = 3 << 6;
/// LVDS CLKB pair power bits (5:4). Powered only in dual-channel (p2 = 7)
/// modesets; Linux v2.6.39 intel_display.c lines 4989-4992.
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h lines 1477-1479:
///   LVDS_CLKB_POWER_MASK = (3 << 4), LVDS_CLKB_POWER_UP = (3 << 4)
pub const LVDS_CLKB_POWER_MASK: u32 = 3 << 4;
pub const LVDS_CLKB_POWER_UP: u32 = 3 << 4;
/// LVDS B0-B3 data-pair power bits (3:2). Powered only in dual-channel
/// (p2 = 7) modesets; Linux v2.6.39 intel_display.c lines 4989-4992.
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h lines 1485-1487:
///   LVDS_B0B3_POWER_MASK = (3 << 2), LVDS_B0B3_POWER_UP = (3 << 2)
pub const LVDS_B0B3_POWER_MASK: u32 = 3 << 2;
pub const LVDS_B0B3_POWER_UP: u32 = 3 << 2;
/// LVDS dither control (bit 25). Preserved by the modeset: the source only
/// adjusts it on Gen >= 4 (Linux v2.6.39 intel_display.c lines 5000-5005),
/// and the 945GM is Gen 3.
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h line 1451:
///   LVDS_ENABLE_DITHER = (1 << 25)
pub const LVDS_ENABLE_DITHER: u32 = 1 << 25;
/// LVDS sync-polarity bits. **Derived from the adjusted mode**, never
/// preserved from firmware: upstream starts `lvds_sync` at zero (Linux
/// v2.6.39 `intel_display.c` line 4543), sets a bit only for a
/// negative-sync flag of the adjusted mode (lines 5005-5008 — a positive
/// sync leaves the bit clear), and then ALWAYS reconciles the live
/// register against that derived value (lines 5009-5020: clear both bits,
/// OR the derived ones). A positive-sync mode therefore clears
/// firmware-programmed negative-sync bits.
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h lines 1453-1454:
///   LVDS_VSYNC_POLARITY = (1 << 21), LVDS_HSYNC_POLARITY = (1 << 20)
pub const LVDS_VSYNC_POLARITY: u32 = 1 << 21;
pub const LVDS_HSYNC_POLARITY: u32 = 1 << 20;
/// LVDS border enable (bit 15). Preserved by the modeset: the source ORs
/// `dev_priv->lvds_border_bits`, which is panel-fitter state this crate does
/// not own (Linux v2.6.39 intel_display.c line 4973).
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h line 1457:
///   LVDS_BORDER_ENABLE = (1 << 15)
pub const LVDS_BORDER_ENABLE: u32 = 1 << 15;

/// PIPECONF / plane bits.
pub const PIPECONF_ENABLE: u32 = 1 << 31;
/// PIPECONF interlace field (bits 23:21). Progressive modesets clear it.
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h lines 2279-2281:
///   PIPECONF_PROGRESSIVE = (0 << 21)
///   PIPECONF_INTERLACE_W_FIELD_INDICATION = (6 << 21)
pub const PIPECONF_INTERLACE_W_FIELD_INDICATION: u32 = 6 << 21;
pub const DSPCNTR_ENABLE: u32 = 1 << 31;
/// 32bpp no-alpha: bits 29:26 = 0b0110.
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h line 2557:
///   DISPPLANE_32BPP_NO_ALPHA = (0x6 << 26)
pub const DSPCNTR_32BPP_NO_ALPHA: u32 = 6 << 26;
/// Plane B control bits (DSPBCNTR).
/// Linux v2.6.39 drivers/gpu/drm/i915/intel_display.c lines 4890-4899:
///   DISPPLANE_GAMMA_ENABLE = 1 << 30
///   DISPPLANE_SEL_PIPE_B = 1 << 24
///
/// Never set by the modeset. The bit routes every pixel through the pipe's
/// palette, and upstream sets it because `intel_crtc_load_lut` fills that
/// palette in the same mode set. This crate does not load one, so setting it
/// showed dark greys as blue and green on the MacBook2,1 (2026-12-23) while
/// black and white looked right. The firmware ran the same plane with the
/// bit clear (`DSPBCNTR = 0x99000000`).
pub const DSPBCNTR_GAMMA_ENABLE: u32 = 1 << 30;
pub const DISPPLANE_SEL_PIPE_B: u32 = 1 << 24;
/// Trickle-feed disable (bit 14), **PCH-split only**.
///
/// Linux v2.6.39 `intel_display.c` guards the write with
/// `if (HAS_PCH_SPLIT(dev))` (line 2184-2186: "must disable"), and the later
/// guard in v4.4 `intel_display.c` line 2770-2771 narrows it to `IS_G4X(dev)`.
/// The 945GM is neither PCH-split nor G4X, so [`modeset_pipe_b`] must leave
/// the bit clear on this hardware. The constant stays exported so a future
/// PCH/G4X modeset can set it and [`crate::PlaneControl`] can decode it from
/// live state.
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h line 2572:
///   DISPPLANE_TRICKLE_FEED_DISABLE = (1<<14) /* Ironlake */
pub const DISPPLANE_TRICKLE_FEED_DISABLE: u32 = 1 << 14;

pub const REFCLK_KHZ: u32 = 96_000;

/// DPLL p1 field encoding for Gen3 (non-Gen2).
/// Linux v2.6.39 drivers/gpu/drm/i915/intel_display.c lines 4835-4844:
/// For non-Gen2 (including 945GM/Gen3), DPLL p1 is encoded as one-hot in bits 23:16:
///   DPLL_FPA01_P1_POST_DIV_MASK = 0x00ff0000 (bits 23:16)
/// (1 << (p1 - 1)) << 16.
/// The p1 value remains the numeric divisor in solver state; only its register field is one-hot.
#[inline]
fn encode_dpll_p1(p1: u32) -> u32 {
    // p1 in 1..=8, one-hot encoding: bit position (p1-1) shifted to bits 23:16
    (1 << (p1 - 1)) << 16
}

/// Aggregate M value for i9xx chips.
/// Linux v2.6.39 drivers/gpu/drm/i915/intel_display.c lines 114-115, 739-749:
///   i9xx aggregate M is 5 * (m1 + 2) + (m2 + 2)
/// The aggregate M must be in range 70..=120 inclusive for valid VCO.
#[inline]
fn aggregate_m(m1: u32, m2: u32) -> u32 {
    5 * (m1 + 2) + (m2 + 2)
}

/// Validate aggregate M is in acceptable range (70..=120).
#[inline]
fn valid_aggregate_m(m: u32) -> bool {
    (70..=120).contains(&m)
}

/// Validate candidate parameters (m1 > m2 for 945GM/Gen3 non-Pineview).
#[inline]
fn valid_candidate(m1: u32, m2: u32) -> bool {
    let m = aggregate_m(m1, m2);
    valid_aggregate_m(m) && m1 > m2
}

/// A computed DPLL/FP setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PllSetting {
    pub n: u32,
    pub m1: u32,
    pub m2: u32,
    pub p1: u32,
    pub p2: u32,
    pub vco_khz: u32,
    pub dot_khz: u32,
    pub fp0: u32,
    pub dpll: u32,
    pub dpll_vco_off: u32,
}

fn abs_diff(a: u32, b: u32) -> u32 {
    a.abs_diff(b)
}

/// Solve Gen3 LVDS PLL for a target dot clock (kHz).
///
/// Limits (issue #28 / i915): n 1..=6, m1 10..=22, m2 5..=9, p1 1..=8,
/// p = p1*p2 in 7..=98, vco 1_400_000..=2_800_000 kHz, dot 20_000..=400_000 kHz.
/// LVDS p2 is 14 when dot <= 112_000 kHz else 7.
///
/// Additional constraints (Linux v2.6.39 intel_display.c lines 739-749, 773-799):
///   i9xx aggregate M is 5 * (m1 + 2) + (m2 + 2) and must be 70..=120 inclusive.
///   945GM/Gen3 (non-Pineview) requires m1 > m2.
pub fn solve_pll(target_dot_khz: u32) -> Option<PllSetting> {
    if !(20_000..=400_000).contains(&target_dot_khz) {
        return None;
    }
    let p2: u32 = if target_dot_khz <= 112_000 { 14 } else { 7 };
    let mut best: Option<PllSetting> = None;
    let mut best_err: u32 = u32::MAX;

    let mut n: u32 = 1;
    while n <= 6 {
        let mut m1: u32 = 10;
        while m1 <= 22 {
            let mut m2: u32 = 5;
            while m2 <= 9 {
                if !valid_candidate(m1, m2) {
                    m2 += 1;
                    continue;
                }
                // vco = refclk * m / (n + 2)
                let vco_khz = (REFCLK_KHZ * aggregate_m(m1, m2)) / (n + 2);
                if (1_400_000..=2_800_000).contains(&vco_khz) {
                    let mut p1: u32 = 1;
                    while p1 <= 8 {
                        let p = p1 * p2;
                        if (7..=98).contains(&p) {
                            let dot_khz = vco_khz / p;
                            let err = abs_diff(dot_khz, target_dot_khz);
                            // Tie-break deterministically (smaller n,m1,m2,p1).
                            let better = match best {
                                None => true,
                                Some(cur) => {
                                    err < best_err
                                        || (err == best_err
                                            && (n, m1, m2, p1) < (cur.n, cur.m1, cur.m2, cur.p1))
                                }
                            };
                            if better {
                                best_err = err;
                                let fp0 = (n << 16) | (m1 << 8) | m2;
                                // DPLL: VCO enable, VGA mode disable, LVDS mode, p1 field (one-hot),
                                // p2 select bit, refclk default.
                                // p1 is one-hot encoded: (1 << (p1-1)) << 16 (Linux v2.6.39 intel_display.c:4835-4844).
                                let p2_bit = if p2 == 7 { DPLL_P2_POST_DIVIDE_7 } else { 0 };
                                let dpll_base = DPLL_VGA_MODE_DIS
                                    | DPLL_MODE_LVDS
                                    | encode_dpll_p1(p1)
                                    | p2_bit
                                    | DPLL_REFCLK_DEFAULT;
                                best = Some(PllSetting {
                                    n,
                                    m1,
                                    m2,
                                    p1,
                                    p2,
                                    vco_khz,
                                    dot_khz,
                                    fp0,
                                    dpll: dpll_base | DPLL_VCO_ENABLE,
                                    dpll_vco_off: dpll_base,
                                });
                            }
                        }
                        p1 += 1;
                    }
                }
                m2 += 1;
            }
            m1 += 1;
        }
        n += 1;
    }
    best
}

/// A CRTC mode line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mode {
    pub hdisplay: u32,
    pub hsync_start: u32,
    pub hsync_end: u32,
    pub htotal: u32,
    pub vdisplay: u32,
    pub vsync_start: u32,
    pub vsync_end: u32,
    pub vtotal: u32,
    pub dot_khz: u32,
    /// Sync polarity of the adjusted mode — the mode's "flags" in upstream
    /// terms. The modeset derives the LVDS port polarity from this field
    /// alone (upstream starts `lvds_sync` at zero, sets a bit only for a
    /// negative-sync flag and always reconciles the live register against
    /// the derived value; Linux v2.6.39 `intel_display.c` lines 4543,
    /// 5005-5020). A firmware-programmed polarity never survives a modeset
    /// whose mode disagrees with it.
    pub sync: PanelSync,
}

impl Mode {
    /// Reference 1280x800@60 timing used by the host tests and modeset
    /// examples (issue #28's VESA-like worked example; 71.885 MHz target →
    /// 72.000 MHz achievable via the PLL).
    ///
    /// NOT an EDID- or platform-verified panel mode: the authoritative
    /// MacBook2,1 panel descriptor (timing, polarity, channel mode) is only
    /// pinned from a real hardware EDID readback (issue #5, reemplazo#28),
    /// derived through [`crate::parse_base_block`] /
    /// [`crate::EdidBase::panel_mode`]. Nothing in this crate treats
    /// 1280x800 as universally valid.
    pub const MODE_1280X800_60: Self = Self {
        hdisplay: 1280,
        hsync_start: 1300, // hdisplay + front porch 20
        hsync_end: 1340,   // hsync_start + sync 40
        htotal: 1440,      // per issue #28 example
        vdisplay: 800,
        vsync_start: 801, // vdisplay + front porch 1
        vsync_end: 804,   // vsync_start + sync 3
        vtotal: 832,      // per issue #28 example
        dot_khz: 71_885,
        // Synthetic worked example, not a panel capture: +h/−v, the CVT
        // reduced-blanking polarity — the same mapping the crate's EDID
        // fixture uses (misc bit 1 set, bit 2 clear → +hsync, −vsync).
        sync: PanelSync {
            h: SyncPolarity::Positive,
            v: SyncPolarity::Negative,
        },
    };
}

/// Largest value storable in a Gen3 pipe-timing register field.
///
/// The pipe-timing registers (HTOTAL/HBLANK/HSYNC/VTOTAL/VBLANK/VSYNC) pack
/// two 13-bit fields, each holding `value - 1` (write packing per Linux
/// v2.6.39 `intel_display.c` lines 5099-5117; the 13-bit field width is the
/// Gen3 pipe-timing field width stated by issue #3, corroborated inside the
/// same register family by the v2.6.39 `i915_reg.h` TV timing masks —
/// `TV_HSYNC_END_MASK 0x1fff0000` / `TV_HTOTAL_MASK 0x00001fff`, lines
/// 1786-1789). So the largest representable value is 0x1FFF + 1 = 8192, and
/// 8193 is the first value a mask would silently truncate.
pub const MAX_TIMING_VALUE: u32 = 0x2000;

/// Largest dimension storable in the Gen3 PIPESRC/DSPSIZE fields.
///
/// PIPESRC and DSPSIZE pack two 12-bit fields holding `value - 1`: Linux
/// i915 reads PIPESRC with the mask `0x0fff0fff` (v4.4 `intel_display.c`
/// `intel_gen6_queue_flip`, lines 11016/11052) and caps Gen3 DRM modes at
/// 4096x4096 (v2.6.39 `intel_display.c` lines 7429-7430: `IS_GEN3` →
/// `max_width = max_height = 4096`). Largest representable value is
/// 0x0FFF + 1 = 4096; 4097 is the first truncated one.
pub const MAX_DIMENSION_VALUE: u32 = 0x1000;

/// Which Gen3 packed register field a mode value feeds (issue #3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedField {
    /// HTOTAL/HBLANK high or low 13-bit half.
    HTotal,
    /// HSYNC high or low 13-bit half.
    HSync,
    /// VTOTAL/VBLANK high or low 13-bit half.
    VTotal,
    /// VSYNC high or low 13-bit half.
    VSync,
    /// PIPESRC/DSPSIZE horizontal 12-bit dimension.
    HDisplay,
    /// PIPESRC/DSPSIZE vertical 12-bit dimension.
    VDisplay,
}

/// Typed refusal from [`encode_mode`] (issue #3): malformed input is
/// refused, never masked into a plausible but wrong hardware mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeError {
    /// Only 32bpp is encodable.
    Bpp,
    /// The timing ordering invariants (hdisplay ≤ hsync_start < hsync_end
    /// ≤ htotal, likewise vertical) do not hold.
    Ordering,
    /// `value` does not fit the Gen3 register field `field` and a mask
    /// would have encoded a different mode.
    FieldOverflow { field: PackedField, value: u32 },
}

/// Pack a timing pair into a Gen3 pipe-timing register half pair.
///
/// The `& 0x1FFF` masks the old encoding applied here are gone: [`encode_mode`]
/// proves every value ≤ [`MAX_TIMING_VALUE`] before packing, so a mask could
/// only hide a future validation drift (issue #3).
fn pack_timing(start: u32, end: u32) -> u32 {
    (end - 1) << 16 | (start - 1)
}

/// Encoded register values for a mode (pipe B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModeRegs {
    pub htotal: u32,
    pub hblank: u32,
    pub hsync: u32,
    pub vtotal: u32,
    pub vblank: u32,
    pub vsync: u32,
    pub pipesrc: u32,
    pub dspstride_bytes: u32,
    pub dspsize: u32,
}

/// Encode a mode line into pipe-B register values.
///
/// Fail-closed (issue #3): every packed field is validated against its real
/// Gen3 width *before* packing — 13-bit timing halves ([`MAX_TIMING_VALUE`])
/// and 12-bit PIPESRC/DSPSIZE dimensions ([`MAX_DIMENSION_VALUE`]) — and an
/// oversized value returns [`EncodeError::FieldOverflow`] naming the field,
/// instead of being masked into a different mode. Values are checked in a
/// fixed order: dimensions, then horizontal timing (sync start, sync end,
/// total), then vertical timing.
pub fn encode_mode(mode: &Mode, bpp: u32) -> Result<ModeRegs, EncodeError> {
    if bpp != 32 {
        return Err(EncodeError::Bpp);
    }
    if mode.hdisplay == 0
        || mode.vdisplay == 0
        || mode.htotal < mode.hdisplay
        || mode.vtotal < mode.vdisplay
        || mode.hsync_start < mode.hdisplay
        || mode.hsync_end <= mode.hsync_start
        || mode.htotal < mode.hsync_end
        || mode.vsync_start < mode.vdisplay
        || mode.vsync_end <= mode.vsync_start
        || mode.vtotal < mode.vsync_end
    {
        return Err(EncodeError::Ordering);
    }
    // Width checks, fixed order: dimensions (12-bit PIPESRC/DSPSIZE fields)
    // first, then horizontal timing, then vertical (13-bit fields). Each
    // half of every packed register is covered: HTOTAL/HBLANK halves are
    // hdisplay (≤ 4096 via the dimension check) and htotal; HSYNC halves
    // are hsync_start and hsync_end; PIPESRC/DSPSIZE halves are the
    // display dimensions themselves.
    for (value, max, field) in [
        (mode.hdisplay, MAX_DIMENSION_VALUE, PackedField::HDisplay),
        (mode.vdisplay, MAX_DIMENSION_VALUE, PackedField::VDisplay),
        (mode.hsync_start, MAX_TIMING_VALUE, PackedField::HSync),
        (mode.hsync_end, MAX_TIMING_VALUE, PackedField::HSync),
        (mode.htotal, MAX_TIMING_VALUE, PackedField::HTotal),
        (mode.vsync_start, MAX_TIMING_VALUE, PackedField::VSync),
        (mode.vsync_end, MAX_TIMING_VALUE, PackedField::VSync),
        (mode.vtotal, MAX_TIMING_VALUE, PackedField::VTotal),
    ] {
        if value > max {
            return Err(EncodeError::FieldOverflow { field, value });
        }
    }
    let bytes_per_pixel = bpp / 8;
    let stride = mode.hdisplay * bytes_per_pixel;
    Ok(ModeRegs {
        htotal: pack_timing(mode.hdisplay, mode.htotal),
        hblank: pack_timing(mode.hdisplay, mode.htotal),
        hsync: pack_timing(mode.hsync_start, mode.hsync_end),
        vtotal: pack_timing(mode.vdisplay, mode.vtotal),
        vblank: pack_timing(mode.vdisplay, mode.vtotal),
        vsync: pack_timing(mode.vsync_start, mode.vsync_end),
        // PIPESRC: (hdisplay-1)<<16 | (vdisplay-1), 12-bit halves
        // (Linux reads the register with mask 0x0fff0fff — see
        // MAX_DIMENSION_VALUE).
        pipesrc: (mode.hdisplay - 1) << 16 | (mode.vdisplay - 1),
        dspstride_bytes: stride,
        // DSPSIZE: (vdisplay-1)<<16 | (hdisplay-1), 12-bit halves
        // (non-PCH write order per Linux v2.6.39 intel_display.c
        // lines 5122-5129).
        dspsize: (mode.vdisplay - 1) << 16 | (mode.hdisplay - 1),
    })
}

/// Recorded MMIO write (reg, value) in program order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOp {
    pub reg: u32,
    pub value: u32,
}

/// Recorded quiescence wait, in program order — the fake's log of
/// [`Mmio::wait_vblank`] / [`Mmio::wait_pipe_off`] calls, so tests can pin
/// WHERE in the restore sequence the waits run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOp {
    /// [`Mmio::wait_vblank`] was called.
    Vblank,
    /// [`Mmio::wait_pipe_off`] was called.
    PipeOff,
}

/// A fake MMIO that records writes and waits and serves reads from a small
/// register file.
pub struct FakeMmio {
    pub writes: Vec<WriteOp>,
    reads: Vec<(u32, u32)>,
    /// Quiescence waits in program order. The default model is instant
    /// success (the hardware is always already quiesced); a test that needs
    /// a scripted timeout wraps this fake and returns
    /// [`QuiesceTimeout`] from the wait it wants to fail.
    pub waits: Vec<WaitOp>,
}

impl FakeMmio {
    pub fn new() -> Self {
        Self {
            writes: Vec::new(),
            reads: Vec::new(),
            waits: Vec::new(),
        }
    }
    pub fn set_read(&mut self, reg: u32, value: u32) {
        self.reads.push((reg, value));
    }
    #[cfg(test)]
    fn last_write(&self, reg: u32) -> Option<u32> {
        self.writes
            .iter()
            .rev()
            .find(|w| w.reg == reg)
            .map(|w| w.value)
    }
    pub fn write_index(&self, reg: u32, value: u32) -> Option<usize> {
        self.writes
            .iter()
            .position(|w| w.reg == reg && w.value == value)
    }
}

impl Default for FakeMmio {
    fn default() -> Self {
        Self::new()
    }
}

impl Mmio for FakeMmio {
    fn read32(&mut self, reg: u32) -> u32 {
        self.reads
            .iter()
            .rev()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
            .unwrap_or(0)
    }
    fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
        // keep a readable view of the last written value
        self.reads.push((reg, value));
        self.writes.push(WriteOp { reg, value });
        Ok(())
    }
    // Default model: instant success (the modeled hardware is always
    // already quiesced), recorded so tests can assert the wait sequence.
    // A scripted-timeout case wraps this fake — see the transaction tests.
    fn wait_vblank(&mut self) -> Result<(), QuiesceTimeout> {
        self.waits.push(WaitOp::Vblank);
        Ok(())
    }
    fn wait_pipe_off(&mut self) -> Result<(), QuiesceTimeout> {
        self.waits.push(WaitOp::PipeOff);
        Ok(())
    }
}

/// Compose the LVDS port value for a modeset from the live register value.
///
/// Linux v2.6.39 `intel_display.c` lines 4962-5022: the live LVDS value is
/// read and port enable, A0-A2/CLKA pair power, pipe selection and the
/// p2-dependent B0-B3/CLKB pair power are adjusted. Border, A3 (24-bit mode)
/// and dither stay exactly as the firmware set them: the source ORs
/// `lvds_border_bits` (panel-fitter state, line 4973), deliberately does not
/// touch A3 (lines 4994-4996) and adjusts dither only on Gen >= 4 (lines
/// 5000-5005 — the 945GM is Gen 3).
///
/// The sync-polarity bits are NOT preserved: the source derives `lvds_sync`
/// from the adjusted mode alone — it starts at zero (line 4543) and a bit is
/// set only for a negative-sync flag (lines 5005-5008) — then ALWAYS
/// reconciles the live register against that derived value (lines
/// 5009-5020: clear both polarity bits, OR `lvds_sync`). A mode with
/// positive syncs therefore clears firmware-programmed negative-sync bits;
/// keeping the firmware polarity would leave the port synced against the
/// mode the pipe is being programmed for.
fn compose_lvds(live: u32, p2: u32, sync: &PanelSync) -> u32 {
    let mut lvds = live;
    // Line 4964: temp |= LVDS_PORT_EN | LVDS_A0A2_CLKA_POWER_UP.
    lvds |= LVDS_PORT_EN | LVDS_A0A2_CLKA_POWER_UP;
    // Lines 4966-4971: pipe 1 selects pipe B (this crate is pipe-B-only).
    lvds |= LVDS_PIPE_B_SELECT;
    // Line 4973: temp |= dev_priv->lvds_border_bits — no panel-fitter state
    // exists here, the OR is a no-op and the live border bit survives.
    // Lines 4989-4992: B0-B3/CLKB pair power follows the solved p2
    // (7 = dual channel powers both pairs up, 14 = single channel clears
    // them); every other value takes the source's else branch.
    if p2 == 7 {
        lvds |= LVDS_B0B3_POWER_UP | LVDS_CLKB_POWER_UP;
    } else {
        lvds &= !(LVDS_B0B3_POWER_UP | LVDS_CLKB_POWER_UP);
    }
    // Lines 4543 + 5005-5008: `lvds_sync` starts at zero and a bit is set
    // exactly for a negative-sync flag of the adjusted mode.
    let mut lvds_sync = 0;
    if sync.h == SyncPolarity::Negative {
        lvds_sync |= LVDS_HSYNC_POLARITY;
    }
    if sync.v == SyncPolarity::Negative {
        lvds_sync |= LVDS_VSYNC_POLARITY;
    }
    // Lines 5009-5020: the live register is always reconciled against the
    // derived value. Upstream gates the rewrite on inequality only to skip
    // its DRM_INFO log; the resulting register value is identical.
    lvds &= !(LVDS_HSYNC_POLARITY | LVDS_VSYNC_POLARITY);
    lvds |= lvds_sync;
    lvds
}

/// Build the modeset write sequence for pipe B, following Linux v2.6.39
/// `intel_display.c` `intel_crtc_mode_set()` (issue #8 — the register-write
/// order below is the source's order, not an invention):
///
/// 1. `FP0_B`, then `DPLL_B` with the VCO disabled (lines 4932-4933).
/// 2. `LVDS` read-modify-write — "The LVDS pin pair needs to be on before
///    the DPLLs are enabled" (lines 4957-5022); port enable, A0-A2/CLKA
///    power, pipe select, the p2-dependent B0-B3/CLKB pair power and the
///    sync-polarity bits (derived from the adjusted mode, lines 4543 +
///    5005-5020) change, everything else is preserved from the live value
///    (`compose_lvds`).
/// 3. `DPLL_B` VCO enable (line 5045) plus the Gen < 4 pixel-multiplier
///    stability re-write of the same value (lines 5062-5068); the 945GM is
///    Gen 3 and takes the re-write branch.
/// 4. `FP1_B` = FP0 — no reduced clock is programmed, so the source's
///    low-frequency else branch writes the full fp to FP1 (lines 5071-5082).
/// 5. Pipe timing registers `HTOTAL_B`..`VSYNC_B` (lines 5099-5117).
/// 6. `DSPBSIZE`/`DSPBPOS` before `PIPESRC` (non-PCH order, lines 5122-5129).
/// 7. `PIPEBCONF` read-modify-write — the source seeds it from the live
///    register (line 4887) and clears the interlace field for progressive
///    modes (lines 5098-5106, write at 5142); `intel_enable_pipe` then sets
///    the enable bit by RMW, skipping the write when it is already set
///    (lines 1495-1522, called at line 5145).
/// 8. `DSPBCNTR` in the source's three phases: a fresh gamma + pipe-B select
///    control word without the enable bit (lines 4890-4899, write at 5155),
///    `intel_enable_plane`'s RMW of the enable bit (lines 1571-1585, called
///    at line 5158), then `intel_pipe_set_base`'s RMW of the live value that
///    selects the pixel format (lines 2155-2187). Trickle feed stays enabled:
///    the source sets `DISPPLANE_TRICKLE_FEED_DISABLE` only under
///    `if (HAS_PCH_SPLIT(dev))` (line 2184), and the 945GM is not PCH-split.
/// 9. `DSPBSTRIDE` then `DSPBADDR` (lines 2194, 2200) — the base write
///    latches the plane on Gen3.
///
/// Panel power sequencing is issue #7; backlight/SMC is not written. The
/// source's `udelay`/`POSTING_READ`/vblank waits are timing concerns owned by
/// the real MMIO layer, not this wire logic.
///
/// A write the backend refuses aborts the sequence with `None` — a dropped
/// write must never surface as success (this path has no snapshot, so the
/// rollback contract lives in [`crate::transaction::modeset_transactional`]).
///
/// Real-hardware bring-up must use
/// [`crate::transaction::modeset_transactional`], not this function: this
/// variant does not quiesce a firmware-owned scanout first, and on 945
/// silicon the FP/DPLL and pipe-timing writes of an ENABLED pipe are
/// ignored (the 2026-12-19 MacBook evidence recorded in
/// [`crate::transaction`]'s module docs).
pub fn modeset_pipe_b<M: Mmio>(
    mmio: &mut M,
    mode: &Mode,
    fb_phys: u32,
    bpp: u32,
) -> Option<ModeRegs> {
    let pll = solve_pll(mode.dot_khz)?;
    // The modeset surface stays Option-based (the kernel consumes it that
    // way); a typed encode refusal — including the issue #3 field-overflow
    // refusals — simply aborts the modeset.
    let regs = encode_mode(mode, bpp).ok()?;

    // 1) FP0, then DPLL with the VCO disabled (lines 4932-4933).
    mmio.write32(REG_FP0_B, pll.fp0).ok()?;
    mmio.write32(REG_DPLL_B, pll.dpll_vco_off).ok()?;

    // 2) LVDS read-modify-write, before the DPLL is enabled (lines 4957-5022).
    let lvds_live = mmio.read32(REG_LVDS);
    mmio.write32(REG_LVDS, compose_lvds(lvds_live, pll.p2, &mode.sync))
        .ok()?;

    // 3) DPLL VCO enable (line 5045), then the Gen < 4 pixel-multiplier
    //    stability re-write of the same value (lines 5062-5068).
    mmio.write32(REG_DPLL_B, pll.dpll).ok()?;
    mmio.write32(REG_DPLL_B, pll.dpll).ok()?;

    // 4) FP1 = FP0 (no reduced clock; lines 5071-5082).
    mmio.write32(REG_FP1_B, pll.fp0).ok()?;

    // 5) Pipe timings (lines 5099-5117).
    mmio.write32(REG_HTOTAL_B, regs.htotal).ok()?;
    mmio.write32(REG_HBLANK_B, regs.hblank).ok()?;
    mmio.write32(REG_HSYNC_B, regs.hsync).ok()?;
    mmio.write32(REG_VTOTAL_B, regs.vtotal).ok()?;
    mmio.write32(REG_VBLANK_B, regs.vblank).ok()?;
    mmio.write32(REG_VSYNC_B, regs.vsync).ok()?;

    // 6) DSPSIZE/DSPPOS before PIPESRC on non-PCH (lines 5122-5129).
    mmio.write32(REG_DSPBSIZE, regs.dspsize).ok()?;
    mmio.write32(REG_DSPBPOS, 0).ok()?;
    mmio.write32(REG_PIPEBSRC, regs.pipesrc).ok()?;

    // 7) PIPECONF read-modify-write: seed from the live register (line 4887),
    //    clear the interlace field for the progressive modes this crate
    //    encodes (lines 5098-5106, write at 5142). Every other bit — BPC,
    //    gamma, dither, double-wide — survives untouched. The cleared pattern
    //    is exactly the source's clear mask in this branch,
    //    `pipeconf &= ~PIPECONF_INTERLACE_W_FIELD_INDICATION` (i915_reg.h line
    //    2280, `6 << 21`), reproduced verbatim: upstream has no
    //    `PIPECONF_INTERLACE_MASK` in v2.6.39 (it arrived in later kernels),
    //    so other interlace encodings are left as the cited revision leaves
    //    them.
    let pipeconf = mmio.read32(REG_PIPEBCONF) & !PIPECONF_INTERLACE_W_FIELD_INDICATION;
    mmio.write32(REG_PIPEBCONF, pipeconf).ok()?;
    // intel_enable_pipe (lines 1495-1522, called at 5145): re-read and set
    // the enable bit only when it is clear.
    let pipeconf_live = mmio.read32(REG_PIPEBCONF);
    if pipeconf_live & PIPECONF_ENABLE == 0 {
        mmio.write32(REG_PIPEBCONF, pipeconf_live | PIPECONF_ENABLE)
            .ok()?;
    }

    // 8) DSPBCNTR phase 1 (lines 4890-4899, write at 5155): fresh gamma +
    //    pipe-B select, deliberately without the enable bit — the source
    //    enables the plane afterwards by RMW. The pixel-format field comes
    //    later, from the base update.
    //    Unlike upstream the gamma bit stays CLEAR: see
    //    [`DSPBCNTR_GAMMA_ENABLE`].
    mmio.write32(REG_DSPBCNTR, DISPPLANE_SEL_PIPE_B).ok()?;
    // Phase 2 — intel_enable_plane (lines 1571-1585, called at 5158): RMW of
    // the enable bit, skipped when already set.
    let dspcntr_live = mmio.read32(REG_DSPBCNTR);
    if dspcntr_live & DSPCNTR_ENABLE == 0 {
        mmio.write32(REG_DSPBCNTR, dspcntr_live | DSPCNTR_ENABLE)
            .ok()?;
    }
    // Phase 3 — intel_pipe_set_base (lines 2155-2187): read-modify-write the
    // live value to select 32bpp-no-alpha, keeping every unrelated bit. On
    // this path the source's `dspcntr &= ~DISPPLANE_PIXFORMAT_MASK` step is a
    // no-op — phase 1 already wrote a control word whose format field is 0 —
    // so the OR below is the source's clear-then-set with the clear proven
    // unnecessary. Trickle feed is not disabled: line 2184 sets it only for
    // `HAS_PCH_SPLIT(dev)`, and the 945GM is not PCH-split.
    let dspcntr_base = mmio.read32(REG_DSPBCNTR) | DSPCNTR_32BPP_NO_ALPHA;
    mmio.write32(REG_DSPBCNTR, dspcntr_base).ok()?;

    // 9) Stride then base (lines 2194, 2200); DSPBADDR latches the plane on
    //    Gen3.
    mmio.write32(REG_DSPBSTRIDE, regs.dspstride_bytes).ok()?;
    mmio.write32(REG_DSPBADDR, fb_phys).ok()?;

    Some(regs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_gma950() {
        assert!(is_gma950(VENDOR_INTEL, DEVICE_GMA950));
        assert!(is_gma950(VENDOR_INTEL, DEVICE_GMA950_MOBILE));
        assert!(!is_gma950(VENDOR_INTEL, 0x1234));
        assert!(!is_gma950(0x11ab, 0x4362));
    }

    #[test]
    fn pll_solves_1280x800_60_to_72mhz() {
        // issue #28 worked example: 1280x800@60 target 71.885 MHz
        // -> n=2, m1=13, m2=7, p1=2, p2=14 => 72.000 MHz, FP0=0x00020D07.
        let pll = solve_pll(71_885).expect("pll solution");
        assert_eq!(pll.n, 2);
        assert_eq!(pll.m1, 13);
        assert_eq!(pll.m2, 7);
        assert_eq!(pll.p1, 2);
        assert_eq!(pll.p2, 14);
        assert_eq!(pll.dot_khz, 72_000);
        assert_eq!(pll.vco_khz, 2_016_000);
        assert_eq!(pll.fp0, 0x0002_0D07);
        // DPLL off then on: VCO enable bit set on the on value only.
        assert_eq!(pll.dpll_vco_off & DPLL_VCO_ENABLE, 0);
        assert_ne!(pll.dpll & DPLL_VCO_ENABLE, 0);
        // LVDS mode, VGA mode dis, p2=14 (bit 24 clear), p1 one-hot in bits 23:16.
        assert_eq!((pll.dpll >> 26) & 0x3, 2); // DPLLB_MODE_LVDS
        assert_ne!(pll.dpll & DPLL_VGA_MODE_DIS, 0);
        assert_eq!(pll.dpll & DPLL_P2_POST_DIVIDE_7, 0); // p2=14
        // p1=2 is one-hot encoded: (1 << (p1-1)) << 16 = 0x0002_0000
        // Extracted from bits 23:16 using DPLL_FPA01_P1_POST_DIV_MASK = 0x00ff0000
        assert_eq!(((pll.dpll >> 16) & 0xff), 2);
        // The exact value from the issue's worked example.
        assert_eq!(pll.dpll, 0x9802_0000);
        assert_eq!(pll.dpll_vco_off, 0x1802_0000);
    }

    #[test]
    fn pll_rejects_out_of_range() {
        assert!(solve_pll(0).is_none());
        assert!(solve_pll(10_000).is_none());
        assert!(solve_pll(500_000).is_none());
    }

    #[test]
    fn mode_encodes_1280x800() {
        let m = Mode::MODE_1280X800_60;
        let r = encode_mode(&m, 32).expect("encode");
        // HTOTAL = (1440-1)<<16 | (1280-1)
        assert_eq!(r.htotal, ((1440 - 1) << 16) | (1280 - 1));
        assert_eq!(r.hblank, ((1440 - 1) << 16) | (1280 - 1));
        assert_eq!(r.hsync, ((1340 - 1) << 16) | (1300 - 1));
        assert_eq!(r.vtotal, ((832 - 1) << 16) | (800 - 1));
        assert_eq!(r.vblank, ((832 - 1) << 16) | (800 - 1));
        assert_eq!(r.vsync, ((804 - 1) << 16) | (801 - 1));
        // PIPESRC: (hdisplay-1)<<16 | (vdisplay-1)
        assert_eq!(r.pipesrc, ((1280 - 1) << 16) | (800 - 1));
        // DSPSIZE: (vdisplay-1)<<16 | (hdisplay-1)
        assert_eq!(r.dspsize, ((800 - 1) << 16) | (1280 - 1));
        assert_eq!(r.dspstride_bytes, 1280 * 4);
    }

    #[test]
    fn encode_rejects_bad_modes() {
        let mut m = Mode::MODE_1280X800_60;
        assert_eq!(encode_mode(&m, 16), Err(EncodeError::Bpp)); // only 32bpp
        m.htotal = 1000; // < hsync_end
        assert_eq!(encode_mode(&m, 32), Err(EncodeError::Ordering));
    }

    // --- Tests for issue #3 (register-field overflow is refused, not masked) ---

    #[test]
    fn htotal_field_boundary() {
        // Largest accepted: the 13-bit HTOTAL half holds htotal-1, so
        // htotal = 0x1FFF + 1 = 8192 still fits.
        let m = Mode {
            htotal: 8192,
            ..Mode::MODE_1280X800_60
        };
        assert!(encode_mode(&m, 32).is_ok());
        // First rejected: 8193-1 = 0x2000 needs 14 bits. The old masked
        // encoder silently wrote (8192 & 0x1FFF) = 0 — a total of 1.
        let m = Mode {
            htotal: 8193,
            ..Mode::MODE_1280X800_60
        };
        assert_eq!(
            encode_mode(&m, 32),
            Err(EncodeError::FieldOverflow {
                field: PackedField::HTotal,
                value: 8193
            })
        );
    }

    #[test]
    fn vtotal_field_boundary() {
        let m = Mode {
            vtotal: 8192,
            ..Mode::MODE_1280X800_60
        };
        assert!(encode_mode(&m, 32).is_ok());
        let m = Mode {
            vtotal: 8193,
            ..Mode::MODE_1280X800_60
        };
        assert_eq!(
            encode_mode(&m, 32),
            Err(EncodeError::FieldOverflow {
                field: PackedField::VTotal,
                value: 8193
            })
        );
    }

    #[test]
    fn hsync_field_boundaries() {
        // Sync coordinates feed the HSYNC halves: largest consistent mode
        // has hsync_start = 8191, hsync_end = htotal = 8192.
        let m = Mode {
            hsync_start: 8191,
            hsync_end: 8192,
            htotal: 8192,
            ..Mode::MODE_1280X800_60
        };
        assert!(encode_mode(&m, 32).is_ok());
        // First rejected hsync_end (with hsync_start still in range):
        // hsync_end - 1 = 0x2000 needs 14 bits; the check order surfaces
        // hsync_end before htotal.
        let m = Mode {
            hsync_end: 8193,
            htotal: 8193,
            ..Mode::MODE_1280X800_60
        };
        assert_eq!(
            encode_mode(&m, 32),
            Err(EncodeError::FieldOverflow {
                field: PackedField::HSync,
                value: 8193
            })
        );
        // First rejected hsync_start: any consistent mode with
        // hsync_start = 8193 needs hsync_end >= 8194, and the fixed check
        // order reports the pushed field itself.
        let m = Mode {
            hsync_start: 8193,
            hsync_end: 8194,
            htotal: 8194,
            ..Mode::MODE_1280X800_60
        };
        assert_eq!(
            encode_mode(&m, 32),
            Err(EncodeError::FieldOverflow {
                field: PackedField::HSync,
                value: 8193
            })
        );
    }

    #[test]
    fn vsync_field_boundaries() {
        let m = Mode {
            vsync_start: 8191,
            vsync_end: 8192,
            vtotal: 8192,
            ..Mode::MODE_1280X800_60
        };
        assert!(encode_mode(&m, 32).is_ok());
        let m = Mode {
            vsync_end: 8193,
            vtotal: 8193,
            ..Mode::MODE_1280X800_60
        };
        assert_eq!(
            encode_mode(&m, 32),
            Err(EncodeError::FieldOverflow {
                field: PackedField::VSync,
                value: 8193
            })
        );
        let m = Mode {
            vsync_start: 8193,
            vsync_end: 8194,
            vtotal: 8194,
            ..Mode::MODE_1280X800_60
        };
        assert_eq!(
            encode_mode(&m, 32),
            Err(EncodeError::FieldOverflow {
                field: PackedField::VSync,
                value: 8193
            })
        );
    }

    #[test]
    fn dimension_field_boundaries() {
        // Dimensions feed the 12-bit PIPESRC/DSPSIZE halves: largest
        // accepted is 4096 = 0x0FFF + 1, first rejected 4097.
        let m = Mode {
            hdisplay: 4096,
            hsync_start: 4096,
            hsync_end: 4097,
            htotal: 4097,
            ..Mode::MODE_1280X800_60
        };
        assert!(encode_mode(&m, 32).is_ok());
        let m = Mode {
            hdisplay: 4097,
            hsync_start: 4097,
            hsync_end: 4098,
            htotal: 4098,
            ..Mode::MODE_1280X800_60
        };
        assert_eq!(
            encode_mode(&m, 32),
            Err(EncodeError::FieldOverflow {
                field: PackedField::HDisplay,
                value: 4097
            })
        );
        // Vertical mirror.
        let m = Mode {
            vdisplay: 4096,
            vsync_start: 4096,
            vsync_end: 4097,
            vtotal: 4097,
            ..Mode::MODE_1280X800_60
        };
        assert!(encode_mode(&m, 32).is_ok());
        let m = Mode {
            vdisplay: 4097,
            vsync_start: 4097,
            vsync_end: 4098,
            vtotal: 4098,
            ..Mode::MODE_1280X800_60
        };
        assert_eq!(
            encode_mode(&m, 32),
            Err(EncodeError::FieldOverflow {
                field: PackedField::VDisplay,
                value: 4097
            })
        );
    }

    #[test]
    fn max_13bit_mode_packs_exact_fields() {
        // The largest all-13-bit mode packs every half at its exact
        // boundary value 0x1FFF — byte-identical to what the packing must
        // produce, with no mask in the path.
        let m = Mode {
            hsync_start: 8191,
            hsync_end: 8192,
            htotal: 8192,
            vsync_start: 8191,
            vsync_end: 8192,
            vtotal: 8192,
            ..Mode::MODE_1280X800_60
        };
        let r = encode_mode(&m, 32).expect("max timing mode encodes");
        assert_eq!(r.htotal, (8192 - 1) << 16 | (1280 - 1));
        assert_eq!(r.hblank, (8192 - 1) << 16 | (1280 - 1));
        assert_eq!(r.hsync, (8192 - 1) << 16 | (8191 - 1));
        assert_eq!(r.vtotal, (8192 - 1) << 16 | (800 - 1));
        assert_eq!(r.vblank, (8192 - 1) << 16 | (800 - 1));
        assert_eq!(r.vsync, (8192 - 1) << 16 | (8191 - 1));
    }

    #[test]
    fn modeset_sequence_order_and_values() {
        let mut mmio = FakeMmio::new();
        // Seed live firmware state so a blind full-register write (the issue
        // #8 bug) cannot satisfy this test: the LVDS write must be the
        // read-modify-write composition of this value and the PIPECONF writes
        // must preserve it.
        // LVDS: border + A3 (24-bit) + dither + both polarity bits, port
        // off, pipe pairs down.
        let lvds_seed = LVDS_BORDER_ENABLE
            | LVDS_A3_POWER_UP
            | LVDS_ENABLE_DITHER
            | LVDS_VSYNC_POLARITY
            | LVDS_HSYNC_POLARITY;
        mmio.set_read(REG_LVDS, lvds_seed);
        // PIPECONF: gamma + dither enabled + dither type ST1, pipe disabled.
        let pipeconf_seed: u32 = (1 << 24) | (1 << 4) | (1 << 2);
        mmio.set_read(REG_PIPEBCONF, pipeconf_seed);

        let mode = Mode::MODE_1280X800_60;
        let fb = 0xC000_0000u32;
        let regs = modeset_pipe_b(&mut mmio, &mode, fb, 32).expect("modeset");

        // 1280x800@60 solves p2 = 14: the LVDS write must be the seeded state
        // plus port enable / A0-A2 power / pipe-B select and minus the
        // dual-channel pair power. The polarity is derived from the mode,
        // not preserved: MODE_1280X800_60 declares +hsync/−vsync, so the
        // derived `lvds_sync` is LVDS_VSYNC_POLARITY only — the seeded
        // HSYNC bit is reconciled away (upstream lines 4543 + 5005-5020).
        // The expectation is spelled out from the register constants, NOT
        // via `compose_lvds`, so a wrong p2-dependent pair power fails this
        // test instead of moving the expectation with the bug (issue #8
        // acceptance gate).
        let expected_lvds = ((lvds_seed & !LVDS_HSYNC_POLARITY)
            | LVDS_PORT_EN
            | LVDS_PIPE_B_SELECT
            | LVDS_A0A2_CLKA_POWER_UP)
            & !(LVDS_B0B3_POWER_UP | LVDS_CLKB_POWER_UP);
        assert_ne!(expected_lvds, lvds_seed, "p2=14 must change the value");
        let lvds_i = mmio.write_index(REG_LVDS, expected_lvds).unwrap();
        assert_eq!(
            mmio.writes.iter().filter(|w| w.reg == REG_LVDS).count(),
            1,
            "exactly one LVDS read-modify-write"
        );
        let fp0_i = mmio.write_index(REG_FP0_B, 0x0002_0D07).unwrap();
        let dpll_off_i = mmio.write_index(REG_DPLL_B, 0x1802_0000).unwrap();
        let dpll_on_i = mmio.write_index(REG_DPLL_B, 0x9802_0000).unwrap();
        let dpll_on2_i = dpll_on_i
            + 1
            + mmio.writes[dpll_on_i + 1..]
                .iter()
                .position(|w| w.reg == REG_DPLL_B && w.value == 0x9802_0000)
                .expect("second DPLL-on write (Gen<4 pixel-multiplier re-write)");
        let fp1_i = mmio.write_index(REG_FP1_B, 0x0002_0D07).unwrap();
        let htotal_i = mmio.write_index(REG_HTOTAL_B, regs.htotal).unwrap();
        let dspsize_i = mmio.write_index(REG_DSPBSIZE, regs.dspsize).unwrap();
        let pipesrc_i = mmio.write_index(REG_PIPEBSRC, regs.pipesrc).unwrap();
        let pipeconf_i = mmio.write_index(REG_PIPEBCONF, pipeconf_seed).unwrap();
        let pipeconf_en_i = mmio
            .write_index(REG_PIPEBCONF, pipeconf_seed | PIPECONF_ENABLE)
            .unwrap();
        // Plane control phases: fresh control word (no enable, no pixel
        // format), then enable, then pixel format (no trickle feed on a
        // non-PCH Gen3 — v2.6.39 line 2184).
        let dspcntr_fresh = DISPPLANE_SEL_PIPE_B;
        let dspcntr_fresh_i = mmio.write_index(REG_DSPBCNTR, dspcntr_fresh).unwrap();
        let dspcntr_en_i = mmio
            .write_index(REG_DSPBCNTR, dspcntr_fresh | DSPCNTR_ENABLE)
            .unwrap();
        let dspcntr_pixfmt_i = mmio
            .write_index(
                REG_DSPBCNTR,
                dspcntr_fresh | DSPCNTR_ENABLE | DSPCNTR_32BPP_NO_ALPHA,
            )
            .unwrap();
        let stride_i = mmio
            .write_index(REG_DSPBSTRIDE, regs.dspstride_bytes)
            .unwrap();
        let addr_i = mmio.write_index(REG_DSPBADDR, fb).unwrap();

        // Linux v2.6.39 intel_display.c: FP0 + DPLL-off (4932-4933), LVDS
        // RMW (4957-5022), DPLL VCO on + Gen<4 re-write (5045, 5062-5068),
        // FP1 (5080), timings (5099-5117), DSPSIZE/POS then PIPESRC
        // (5122-5129), PIPECONF + enable (5142-5145), DSPCNTR phases
        // (5155-5158, 2155-2187), stride then base (2194, 2200).
        assert!(fp0_i < dpll_off_i, "FP0 before DPLL off");
        assert!(dpll_off_i < lvds_i, "DPLL off before LVDS");
        assert!(lvds_i < dpll_on_i, "LVDS before DPLL VCO enable");
        assert!(dpll_on_i < dpll_on2_i, "Gen<4 pixel-multiplier re-write");
        assert!(dpll_on2_i < fp1_i, "FP1 after DPLL");
        assert!(fp1_i < htotal_i, "FP1 before timings");
        assert!(htotal_i < dspsize_i, "timings before DSPSIZE");
        assert!(dspsize_i < pipesrc_i, "DSPSIZE/DSPPOS before PIPESRC");
        assert!(pipesrc_i < pipeconf_i, "PIPESRC before PIPECONF");
        assert!(pipeconf_i < pipeconf_en_i, "PIPECONF before its enable");
        assert!(pipeconf_en_i < dspcntr_fresh_i, "pipe on before plane");
        assert!(
            dspcntr_fresh_i < dspcntr_en_i,
            "fresh control before enable"
        );
        assert!(
            dspcntr_en_i < dspcntr_pixfmt_i,
            "enable before pixel format"
        );
        assert!(dspcntr_pixfmt_i < stride_i, "plane control before stride");
        assert!(stride_i < addr_i, "stride before base");

        // Exactly one DPLL-off write and two identical DPLL-on writes
        // (VCO enable + Gen < 4 pixel-multiplier stability re-write).
        let dpll_writes: Vec<u32> = mmio
            .writes
            .iter()
            .filter(|w| w.reg == REG_DPLL_B)
            .map(|w| w.value)
            .collect();
        assert_eq!(dpll_writes, [0x1802_0000, 0x9802_0000, 0x9802_0000]);

        // sanity: key register values
        assert_eq!(
            mmio.last_write(REG_PIPEBSRC),
            Some(((1280 - 1) << 16) | (800 - 1))
        );
        assert_eq!(
            mmio.last_write(REG_DSPBSIZE),
            Some(((800 - 1) << 16) | (1280 - 1))
        );
        assert_eq!(mmio.last_write(REG_DSPBPOS), Some(0));
        // The written stateful values are the RMW compositions, never blind
        // constants: seeded unrelated bits survive, required bits change.
        assert_eq!(mmio.last_write(REG_LVDS), Some(expected_lvds));
        assert_eq!(
            mmio.last_write(REG_PIPEBCONF),
            Some(pipeconf_seed | PIPECONF_ENABLE)
        );
    }

    // --- Tests for issue #4 fixes ---

    #[test]
    fn lvds_power_up_constant_is_correct() {
        // Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h lines 1462-1464:
        //   LVDS_A0A2_CLKA_POWER_UP = (3 << 8)
        assert_eq!(LVDS_A0A2_CLKA_POWER_UP, 3 << 8);
        assert_eq!(LVDS_A0A2_CLKA_POWER_MASK, 3 << 8);
        assert_eq!(LVDS_A0A2_CLKA_POWER_DOWN, 0);
    }

    #[test]
    fn dpll_p1_encoding_one_hot() {
        // Linux v2.6.39 drivers/gpu/drm/i915/intel_display.c lines 4835-4844:
        //   DPLL_FPA01_P1_POST_DIV_MASK = 0x00ff0000 (bits 23:16)
        // One-hot encoding: p1=1 maps to bit 16, p1=8 maps to bit 23.
        // Literal expected table derived from Linux v2.6.39:
        const EXPECTED: [(u32, u32); 8] = [
            (1, 0x0001_0000),
            (2, 0x0002_0000),
            (3, 0x0004_0000),
            (4, 0x0008_0000),
            (5, 0x0010_0000),
            (6, 0x0020_0000),
            (7, 0x0040_0000),
            (8, 0x0080_0000),
        ];
        for &(p1, expected) in EXPECTED.iter() {
            let encoded = encode_dpll_p1(p1);
            assert_eq!(encoded, expected, "p1={}", p1);
        }
    }

    #[test]
    fn aggregate_m_boundaries() {
        // Aggregate M must be 70..=120 inclusive.
        // Valid boundaries
        assert!(valid_aggregate_m(70));
        assert!(valid_aggregate_m(120));
        // Invalid boundaries
        assert!(!valid_aggregate_m(69));
        assert!(!valid_aggregate_m(121));
    }

    #[test]
    fn candidate_validation_rejects_invalid_candidates() {
        // Test aggregate-M-invalid candidate: m1=10, m2=5 => M=67 < 70
        assert!(
            !valid_candidate(10, 5),
            "m1=10, m2=5 => M=67 < 70, should be rejected"
        );

        // Test aggregate-valid but m1 <= m2 candidate: m1=10, m2=10 => M=72, m1 not > m2
        assert!(
            !valid_candidate(10, 10),
            "m1=10, m2=10 => M=72, m1 not > m2, should be rejected"
        );

        // Test valid candidate: m1=20, m2=6 => M=118, m1 > m2
        assert!(
            valid_candidate(20, 6),
            "m1=20, m2=6 => M=118, valid candidate"
        );
    }

    #[test]
    fn solve_27mhz_rejects_invalid_candidates() {
        // 27 MHz (27_000 kHz) solve should reject candidates with aggregate M outside 70..=120
        // and select a valid candidate with aggregate M in range.
        // Target: 27_000 kHz
        // Expected: n=3, m1=20, m2=6, p1=6, p2=14
        // Aggregate M = 5 * (20 + 2) + (6 + 2) = 118
        // VCO = 96_000 * 118 / (3 + 2) = 2_265_600 kHz
        // dot = 2_265_600 / (6 * 14) = 26_971.43... kHz
        // error = |26_971 - 27_000| = 29 kHz
        let pll = solve_pll(27_000).expect("27 MHz solution");
        assert_eq!(pll.n, 3);
        assert_eq!(pll.m1, 20);
        assert_eq!(pll.m2, 6);
        assert_eq!(pll.p1, 6);
        assert_eq!(pll.p2, 14);
        // Verify m1 > m2 constraint (945GM/Gen3 non-Pineview)
        assert!(pll.m1 > pll.m2);
        // Verify aggregate M is in valid range
        let m = aggregate_m(pll.m1, pll.m2);
        assert!(valid_aggregate_m(m));
        assert_eq!(m, 118);
        // Verify VCO and dot
        assert_eq!(pll.vco_khz, 2_265_600);
        assert_eq!(pll.dot_khz, 26_971);
        assert_eq!(pll.fp0, (3 << 16) | (20 << 8) | 6);
        // Verify the error is exactly 27 MHz ± 29 kHz
        assert_eq!(pll.dot_khz.abs_diff(27_000), 29);
    }

    #[test]
    fn plane_b_modeset_selects_pipe_b_without_the_unloaded_palette() {
        // Execute modeset_pipe_b and verify the final DSPBCNTR write against
        // the source-derived literal: enable (31) +
        // 32bpp-no-alpha (29:26 = 6) + pipe-B select (24) = 0x9900_0000,
        // the value the MacBook2,1 firmware itself ran. The
        // enable bit arrives via intel_enable_plane's RMW and the pixel
        // format via intel_pipe_set_base's RMW (issue #8). Trickle-feed
        // disable (bit 14) is deliberately absent: Linux v2.6.39
        // intel_display.c line 2184 sets it only under
        // `if (HAS_PCH_SPLIT(dev))`, and the 945GM is not PCH-split.
        // Linux v2.6.39 intel_display.c / i915_reg.h:
        //   DSPCNTR_ENABLE = 1 << 31
        //   DSPCNTR_32BPP_NO_ALPHA = 6 << 26
        //   DISPPLANE_SEL_PIPE_B = 1 << 24
        let mut mmio = FakeMmio::new();
        let mode = Mode::MODE_1280X800_60;
        let fb = 0xC000_0000u32;
        let _regs = modeset_pipe_b(&mut mmio, &mode, fb, 32).expect("modeset");

        // Verify the actual DSPBCNTR write value against source-derived literal
        let expected_plane_ctrl: u32 = 0x9900_0000;
        assert_eq!(
            mmio.last_write(REG_DSPBCNTR),
            Some(expected_plane_ctrl),
            "REG_DSPBCNTR should be 0x9900_0000 (enable + 32bpp + pipe-B)"
        );

        // Verify the value has correct bit composition
        let plane_ctrl = mmio.last_write(REG_DSPBCNTR).unwrap();
        assert!(plane_ctrl & DSPCNTR_ENABLE != 0, "enable bit set");
        assert_eq!(
            plane_ctrl & DSPBCNTR_GAMMA_ENABLE,
            0,
            "no palette is loaded, so pixels must bypass it"
        );
        assert!(
            plane_ctrl & DISPPLANE_SEL_PIPE_B != 0,
            "pipe-B select bit set"
        );
        assert_eq!((plane_ctrl >> 26) & 0xf, 0b0110, "32bpp-no-alpha bits");
        assert_eq!(
            plane_ctrl & DISPPLANE_TRICKLE_FEED_DISABLE,
            0,
            "trickle feed stays enabled on a non-PCH Gen3 (v2.6.39 line 2184)"
        );
    }

    // --- Tests for issue #8 (live LVDS/PIPECONF/DSPCNTR preservation) ---

    #[test]
    fn lvds_rmw_clears_firmware_polarity_for_a_positive_sync_mode() {
        // The LVDS polarity is derived from the adjusted mode, never
        // preserved (upstream intel_display.c line 4543 starts `lvds_sync`
        // at zero, lines 5005-5008 set a bit only for a negative flag,
        // lines 5009-5020 always reconcile): firmware latches both polarity
        // bits, the mode declares positive syncs — both bits must end
        // CLEAR. Firmware-style live value otherwise: port disabled,
        // dual-channel pairs powered, 24-bit (A3) mode, dither, border.
        // 1280x800@60 solves p2 = 14 (single channel), so the modeset must
        // clear B0-B3/CLKB too.
        let mode = Mode {
            sync: PanelSync {
                h: SyncPolarity::Positive,
                v: SyncPolarity::Positive,
            },
            ..Mode::MODE_1280X800_60
        };
        let seed = LVDS_ENABLE_DITHER
            | LVDS_VSYNC_POLARITY
            | LVDS_HSYNC_POLARITY
            | LVDS_BORDER_ENABLE
            | LVDS_A3_POWER_UP
            | LVDS_CLKB_POWER_UP
            | LVDS_B0B3_POWER_UP;
        assert_eq!(solve_pll(mode.dot_khz).unwrap().p2, 14);

        let mut mmio = FakeMmio::new();
        mmio.set_read(REG_LVDS, seed);
        modeset_pipe_b(&mut mmio, &mode, 0xC000_0000, 32).expect("modeset");

        let written = mmio.last_write(REG_LVDS).expect("LVDS written");
        // Required bits change: port on, pipe B, A0-A2/CLKA powered,
        // dual-channel pairs cleared (p2 = 14).
        assert_ne!(written & LVDS_PORT_EN, 0);
        assert_eq!(written & LVDS_PIPE_MASK, LVDS_PIPE_B_SELECT);
        assert_eq!(written & LVDS_A0A2_CLKA_POWER_MASK, LVDS_A0A2_CLKA_POWER_UP);
        assert_eq!(written & LVDS_B0B3_POWER_MASK, 0, "p2=14 clears B0-B3");
        assert_eq!(written & LVDS_CLKB_POWER_MASK, 0, "p2=14 clears CLKB");
        // The derived polarity for a positive/positive mode is zero: both
        // firmware negative-sync bits are reconciled away, not preserved.
        assert_eq!(
            written & (LVDS_HSYNC_POLARITY | LVDS_VSYNC_POLARITY),
            0,
            "a positive-sync mode clears firmware polarity bits"
        );
        // Unrelated firmware bits survive bit-exact.
        let untouched = LVDS_ENABLE_DITHER | LVDS_BORDER_ENABLE | LVDS_A3_POWER_MASK;
        assert_eq!(written & untouched, seed & untouched);
        // ...and the whole value is exactly the RMW composition: the seeded
        // dual-channel pair power is cleared because p2 = 14, and the
        // derived polarity (positive/positive → no bits) replaces the
        // seeded one.
        assert_eq!(
            written,
            (seed | LVDS_PORT_EN | LVDS_PIPE_B_SELECT | LVDS_A0A2_CLKA_POWER_UP)
                & !(LVDS_B0B3_POWER_MASK
                    | LVDS_CLKB_POWER_MASK
                    | LVDS_HSYNC_POLARITY
                    | LVDS_VSYNC_POLARITY)
        );
        // The DPLL follows the solved p2: divide-by-7 bit clear.
        let dpll = mmio.last_write(REG_DPLL_B).expect("DPLL written");
        assert_eq!(dpll & DPLL_P2_POST_DIVIDE_7, 0, "p2=14 DPLL bit");
    }

    #[test]
    fn lvds_rmw_sets_firmware_polarity_for_a_negative_sync_mode() {
        // The mirror case (upstream lines 5005-5008: a bit set means a
        // negative flag): firmware polarity bits clear, the mode declares
        // negative syncs — both bits must end SET whatever the firmware
        // had, and the unowned firmware bits still survive.
        let mode = Mode {
            sync: PanelSync {
                h: SyncPolarity::Negative,
                v: SyncPolarity::Negative,
            },
            ..Mode::MODE_1280X800_60
        };
        let seed = LVDS_ENABLE_DITHER | LVDS_BORDER_ENABLE | LVDS_A3_POWER_UP;
        let mut mmio = FakeMmio::new();
        mmio.set_read(REG_LVDS, seed);
        modeset_pipe_b(&mut mmio, &mode, 0xC000_0000, 32).expect("modeset");

        let written = mmio.last_write(REG_LVDS).expect("LVDS written");
        assert_eq!(
            written & (LVDS_HSYNC_POLARITY | LVDS_VSYNC_POLARITY),
            LVDS_HSYNC_POLARITY | LVDS_VSYNC_POLARITY,
            "a negative-sync mode sets both polarity bits regardless of firmware"
        );
        assert_eq!(
            written & (LVDS_ENABLE_DITHER | LVDS_BORDER_ENABLE | LVDS_A3_POWER_MASK),
            seed,
            "dither/border/A3 stay as the firmware set them"
        );
    }

    #[test]
    fn lvds_rmw_powers_dual_channel_pairs_for_p2_7() {
        // A dot clock above 112 MHz solves p2 = 7 (dual channel): the modeset
        // must power up B0-B3 and CLKB on top of the preserved state.
        let mode = Mode {
            dot_khz: 150_000,
            ..Mode::MODE_1280X800_60
        };
        assert_eq!(solve_pll(mode.dot_khz).unwrap().p2, 7);

        let seed = LVDS_BORDER_ENABLE | LVDS_A3_POWER_UP;
        let mut mmio = FakeMmio::new();
        mmio.set_read(REG_LVDS, seed);
        modeset_pipe_b(&mut mmio, &mode, 0xC000_0000, 32).expect("modeset");

        let written = mmio.last_write(REG_LVDS).expect("LVDS written");
        assert_eq!(
            written & (LVDS_B0B3_POWER_MASK | LVDS_CLKB_POWER_MASK),
            LVDS_B0B3_POWER_UP | LVDS_CLKB_POWER_UP,
            "p2=7 powers up B0-B3 and CLKB"
        );
        assert_eq!(
            written & (LVDS_BORDER_ENABLE | LVDS_A3_POWER_MASK),
            seed,
            "border and A3 bits survive"
        );
        // The DPLL follows the solved p2: divide-by-7 bit set.
        let dpll = mmio.last_write(REG_DPLL_B).expect("DPLL written");
        assert_ne!(dpll & DPLL_P2_POST_DIVIDE_7, 0, "p2=7 DPLL bit");
    }

    #[test]
    fn compose_lvds_preserves_every_unadjusted_bit() {
        // The modeset adjusts exactly: port enable (31), pipe select (30),
        // A0-A2/CLKA (9:8), CLKB (5:4), B0-B3 (3:2) and the sync-polarity
        // bits (21/20 — derived from the mode, never preserved). Every
        // other bit of the live value must survive both p2 variants and
        // both polarities.
        let adjusted = LVDS_PORT_EN
            | LVDS_PIPE_MASK
            | LVDS_A0A2_CLKA_POWER_MASK
            | LVDS_CLKB_POWER_MASK
            | LVDS_B0B3_POWER_MASK
            | LVDS_HSYNC_POLARITY
            | LVDS_VSYNC_POLARITY;
        for live in [0u32, u32::MAX, 0x1234_5678, 0x8C20_8BC0] {
            for p2 in [7u32, 14] {
                for sync in [
                    PanelSync {
                        h: SyncPolarity::Positive,
                        v: SyncPolarity::Positive,
                    },
                    PanelSync {
                        h: SyncPolarity::Negative,
                        v: SyncPolarity::Negative,
                    },
                ] {
                    let out = compose_lvds(live, p2, &sync);
                    assert_eq!(out & !adjusted, live & !adjusted, "live={live:#x} p2={p2}");
                    assert_ne!(out & LVDS_PORT_EN, 0);
                    assert_eq!(out & LVDS_PIPE_MASK, LVDS_PIPE_B_SELECT);
                    assert_eq!(out & LVDS_A0A2_CLKA_POWER_MASK, LVDS_A0A2_CLKA_POWER_UP);
                    // The written polarity is exactly the mode's, not the
                    // live value's: negative → bit set, positive → clear.
                    let expected_h = if sync.h == SyncPolarity::Negative {
                        LVDS_HSYNC_POLARITY
                    } else {
                        0
                    };
                    let expected_v = if sync.v == SyncPolarity::Negative {
                        LVDS_VSYNC_POLARITY
                    } else {
                        0
                    };
                    assert_eq!(
                        out & (LVDS_HSYNC_POLARITY | LVDS_VSYNC_POLARITY),
                        expected_h | expected_v,
                        "live={live:#x} p2={p2}"
                    );
                }
            }
        }
    }

    #[test]
    fn pipeconf_rmw_preserves_live_state() {
        // Live firmware state: gamma, dither enabled with type ST1, pipe
        // disabled, progressive. The modeset writes the live value back
        // (interlace field cleared — progressive) and then sets the enable
        // bit with a second read-modify-write (intel_enable_pipe); nothing
        // else may change.
        let seed: u32 = (1 << 24) | (1 << 4) | (1 << 2);
        let mut mmio = FakeMmio::new();
        mmio.set_read(REG_PIPEBCONF, seed);
        modeset_pipe_b(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32).expect("modeset");
        let pipeconf_writes: Vec<u32> = mmio
            .writes
            .iter()
            .filter(|w| w.reg == REG_PIPEBCONF)
            .map(|w| w.value)
            .collect();
        assert_eq!(pipeconf_writes, [seed, seed | PIPECONF_ENABLE]);

        // Interlace-seeded live value: the progressive modeset clears the
        // interlace field (6 << 21) and preserves everything else.
        let seed_interlaced = seed | PIPECONF_INTERLACE_W_FIELD_INDICATION;
        let mut mmio = FakeMmio::new();
        mmio.set_read(REG_PIPEBCONF, seed_interlaced);
        modeset_pipe_b(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32).expect("modeset");
        let pipeconf_writes: Vec<u32> = mmio
            .writes
            .iter()
            .filter(|w| w.reg == REG_PIPEBCONF)
            .map(|w| w.value)
            .collect();
        assert_eq!(
            pipeconf_writes,
            [seed, seed | PIPECONF_ENABLE],
            "interlace field cleared, all other live bits preserved"
        );
    }

    #[test]
    fn plane_control_fresh_then_enable_then_pixfmt_rmw() {
        // DSPBCNTR follows the source's three phases: a fresh gamma+pipe-B
        // control word without the enable bit (intel_crtc_mode_set), the
        // enable bit RMW (intel_enable_plane), then the intel_pipe_set_base
        // RMW that adds the pixel format to the live value. No phase may
        // collapse into one blind write, and no phase may set the PCH-only
        // trickle-feed bit on this non-PCH Gen3 part.
        let mut mmio = FakeMmio::new();
        modeset_pipe_b(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32).expect("modeset");

        let dspcntr_writes: Vec<u32> = mmio
            .writes
            .iter()
            .filter(|w| w.reg == REG_DSPBCNTR)
            .map(|w| w.value)
            .collect();
        let fresh = DISPPLANE_SEL_PIPE_B;
        assert_eq!(
            dspcntr_writes,
            [
                fresh,
                fresh | DSPCNTR_ENABLE,
                fresh | DSPCNTR_ENABLE | DSPCNTR_32BPP_NO_ALPHA,
            ]
        );
        assert_eq!(
            dspcntr_writes[2] & DISPPLANE_TRICKLE_FEED_DISABLE,
            0,
            "Gen3 non-PCH leaves trickle feed alone (v2.6.39 line 2184)"
        );
    }

    /// MMIO wrapper that injects a marker bit into one chosen DSPBCNTR read,
    /// so a test can prove the plane control is read-modify-written instead
    /// of written from a constant.
    struct MarkerReadMmio {
        inner: FakeMmio,
        dspcntr_reads: u32,
        inject_on_read: u32,
        marker: u32,
    }

    impl MarkerReadMmio {
        fn new(inject_on_read: u32, marker: u32) -> Self {
            Self {
                inner: FakeMmio::new(),
                dspcntr_reads: 0,
                inject_on_read,
                marker,
            }
        }
    }

    impl Mmio for MarkerReadMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            let value = self.inner.read32(reg);
            if reg == REG_DSPBCNTR {
                self.dspcntr_reads += 1;
                if self.dspcntr_reads == self.inject_on_read {
                    return value | self.marker;
                }
            }
            value
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
            self.inner.write32(reg, value)
        }
        fn wait_vblank(&mut self) -> Result<(), QuiesceTimeout> {
            self.inner.wait_vblank()
        }
        fn wait_pipe_off(&mut self) -> Result<(), QuiesceTimeout> {
            self.inner.wait_pipe_off()
        }
    }

    #[test]
    fn plane_control_base_update_preserves_live_bits() {
        // The third DSPBCNTR phase (intel_pipe_set_base) must merge the pixel
        // format into the value it reads back, not write a constant. A marker
        // bit that only the read returns (never written by any earlier phase)
        // must therefore appear in the final write.
        //
        // MUTATION KILLED: replacing
        //   `read32(REG_DSPBCNTR) | DSPCNTR_32BPP_NO_ALPHA`
        // with a constant control word drops the marker and fails; so does
        // re-adding DISPPLANE_TRICKLE_FEED_DISABLE to the final write.
        const MARKER: u32 = 1 << 5; // unrelated to format/enable/gamma/pipe/trickle
        let mut mmio = MarkerReadMmio::new(2, MARKER); // read #2 == base update
        modeset_pipe_b(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32).expect("modeset");

        let final_write = mmio
            .inner
            .writes
            .iter()
            .rev()
            .find(|w| w.reg == REG_DSPBCNTR)
            .map(|w| w.value)
            .expect("DSPBCNTR written");
        assert_ne!(
            final_write & MARKER,
            0,
            "base update must read-modify-write the live control word"
        );
        assert_eq!(
            final_write,
            0x9900_0000 | MARKER,
            "fresh+enable+pixel format, merged with the live marker bit"
        );
    }

    #[test]
    fn quiesce_status_constants_match_upstream() {
        // The status registers and bits the bounded quiescence waits poll,
        // pinned against Linux v2.6.39 i915_reg.h: _PIPEBDSL 0x71000 (line
        // 2605), _PIPEBSTAT 0x71024 (line 2607),
        // PIPE_VBLANK_INTERRUPT_STATUS (1UL<<1) (line 2322),
        // DSL_LINEMASK 0x00000fff (line 2267).
        assert_eq!(REG_PIPEBDSL, 0x71000);
        assert_eq!(REG_PIPEBSTAT, 0x71024);
        assert_eq!(PIPEBSTAT_VBLANK_INTERRUPT_STATUS, 1 << 1);
        assert_eq!(DSL_LINEMASK, 0x0000_0fff);
        // Poll predicates decode real-shaped register reads.
        assert!(pipebstat_vblank_pending(PIPEBSTAT_VBLANK_INTERRUPT_STATUS));
        assert!(!pipebstat_vblank_pending(0));
        assert!(!pipebstat_vblank_pending(1 << 31));
        assert_eq!(pipedsl_line(0x0ABC_1234), 0x0234);
        assert_eq!(pipedsl_line(DSL_LINEMASK), DSL_LINEMASK);
        // The wait stages are distinguishable: a timeout names its wait.
        assert_ne!(QuiesceStage::Vblank, QuiesceStage::PipeOff);
    }
}
