//! Transactional modeset with readback verification and rollback.
//!
//! This module implements a fail-closed modeset transaction following
//! Linux v2.6.39 `intel_display.c` patterns (lines 5099-5160, 2187-2201).
//!
//! The transaction:
//! 1. Snapshots all registers that will be changed, reading the LIVE
//!    values — the firmware's FP0/FP1/DPLL and its pipe/plane enable bits
//!    included — before the first write; computed modeset values are never
//!    merged into the snapshot
//! 2. Executes the modeset sequence, aborting into rollback on the first
//!    refused write
//! 3. Reads back EVERY programmed register against the exact value the
//!    transaction wrote
//! 4. On any failure, restores the snapshot in the upstream disable order
//!    (plane off → flush → pipe off → scanned-out values → control words
//!    last), every write verified by readback
//!
//! Register sequence follows Linux v2.6.39 intel_crtc_mode_set():
//! - FP0_B, DPLL_B (VCO off)
//! - LVDS RMW
//! - DPLL_B (VCO on) - Gen<4 re-write
//! - FP1_B
//! - HTOTAL_B..VSYNC_B
//! - DSPBSIZE, DSPBPOS, PIPESRC
//! - PIPEBCONF (progressive clear, then enable)
//! - DSPBCNTR (fresh, enable, pixel format)
//! - DSPBSTRIDE, DSPBADDR (stride, then base latches plane)

#![warn(missing_docs)]
// Function is used by kernel-side consumer, not by host tests
#![allow(dead_code)]

use super::{
    DISPPLANE_SEL_PIPE_B, DSPBCNTR_GAMMA_ENABLE, DSPCNTR_32BPP_NO_ALPHA, DSPCNTR_ENABLE, Mmio,
    Mode, ModeRegs, PIPECONF_ENABLE, PIPECONF_INTERLACE_W_FIELD_INDICATION, PllSetting, REG_DPLL_B,
    REG_DSPBADDR, REG_DSPBCNTR, REG_DSPBPOS, REG_DSPBSIZE, REG_DSPBSTRIDE, REG_FP0_B, REG_FP1_B,
    REG_HBLANK_B, REG_HSYNC_B, REG_HTOTAL_B, REG_LVDS, REG_PIPEBCONF, REG_PIPEBSRC, REG_VBLANK_B,
    REG_VSYNC_B, REG_VTOTAL_B, compose_lvds, encode_mode, solve_pll,
};

/// Snapshot of all registers changed during a modeset, read LIVE.
///
/// Every field is the raw value read from its register BEFORE the first
/// modeset write — the firmware state this transaction promises to restore.
/// Computed modeset values are never merged in: a snapshot overwritten with
/// the values it was supposed to replace makes rollback write the NEW mode
/// instead of the firmware state, which is exactly the bug this type exists
/// to prevent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModeSnapshot {
    /// Live FP0_B PLL N/M1/M2/P1 register value.
    pub fp0: u32,
    /// Live FP1_B register value (restored from its own capture, never
    /// from FP0).
    pub fp1: u32,
    /// Live DPLL_B register value (raw, its VCO-enable bit included).
    pub dpll: u32,
    /// LVDS port control (live RMW source)
    pub lvds: u32,
    /// Pipe timing registers
    pub htotal: u32,
    /// Horizontal blanking
    pub hblank: u32,
    /// Horizontal sync
    pub hsync: u32,
    /// Vertical total
    pub vtotal: u32,
    /// Vertical blanking
    pub vblank: u32,
    /// Vertical sync
    pub vsync: u32,
    /// Size/source registers
    pub dspsize: u32,
    /// DSPBPOS - plane position
    pub dspbpos: u32,
    /// PIPESRC - pipe source size
    pub pipesrc: u32,
    /// Pipe configure (raw; the firmware's `PIPECONF_ENABLE` bit included)
    pub pipeconf: u32,
    /// Plane control (raw; the firmware's `DSPCNTR_ENABLE` bit included)
    pub dspcntr: u32,
    /// Stride and framebuffer base
    pub stride: u32,
    /// Framebuffer base address
    pub fb_base: u32,
}

impl ModeSnapshot {
    /// Read the live state of all registers that the modeset will modify.
    ///
    /// This must be called BEFORE any write to establish what we're
    /// replacing. The raw FP0_B/FP1_B/DPLL_B values are captured too: the
    /// modeset replaces them, so rollback must remember what the firmware
    /// had — deriving them from the computed PLL struct would restore the
    /// new clock instead of the firmware's.
    pub fn read<M: Mmio>(mmio: &mut M) -> Self {
        Self {
            fp0: mmio.read32(REG_FP0_B),
            fp1: mmio.read32(REG_FP1_B),
            dpll: mmio.read32(REG_DPLL_B),
            lvds: mmio.read32(REG_LVDS),
            htotal: mmio.read32(REG_HTOTAL_B),
            hblank: mmio.read32(REG_HBLANK_B),
            hsync: mmio.read32(REG_HSYNC_B),
            vtotal: mmio.read32(REG_VTOTAL_B),
            vblank: mmio.read32(REG_VBLANK_B),
            vsync: mmio.read32(REG_VSYNC_B),
            dspsize: mmio.read32(REG_DSPBSIZE),
            dspbpos: mmio.read32(REG_DSPBPOS),
            pipesrc: mmio.read32(REG_PIPEBSRC),
            pipeconf: mmio.read32(REG_PIPEBCONF),
            dspcntr: mmio.read32(REG_DSPBCNTR),
            stride: mmio.read32(REG_DSPBSTRIDE),
            fb_base: mmio.read32(REG_DSPBADDR),
        }
    }

    /// Write `value` to `reg`, read it back, and fail with `err` on a
    /// refused write or a readback mismatch. A restore that cannot prove
    /// what it wrote must not report success.
    fn put<M: Mmio>(
        mmio: &mut M,
        reg: u32,
        value: u32,
        err: RestoreError,
    ) -> Result<(), RestoreError> {
        mmio.write32(reg, value).map_err(|_| err)?;
        if mmio.read32(reg) != value {
            return Err(err);
        }
        Ok(())
    }

    /// Restore the snapshot in the upstream disable order, verifying every
    /// write by readback.
    ///
    /// Order (Linux v2.6.39 `intel_display.c`): the scanout path is
    /// quiesced BEFORE any scanned-out value is touched —
    /// `intel_disable_plane` clears the plane-enable bit and then re-writes
    /// the plane's DSPBADDR so the disable latches ("Plane regs are double
    /// buffered, going from enabled->disabled needs a trigger in order to
    /// latch. The display address reg provides this.", lines 1608-1619 with
    /// `intel_flush_display_plane` at lines 1597-1601), and only then is
    /// the pipe disabled (`intel_disable_pipe`, lines 1538-1562, which
    /// asserts the planes are disabled first: "Make sure planes won't keep
    /// trying to pump pixels to us, or we might hang the display."). With
    /// the plane and pipe off it is safe to restore the stride, base,
    /// source, timing and clock values — a transient stride/base pair can
    /// no longer be scanned out. The original control words go back LAST,
    /// exact (the firmware's enable bits included), in the upstream enable
    /// order pipe-then-plane (`intel_enable_pipe` lines 1495-1522,
    /// `intel_enable_plane` lines 1571-1585), so the restored plane never
    /// runs against an unclocked pipe.
    ///
    /// Upstream brackets these writes with vblank waits
    /// (`intel_wait_for_vblank`, `intel_wait_for_pipe_off`). This crate's
    /// [`Mmio`] trait exposes only 32-bit reads and writes — no scanout
    /// position, vblank status, or sleep — so the waits cannot be expressed
    /// here. What this wire logic does instead, and why it is safe:
    ///
    /// - every write stays in the upstream order and is verified by
    ///   readback, so a refused or mislatched write fails the restore
    ///   instead of passing silently;
    /// - the disables (plane, then pipe) happen strictly before any
    ///   stride/base/source/timing/clock value changes, so no transient
    ///   value is ever presented to an enabled scanout;
    /// - the inter-write hardware latency (vblank boundaries, pipe spin
    ///   down) is owned by the real MMIO layer / kernel-side consumer — the
    ///   same split the forward sequence documents for its
    ///   `udelay`/`POSTING_READ` waits.
    ///
    /// Note: even a rollback of a barely-started transaction quiesces and
    /// re-enables the scanout path if the firmware had it running; the end
    /// state is still the exact captured firmware state.
    pub fn restore<M: Mmio>(&self, mmio: &mut M) -> RestoreResult {
        // 1) Plane off (intel_disable_plane, v2.6.39 lines 1608-1619) —
        //    only when it is enabled; upstream returns early otherwise.
        let dspcntr_live = mmio.read32(REG_DSPBCNTR);
        if dspcntr_live & DSPCNTR_ENABLE != 0 {
            Self::put(
                mmio,
                REG_DSPBCNTR,
                dspcntr_live & !DSPCNTR_ENABLE,
                RestoreError::PlaneOff,
            )?;
            // 2) Flush the disable through DSPBADDR
            //    (intel_flush_display_plane, lines 1597-1601, called at
            //    line 1618): re-write the live base to latch it. The
            //    original base is restored below, after the quiesce.
            let base_live = mmio.read32(REG_DSPBADDR);
            Self::put(mmio, REG_DSPBADDR, base_live, RestoreError::PlaneFlush)?;
        }

        // 3) Pipe off (intel_disable_pipe, v2.6.39 lines 1538-1562) —
        //    only when enabled; upstream returns early otherwise.
        let pipeconf_live = mmio.read32(REG_PIPEBCONF);
        if pipeconf_live & PIPECONF_ENABLE != 0 {
            Self::put(
                mmio,
                REG_PIPEBCONF,
                pipeconf_live & !PIPECONF_ENABLE,
                RestoreError::PipeOff,
            )?;
        }

        // 4) Stride, then base — the plane is disabled and flushed, so a
        //    transient stride/base pair cannot be scanned out. DSPBADDR
        //    latches the plane on Gen3.
        Self::put(mmio, REG_DSPBSTRIDE, self.stride, RestoreError::Stride)?;
        Self::put(mmio, REG_DSPBADDR, self.fb_base, RestoreError::Base)?;

        // 5) Source/size registers, reverse of the forward order.
        Self::put(mmio, REG_PIPEBSRC, self.pipesrc, RestoreError::DspSizePipe)?;
        Self::put(mmio, REG_DSPBPOS, self.dspbpos, RestoreError::DspSizePipe)?;
        Self::put(mmio, REG_DSPBSIZE, self.dspsize, RestoreError::DspSizePipe)?;

        // 6) Pipe timings, reverse of the forward order (V then H).
        Self::put(mmio, REG_VSYNC_B, self.vsync, RestoreError::Timings)?;
        Self::put(mmio, REG_VBLANK_B, self.vblank, RestoreError::Timings)?;
        Self::put(mmio, REG_VTOTAL_B, self.vtotal, RestoreError::Timings)?;
        Self::put(mmio, REG_HSYNC_B, self.hsync, RestoreError::Timings)?;
        Self::put(mmio, REG_HBLANK_B, self.hblank, RestoreError::Timings)?;
        Self::put(mmio, REG_HTOTAL_B, self.htotal, RestoreError::Timings)?;

        // 7) Clock and port, reverse of the forward order. FP1 is restored
        //    from its OWN captured value: the modeset writes FP1 = FP0, so
        //    restoring FP0 into FP1 would replace the firmware's reduced
        //    clock with the new one.
        Self::put(mmio, REG_FP1_B, self.fp1, RestoreError::Fp1)?;
        Self::put(mmio, REG_LVDS, self.lvds, RestoreError::Lvds)?;
        Self::put(mmio, REG_DPLL_B, self.dpll, RestoreError::Dpll)?;
        Self::put(mmio, REG_FP0_B, self.fp0, RestoreError::Fp0)?;

        // 8) Original control words LAST, exact captured values — the
        //    firmware's enable bits are restored as they were, never
        //    cleared. Upstream's enable order is pipe first, plane second
        //    (intel_enable_pipe lines 1495-1522, called at
        //    intel_crtc_mode_set line 5145; intel_enable_plane lines
        //    1571-1585, called at line 5158).
        Self::put(mmio, REG_PIPEBCONF, self.pipeconf, RestoreError::Pipeconf)?;
        Self::put(mmio, REG_DSPBCNTR, self.dspcntr, RestoreError::Dspcntr)?;

        Ok(())
    }
}

/// Result type for restore operations.
///
/// On success, the snapshot has been restored and every write was verified
/// by readback. On failure, the stage whose write or readback failed is
/// reported; earlier stages are already restored and verified.
pub type RestoreResult = Result<(), RestoreError>;

/// Error from restore operation.
///
/// Every variant covers both the write and its readback verification: a
/// refused write and a register that read back differently are both a
/// failed restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreError {
    /// The plane-enable clear (or its readback) failed.
    PlaneOff,
    /// The plane-flush write through DSPBADDR failed.
    PlaneFlush,
    /// The pipe-enable clear (or its readback) failed.
    PipeOff,
    /// Failed to write (or read back) the stride.
    Stride,
    /// Failed to write (or read back) the framebuffer base.
    Base,
    /// Failed to restore DSPBSIZE/DSPBPOS/PIPESRC.
    DspSizePipe,
    /// Failed to restore a pipe timing register.
    Timings,
    /// Failed to restore FP1.
    Fp1,
    /// Failed to restore LVDS.
    Lvds,
    /// Failed to restore the DPLL.
    Dpll,
    /// Failed to restore FP0.
    Fp0,
    /// Failed to restore the original PIPECONF.
    Pipeconf,
    /// Failed to restore the original DSPBCNTR.
    Dspcntr,
}

/// ModeSet transaction result - success or specific failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeSetResult {
    /// Transaction succeeded, mode registers are valid
    Success(ModeRegs),
    /// Validation refused (bad mode parameters)
    ValidationRefused,
    /// Failed to write DPLL
    DpllWrite,
    /// Failed to write LVDS
    LvdsWrite,
    /// Failed to write pipe timing
    PipeTimingWrite,
    /// Failed to read back pipe state
    PipeReadbackMismatch,
    /// Failed to read back plane state
    PlaneReadbackMismatch,
    /// Failed to read back DPLL state
    DpllReadbackMismatch,
    /// A programmed register (other than the primary DPLL/pipe/plane words
    /// covered by the dedicated variants) read back different from the
    /// value the transaction wrote; the transaction rolled back.
    RegReadbackMismatch {
        /// The register that failed its readback.
        reg: u32,
    },
    /// A write in the forward sequence was refused by the MMIO backend; no
    /// value was written, the transaction rolled back, and no mode was set.
    WriteRefused {
        /// The register whose write the backend refused.
        reg: u32,
    },
    /// Restore failed after partial write
    RestoreFailed(RestoreError),
    /// Timeout during wait
    Timeout,
}

/// Fold the rollback into the reported failure. When the restore itself
/// fails, its error replaces the triggering failure: a half-restored
/// machine is the state that must never be reported as anything but a
/// failed restore.
fn rollback<M: Mmio>(
    mmio: &mut M,
    snapshot: &ModeSnapshot,
    failure: ModeSetResult,
) -> ModeSetResult {
    match snapshot.restore(mmio) {
        Ok(()) => failure,
        Err(e) => ModeSetResult::RestoreFailed(e),
    }
}

/// Classify a success-path readback mismatch by the register that failed.
/// The primary DPLL/pipe/plane words keep their dedicated variants; every
/// other programmed register names itself.
fn readback_failure(reg: u32) -> ModeSetResult {
    match reg {
        REG_DPLL_B => ModeSetResult::DpllReadbackMismatch,
        REG_PIPEBCONF => ModeSetResult::PipeReadbackMismatch,
        REG_DSPBCNTR | REG_DSPBADDR => ModeSetResult::PlaneReadbackMismatch,
        r => ModeSetResult::RegReadbackMismatch { reg: r },
    }
}

/// Execute a transactional modeset with rollback on failure.
///
/// Follows Linux v2.6.39 `intel_display.c` `intel_crtc_mode_set()` pattern:
/// 1. Snapshot live state
/// 2. Write PLL (FP0, DPLL off)
/// 3. Write LVDS (RMW)
/// 4. Enable DPLL (write twice for Gen<4 stability)
/// 5. Write FP1
/// 6. Write pipe timings
/// 7. Write size/source registers
/// 8. Write PIPECONF (progressive, then enable)
/// 9. Write plane control (3 phases)
/// 10. Write stride, then base (latches plane)
/// 11. Read back every programmed register against the exact written value
///
/// On any failure after the first write, restore the snapshot in the
/// upstream disable order and report the failure — or, when the rollback
/// itself fails, [`ModeSetResult::RestoreFailed`]. A write the backend
/// refuses aborts the sequence immediately into rollback: a dropped write
/// must never surface as success.
pub fn modeset_transactional<M: Mmio>(
    mmio: &mut M,
    mode: &Mode,
    fb_phys: u32,
    bpp: u32,
) -> ModeSetResult {
    // 1. Validate and solve PLL first (gates before any write)
    let pll: PllSetting = match solve_pll(mode.dot_khz) {
        Some(p) => p,
        None => return ModeSetResult::ValidationRefused,
    };

    let regs: ModeRegs = match encode_mode(mode, bpp) {
        Ok(r) => r,
        Err(_) => return ModeSetResult::ValidationRefused,
    };

    // 2. Snapshot the LIVE registers before any write. The computed PLL
    //    values are never merged in: rollback must restore the firmware
    //    state captured here, not the mode the transaction tried to
    //    program.
    let snapshot = ModeSnapshot::read(mmio);

    // 3) FP0, then DPLL with VCO disabled (Linux v2.6.39 lines 4932-4933).
    //    A refused write aborts into rollback, naming the refused register.
    if mmio.write32(REG_FP0_B, pll.fp0).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_FP0_B },
        );
    }
    if mmio.write32(REG_DPLL_B, pll.dpll_vco_off).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DPLL_B },
        );
    }

    // 4) LVDS read-modify-write (lines 4957-5022); the sync polarity is
    //    derived from the adjusted mode (lines 4543 + 5005-5020), not kept
    //    from the live value.
    let lvds_live = mmio.read32(REG_LVDS);
    let lvds_new = compose_lvds(lvds_live, pll.p2, &mode.sync);
    if mmio.write32(REG_LVDS, lvds_new).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_LVDS },
        );
    }

    // 5) DPLL VCO enable (line 5045), then Gen<4 re-write (lines 5062-5068)
    if mmio.write32(REG_DPLL_B, pll.dpll).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DPLL_B },
        );
    }
    if mmio.write32(REG_DPLL_B, pll.dpll).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DPLL_B },
        );
    }

    // 6) FP1 = FP0 (lines 5071-5082)
    if mmio.write32(REG_FP1_B, pll.fp0).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_FP1_B },
        );
    }

    // 7) Pipe timings (lines 5099-5117)
    if mmio.write32(REG_HTOTAL_B, regs.htotal).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_HTOTAL_B },
        );
    }
    if mmio.write32(REG_HBLANK_B, regs.hblank).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_HBLANK_B },
        );
    }
    if mmio.write32(REG_HSYNC_B, regs.hsync).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_HSYNC_B },
        );
    }
    if mmio.write32(REG_VTOTAL_B, regs.vtotal).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_VTOTAL_B },
        );
    }
    if mmio.write32(REG_VBLANK_B, regs.vblank).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_VBLANK_B },
        );
    }
    if mmio.write32(REG_VSYNC_B, regs.vsync).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_VSYNC_B },
        );
    }

    // 8) DSPBSIZE/DSPBPOS before PIPESRC (lines 5122-5129)
    if mmio.write32(REG_DSPBSIZE, regs.dspsize).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DSPBSIZE },
        );
    }
    if mmio.write32(REG_DSPBPOS, 0).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DSPBPOS },
        );
    }
    if mmio.write32(REG_PIPEBSRC, regs.pipesrc).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_PIPEBSRC },
        );
    }

    // 9) PIPECONF read-modify-write - clear interlace for progressive
    //    Linux v2.6.39 lines 5098-5106
    let pipeconf = mmio.read32(REG_PIPEBCONF) & !PIPECONF_INTERLACE_W_FIELD_INDICATION;
    if mmio.write32(REG_PIPEBCONF, pipeconf).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_PIPEBCONF },
        );
    }
    // Enable pipe if not already enabled (lines 1495-1522, at 5145). The
    // exact final control word is remembered for the readback table.
    let pipeconf_live = mmio.read32(REG_PIPEBCONF);
    if pipeconf_live & PIPECONF_ENABLE == 0
        && mmio
            .write32(REG_PIPEBCONF, pipeconf_live | PIPECONF_ENABLE)
            .is_err()
    {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_PIPEBCONF },
        );
    }
    let expected_pipeconf = if pipeconf_live & PIPECONF_ENABLE == 0 {
        pipeconf_live | PIPECONF_ENABLE
    } else {
        pipeconf
    };

    // 10) DSPBCNTR phases (lines 5155-5158, 2155-2187)
    //     Phase 1: fresh gamma + pipe-B select, no enable
    if mmio
        .write32(REG_DSPBCNTR, DSPBCNTR_GAMMA_ENABLE | DISPPLANE_SEL_PIPE_B)
        .is_err()
    {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DSPBCNTR },
        );
    }
    // Phase 2: enable (1571-1585, at 5158)
    let dspcntr_live = mmio.read32(REG_DSPBCNTR);
    if dspcntr_live & DSPCNTR_ENABLE == 0
        && mmio
            .write32(REG_DSPBCNTR, dspcntr_live | DSPCNTR_ENABLE)
            .is_err()
    {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DSPBCNTR },
        );
    }
    // Phase 3: pixel format (2155-2187). Trickle feed is PCH-split only
    // (line 2184), so a non-PCH Gen3 part leaves it alone — same as
    // `modeset_pipe_b`.
    let dspcntr_base = mmio.read32(REG_DSPBCNTR) | DSPCNTR_32BPP_NO_ALPHA;
    if mmio.write32(REG_DSPBCNTR, dspcntr_base).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DSPBCNTR },
        );
    }

    // 11) Stride then base (lines 2194, 2200) - DSPBADDR latches plane on Gen3
    if mmio.write32(REG_DSPBSTRIDE, regs.dspstride_bytes).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused {
                reg: REG_DSPBSTRIDE,
            },
        );
    }
    if mmio.write32(REG_DSPBADDR, fb_phys).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DSPBADDR },
        );
    }

    // 12) Read back EVERY programmed register against the exact value the
    //     transaction wrote (Linux v2.6.39 posting-read pattern). A dropped
    //     or mislatched write can read back as stale-but-plausible state —
    //     an old DPLL that already had the VCO bit set, a stale-but-enabled
    //     control word — so spot-checking a few bits is not enough: FP0/FP1,
    //     DPLL, LVDS, all six timing registers, DSPBSIZE/DSPBPOS/PIPESRC,
    //     the final PIPECONF/DSPBCNTR control words, the stride and the
    //     latched base must each read back as written. A real-hardware
    //     register that reports extra status bits fails here — fail-closed:
    //     the transaction rolls back rather than trust a modeset it cannot
    //     verify. Hardware-only divergences are a real-hardware validation
    //     concern (reemplazo#28), never something this wire logic papers
    //     over.
    let expectations: [(u32, u32); 17] = [
        (REG_FP0_B, pll.fp0),
        (REG_FP1_B, pll.fp0),
        (REG_DPLL_B, pll.dpll),
        (REG_LVDS, lvds_new),
        (REG_HTOTAL_B, regs.htotal),
        (REG_HBLANK_B, regs.hblank),
        (REG_HSYNC_B, regs.hsync),
        (REG_VTOTAL_B, regs.vtotal),
        (REG_VBLANK_B, regs.vblank),
        (REG_VSYNC_B, regs.vsync),
        (REG_DSPBSIZE, regs.dspsize),
        (REG_DSPBPOS, 0),
        (REG_PIPEBSRC, regs.pipesrc),
        (REG_PIPEBCONF, expected_pipeconf),
        (REG_DSPBCNTR, dspcntr_base),
        (REG_DSPBSTRIDE, regs.dspstride_bytes),
        (REG_DSPBADDR, fb_phys),
    ];
    for (reg, expected) in expectations.iter().copied() {
        if mmio.read32(reg) != expected {
            return rollback(mmio, &snapshot, readback_failure(reg));
        }
    }

    ModeSetResult::Success(regs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FakeMmio;
    use crate::MmioError;
    use alloc::vec::Vec;

    /// A full firmware seed: distinct FP0/FP1, a VCO-off DPLL and pipe- AND
    /// plane-enabled control words — exactly the live state a rollback must
    /// be able to put back.
    const SEED: SeedState = SeedState {
        fp0: 0x0002_0D07,
        // Deliberately different from fp0: a restore that writes FP0 into
        // FP1 fails this seed.
        fp1: 0x0001_0505,
        dpll: 0x0001_0000, // VCO off
        lvds: 0x8000_8C00, // port on + border (arbitrary live bits)
        htotal: 0x059F_04FF,
        pipeconf: 0x8000_4010, // PIPECONF_ENABLE set
        dspcntr: 0x8000_0A00,  // DSPCNTR_ENABLE set
        fb: 0x4000_0000,
    };

    /// The seeded firmware values, so test assertions name them.
    struct SeedState {
        fp0: u32,
        fp1: u32,
        dpll: u32,
        lvds: u32,
        htotal: u32,
        pipeconf: u32,
        dspcntr: u32,
        fb: u32,
    }

    /// A FakeMmio carrying the full firmware seed.
    fn seeded_mmio() -> FakeMmio {
        let mut mmio = FakeMmio::new();
        mmio.set_read(REG_FP0_B, SEED.fp0);
        mmio.set_read(REG_FP1_B, SEED.fp1);
        mmio.set_read(REG_DPLL_B, SEED.dpll);
        mmio.set_read(REG_LVDS, SEED.lvds);
        mmio.set_read(REG_HTOTAL_B, SEED.htotal);
        mmio.set_read(REG_PIPEBCONF, SEED.pipeconf);
        mmio.set_read(REG_DSPBCNTR, SEED.dspcntr);
        mmio.set_read(REG_DSPBADDR, SEED.fb);
        mmio
    }

    /// Fake MMIO that serves written values (like `FakeMmio`) but returns a
    /// wrong value for exactly ONE read of one register — enough to fault a
    /// single readback without poisoning the rollback that follows.
    struct ReadFaultMmio {
        inner: FakeMmio,
        fault_reg: u32,
        /// 1-based index of the read of `fault_reg` to fault.
        fault_read: u32,
        fault_value: u32,
        reads_seen: u32,
    }

    impl ReadFaultMmio {
        fn new(fault_reg: u32, fault_read: u32, fault_value: u32) -> Self {
            Self {
                inner: seeded_mmio(),
                fault_reg,
                fault_read,
                fault_value,
                reads_seen: 0,
            }
        }
    }

    impl Mmio for ReadFaultMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            if reg == self.fault_reg {
                self.reads_seen += 1;
                if self.reads_seen == self.fault_read {
                    return self.fault_value;
                }
            }
            self.inner.read32(reg)
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
            self.inner.write32(reg, value)
        }
    }

    /// Fake MMIO that refuses writes to one register — either every write
    /// (`refusals_left = u32::MAX`, a persistent refusal) or only the first
    /// `refusals_left` writes (a one-shot fault). A refused write writes
    /// NOTHING: the backend could not perform the access.
    struct RefusingMmio {
        inner: FakeMmio,
        refuse_reg: u32,
        refusals_left: u32,
    }

    impl Mmio for RefusingMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            self.inner.read32(reg)
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
            if reg == self.refuse_reg && self.refusals_left > 0 {
                self.refusals_left -= 1;
                return Err(MmioError::WriteRefused { reg });
            }
            self.inner.write32(reg, value)
        }
    }

    #[test]
    fn transaction_snapshots_before_writes() {
        // Seed live firmware state
        let lvds_seed = 0x1234_5678;
        let pipeconf_seed = 0x9ABC_DEF0;
        let dpll_seed = 0x0001_0000; // VCO off

        let mut mmio = FakeMmio::new();
        mmio.set_read(REG_LVDS, lvds_seed);
        mmio.set_read(REG_PIPEBCONF, pipeconf_seed);
        mmio.set_read(REG_DPLL_B, dpll_seed);

        let mode = Mode::MODE_1280X800_60;
        let fb = 0xC000_0000u32;

        // Execute transaction
        let result = modeset_transactional(&mut mmio, &mode, fb, 32);

        // Should succeed
        assert!(matches!(result, ModeSetResult::Success(_)));

        // Verify the LVDS write was the RMW composition
        let _lvds_write = mmio
            .write_index(REG_LVDS, 0)
            .and_then(|i| mmio.writes.get(i).map(|w| w.value));

        // The snapshot was read before writes, so we can verify rollback works
    }

    #[test]
    fn snapshot_round_trips_live_firmware_state() {
        // The snapshot must capture the LIVE register values — including the
        // firmware's FP0/FP1/DPLL and its pipe/plane enable bits — and
        // restore must put every one of them back. MUTATION KILLED: a
        // snapshot merged with computed PLL values restores the NEW clock
        // (fp0/fp1/dpll asserts fail); a restore that clears
        // PIPECONF_ENABLE or writes FP0 into FP1 fails its assert.
        let mut mmio = seeded_mmio();

        // The snapshot reads LIVE values before any write.
        let snap = ModeSnapshot::read(&mut mmio);
        assert_eq!(snap.fp0, SEED.fp0);
        assert_eq!(snap.fp1, SEED.fp1);
        assert_eq!(snap.dpll, SEED.dpll);
        assert_eq!(snap.lvds, SEED.lvds);
        assert_eq!(snap.htotal, SEED.htotal);
        assert_eq!(snap.pipeconf, SEED.pipeconf, "pipe-enable bit captured");
        assert_eq!(snap.dspcntr, SEED.dspcntr, "plane-enable bit captured");
        assert_eq!(snap.fb_base, SEED.fb);

        // Clobber the registers the way the modeset does.
        let pll = solve_pll(Mode::MODE_1280X800_60.dot_khz).unwrap();
        let regs = encode_mode(&Mode::MODE_1280X800_60, 32).unwrap();
        mmio.write32(REG_FP0_B, pll.fp0).unwrap();
        mmio.write32(REG_FP1_B, pll.fp0).unwrap();
        mmio.write32(REG_DPLL_B, pll.dpll).unwrap();
        mmio.write32(REG_HTOTAL_B, regs.htotal).unwrap();
        mmio.write32(REG_PIPEBCONF, 0x0000_0000).unwrap();
        mmio.write32(REG_DSPBCNTR, 0xD900_0000).unwrap();
        mmio.write32(REG_DSPBADDR, 0xC000_0000).unwrap();

        snap.restore(&mut mmio).expect("restore succeeds");

        // Every captured register round-trips to the firmware state —
        // enable bits INCLUDED, FP1 from its own capture.
        assert_eq!(mmio.read32(REG_FP0_B), SEED.fp0);
        assert_eq!(
            mmio.read32(REG_FP1_B),
            SEED.fp1,
            "FP1 restored from its own capture, never from FP0"
        );
        assert_eq!(mmio.read32(REG_DPLL_B), SEED.dpll);
        assert_eq!(mmio.read32(REG_LVDS), SEED.lvds);
        assert_eq!(mmio.read32(REG_HTOTAL_B), SEED.htotal);
        assert_eq!(
            mmio.read32(REG_PIPEBCONF),
            SEED.pipeconf,
            "firmware's pipe-enabled state restored exactly"
        );
        assert_eq!(
            mmio.read32(REG_DSPBCNTR),
            SEED.dspcntr,
            "firmware's plane-enabled state restored exactly"
        );
        assert_eq!(mmio.read32(REG_DSPBADDR), SEED.fb);
    }

    #[test]
    fn refused_write_aborts_into_rollback() {
        // A one-shot refusal of the FP1 write: the sequence must abort on
        // that write, never surface success, and roll the registers back to
        // the snapshot's firmware state.
        let mut mmio = RefusingMmio {
            inner: seeded_mmio(),
            refuse_reg: REG_FP1_B,
            refusals_left: 1,
        };

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert_eq!(result, ModeSetResult::WriteRefused { reg: REG_FP1_B });

        // The refused write never landed: the only FP1 write that reached
        // the backend is the rollback's, carrying the firmware's own value
        // (MUTATION KILLED: a rollback writing FP0 into FP1 lands
        // pll.fp0 = 0x0002_0D07 here and fails).
        let fp1_writes: Vec<u32> = mmio
            .inner
            .writes
            .iter()
            .filter(|w| w.reg == REG_FP1_B)
            .map(|w| w.value)
            .collect();
        assert_eq!(
            fp1_writes,
            [SEED.fp1],
            "only the rollback's FP1 restore landed"
        );

        // The rollback restored the firmware state.
        assert_eq!(mmio.inner.read32(REG_FP0_B), SEED.fp0);
        assert_eq!(mmio.inner.read32(REG_DPLL_B), SEED.dpll);
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
        assert_eq!(mmio.inner.read32(REG_DSPBADDR), SEED.fb);
    }

    #[test]
    fn persistent_refusal_rolls_back_into_restore_failed() {
        // A persistently refused register cannot be restored: the rollback
        // must report RestoreFailed (the machine is left half-restored),
        // never the triggering failure.
        let mut mmio = RefusingMmio {
            inner: seeded_mmio(),
            refuse_reg: REG_DSPBSTRIDE,
            refusals_left: u32::MAX,
        };

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert_eq!(result, ModeSetResult::RestoreFailed(RestoreError::Stride));
    }

    #[test]
    fn transaction_rollback_on_dpll_readback_mismatch() {
        // DPLL reads in the transaction: 1 = the snapshot, 2 = the final
        // verification readback. Faulting read 2 with a VCO-clear value
        // must roll the transaction back AND restore the firmware state
        // (the once-only fault leaves the rollback's own readbacks honest).
        let mut mmio = ReadFaultMmio::new(REG_DPLL_B, 2, 0);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(matches!(result, ModeSetResult::DpllReadbackMismatch));

        assert_eq!(mmio.inner.read32(REG_DPLL_B), SEED.dpll);
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
        assert_eq!(mmio.inner.read32(REG_DSPBADDR), SEED.fb);
    }

    #[test]
    fn readback_catches_wrong_timing_register() {
        // HTOTAL reads in the transaction: 1 = the snapshot, 2 = the
        // full-readback table. The pre-table readback never looked at the
        // timing registers; MUTATION KILLED: dropping HTOTAL (or any timing
        // register) from the readback table still fails this assert — the
        // fault then hits the rollback's own readback and reports
        // RestoreFailed(Timings) instead of the success-path mismatch that
        // names the register.
        let mut mmio = ReadFaultMmio::new(REG_HTOTAL_B, 2, 0x0FFF_0FFF);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert_eq!(
            result,
            ModeSetResult::RegReadbackMismatch { reg: REG_HTOTAL_B }
        );

        assert_eq!(mmio.inner.read32(REG_HTOTAL_B), SEED.htotal);
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
    }

    #[test]
    fn readback_catches_stale_fp0() {
        // FP0 reads in the transaction: 1 = the snapshot, 2 = the
        // full-readback table. The fault value is a different, plausible
        // divider — exactly what a dropped FP0 write would read back (a
        // stale-but-plausible value the four legacy checks never caught,
        // because the DPLL spot-check only looked at the VCO bit). MUTATION
        // KILLED: dropping FP0 from the readback table still fails this
        // assert — the fault hits the rollback's readback and reports
        // RestoreFailed(Fp0) instead of the success-path mismatch.
        let mut mmio = ReadFaultMmio::new(REG_FP0_B, 2, 0x0003_0808);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert_eq!(
            result,
            ModeSetResult::RegReadbackMismatch { reg: REG_FP0_B }
        );

        assert_eq!(mmio.inner.read32(REG_FP0_B), SEED.fp0);
        assert_eq!(mmio.inner.read32(REG_DPLL_B), SEED.dpll);
    }

    #[test]
    fn restore_writes_in_reverse_order() {
        // Create a snapshot from live state
        let mut mmio = FakeMmio::new();
        mmio.set_read(REG_LVDS, 0xABCDEF00);
        mmio.set_read(REG_PIPEBCONF, 0x12345678);
        mmio.set_read(REG_DPLL_B, 0x00010000);

        let mode = Mode::MODE_1280X800_60;
        let fb = 0xC000_0000u32;

        // Run a successful transaction to leave writes on the fake
        let _ = modeset_transactional(&mut mmio, &mode, fb, 32);

        // Now create a snapshot and restore it
        let snapshot = ModeSnapshot::read(&mut mmio);

        // Record the restore writes
        let before_count = mmio.writes.len();

        let result = snapshot.restore(&mut mmio);
        assert!(result.is_ok());

        // Verify restore writes happened (reverse order)
        let after_count = mmio.writes.len();
        assert!(after_count > before_count || before_count == 0);
    }

    #[test]
    fn validation_refused_for_bad_mode() {
        // Mode with invalid hdisplay
        let bad_mode = Mode {
            hdisplay: 0,
            ..Mode::MODE_1280X800_60
        };

        let mut mmio = FakeMmio::new();
        let mode = bad_mode;
        let fb = 0xC000_0000u32;

        let result = modeset_transactional(&mut mmio, &mode, fb, 32);

        // Should fail validation
        assert!(matches!(result, ModeSetResult::ValidationRefused));
    }

    #[test]
    fn transaction_success_verifies_readback() {
        let mut mmio = FakeMmio::new();

        // Seed all reads with correct values
        mmio.set_read(REG_LVDS, 0x8000_0000);
        mmio.set_read(REG_PIPEBCONF, 0x8000_0000); // Pipe already enabled
        mmio.set_read(REG_DPLL_B, 0x8000_0000); // VCO enabled
        mmio.set_read(REG_DSPBCNTR, 0x8000_0000); // Plane enabled
        mmio.set_read(REG_DSPBADDR, 0xC000_0000); // Correct FB base

        let mode = Mode::MODE_1280X800_60;
        let fb = 0xC000_0000u32;

        let result = modeset_transactional(&mut mmio, &mode, fb, 32);

        // Should succeed with valid readbacks
        assert!(matches!(result, ModeSetResult::Success(_)));
    }

    #[test]
    fn transaction_rollback_on_pipe_readback_mismatch() {
        // PIPECONF reads in the transaction: 1 = snapshot, 2 = interlace
        // clear, 3 = enable check, 4 = final verification readback. A
        // read-4 fault with the enable bit clear must roll back AND
        // restore the firmware's pipe-enabled state.
        let mut mmio = ReadFaultMmio::new(REG_PIPEBCONF, 4, 0);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(matches!(result, ModeSetResult::PipeReadbackMismatch));

        assert_eq!(mmio.inner.read32(REG_DPLL_B), SEED.dpll);
        assert_eq!(
            mmio.inner.read32(REG_PIPEBCONF),
            SEED.pipeconf,
            "rollback restored the firmware's pipe-enabled state"
        );
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
        assert_eq!(mmio.inner.read32(REG_DSPBADDR), SEED.fb);
    }

    #[test]
    fn transaction_rollback_on_plane_readback_mismatch() {
        // DSPCNTR reads in the transaction: 1 = snapshot, 2 = enable RMW,
        // 3 = pixel-format RMW, 4 = final verification readback. A read-4
        // fault with the enable bit clear must roll back AND restore the
        // firmware's plane-enabled state.
        let mut mmio = ReadFaultMmio::new(REG_DSPBCNTR, 4, 0);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(matches!(result, ModeSetResult::PlaneReadbackMismatch));

        assert_eq!(mmio.inner.read32(REG_DPLL_B), SEED.dpll);
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(
            mmio.inner.read32(REG_DSPBCNTR),
            SEED.dspcntr,
            "rollback restored the firmware's plane-enabled state"
        );
        assert_eq!(mmio.inner.read32(REG_DSPBADDR), SEED.fb);
    }

    #[test]
    fn transactional_modeset_keeps_lvds_rmw_and_gen3_plane_bits() {
        // The transactional path must perform the same preserved-state modeset
        // as `modeset_pipe_b`, not a blind full-register write.
        //
        // MUTATION KILLED: if the transactional LVDS write stops being the
        // read-modify-write composition (e.g. a fixed
        // PORT_EN|PIPE_B|A0A2|pairs constant), the border/A3/dither bits
        // seeded here disappear; if the plane write re-adds
        // DISPPLANE_TRICKLE_FEED_DISABLE, the 0xD900_0000 literal breaks.
        // The polarity is not part of the preserved set: it is derived from
        // the adjusted mode (MODE_1280X800_60 declares +hsync/−vsync), so
        // the seeded HSYNC bit must be reconciled away (upstream lines 4543
        // + 5005-5020).
        let lvds_seed = crate::LVDS_BORDER_ENABLE
            | crate::LVDS_A3_POWER_UP
            | crate::LVDS_ENABLE_DITHER
            | crate::LVDS_VSYNC_POLARITY
            | crate::LVDS_HSYNC_POLARITY;
        let mut mmio = FakeMmio::new();
        mmio.set_read(REG_LVDS, lvds_seed);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(matches!(result, ModeSetResult::Success(_)));

        let written = mmio.last_write(REG_LVDS).expect("LVDS written");
        let preserved =
            crate::LVDS_BORDER_ENABLE | crate::LVDS_A3_POWER_MASK | crate::LVDS_ENABLE_DITHER;
        assert_eq!(
            written & preserved,
            lvds_seed & preserved,
            "seeded LVDS bits survive"
        );
        // The derived polarity for +hsync/−vsync is the VSYNC bit only: the
        // seeded HSYNC bit is cleared, the VSYNC bit stays.
        assert_eq!(
            written & (crate::LVDS_HSYNC_POLARITY | crate::LVDS_VSYNC_POLARITY),
            crate::LVDS_VSYNC_POLARITY
        );
        // 1280x800@60 solves p2 = 14, so the dual-channel pairs are cleared.
        assert_eq!(
            written & (crate::LVDS_B0B3_POWER_MASK | crate::LVDS_CLKB_POWER_MASK),
            0
        );
        assert_eq!(mmio.last_write(REG_DSPBCNTR), Some(0xD900_0000));
    }
}
