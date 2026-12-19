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
//!    refused write; each PLL-group write (FP0, DPLL VCO-off, DPLL VCO-on,
//!    FP1) is followed by an immediate side-effect-free readback recorded
//!    into the result — a divergence there means the write was already
//!    ignored/clamped at write time, a match there with a later divergence
//!    means the register changed after the write
//! 3. Reads back EVERY programmed register against the exact value the
//!    transaction wrote, COLLECTING every divergence (not stopping at the
//!    first) so the failure report names the full set
//! 4. On any failure, restores the snapshot in the upstream disable order
//!    (plane off → flush → bounded vblank wait → pipe off → bounded
//!    pipe-off wait → scanned-out values → control words last), every
//!    write verified by readback and every wait bounded — a wait timeout
//!    fails the restore instead of continuing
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
    Mode, ModeRegs, PIPECONF_ENABLE, PIPECONF_INTERLACE_W_FIELD_INDICATION, PllSetting,
    QuiesceTimeout, REG_DPLL_B, REG_DSPBADDR, REG_DSPBCNTR, REG_DSPBPOS, REG_DSPBSIZE,
    REG_DSPBSTRIDE, REG_FP0_B, REG_FP1_B, REG_HBLANK_B, REG_HSYNC_B, REG_HTOTAL_B, REG_LVDS,
    REG_PIPEBCONF, REG_PIPEBSRC, REG_VBLANK_B, REG_VSYNC_B, REG_VTOTAL_B, compose_lvds,
    encode_mode, solve_pll,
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

    /// Restore the snapshot in the upstream disable order, quiescing the
    /// scanout path first and verifying every write by readback.
    ///
    /// Order (Linux v2.6.39 `intel_display.c`) — the scanout path is driven
    /// to a PROVEN hardware-quiescent state before any scanned-out value is
    /// touched, exactly as upstream does it:
    ///
    /// 1. `intel_disable_plane` (lines 1608-1621): clear the plane-enable
    ///    bit (line 1617), re-write DSPBADDR so the double-buffered disable
    ///    latches (line 1618; `intel_flush_display_plane`, lines 1597-1601:
    ///    "Plane regs are double buffered, going from enabled->disabled
    ///    needs a trigger in order to latch. The display address reg
    ///    provides this."), then `intel_wait_for_vblank` (line 1619) — a
    ///    BOUNDED wait ([`Mmio::wait_vblank`], [`REG_PIPEBSTAT`] vblank
    ///    status) proving the disable latched. Upstream waits AFTER the
    ///    flush: the DSPBADDR write is the trigger that latches the
    ///    disable, so a wait before it would prove nothing.
    /// 2. `intel_disable_pipe` (lines 1536-1560): clear the pipe-enable bit
    ///    (line 1557) — "Make sure planes won't keep trying to pump pixels
    ///    to us, or we might hang the display." — then
    ///    `intel_wait_for_pipe_off` (line 1560), a BOUNDED wait
    ///    ([`Mmio::wait_pipe_off`]). On this pre-Gen4 part upstream does
    ///    not spin on the vblank bit (a disabled pipe produces no more
    ///    vblanks); it polls PIPEDSL ([`REG_PIPEBDSL`]) until the scanline
    ///    settles.
    /// 3. With plane and pipe proven off it is safe to restore the stride,
    ///    base, source, timing and clock values — a transient stride/base
    ///    pair can no longer be scanned out. The original control words go
    ///    back LAST, exact (the firmware's enable bits included), in the
    ///    upstream enable order pipe-then-plane (`intel_enable_pipe` lines
    ///    1495-1522, `intel_enable_plane` lines 1571-1585), so the restored
    ///    plane never runs against an unclocked pipe.
    ///
    /// The quiescence contract is ENFORCED BY THE API, not delegated:
    /// every [`Mmio`] implementor must provide [`Mmio::wait_vblank`] and
    /// [`Mmio::wait_pipe_off`] (no default no-op impls), each polling the
    /// real status register with a bounded iteration cap. A wait that
    /// exceeds its cap returns
    /// [`QuiesceTimeout`]`{ stage }`, which this restore maps to
    /// [`RestoreError::Quiesce`] and STOPS on: with the plane or pipe
    /// possibly still scanning, no scanned-out value may move, and no
    /// "continue anyway" path exists. (Upstream bounds the same waits at
    /// 50 ms / 100 ms; the cap and the inter-poll delay are owned by the
    /// implementor — the same split the forward sequence documents for its
    /// `udelay`/`POSTING_READ` waits.)
    ///
    /// Note: even a rollback of a barely-started transaction quiesces and
    /// re-enables the scanout path if the firmware had it running; the end
    /// state is still the exact captured firmware state.
    pub fn restore<M: Mmio>(&self, mmio: &mut M) -> RestoreResult {
        // 1) Plane off (intel_disable_plane, v2.6.39 lines 1608-1621) —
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
            // 3) Bounded vblank wait (intel_wait_for_vblank, called at
            //    line 1619): proves the disable latched before the pipe —
            //    and later the scanned-out values — are touched. A timeout
            //    STOPS the restore (fail-closed).
            mmio.wait_vblank().map_err(RestoreError::Quiesce)?;
        }

        // 4) Pipe off (intel_disable_pipe, v2.6.39 lines 1536-1560) —
        //    only when enabled; upstream returns early otherwise.
        let pipeconf_live = mmio.read32(REG_PIPEBCONF);
        if pipeconf_live & PIPECONF_ENABLE != 0 {
            Self::put(
                mmio,
                REG_PIPEBCONF,
                pipeconf_live & !PIPECONF_ENABLE,
                RestoreError::PipeOff,
            )?;
            // 5) Bounded pipe-off wait (intel_wait_for_pipe_off, called at
            //    line 1560): on this pre-Gen4 part upstream waits for the
            //    PIPEDSL scanline to settle, since a disabled pipe
            //    produces no more vblanks. A timeout STOPS the restore —
            //    the pipe may still be pumping pixels.
            mmio.wait_pipe_off().map_err(RestoreError::Quiesce)?;
        }

        // 6) Stride, then base — the plane is disabled, flushed and
        //    vblank-proven off, and the pipe is proven off, so a transient
        //    stride/base pair cannot be scanned out. DSPBADDR latches the
        //    plane on Gen3.
        Self::put(mmio, REG_DSPBSTRIDE, self.stride, RestoreError::Stride)?;
        Self::put(mmio, REG_DSPBADDR, self.fb_base, RestoreError::Base)?;

        // 7) Source/size registers, reverse of the forward order.
        Self::put(mmio, REG_PIPEBSRC, self.pipesrc, RestoreError::DspSizePipe)?;
        Self::put(mmio, REG_DSPBPOS, self.dspbpos, RestoreError::DspSizePipe)?;
        Self::put(mmio, REG_DSPBSIZE, self.dspsize, RestoreError::DspSizePipe)?;

        // 8) Pipe timings, reverse of the forward order (V then H).
        Self::put(mmio, REG_VSYNC_B, self.vsync, RestoreError::Timings)?;
        Self::put(mmio, REG_VBLANK_B, self.vblank, RestoreError::Timings)?;
        Self::put(mmio, REG_VTOTAL_B, self.vtotal, RestoreError::Timings)?;
        Self::put(mmio, REG_HSYNC_B, self.hsync, RestoreError::Timings)?;
        Self::put(mmio, REG_HBLANK_B, self.hblank, RestoreError::Timings)?;
        Self::put(mmio, REG_HTOTAL_B, self.htotal, RestoreError::Timings)?;

        // 9) Clock and port, reverse of the forward order. FP1 is restored
        //    from its OWN captured value: the modeset writes FP1 = FP0, so
        //    restoring FP0 into FP1 would replace the firmware's reduced
        //    clock with the new one.
        Self::put(mmio, REG_FP1_B, self.fp1, RestoreError::Fp1)?;
        Self::put(mmio, REG_LVDS, self.lvds, RestoreError::Lvds)?;
        Self::put(mmio, REG_DPLL_B, self.dpll, RestoreError::Dpll)?;
        Self::put(mmio, REG_FP0_B, self.fp0, RestoreError::Fp0)?;

        // 10) Original control words LAST, exact captured values — the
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
/// Every write variant covers both the write and its readback
/// verification: a refused write and a register that read back differently
/// are both a failed restore. The [`RestoreError::Quiesce`] variant is a
/// different refusal shape: a bounded quiescence wait never reached the
/// waited hardware state, so the restore stopped before the first
/// scanned-out value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreError {
    /// The plane-enable clear (or its readback) failed.
    PlaneOff,
    /// The plane-flush write through DSPBADDR failed.
    PlaneFlush,
    /// A bounded quiescence wait timed out (`wait_vblank` or
    /// `wait_pipe_off`): the scanout path may still be running, so the
    /// restore stopped BEFORE touching any scanned-out value — never
    /// "continue anyway". The [`QuiesceTimeout`] names the stage.
    Quiesce(QuiesceTimeout),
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

/// Length of the full-readback table: every register the forward sequence
/// programs. Bounds [`ReadbackReport`]'s divergence array (one divergence
/// per table row, at most).
pub const READBACK_TABLE_LEN: usize = 17;

/// One readback divergence: the register, the exact value the transaction
/// wrote, and the value read back after the forward sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadbackDivergence {
    /// The register that read back differently from what was written.
    pub reg: u32,
    /// The value the transaction wrote.
    pub expected: u32,
    /// The value actually read back.
    pub actual: u32,
}

/// What a PLL-group register read back DIRECTLY after its forward write,
/// before any other register was touched.
///
/// The forward sequence records one of these for FP0 (the first write,
/// made while the firmware's DPLL may still have the VCO enabled and the
/// pipe live), for the DPLL after its VCO-off write, for the DPLL after
/// its VCO-on write, and for FP1. A divergence between `written` and
/// `read_back` means the write was refused, ignored or clamped AT WRITE
/// TIME; a match here alongside a divergence in the final readback table
/// means the register CHANGED LATER. The pair distinguishes "write
/// ignored" from "changed after the write" in one hardware log — the
/// discriminating data the 2026-12-18 MacBook FP0_B FATAL could not
/// provide (that log knew only that the final readback differed).
///
/// These readbacks are pure diagnostics: they never gate the sequence
/// (only the final readback table fails the transaction) and the reads
/// are side-effect-free on the PLL-group registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PllImmediate {
    /// The register that was written and then read back.
    pub reg: u32,
    /// The value the forward sequence wrote.
    pub written: u32,
    /// The value read back immediately after the write.
    pub read_back: u32,
}

/// Number of PLL-group immediate readbacks the forward sequence records:
/// FP0, DPLL (VCO off), DPLL (VCO on), FP1.
pub const PLL_IMMEDIATE_LEN: usize = 4;

/// The full readback report carried by the readback-mismatch results.
///
/// The transaction rolls back on a readback divergence exactly as before —
/// fail-closed behavior is unchanged — but it now READS every programmed
/// register before rolling back and reports the FULL divergence set, so a
/// first-register failure no longer hides whether the other sixteen were
/// fine (the 2026-12-18 MacBook FATAL stopped at FP0_B, the table's first
/// entry, and the remaining 16 registers were never evaluated). It also
/// carries the PLL-group immediate readbacks (see [`PllImmediate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadbackReport {
    /// Every diverging register, in readback-table order. Entries at and
    /// beyond `count` are zeroed placeholders (`reg == 0` is not a display
    /// register).
    pub entries: [ReadbackDivergence; READBACK_TABLE_LEN],
    /// Number of valid entries: 1..=[`READBACK_TABLE_LEN`] in a real
    /// readback-mismatch result.
    pub count: usize,
    /// PLL-group immediate readbacks, in write order. An entry is `None`
    /// only when the transaction failed before that write happened — in a
    /// readback-mismatch result every entry is `Some`, because the
    /// readback table runs after all PLL-group writes.
    pub pll_immediate: [Option<PllImmediate>; PLL_IMMEDIATE_LEN],
}

impl ReadbackReport {
    /// The first divergence — the one that triggered the rollback and
    /// classifies the result variant.
    pub fn first(&self) -> &ReadbackDivergence {
        &self.entries[0]
    }

    /// Iterate the valid divergences in readback-table order.
    pub fn iter(&self) -> impl Iterator<Item = &ReadbackDivergence> {
        self.entries[..self.count].iter()
    }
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
    /// The PIPECONF word read back different from the value the
    /// transaction wrote; the transaction rolled back. The report carries
    /// the FULL divergence set and the PLL-group immediate readbacks, not
    /// just this first divergence.
    PipeReadbackMismatch(ReadbackReport),
    /// The plane control word (DSPBCNTR/DSPBADDR) read back different from
    /// the value the transaction wrote; the transaction rolled back. The
    /// report carries the FULL divergence set and the PLL-group immediate
    /// readbacks, not just this first divergence.
    PlaneReadbackMismatch(ReadbackReport),
    /// The DPLL read back different from the value the transaction wrote;
    /// the transaction rolled back. The report carries the FULL divergence
    /// set and the PLL-group immediate readbacks, not just this first
    /// divergence.
    DpllReadbackMismatch(ReadbackReport),
    /// A programmed register (other than the primary DPLL/pipe/plane words
    /// covered by the dedicated variants) read back different from the
    /// value the transaction wrote; the transaction rolled back. The
    /// report carries the FULL divergence set and the PLL-group immediate
    /// readbacks, not just this first divergence.
    RegReadbackMismatch(ReadbackReport),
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

/// Classify a success-path readback mismatch by the FIRST diverging
/// register. The primary DPLL/pipe/plane words keep their dedicated
/// variants; every other programmed register names itself. The report —
/// the FULL divergence set plus the PLL-group immediate readbacks — rides
/// every variant, so the classification changes only which headline the
/// consumer prints, never how much data was collected.
fn readback_failure(report: ReadbackReport) -> ModeSetResult {
    match report.entries[0].reg {
        REG_DPLL_B => ModeSetResult::DpllReadbackMismatch(report),
        REG_PIPEBCONF => ModeSetResult::PipeReadbackMismatch(report),
        REG_DSPBCNTR | REG_DSPBADDR => ModeSetResult::PlaneReadbackMismatch(report),
        _ => ModeSetResult::RegReadbackMismatch(report),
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
/// 11. Read back every programmed register against the exact written value,
///     collecting EVERY divergence into the failure report (never stopping
///     at the first), alongside the PLL-group immediate readbacks that
///     separate "write ignored/clamped at write time" from "changed later"
///
/// On any failure after the first write, restore the snapshot in the
/// upstream disable order (bounded quiescence waits included — a wait
/// timeout fails the rollback as
/// [`ModeSetResult::RestoreFailed`]`(`[`RestoreError::Quiesce`]`)`) and
/// report the failure — or, when the rollback itself fails,
/// [`ModeSetResult::RestoreFailed`]. A write the backend refuses aborts
/// the sequence immediately into rollback: a dropped write must never
/// surface as success.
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
    //    Each write is followed by an IMMEDIATE readback of the register
    //    just written (see [`PllImmediate`]): a divergence here means the
    //    write was already ignored or clamped AT WRITE TIME, while a
    //    match here with a final-table divergence means the register
    //    changed later. FP0 is written FIRST, while the firmware's DPLL
    //    may still have the VCO enabled and the pipe live — exactly the
    //    state the 2026-12-18 MacBook failure happened in. The immediate
    //    readbacks are diagnostics only: they never gate the sequence,
    //    and these reads are side-effect-free.
    let mut pll_immediate = [None; PLL_IMMEDIATE_LEN];
    if mmio.write32(REG_FP0_B, pll.fp0).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_FP0_B },
        );
    }
    pll_immediate[0] = Some(PllImmediate {
        reg: REG_FP0_B,
        written: pll.fp0,
        read_back: mmio.read32(REG_FP0_B),
    });
    if mmio.write32(REG_DPLL_B, pll.dpll_vco_off).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DPLL_B },
        );
    }
    pll_immediate[1] = Some(PllImmediate {
        reg: REG_DPLL_B,
        written: pll.dpll_vco_off,
        read_back: mmio.read32(REG_DPLL_B),
    });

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
    pll_immediate[2] = Some(PllImmediate {
        reg: REG_DPLL_B,
        written: pll.dpll,
        read_back: mmio.read32(REG_DPLL_B),
    });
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
    pll_immediate[3] = Some(PllImmediate {
        reg: REG_FP1_B,
        written: pll.fp0,
        read_back: mmio.read32(REG_FP1_B),
    });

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
    //
    //     EVERY divergence is COLLECTED before the rollback (the reads are
    //     side-effect-free, so reading the whole table changes no state;
    //     the rollback and the fail-closed behavior are unchanged). The
    //     old fail-at-first-divergence loop stopped at FP0_B — the table's
    //     first entry — in the 2026-12-18 MacBook failure, and the state
    //     of the other sixteen registers was never learned.
    let expectations: [(u32, u32); READBACK_TABLE_LEN] = [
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
    let mut divergences = [ReadbackDivergence {
        reg: 0,
        expected: 0,
        actual: 0,
    }; READBACK_TABLE_LEN];
    let mut count = 0usize;
    for (reg, expected) in expectations.iter().copied() {
        let actual = mmio.read32(reg);
        if actual != expected {
            // `count` can never reach READBACK_TABLE_LEN here: the loop
            // walks the READBACK_TABLE_LEN-entry table and increments the
            // counter at most once per row, so the index is in bounds.
            divergences[count] = ReadbackDivergence {
                reg,
                expected,
                actual,
            };
            count += 1;
        }
    }
    if count > 0 {
        return rollback(
            mmio,
            &snapshot,
            readback_failure(ReadbackReport {
                entries: divergences,
                count,
                pll_immediate,
            }),
        );
    }

    ModeSetResult::Success(regs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FakeMmio;
    use crate::MmioError;
    use crate::QuiesceStage;
    use crate::WaitOp;
    use alloc::vec;
    use alloc::vec::Vec;

    /// A full firmware seed: distinct FP0/FP1, a VCO-off DPLL and pipe- AND
    /// plane-enabled control words — exactly the live state a rollback must
    /// be able to put back. EVERY snapshot register carries its own distinct
    /// nonzero value, so the exact-sequence test fails on any cross-wiring
    /// of captured values, not just on missing writes.
    const SEED: SeedState = SeedState {
        fp0: 0x0002_0D07,
        // Deliberately different from fp0: a restore that writes FP0 into
        // FP1 fails this seed.
        fp1: 0x0001_0505,
        dpll: 0x0001_0000, // VCO off
        lvds: 0x8000_8C00, // port on + border (arbitrary live bits)
        htotal: 0x059F_04FF,
        hblank: 0x053F_049F,
        hsync: 0x053B_0513,
        vtotal: 0x033F_031F,
        vblank: 0x032F_031F,
        vsync: 0x0323_0320,
        dspsize: 0x031F_04FF,
        dspbpos: 0x0000_001A,
        pipesrc: 0x04FF_031F,
        pipeconf: 0x8000_4010, // PIPECONF_ENABLE set
        dspcntr: 0x8000_0A00,  // DSPCNTR_ENABLE set
        stride: 0x0000_1400,
        fb: 0x4000_0000,
    };

    /// The seeded firmware values, so test assertions name them.
    struct SeedState {
        fp0: u32,
        fp1: u32,
        dpll: u32,
        lvds: u32,
        htotal: u32,
        hblank: u32,
        hsync: u32,
        vtotal: u32,
        vblank: u32,
        vsync: u32,
        dspsize: u32,
        dspbpos: u32,
        pipesrc: u32,
        pipeconf: u32,
        dspcntr: u32,
        stride: u32,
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
        mmio.set_read(REG_HBLANK_B, SEED.hblank);
        mmio.set_read(REG_HSYNC_B, SEED.hsync);
        mmio.set_read(REG_VTOTAL_B, SEED.vtotal);
        mmio.set_read(REG_VBLANK_B, SEED.vblank);
        mmio.set_read(REG_VSYNC_B, SEED.vsync);
        mmio.set_read(REG_DSPBSIZE, SEED.dspsize);
        mmio.set_read(REG_DSPBPOS, SEED.dspbpos);
        mmio.set_read(REG_PIPEBSRC, SEED.pipesrc);
        mmio.set_read(REG_PIPEBCONF, SEED.pipeconf);
        mmio.set_read(REG_DSPBCNTR, SEED.dspcntr);
        mmio.set_read(REG_DSPBSTRIDE, SEED.stride);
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
        fn wait_vblank(&mut self) -> Result<(), QuiesceTimeout> {
            self.inner.wait_vblank()
        }
        fn wait_pipe_off(&mut self) -> Result<(), QuiesceTimeout> {
            self.inner.wait_pipe_off()
        }
    }

    /// A FakeMmio that faults the Nth read of SEVERAL registers — enough
    /// to put two divergences into one readback table.
    struct MultiReadFaultMmio {
        inner: FakeMmio,
        /// `(reg, 1-based read-of-reg index, value served for that read)`.
        faults: Vec<(u32, u32, u32)>,
        /// Per-register read counters, `(reg, count)` in first-seen order.
        reads_seen: Vec<(u32, u32)>,
    }

    impl MultiReadFaultMmio {
        fn new(faults: Vec<(u32, u32, u32)>) -> Self {
            Self {
                inner: seeded_mmio(),
                faults,
                reads_seen: Vec::new(),
            }
        }

        /// 1-based index of this read of `reg`.
        fn bump(&mut self, reg: u32) -> u32 {
            for (r, count) in self.reads_seen.iter_mut() {
                if *r == reg {
                    *count += 1;
                    return *count;
                }
            }
            self.reads_seen.push((reg, 1));
            1
        }
    }

    impl Mmio for MultiReadFaultMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            let n = self.bump(reg);
            for (r, index, value) in &self.faults {
                if *r == reg && *index == n {
                    return *value;
                }
            }
            self.inner.read32(reg)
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
        fn wait_vblank(&mut self) -> Result<(), QuiesceTimeout> {
            self.inner.wait_vblank()
        }
        fn wait_pipe_off(&mut self) -> Result<(), QuiesceTimeout> {
            self.inner.wait_pipe_off()
        }
    }

    /// A FakeMmio that ACCEPTS writes to one register but DROPS them: the
    /// write reports `Ok` (the backend performed the access) yet the
    /// register keeps its current value — the "write ignored by the
    /// hardware" model of the 2026-12-18 MacBook FP0_B failure (hypothesis
    /// A: an FP0 write with the DPLL VCO still enabled). Distinct from
    /// [`RefusingMmio`]: there the backend refuses, here the hardware
    /// silently ignores.
    struct IgnoringWriteMmio {
        inner: FakeMmio,
        ignore_reg: u32,
    }

    impl Mmio for IgnoringWriteMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            self.inner.read32(reg)
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
            if reg == self.ignore_reg {
                return Ok(());
            }
            self.inner.write32(reg, value)
        }
        fn wait_vblank(&mut self) -> Result<(), QuiesceTimeout> {
            self.inner.wait_vblank()
        }
        fn wait_pipe_off(&mut self) -> Result<(), QuiesceTimeout> {
            self.inner.wait_pipe_off()
        }
    }

    /// Events recorded by [`SequenceMmio`], in program order: every write
    /// the restore makes AND every quiescence wait it calls. Separate
    /// write/wait logs cannot show where a wait ran, so the exact-sequence
    /// assertion needs one interleaved log.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Event {
        Write { reg: u32, value: u32 },
        WaitVblank,
        WaitPipeOff,
    }

    /// A FakeMmio that records writes and quiescence waits into one
    /// program-order event log, so a test can assert the restore's exact
    /// sequence (waits included), not just counts.
    struct SequenceMmio {
        inner: FakeMmio,
        events: Vec<Event>,
    }

    impl SequenceMmio {
        fn new() -> Self {
            Self {
                inner: seeded_mmio(),
                events: Vec::new(),
            }
        }
    }

    impl Mmio for SequenceMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            self.inner.read32(reg)
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
            self.events.push(Event::Write { reg, value });
            self.inner.write32(reg, value)
        }
        fn wait_vblank(&mut self) -> Result<(), QuiesceTimeout> {
            self.events.push(Event::WaitVblank);
            self.inner.wait_vblank()
        }
        fn wait_pipe_off(&mut self) -> Result<(), QuiesceTimeout> {
            self.events.push(Event::WaitPipeOff);
            self.inner.wait_pipe_off()
        }
    }

    /// A FakeMmio with a scripted quiescence-timeout: the named wait
    /// exhausts its bounded cap (modelled as an immediate
    /// [`QuiesceTimeout`]), everything else behaves like the seed fake.
    struct TimeoutMmio {
        inner: FakeMmio,
        /// The wait that fails.
        fail: WaitOp,
    }

    impl TimeoutMmio {
        fn new(fail: WaitOp) -> Self {
            Self {
                inner: seeded_mmio(),
                fail,
            }
        }
    }

    impl Mmio for TimeoutMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            self.inner.read32(reg)
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
            self.inner.write32(reg, value)
        }
        fn wait_vblank(&mut self) -> Result<(), QuiesceTimeout> {
            if self.fail == WaitOp::Vblank {
                return Err(QuiesceTimeout {
                    stage: QuiesceStage::Vblank,
                });
            }
            self.inner.wait_vblank()
        }
        fn wait_pipe_off(&mut self) -> Result<(), QuiesceTimeout> {
            if self.fail == WaitOp::PipeOff {
                return Err(QuiesceTimeout {
                    stage: QuiesceStage::PipeOff,
                });
            }
            self.inner.wait_pipe_off()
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
        // DPLL reads in the transaction: 1 = the snapshot, 2 = the
        // immediate readback after the VCO-off write, 3 = the immediate
        // readback after the VCO-on write, 4 = the final verification
        // readback. Faulting read 4 with a VCO-clear value must roll the
        // transaction back AND restore the firmware state (the once-only
        // fault leaves the rollback's own readbacks honest).
        let mut mmio = ReadFaultMmio::new(REG_DPLL_B, 4, 0);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        let ModeSetResult::DpllReadbackMismatch(report) = result else {
            panic!("expected DpllReadbackMismatch, got {result:?}")
        };

        // The report names the DPLL divergence with the exact values.
        let pll = solve_pll(Mode::MODE_1280X800_60.dot_khz).unwrap();
        assert_eq!(report.first().reg, REG_DPLL_B);
        assert_eq!(report.first().expected, pll.dpll);
        assert_eq!(report.first().actual, 0);
        assert_eq!(report.count, 1, "only the DPLL diverged");
        // The PLL-group immediates were collected on the forward path and
        // all matched (the fake serves written values).
        assert!(report.pll_immediate.iter().all(Option::is_some));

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
        let ModeSetResult::RegReadbackMismatch(report) = result else {
            panic!("expected RegReadbackMismatch, got {result:?}")
        };
        assert_eq!(report.count, 1, "only HTOTAL diverged");
        assert_eq!(report.first().reg, REG_HTOTAL_B);

        let regs = encode_mode(&Mode::MODE_1280X800_60, 32).unwrap();
        assert_eq!(report.first().expected, regs.htotal);
        assert_eq!(report.first().actual, 0x0FFF_0FFF);

        assert_eq!(mmio.inner.read32(REG_HTOTAL_B), SEED.htotal);
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
    }

    #[test]
    fn readback_catches_stale_fp0() {
        // FP0 reads in the transaction: 1 = the snapshot, 2 = the
        // immediate post-write readback, 3 = the full-readback table. The
        // fault value is a different, plausible divider — exactly what a
        // dropped FP0 write would read back (a stale-but-plausible value
        // the four legacy checks never caught, because the DPLL spot-check
        // only looked at the VCO bit). MUTATION KILLED: dropping FP0 from
        // the readback table still fails this assert — the fault hits the
        // rollback's readback and reports RestoreFailed(Fp0) instead of
        // the success-path mismatch.
        let mut mmio = ReadFaultMmio::new(REG_FP0_B, 3, 0x0003_0808);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        let ModeSetResult::RegReadbackMismatch(report) = result else {
            panic!("expected RegReadbackMismatch, got {result:?}")
        };
        assert_eq!(report.count, 1, "only FP0 diverged");
        assert_eq!(report.first().reg, REG_FP0_B);
        let pll = solve_pll(Mode::MODE_1280X800_60.dot_khz).unwrap();
        assert_eq!(report.first().expected, pll.fp0);
        assert_eq!(report.first().actual, 0x0003_0808);

        // The "changed later" shape: the IMMEDIATE post-write readback
        // matched (the fault hits only read 3, the final table), while the
        // final readback diverged — the report lets a consumer tell this
        // apart from a write that was ignored at write time.
        let fp0_immediate = report.pll_immediate[0].expect("FP0 immediate recorded");
        assert_eq!(fp0_immediate.reg, REG_FP0_B);
        assert_eq!(fp0_immediate.written, pll.fp0);
        assert_eq!(
            fp0_immediate.read_back, pll.fp0,
            "the immediate readback matched — the divergence appeared only at the final table"
        );

        assert_eq!(mmio.inner.read32(REG_FP0_B), SEED.fp0);
        assert_eq!(mmio.inner.read32(REG_DPLL_B), SEED.dpll);
    }

    #[test]
    fn pll_immediate_readback_records_a_write_ignored_at_write_time() {
        // The 2026-12-18 MacBook shape (hypothesis A): FP0's write is
        // ACCEPTED by the backend but IGNORED by the hardware — the
        // register keeps its firmware value. The report must record that
        // the divergence existed AT WRITE TIME: pll_immediate[0] carries
        // written = the solved divider, read_back = the firmware's value,
        // while the final-table divergence carries the same stale actual
        // value. MUTATION KILLED: a report that only carries the final
        // divergence cannot distinguish this from "changed later".
        let ignored_fp0_seed = 0x0001_0505; // deliberately != the solved FP0
        let mut mmio = IgnoringWriteMmio {
            inner: seeded_mmio(),
            ignore_reg: REG_FP0_B,
        };
        mmio.inner.set_read(REG_FP0_B, ignored_fp0_seed);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        let ModeSetResult::RegReadbackMismatch(report) = result else {
            panic!("expected RegReadbackMismatch, got {result:?}")
        };

        let pll = solve_pll(Mode::MODE_1280X800_60.dot_khz).unwrap();
        // Final-table divergence: expected = the written divider, actual =
        // the firmware value the hardware kept.
        assert_eq!(report.first().reg, REG_FP0_B);
        assert_eq!(report.first().expected, pll.fp0);
        assert_eq!(report.first().actual, ignored_fp0_seed);
        // Immediate readback: the same divergence, present RIGHT AFTER the
        // write — proving the write was ignored at write time, not changed
        // later.
        let fp0_immediate = report.pll_immediate[0].expect("FP0 immediate recorded");
        assert_eq!(fp0_immediate.written, pll.fp0);
        assert_eq!(fp0_immediate.read_back, ignored_fp0_seed);
        // The DPLL writes were honored (the fake only ignores FP0), so the
        // DPLL immediates show match=true — the log can separate the two
        // shapes at a glance.
        let dpll_off_immediate = report.pll_immediate[1].expect("DPLL immediate recorded");
        assert_eq!(dpll_off_immediate.written, dpll_off_immediate.read_back);
        let dpll_on_immediate = report.pll_immediate[2].expect("DPLL immediate recorded");
        assert_eq!(dpll_on_immediate.written, dpll_on_immediate.read_back);
    }

    #[test]
    fn pll_immediate_readback_is_diagnostic_only() {
        // Faulting the IMMEDIATE post-write readback of FP0 (read 2) must
        // NOT fail the transaction: the immediate readbacks record data for
        // the failure report and never gate the sequence — only the final
        // readback table decides. MUTATION KILLED: an implementation that
        // promotes the immediate readbacks to gates changes the
        // transaction's fail surface and fails this assert.
        let mut mmio = ReadFaultMmio::new(REG_FP0_B, 2, 0x0001_0505);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(
            matches!(result, ModeSetResult::Success(_)),
            "an immediate-readback divergence is diagnostic data, never a gate"
        );
    }

    #[test]
    fn readback_mismatch_carries_the_full_divergence_set() {
        // TWO registers diverge at the final table — FP0 (read 3: 1 =
        // snapshot, 2 = immediate, 3 = final) and HTOTAL (read 2: 1 =
        // snapshot, 2 = final). The report must carry BOTH, in table order
        // (FP0 is the table's first entry, HTOTAL a later one), and the
        // rollback must still have restored the firmware state. MUTATION
        // KILLED: the old fail-at-first-divergence loop reports only FP0
        // (count == 1) and never learns HTOTAL's state — exactly what
        // blinded the 2026-12-18 MacBook log.
        let mut mmio = MultiReadFaultMmio::new(vec![
            (REG_FP0_B, 3, 0x0003_0808),
            (REG_HTOTAL_B, 2, 0x0FFF_0FFF),
        ]);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        let ModeSetResult::RegReadbackMismatch(report) = result else {
            panic!("expected RegReadbackMismatch, got {result:?}")
        };

        assert_eq!(report.count, 2, "both divergences must be reported");
        assert_eq!(report.entries[0].reg, REG_FP0_B, "table order preserved");
        assert_eq!(report.entries[0].actual, 0x0003_0808);
        assert_eq!(report.entries[1].reg, REG_HTOTAL_B, "table order preserved");
        assert_eq!(report.entries[1].actual, 0x0FFF_0FFF);
        // Expected values are the exact written values.
        let pll = solve_pll(Mode::MODE_1280X800_60.dot_khz).unwrap();
        let regs = encode_mode(&Mode::MODE_1280X800_60, 32).unwrap();
        assert_eq!(report.entries[0].expected, pll.fp0);
        assert_eq!(report.entries[1].expected, regs.htotal);
        // Fail-closed behavior is unchanged: the rollback restored the
        // firmware state.
        assert_eq!(mmio.inner.read32(REG_FP0_B), SEED.fp0);
        assert_eq!(mmio.inner.read32(REG_HTOTAL_B), SEED.htotal);
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
    }

    #[test]
    fn restore_write_sequence_is_exact() {
        // LOW fix: the old `restore_writes_in_reverse_order` only counted
        // writes, so reordering or dropping steps passed silently. This
        // asserts the restore's ENTIRE program order — every write with
        // its exact captured value, and every bounded quiescence wait in
        // its upstream slot.
        //
        // Upstream slots (v2.6.39 intel_display.c): intel_disable_plane =
        // disable write (1617) → DSPBADDR flush (1618) → wait_for_vblank
        // (1619); intel_disable_pipe = disable write (1557) →
        // wait_for_pipe_off (1560); then the scanned-out values (stride →
        // base → source/size → timings V→H → clock/port), control words
        // LAST (pipe, then plane).
        let mut mmio = SequenceMmio::new();
        let snapshot = ModeSnapshot::read(&mut mmio);

        let result = snapshot.restore(&mut mmio);
        assert!(result.is_ok());

        let expected = [
            Event::Write {
                reg: REG_DSPBCNTR,
                value: SEED.dspcntr & !DSPCNTR_ENABLE,
            },
            Event::Write {
                reg: REG_DSPBADDR,
                value: SEED.fb, // the flush re-writes the live base
            },
            Event::WaitVblank,
            Event::Write {
                reg: REG_PIPEBCONF,
                value: SEED.pipeconf & !PIPECONF_ENABLE,
            },
            Event::WaitPipeOff,
            Event::Write {
                reg: REG_DSPBSTRIDE,
                value: SEED.stride,
            },
            Event::Write {
                reg: REG_DSPBADDR,
                value: SEED.fb,
            },
            Event::Write {
                reg: REG_PIPEBSRC,
                value: SEED.pipesrc,
            },
            Event::Write {
                reg: REG_DSPBPOS,
                value: SEED.dspbpos,
            },
            Event::Write {
                reg: REG_DSPBSIZE,
                value: SEED.dspsize,
            },
            Event::Write {
                reg: REG_VSYNC_B,
                value: SEED.vsync,
            },
            Event::Write {
                reg: REG_VBLANK_B,
                value: SEED.vblank,
            },
            Event::Write {
                reg: REG_VTOTAL_B,
                value: SEED.vtotal,
            },
            Event::Write {
                reg: REG_HSYNC_B,
                value: SEED.hsync,
            },
            Event::Write {
                reg: REG_HBLANK_B,
                value: SEED.hblank,
            },
            Event::Write {
                reg: REG_HTOTAL_B,
                value: SEED.htotal,
            },
            Event::Write {
                reg: REG_FP1_B,
                value: SEED.fp1,
            },
            Event::Write {
                reg: REG_LVDS,
                value: SEED.lvds,
            },
            Event::Write {
                reg: REG_DPLL_B,
                value: SEED.dpll,
            },
            Event::Write {
                reg: REG_FP0_B,
                value: SEED.fp0,
            },
            Event::Write {
                reg: REG_PIPEBCONF,
                value: SEED.pipeconf,
            },
            Event::Write {
                reg: REG_DSPBCNTR,
                value: SEED.dspcntr,
            },
        ];
        assert_eq!(mmio.events, expected);
        // The fake's own wait log agrees with the interleaved sequence.
        assert_eq!(mmio.inner.waits, [WaitOp::Vblank, WaitOp::PipeOff]);
        // The end state is the exact firmware state.
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
    }

    #[test]
    fn vblank_wait_timeout_stops_restore_before_value_writes() {
        // A wait_vblank timeout must fail the restore with
        // RestoreError::Quiesce and must NOT continue into the pipe
        // disable or any scanned-out value write: with the plane possibly
        // still scanning, moving stride/base/timing/clock is exactly the
        // transient-value bug the quiescence exists to prevent.
        // MUTATION KILLED: a "continue anyway" path (or a swallowed
        // timeout) reaches the value writes and fails the register asserts.
        let mut mmio = TimeoutMmio::new(WaitOp::Vblank);
        let snapshot = ModeSnapshot::read(&mut mmio);

        let result = snapshot.restore(&mut mmio);
        assert_eq!(
            result,
            Err(RestoreError::Quiesce(QuiesceTimeout {
                stage: QuiesceStage::Vblank
            }))
        );

        // Only the plane disable + its DSPBADDR flush landed: the pipe was
        // never disabled and NO scanned-out value register was touched.
        let regs: Vec<u32> = mmio.inner.writes.iter().map(|w| w.reg).collect();
        assert_eq!(regs, [REG_DSPBCNTR, REG_DSPBADDR]);
        assert_eq!(
            mmio.inner.read32(REG_PIPEBCONF),
            SEED.pipeconf,
            "the pipe was never disabled after the timeout"
        );
        assert_eq!(mmio.inner.read32(REG_DSPBSTRIDE), SEED.stride);
        assert_eq!(mmio.inner.read32(REG_HTOTAL_B), SEED.htotal);
    }

    #[test]
    fn pipe_off_wait_timeout_stops_restore_before_value_writes() {
        // A wait_pipe_off timeout must fail the restore with
        // RestoreError::Quiesce and must NOT continue into the value
        // writes: the pipe may still be pumping pixels.
        let mut mmio = TimeoutMmio::new(WaitOp::PipeOff);
        let snapshot = ModeSnapshot::read(&mut mmio);

        let result = snapshot.restore(&mut mmio);
        assert_eq!(
            result,
            Err(RestoreError::Quiesce(QuiesceTimeout {
                stage: QuiesceStage::PipeOff
            }))
        );

        // The plane quiesce completed (disable + flush + vblank wait) and
        // the pipe disable write landed — but NO scanned-out value register
        // was touched.
        let regs: Vec<u32> = mmio.inner.writes.iter().map(|w| w.reg).collect();
        assert_eq!(regs, [REG_DSPBCNTR, REG_DSPBADDR, REG_PIPEBCONF]);
        assert_eq!(mmio.inner.read32(REG_DSPBSTRIDE), SEED.stride);
        assert_eq!(mmio.inner.read32(REG_HTOTAL_B), SEED.htotal);
    }

    #[test]
    fn restore_skips_waits_when_scanout_already_off() {
        // Firmware with pipe AND plane disabled: upstream returns early
        // from both intel_disable_plane (line 1613) and intel_disable_pipe
        // (line 1550) — no disable writes, no quiescence waits; the values
        // are still restored.
        let mut mmio = seeded_mmio();
        let pipeconf_off = SEED.pipeconf & !PIPECONF_ENABLE;
        let dspcntr_off = SEED.dspcntr & !DSPCNTR_ENABLE;
        mmio.set_read(REG_PIPEBCONF, pipeconf_off);
        mmio.set_read(REG_DSPBCNTR, dspcntr_off);

        let snapshot = ModeSnapshot::read(&mut mmio);
        snapshot.restore(&mut mmio).expect("restore succeeds");

        // No quiescence wait ran at all. The DISABLE writes are skipped
        // (upstream's early returns): the first write is the stride value,
        // not a control word. The final control-word restore still runs —
        // it must, the end state is the exact firmware state — so the LAST
        // two writes are the control words (pipe, then plane).
        assert!(mmio.waits.is_empty());
        assert_eq!(mmio.writes[0].reg, REG_DSPBSTRIDE);
        assert!(
            !mmio.writes[..mmio.writes.len() - 2]
                .iter()
                .any(|w| w.reg == REG_PIPEBCONF || w.reg == REG_DSPBCNTR)
        );
        assert_eq!(mmio.writes[mmio.writes.len() - 2].reg, REG_PIPEBCONF);
        assert_eq!(mmio.writes[mmio.writes.len() - 1].reg, REG_DSPBCNTR);
        // Every captured value still round-trips.
        assert_eq!(mmio.read32(REG_DSPBSTRIDE), SEED.stride);
        assert_eq!(mmio.read32(REG_HTOTAL_B), SEED.htotal);
        assert_eq!(mmio.read32(REG_FP0_B), SEED.fp0);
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
        assert!(matches!(result, ModeSetResult::PipeReadbackMismatch(_)));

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
        assert!(matches!(result, ModeSetResult::PlaneReadbackMismatch(_)));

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
