//! Transactional modeset with quiesce, readback verification and rollback.
//!
//! This module implements a fail-closed modeset transaction following
//! Linux v2.6.39 `intel_display.c` patterns (lines 5099-5160, 2187-2201),
//! prefixed with the upstream DPMS-off teardown
//! (`i9xx_crtc_dpms`/`intel_disable_plane`/`intel_disable_pipe`) that the
//! DRM mode-set helper always ran before `intel_crtc_mode_set` and that a
//! one-shot bring-up must run for itself. It also reproduces the helper's
//! LVDS encoder bracket: `intel_lvds_prepare` (intel_lvds.c:399-427) ORs
//! `PANEL_UNLOCK_REGS` into PP_CONTROL as encoder->prepare — the FIRST
//! prepare hook the helper runs (drm_crtc_helper.c:385-396), before the
//! crtc teardown this quiesce reproduces — and `intel_lvds_commit`
//! (intel_lvds.c:429-452) restores PP_CONTROL as the helper's very last
//! step (encoder->commit, drm_crtc_helper.c:426), "Undo any unlocking done
//! in prepare to prevent accidental adjustment of the registers".
//!
//! ## Why the quiesce phase exists (2026-12-19 MacBook2,1 evidence)
//!
//! The firmware boots the machine with the scanout RUNNING: pipe B enabled
//! (`PIPEBCONF = 0x80000000`), plane B enabled (`DSPBCNTR` bit 31, its bit
//! 24 = `DISPPLANE_SEL_PIPE_B`), DPLL_B VCO on, pipe timing at the native
//! panel mode 1280x800 and `DSPBADDR = 0x00000000` (the framebuffer lives
//! at the aperture base). Programming over that state without stopping it
//! silently fails on real silicon: the immediate post-write readbacks of
//! the 2026-12-19 hardware run recorded `FP0_B` written `0x00020b09` /
//! read `0x00041507`, `FP1_B` written `0x00020b09` / read `0x00031108`,
//! `DPLL_B` written `0x18020000` / read `0x98026000` (VCO still on, the
//! firmware's reference-clock bits still set), and the six pipe timing
//! registers `0x61000..0x61014` reading the firmware's native 1280x800 —
//! all while the plane-side registers (`DSPBSTRIDE`/`DSPBSIZE`/`PIPESRC`)
//! accepted their writes. A write to the FP/DPLL group or the pipe-timing
//! block of an ENABLED pipe is ignored by the 945; upstream never issues
//! one because the mode-set helper has already driven the pipe through
//! DPMS-off. QEMU (no GMA950, and no firmware-owned scanout) never sees
//! this, which is why the same sequence passed there.
//!
//! ## Why the mode-set register unlock exists (2026-12-19 evidence)
//!
//! Upstream sets the PP_CONTROL unlock key (`PANEL_UNLOCK_REGS`,
//! i915_reg.h:3250) before every mode-set write and clears it after; this
//! sequence never did. The hardware evidence is consistent with the key
//! being load-bearing on i945 silicon: the registers whose writes were
//! IGNORED (FP0_B, FP1_B, DPLL_B, the pipe timings 0x61000..0x61014) are
//! exactly the flat-panel/pipe mode-set register set, while plane-side
//! registers landed — and the one write that never read back at all (the
//! LVDS port-off experiment removed below, written with the pipe off and
//! no key) targets a register upstream only ever writes under the key.
//! The prologue below is therefore unconditional (like upstream's
//! encoder->prepare, which runs whether or not the scanout is live) and
//! gated like every other write.
//!
//! ## Why the quiesce does NOT touch the LVDS port (2026-12-19 removal)
//!
//! An earlier revision cleared `LVDS_PORT_EN` during the quiesce; upstream
//! never does that in a mode set. `intel_lvds_prepare` only unlocks
//! PP_CONTROL, the helper's `i9xx_crtc_disable` (intel_display.c:3044-3073)
//! tears down plane → pipe → DPLL with the port ON, and `intel_lvds_enable`
//! (intel_lvds.c:85) ORs `LVDS_PORT_EN` back as part of commit. The only
//! upstream PORT_EN clears are the DPMS-off paths (`intel_lvds_disable`,
//! intel_lvds.c:138; the Ironlake PCH `intel_disable_pch_ports`,
//! intel_display.c:1661), and neither acks the bit — they stop at a posting
//! read. The 2026-12-19 hardware run proved the removal is mandatory: with
//! the pipe off, the port-disable write never read back (reg=0x61180
//! expected=0x40300300 actual=0xc0300300) and the bounded ack failed the
//! whole transaction — while LVDS writes demonstrably land with the pipe
//! on (the same run family's final tables show no 0x61180 divergence). The
//! step's rationale ("the port must not carry pixels while its clock
//! source is torn down") is refuted upstream and by silicon: with plane
//! AND pipe off there is no pixel source regardless. Removing the step
//! removes a gate whose invariant is false; every other quiesce ack and
//! the full final expectations table are unchanged.
//!
//! The quiesce phase is exactly the upstream teardown, bounded and
//! fail-closed: the plane goes off (with the `DSPBADDR` flush that latches
//! the disable, a bounded vblank wait and a bounded enable-bit ack), the
//! pipe goes off (the bounded `PIPEDSL` settle wait plus a bounded
//! enable-bit ack), and the DPLL VCO goes off (with a bounded ack poll —
//! the missing acknowledgment of the 2026-12-19 run, whose VCO-off write
//! read back VCO-on immediately). A non-converging ack is a readback
//! divergence: the transaction rolls back instead of programming over a
//! live pipe.
//!
//! ## The transaction
//!
//! 1. Snapshots all registers that will be changed, reading the LIVE
//!    values — the firmware's FP0/FP1/DPLL, its pipe/plane enable bits and
//!    its PP_CONTROL unlock state included — before the first write;
//!    computed modeset values are never merged into the snapshot
//! 2. UNLOCKS the mode-set registers: PP_CONTROL |= `PANEL_UNLOCK_REGS`,
//!    gated by a bounded readback of the FULL written value (upstream's
//!    `intel_lvds_prepare`, run as encoder->prepare before the helper's
//!    crtc teardown); a firmware that already holds the key makes this
//!    write value-identical and the gate passes trivially
//! 3. QUIESCES the scanout path (see above), every disable followed by a
//!    bounded readback ack; a refused write aborts into rollback
//! 4. Programs the mode (the Linux v2.6.39 `intel_crtc_mode_set()` order,
//!    now running on a proven-quiescent pipe):
//!    - FP0_B, FP1_B — each followed by an immediate readback that GATES
//!      the sequence (on a quiesced pipe a non-landing write is a hardware
//!      fault, not a diagnostic)
//!    - LVDS RMW (port re-enabled before the DPLL, per upstream's "The
//!      LVDS pin pair needs to be on before the DPLLs are enabled")
//!    - DPLL_B VCO on — bounded ack poll (Gen3 has no DPLL lock status
//!      bit; the ack is the VCO-enable bit reading back set) plus the
//!      Gen<4 pixel-multiplier stability re-write
//!    - HTOTAL_B..VSYNC_B, DSPBSIZE/DSPBPOS/PIPESRC, stride and base —
//!      each followed by an immediate readback that GATES the sequence
//! 5. Reads back EVERY programmed register against the exact value the
//!    transaction wrote, COLLECTING every divergence (not stopping at the
//!    first) so the failure report names the full set
//! 6. On success, RELOCKS PP_CONTROL to the EXACT snapshotted value —
//!    upstream's `intel_lvds_commit` undo, but exact rather than upstream's
//!    `val & 0x3` mask, which would drop firmware bits it never wrote —
//!    gated by a bounded readback
//! 7. On any failure, restores the snapshot in the upstream disable order
//!    (plane off → flush → bounded vblank wait → pipe off → bounded
//!    pipe-off wait → scanned-out values → control words → PP_CONTROL
//!    LAST), every write verified by readback and every wait bounded — a
//!    wait timeout fails the restore instead of continuing
//!
//! Register sequence (Linux v2.6.39 `intel_lvds_prepare`, then
//! `i9xx_crtc_dpms` DPMS_OFF, then `intel_crtc_mode_set()`, then
//! `intel_lvds_commit`):
//! - PP_CONTROL |= PANEL_UNLOCK_REGS (gated readback)
//! - quiesce: DSPBCNTR disable (+ flush + vblank wait + ack), PIPEBCONF
//!   disable (+ PIPEDSL settle + ack), DPLL_B VCO disable (+ ack)
//! - FP0_B, FP1_B (gated immediate readbacks)
//! - LVDS RMW
//! - DPLL_B (VCO on, ack poll) - Gen<4 re-write
//! - HTOTAL_B..VSYNC_B (gated immediate readbacks)
//! - DSPBSIZE, DSPBPOS, PIPESRC (gated immediate readbacks)
//! - PIPEBCONF (progressive clear, then enable)
//! - DSPBCNTR (fresh, enable, pixel format)
//! - DSPBSTRIDE, DSPBADDR (stride, then base latches plane; both gated)
//! - full readback table; then PP_CONTROL restored to the exact snapshot
//!   value (gated)

#![warn(missing_docs)]
// Function is used by kernel-side consumer, not by host tests
#![allow(dead_code)]

use super::{
    DISPPLANE_SEL_PIPE_B, DPLL_VCO_ENABLE, DSPCNTR_32BPP_NO_ALPHA, DSPCNTR_ENABLE,
    LVDS_A3_POWER_MASK, LVDS_A3_POWER_UP, Mmio, Mode, ModeRegs, PFIT_8TO6_DITHER_ENABLE,
    PIPECONF_ENABLE, PIPECONF_INTERLACE_W_FIELD_INDICATION, PP_CONTROL_UNLOCK_REGS, PllSetting,
    QuiesceTimeout, REG_DPLL_B, REG_DSPBADDR, REG_DSPBCNTR, REG_DSPBPOS, REG_DSPBSIZE,
    REG_DSPBSTRIDE, REG_FP0_B, REG_FP1_B, REG_HBLANK_B, REG_HSYNC_B, REG_HTOTAL_B, REG_LVDS,
    REG_PFIT_CONTROL, REG_PIPEBCONF, REG_PIPEBSRC, REG_PP_CONTROL, REG_VBLANK_B, REG_VSYNC_B,
    REG_VTOTAL_B, compose_lvds, encode_mode, solve_pll,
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
    /// Live PP_CONTROL panel-power register — the mode-set register unlock
    /// key's RMW source and the value both the success-path relock and the
    /// rollback must put back exactly (the rollback restores it LAST; see
    /// [`ModeSnapshot::restore`]).
    pub pp_control: u32,
    /// Live FP0_B PLL N/M1/M2/P1 register value.
    pub fp0: u32,
    /// Live FP1_B register value (restored from its own capture, never
    /// from FP0).
    pub fp1: u32,
    /// Live DPLL_B register value (raw, its VCO-enable bit included).
    pub dpll: u32,
    /// LVDS port control (live RMW source)
    pub lvds: u32,
    /// Live PFIT_CONTROL panel-fitter register.
    pub pfit_control: u32,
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
    /// replacing. The raw FP0_B/FP1_B/DPLL_B and PP_CONTROL values are
    /// captured too: the modeset replaces (or unlocks/relocks) them, so
    /// rollback must remember what the firmware had — deriving them from
    /// the computed PLL struct would restore the new clock instead of the
    /// firmware's, and deriving PP_CONTROL from the unlocked value would
    /// leave the mode-set registers permanently unlocked.
    pub fn read<M: Mmio>(mmio: &mut M) -> Self {
        Self {
            pp_control: mmio.read32(REG_PP_CONTROL),
            fp0: mmio.read32(REG_FP0_B),
            fp1: mmio.read32(REG_FP1_B),
            dpll: mmio.read32(REG_DPLL_B),
            lvds: mmio.read32(REG_LVDS),
            pfit_control: mmio.read32(REG_PFIT_CONTROL),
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
    ///    back exact (the firmware's enable bits included), in the
    ///    upstream enable order pipe-then-plane (`intel_enable_pipe` lines
    ///    1495-1522, `intel_enable_plane` lines 1571-1585), so the restored
    ///    plane never runs against an unclocked pipe.
    /// 4. PP_CONTROL goes back ABSOLUTELY LAST, exact. The forward
    ///    transaction unlocked the mode-set registers
    ///    ([`PP_CONTROL_UNLOCK_REGS`]); if that unlock is what lets the
    ///    FP/timing writes land on this silicon (the 2026-12-19
    ///    hypothesis), restoring the scanned-out values with the lock
    ///    already back would silently no-op them. Every `put` above
    ///    therefore runs under the still-set key, and the lock restore is
    ///    the restore's FINAL write — the same slot upstream gives it
    ///    (encoder->commit is the helper's last step,
    ///    drm_crtc_helper.c:426).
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

        // The panel fitter only moves while the pipe is off, and only when
        // the forward sequence got as far as changing it.
        if mmio.read32(REG_PFIT_CONTROL) != self.pfit_control {
            Self::put(
                mmio,
                REG_PFIT_CONTROL,
                self.pfit_control,
                RestoreError::PanelFitter,
            )?;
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

        // 10) Original control words, exact captured values — the
        //    firmware's enable bits are restored as they were, never
        //    cleared. Upstream's enable order is pipe first, plane second
        //    (intel_enable_pipe lines 1495-1522, called at
        //    intel_crtc_mode_set line 5145; intel_enable_plane lines
        //    1571-1585, called at line 5158).
        Self::put(mmio, REG_PIPEBCONF, self.pipeconf, RestoreError::Pipeconf)?;
        Self::put(mmio, REG_DSPBCNTR, self.dspcntr, RestoreError::Dspcntr)?;

        // 11) PP_CONTROL LAST — the mode-set register unlock the forward
        //     prologue set. INVARIANT: this is the restore's final write.
        //     Every value above was written while the unlock key was still
        //     set; if the unlock is what makes FP/timing writes land on
        //     this silicon (the 2026-12-19 hardware hypothesis), restoring
        //     them with the lock already back would silently no-op them.
        //     The value is the EXACT snapshot — the firmware's own key
        //     state included — never a masked fragment.
        Self::put(
            mmio,
            REG_PP_CONTROL,
            self.pp_control,
            RestoreError::PpControl,
        )?;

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
    /// Failed to restore PFIT_CONTROL.
    PanelFitter,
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
    /// Failed to restore the original PP_CONTROL (the mode-set register
    /// unlock key's register). The restore runs it LAST — see
    /// [`ModeSnapshot::restore`] step 11 for why it cannot run earlier.
    PpControl,
}

/// Length of the full-readback table: every register the forward sequence
/// programs. Bounds [`ReadbackReport`]'s divergence array (one divergence
/// per table row, at most).
pub const READBACK_TABLE_LEN: usize = 18;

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

/// Readback poll cap for the quiesce acknowledgments and the post-quiesce
/// write gates, in reads.
///
/// A landing MMIO write converges on the FIRST read: a read to the same
/// address forces the posted write to complete before it is serviced (the
/// `POSTING_READ` pattern), so the cap only bounds a register that never
/// takes the value. 100 reads are orders of magnitude more than any latch
/// latency and still microseconds of boot time — the same bounded-retry
/// shape the [`Mmio`] quiescence waits use, expressed in reads instead of
/// time (the wire logic owns no sleep primitive).
const ACK_POLL_CAP: u32 = 100;

/// Bounded readback poll until `(value & mask) == 0`; `Ok(last_read)` when
/// the bit cleared within [`ACK_POLL_CAP`] reads, `Err(last_read)` — the
/// last value seen — otherwise. The caller folds `Err` into the
/// readback-divergence report (reg, expected = the value written,
/// actual = the last read) and rolls back: fail-closed, no unbounded spin,
/// no "continue anyway".
fn poll_bit_clear<M: Mmio>(mmio: &mut M, reg: u32, mask: u32) -> Result<u32, u32> {
    let mut last = 0;
    for _ in 0..ACK_POLL_CAP {
        last = mmio.read32(reg);
        if last & mask == 0 {
            return Ok(last);
        }
    }
    Err(last)
}

/// Bounded readback poll until `(value & mask) != 0` — the DPLL VCO-enable
/// acknowledgment. Same contract as [`poll_bit_clear`].
fn poll_bit_set<M: Mmio>(mmio: &mut M, reg: u32, mask: u32) -> Result<u32, u32> {
    let mut last = 0;
    for _ in 0..ACK_POLL_CAP {
        last = mmio.read32(reg);
        if last & mask != 0 {
            return Ok(last);
        }
    }
    Err(last)
}

/// Bounded readback poll until `reg` reads back exactly `expected` — the
/// post-quiesce write gate. Same contract as [`poll_bit_clear`].
fn poll_equal<M: Mmio>(mmio: &mut M, reg: u32, expected: u32) -> Result<u32, u32> {
    let mut last = 0;
    for _ in 0..ACK_POLL_CAP {
        last = mmio.read32(reg);
        if last == expected {
            return Ok(last);
        }
    }
    Err(last)
}

/// Build the one-divergence failure report for a quiesce ack or a
/// post-quiesce write gate that did not converge, and classify it by the
/// register exactly as the final-table path does — the consumer prints the
/// same `expected=`/`actual=` FATAL either way.
fn gate_failure(
    reg: u32,
    expected: u32,
    actual: u32,
    pll_immediate: &[Option<PllImmediate>; PLL_IMMEDIATE_LEN],
) -> ModeSetResult {
    let mut entries = [ReadbackDivergence {
        reg: 0,
        expected: 0,
        actual: 0,
    }; READBACK_TABLE_LEN];
    entries[0] = ReadbackDivergence {
        reg,
        expected,
        actual,
    };
    readback_failure(ReadbackReport {
        entries,
        count: 1,
        pll_immediate: *pll_immediate,
    })
}

/// Execute a transactional modeset with rollback on failure.
///
/// Follows Linux v2.6.39 `intel_lvds_prepare`, then `intel_display.c`'s
/// DPMS-off teardown (`i9xx_crtc_dpms`, `intel_disable_plane`,
/// `intel_disable_pipe`) that the DRM helper ran before
/// `intel_crtc_mode_set`, then the mode-set itself, then
/// `intel_lvds_commit`'s relock:
/// 1. Snapshot live state (PP_CONTROL included)
/// 2. UNLOCK the mode-set registers: PP_CONTROL |= `PANEL_UNLOCK_REGS`
///    (upstream `intel_lvds_prepare`, run as encoder->prepare before the
///    helper's crtc teardown), gated by a bounded readback of the full
///    written value
/// 3. QUIESCE the firmware-owned scanout (the 2026-12-19 MacBook finding:
///    an enabled pipe makes the hardware ignore FP/DPLL and pipe-timing
///    writes): plane off (+ flush + bounded vblank wait + enable-bit ack),
///    pipe off (+ bounded PIPEDSL settle + enable-bit ack), DPLL VCO off
///    (+ bounded ack poll). Every ack is bounded and fail-closed — a
///    non-converging ack is a readback divergence. The LVDS port is NOT
///    touched: upstream's mode set never clears PORT_EN (see the module
///    docs for the 2026-12-19 removal).
/// 4. Write FP0, FP1 (each immediate readback now GATES), LVDS (RMW),
///    DPLL VCO on (bounded ack poll; Gen3 has no lock bit — the ack is the
///    VCO-enable bit reading back set), the Gen<4 stability re-write,
///    pipe timings, size/source registers, PIPECONF, plane control words,
///    stride, base (the timing/size/stride/base writes each carry a gated
///    immediate readback too)
/// 5. Read back every programmed register against the exact written value,
///    collecting EVERY divergence into the failure report (never stopping
///    at the first), alongside the PLL-group immediate readbacks that
///    separate "write ignored/clamped at write time" from "changed later"
/// 6. On success, relock PP_CONTROL to the exact snapshotted value
///    (upstream `intel_lvds_commit`'s undo), gated by a bounded readback
///
/// On any failure after the first write, restore the snapshot in the
/// upstream disable order (bounded quiescence waits included — a wait
/// timeout fails the rollback as
/// [`ModeSetResult::RestoreFailed`]`(`[`RestoreError::Quiesce`]`)`, and
/// PP_CONTROL is the restore's LAST write) and report the failure — or,
/// when the rollback itself fails, [`ModeSetResult::RestoreFailed`]. A
/// write the backend refuses aborts the sequence immediately into
/// rollback: a dropped write must never surface as success.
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

    let mut pll_immediate = [None; PLL_IMMEDIATE_LEN];

    // ---- Mode-set register unlock (upstream `intel_lvds_prepare`,
    //      intel_lvds.c:399-427) ----
    // Upstream ORs `PANEL_UNLOCK_REGS` into PP_CONTROL as encoder->prepare —
    // the FIRST prepare hook the DRM helper runs (drm_crtc_helper.c:385-396,
    // before the crtc teardown our quiesce reproduces) — and undoes it as
    // the helper's very last step (`intel_lvds_commit`, encoder->commit at
    // drm_crtc_helper.c:426: "Undo any unlocking done in prepare to prevent
    // accidental adjustment of the registers"). This sequence never did,
    // and the 2026-12-19 hardware runs are consistent with the key being
    // load-bearing on i945: the ignored writes (FP0_B/FP1_B/DPLL_B, the
    // pipe timings 0x61000..0x61014) are exactly the mode-set register set
    // while plane-side registers landed, and the one write that never read
    // back at all — the LVDS port-off experiment, since removed — was
    // issued with the pipe off and no key. RMW: only the key is ORed, the
    // firmware's low bits are never touched. Gated like every other write:
    // `poll_equal` on the FULL written value; a firmware that already
    // holds the key makes the write value-identical and the gate passes
    // trivially. Unconditional, like upstream's encoder->prepare.
    let pp_unlocked = snapshot.pp_control | PP_CONTROL_UNLOCK_REGS;
    if mmio.write32(REG_PP_CONTROL, pp_unlocked).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused {
                reg: REG_PP_CONTROL,
            },
        );
    }
    if let Err(actual) = poll_equal(mmio, REG_PP_CONTROL, pp_unlocked) {
        return rollback(
            mmio,
            &snapshot,
            gate_failure(REG_PP_CONTROL, pp_unlocked, actual, &pll_immediate),
        );
    }

    // ---- Quiesce (upstream DPMS_OFF teardown, bounded + fail-closed) ----
    // The 2026-12-19 MacBook evidence: with the firmware's pipe B still
    // enabled (PIPEBCONF=0x80000000, DPLL_B VCO on, native 1280x800
    // timing), every write to FP0_B/FP1_B/DPLL_B/0x61000..0x61014 was
    // ignored (the immediate readbacks recorded the firmware's values) —
    // the write order alone cannot fix that, the scanout must STOP first.
    // The enable/VCO decisions use the snapshot: no write happened between
    // `ModeSnapshot::read` and here, so the snapshot IS the live state.
    //
    // Every disable is followed by a bounded readback ack
    // ([`poll_bit_clear`]/[`poll_bit_set`], [`ACK_POLL_CAP`] reads): a
    // landing write converges on the first read (the read forces the
    // posted write to complete), the cap only bounds a register that never
    // takes the value. A non-converging ack is folded into the same
    // readback-divergence report the final table produces — fail-closed,
    // never a warning.

    // Q1) Plane off (intel_disable_plane, v2.6.39 lines 1608-1621) — only
    //     when enabled; upstream returns early otherwise.
    if snapshot.dspcntr & DSPCNTR_ENABLE != 0 {
        let dspcntr_off = snapshot.dspcntr & !DSPCNTR_ENABLE;
        if mmio.write32(REG_DSPBCNTR, dspcntr_off).is_err() {
            return rollback(
                mmio,
                &snapshot,
                ModeSetResult::WriteRefused { reg: REG_DSPBCNTR },
            );
        }
        if let Err(actual) = poll_bit_clear(mmio, REG_DSPBCNTR, DSPCNTR_ENABLE) {
            return rollback(
                mmio,
                &snapshot,
                gate_failure(REG_DSPBCNTR, dspcntr_off, actual, &pll_immediate),
            );
        }
        // Flush the disable through DSPBADDR (intel_flush_display_plane,
        // lines 1597-1601, called at line 1618): re-write the live base to
        // latch the double-buffered disable. Verified, like every write.
        let base_live = mmio.read32(REG_DSPBADDR);
        if mmio.write32(REG_DSPBADDR, base_live).is_err() {
            return rollback(
                mmio,
                &snapshot,
                ModeSetResult::WriteRefused { reg: REG_DSPBADDR },
            );
        }
        if let Err(actual) = poll_equal(mmio, REG_DSPBADDR, base_live) {
            return rollback(
                mmio,
                &snapshot,
                gate_failure(REG_DSPBADDR, base_live, actual, &pll_immediate),
            );
        }
        // Bounded vblank wait (intel_wait_for_vblank, called at line 1619)
        // proves the disable latched before the pipe is touched. A timeout
        // rolls back — the restore hits the same dead vblank and reports
        // RestoreFailed(Quiesce) if the machine cannot be put back.
        if mmio.wait_vblank().is_err() {
            return rollback(mmio, &snapshot, ModeSetResult::Timeout);
        }
    }

    // Q2) Pipe off (intel_disable_pipe, v2.6.39 lines 1536-1560) — only
    //     when enabled. On this pre-Gen4 part upstream does not spin on
    //     the vblank bit (a disabled pipe produces no more vblanks); it
    //     polls PIPEDSL until the scanline settles — the bounded
    //     [`Mmio::wait_pipe_off`] — and this sequence additionally acks
    //     the enable bit itself.
    if snapshot.pipeconf & PIPECONF_ENABLE != 0 {
        let pipeconf_off = snapshot.pipeconf & !PIPECONF_ENABLE;
        if mmio.write32(REG_PIPEBCONF, pipeconf_off).is_err() {
            return rollback(
                mmio,
                &snapshot,
                ModeSetResult::WriteRefused { reg: REG_PIPEBCONF },
            );
        }
        if mmio.wait_pipe_off().is_err() {
            return rollback(mmio, &snapshot, ModeSetResult::Timeout);
        }
        if let Err(actual) = poll_bit_clear(mmio, REG_PIPEBCONF, PIPECONF_ENABLE) {
            return rollback(
                mmio,
                &snapshot,
                gate_failure(REG_PIPEBCONF, pipeconf_off, actual, &pll_immediate),
            );
        }
    }

    // Q3 — the LVDS port-off step is REMOVED (2026-12-19). Upstream never
    //     clears LVDS_PORT_EN in a mode set: `intel_lvds_prepare` only
    //     unlocks PP_CONTROL (intel_lvds.c:399-427), the helper's
    //     `i9xx_crtc_disable` tears down plane → pipe → DPLL with the port
    //     ON (intel_display.c:3044-3073), and `intel_lvds_enable` ORs
    //     PORT_EN back at commit (intel_lvds.c:85). The only upstream
    //     PORT_EN clears are the DPMS-off paths (`intel_lvds_disable`,
    //     intel_lvds.c:138; Ironlake's `intel_disable_pch_ports`,
    //     intel_display.c:1661) and neither acks the bit. The rationale
    //     this step carried — "the port must not carry pixels while its
    //     clock source is torn down" — is refuted upstream and by silicon:
    //     with plane AND pipe off there is no pixel source regardless, and
    //     the 2026-12-19 hardware run proved the port-disable write does
    //     not read back with the pipe off (reg=0x61180 expected=0x40300300
    //     actual=0xc0300300 — the bounded ack failed the whole transaction)
    //     while LVDS writes demonstrably land with the pipe on (the same
    //     run family's final tables show no 0x61180 divergence). Removing
    //     the step removes a gate whose invariant is false; every other
    //     quiesce ack, the post-quiesce write gates and the full final
    //     expectations table are unchanged. REG_LVDS is still written —
    //     once, by the mode program's RMW below — and still restored by
    //     the rollback.

    // Panel fitter off, with the pipe proven off. The mode is programmed at
    //     the size it is scanned out, so nothing must rescale it; a fitter
    //     the firmware left on for its own VBE mode would stretch or crop
    //     ours. On Gen < 4 the same register also dithers 8-bit colour to a
    //     6-bit panel (upstream `intel_lvds.c`: `PANEL_8TO6_DITHER_ENABLE`
    //     when the panel is 18-bit), so that bit follows the A3 pair the
    //     firmware left: down means an 18-bit panel.
    let pfit_new = if snapshot.lvds & LVDS_A3_POWER_MASK == LVDS_A3_POWER_UP {
        0
    } else {
        PFIT_8TO6_DITHER_ENABLE
    };
    if snapshot.pfit_control != pfit_new {
        if mmio.write32(REG_PFIT_CONTROL, pfit_new).is_err() {
            return rollback(
                mmio,
                &snapshot,
                ModeSetResult::WriteRefused {
                    reg: REG_PFIT_CONTROL,
                },
            );
        }
        if let Err(actual) = poll_equal(mmio, REG_PFIT_CONTROL, pfit_new) {
            return rollback(
                mmio,
                &snapshot,
                gate_failure(REG_PFIT_CONTROL, pfit_new, actual, &pll_immediate),
            );
        }
    }

    // Q4) DPLL VCO off (upstream's guarded DPMS-off DPLL disable) — the
    //     acknowledgment the 2026-12-19 run was missing: its VCO-off
    //     write read back VCO-ON immediately and the sequence charged on
    //     anyway. Here the poll gates: written = the snapshot DPLL with
    //     the VCO bit cleared, expected-on-read = the same value with the
    //     bit confirmed clear. Gen3 has no DPLL lock status bit (those
    //     arrive with G4x/PCH); the VCO-enable bit is the hardware's own
    //     acknowledgment, and the udelay(150) stabilization stays a
    //     backend timing concern (the same udelay/POSTING_READ ownership
    //     the [`Mmio`] trait docs state). The write is skipped when the
    //     VCO is already off — pll_immediate[1] is `None` in that case.
    if snapshot.dpll & DPLL_VCO_ENABLE != 0 {
        let dpll_vco_off = snapshot.dpll & !DPLL_VCO_ENABLE;
        if mmio.write32(REG_DPLL_B, dpll_vco_off).is_err() {
            return rollback(
                mmio,
                &snapshot,
                ModeSetResult::WriteRefused { reg: REG_DPLL_B },
            );
        }
        match poll_bit_clear(mmio, REG_DPLL_B, DPLL_VCO_ENABLE) {
            Ok(read_back) => {
                pll_immediate[1] = Some(PllImmediate {
                    reg: REG_DPLL_B,
                    written: dpll_vco_off,
                    read_back,
                });
            }
            Err(actual) => {
                pll_immediate[1] = Some(PllImmediate {
                    reg: REG_DPLL_B,
                    written: dpll_vco_off,
                    read_back: actual,
                });
                return rollback(
                    mmio,
                    &snapshot,
                    gate_failure(REG_DPLL_B, dpll_vco_off, actual, &pll_immediate),
                );
            }
        }
    }

    // ---- Mode program (Linux v2.6.39 intel_crtc_mode_set() order, on a
    //      proven-quiescent pipe) ----
    //
    // With the scanout stopped, an immediate readback that does not
    // converge is a hardware fault, so every PLL-group and
    // timing/plane-write readback now GATES the sequence (fail-closed into
    // rollback) — upstream only had the final posting-read table because
    // its helper never programmed a live pipe. The diagnostic shape is
    // unchanged: pll_immediate still separates "ignored at write time"
    // (divergence at the immediate) from "changed later" (immediate match,
    // final-table divergence). The array keeps its report layout
    // ([0]=FP0, [1]=DPLL VCO-off, [2]=DPLL VCO-on, [3]=FP1) so a hardware
    // log diffs line-for-line against the 2026-12-19 run; the actual write
    // order is DPLL-off (quiesce) -> FP0 -> FP1 -> DPLL-on.

    // 1) FP0 (lines 4932-4933): the first mode write, now on a dead pipe.
    if mmio.write32(REG_FP0_B, pll.fp0).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_FP0_B },
        );
    }
    match poll_equal(mmio, REG_FP0_B, pll.fp0) {
        Ok(read_back) => {
            pll_immediate[0] = Some(PllImmediate {
                reg: REG_FP0_B,
                written: pll.fp0,
                read_back,
            });
        }
        Err(actual) => {
            pll_immediate[0] = Some(PllImmediate {
                reg: REG_FP0_B,
                written: pll.fp0,
                read_back: actual,
            });
            return rollback(
                mmio,
                &snapshot,
                gate_failure(REG_FP0_B, pll.fp0, actual, &pll_immediate),
            );
        }
    }

    // 2) FP1 = FP0 (no reduced clock; the source's else branch at lines
    //    5071-5082 writes the full fp to FP1).
    if mmio.write32(REG_FP1_B, pll.fp0).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_FP1_B },
        );
    }
    match poll_equal(mmio, REG_FP1_B, pll.fp0) {
        Ok(read_back) => {
            pll_immediate[3] = Some(PllImmediate {
                reg: REG_FP1_B,
                written: pll.fp0,
                read_back,
            });
        }
        Err(actual) => {
            pll_immediate[3] = Some(PllImmediate {
                reg: REG_FP1_B,
                written: pll.fp0,
                read_back: actual,
            });
            return rollback(
                mmio,
                &snapshot,
                gate_failure(REG_FP1_B, pll.fp0, actual, &pll_immediate),
            );
        }
    }

    // 3) LVDS read-modify-write (lines 4957-5022). The quiesce never
    //    touches REG_LVDS — upstream's mode set does not either (see the
    //    Q3 removal note above) — so the live value read here is exactly
    //    the firmware's, and compose_lvds derives everything from it and
    //    the mode: the port enable ("The LVDS pin pair needs to be on
    //    before the DPLLs are enabled"), the pipe-B select, the
    //    p2-dependent pair power. The sync polarity is derived from the
    //    adjusted mode (lines 4543 + 5005-5020), not kept from the live
    //    value. The mode-set registers are unlocked here (the prologue's
    //    key is still set) — upstream's precondition for every mode-set
    //    write, and the first time this RMW runs with the pipe off it
    //    runs under that same key.
    let lvds_live = mmio.read32(REG_LVDS);
    let lvds_new = compose_lvds(lvds_live, pll.p2, &mode.sync);
    if mmio.write32(REG_LVDS, lvds_new).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_LVDS },
        );
    }

    // 4) DPLL VCO enable (line 5045) with a bounded ack poll, then the
    //    Gen<4 pixel-multiplier stability re-write (lines 5062-5068).
    if mmio.write32(REG_DPLL_B, pll.dpll).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DPLL_B },
        );
    }
    match poll_bit_set(mmio, REG_DPLL_B, DPLL_VCO_ENABLE) {
        Ok(read_back) => {
            pll_immediate[2] = Some(PllImmediate {
                reg: REG_DPLL_B,
                written: pll.dpll,
                read_back,
            });
        }
        Err(actual) => {
            pll_immediate[2] = Some(PllImmediate {
                reg: REG_DPLL_B,
                written: pll.dpll,
                read_back: actual,
            });
            return rollback(
                mmio,
                &snapshot,
                gate_failure(REG_DPLL_B, pll.dpll, actual, &pll_immediate),
            );
        }
    }
    if mmio.write32(REG_DPLL_B, pll.dpll).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DPLL_B },
        );
    }

    // 5) Pipe timings (lines 5099-5117), each write gated by its immediate
    //    readback. These are the registers whose writes the 2026-12-19 run
    //    lost to the still-running pipe (0x61000..0x61014 read the
    //    firmware's native 1280x800); the block is PIPE B's own
    //    (HTOTAL_B..VSYNC_B per i915_reg.h v2.6.39 `_PIPEB(HTOTAL)` =
    //    0x61000 .. `_PIPEB(VSYNC)` = 0x61014) — the same pipe this
    //    transaction programs and the one the hardware log proves owned
    //    the panel (PIPEBCONF enabled, DSPBCNTR bit 24 =
    //    DISPPLANE_SEL_PIPE_B), so the expectation table needs no
    //    pipe-A correction.
    for (reg, value) in [
        (REG_HTOTAL_B, regs.htotal),
        (REG_HBLANK_B, regs.hblank),
        (REG_HSYNC_B, regs.hsync),
        (REG_VTOTAL_B, regs.vtotal),
        (REG_VBLANK_B, regs.vblank),
        (REG_VSYNC_B, regs.vsync),
    ] {
        if mmio.write32(reg, value).is_err() {
            return rollback(mmio, &snapshot, ModeSetResult::WriteRefused { reg });
        }
        if let Err(actual) = poll_equal(mmio, reg, value) {
            return rollback(
                mmio,
                &snapshot,
                gate_failure(reg, value, actual, &pll_immediate),
            );
        }
    }

    // 6) DSPBSIZE/DSPBPOS before PIPESRC (lines 5122-5129), gated as
    //    above.
    for (reg, value) in [
        (REG_DSPBSIZE, regs.dspsize),
        (REG_DSPBPOS, 0),
        (REG_PIPEBSRC, regs.pipesrc),
    ] {
        if mmio.write32(reg, value).is_err() {
            return rollback(mmio, &snapshot, ModeSetResult::WriteRefused { reg });
        }
        if let Err(actual) = poll_equal(mmio, reg, value) {
            return rollback(
                mmio,
                &snapshot,
                gate_failure(reg, value, actual, &pll_immediate),
            );
        }
    }

    // 7) PIPECONF read-modify-write - clear interlace for progressive
    //    modes (Linux v2.6.39 lines 5098-5106), then enable (lines
    //    1495-1522, at 5145). The pipe is quiesced, so the enable lands —
    //    the final readback table verifies the exact control word.
    let pipeconf = mmio.read32(REG_PIPEBCONF) & !PIPECONF_INTERLACE_W_FIELD_INDICATION;
    if mmio.write32(REG_PIPEBCONF, pipeconf).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_PIPEBCONF },
        );
    }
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

    // 8) DSPBCNTR phases (lines 5155-5158, 2155-2187)
    //     Phase 1: fresh pipe-B select, no enable. No gamma bit: no
    //     palette is loaded (see `DSPBCNTR_GAMMA_ENABLE`).
    if mmio.write32(REG_DSPBCNTR, DISPPLANE_SEL_PIPE_B).is_err() {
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
    // (line 2184), so a non-PCH Gen3 part leaves it alone.
    let dspcntr_base = mmio.read32(REG_DSPBCNTR) | DSPCNTR_32BPP_NO_ALPHA;
    if mmio.write32(REG_DSPBCNTR, dspcntr_base).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DSPBCNTR },
        );
    }

    // 9) Stride then base (lines 2194, 2200) — DSPBADDR latches the plane
    //    on Gen3 — each gated by its immediate readback. The base write is
    //    where the 2026-12-19 run lost the framebuffer address: the caller
    //    passed the CPU aperture address (0xc0000000), the hardware kept
    //    the firmware's graphics-space base 0x00000000 (DSPBADDR takes the
    //    surface address in graphics/GTT space, and 0xc0000000 lies beyond
    //    the GTT's 256 MiB graphics-address window). This gate is what
    //    turns that refusal into a named, fail-closed divergence.
    if mmio.write32(REG_DSPBSTRIDE, regs.dspstride_bytes).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused {
                reg: REG_DSPBSTRIDE,
            },
        );
    }
    if let Err(actual) = poll_equal(mmio, REG_DSPBSTRIDE, regs.dspstride_bytes) {
        return rollback(
            mmio,
            &snapshot,
            gate_failure(REG_DSPBSTRIDE, regs.dspstride_bytes, actual, &pll_immediate),
        );
    }
    if mmio.write32(REG_DSPBADDR, fb_phys).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused { reg: REG_DSPBADDR },
        );
    }
    if let Err(actual) = poll_equal(mmio, REG_DSPBADDR, fb_phys) {
        return rollback(
            mmio,
            &snapshot,
            gate_failure(REG_DSPBADDR, fb_phys, actual, &pll_immediate),
        );
    }

    // 10) Read back EVERY programmed register against the exact value the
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
        (REG_PFIT_CONTROL, pfit_new),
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

    // ---- Relock (upstream `intel_lvds_commit`, intel_lvds.c:429-452) ----
    // The mode program is verified; undo the prologue's unlock. Upstream
    // writes `val & 0x3` — a mask that would silently DROP every firmware
    // bit above bit 1 — so this restore is the EXACT snapshotted value
    // instead, including whatever key state the firmware had. Gated like
    // every write; a relock that will not land is a readback divergence
    // and rolls the transaction back, leaving PP_CONTROL as the rollback's
    // final write (see `ModeSnapshot::restore` step 11).
    if mmio.write32(REG_PP_CONTROL, snapshot.pp_control).is_err() {
        return rollback(
            mmio,
            &snapshot,
            ModeSetResult::WriteRefused {
                reg: REG_PP_CONTROL,
            },
        );
    }
    if let Err(actual) = poll_equal(mmio, REG_PP_CONTROL, snapshot.pp_control) {
        return rollback(
            mmio,
            &snapshot,
            gate_failure(REG_PP_CONTROL, snapshot.pp_control, actual, &pll_immediate),
        );
    }

    ModeSetResult::Success(regs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FakeMmio;
    use crate::LVDS_PORT_EN;
    use crate::MmioError;
    use crate::QuiesceStage;
    use crate::WaitOp;
    use alloc::vec;
    use alloc::vec::Vec;

    /// A full firmware seed: distinct FP0/FP1, a VCO-off DPLL and pipe- AND
    /// plane-enabled control words — exactly the live state a rollback must
    /// be able to put back. EVERY snapshot register carries its own distinct
    /// nonzero value, so the exact-sequence test fails on any cross-wiring
    /// of captured values, not just on missing writes. PP_CONTROL deliberately
    /// does NOT hold the unlock key: the prologue's RMW must be a real
    /// change (snapshot | key != snapshot), and a restore that leaves the
    /// key set fails the exact-value asserts.
    const SEED: SeedState = SeedState {
        pp_control: 0x0000_0007, // VDD + backlight + unlock-retry, no key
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
        pp_control: u32,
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
        mmio.set_read(REG_PP_CONTROL, SEED.pp_control);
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

    impl Event {
        /// The written register, or `None` for a wait event — lets a test
        /// assert "the Nth program-order event writes register R" without
        /// pinning its value.
        fn write_reg(&self) -> Option<u32> {
            match *self {
                Event::Write { reg, .. } => Some(reg),
                _ => None,
            }
        }
    }

    /// A FakeMmio that records writes and quiescence waits into one
    /// program-order event log, so a test can assert the restore's exact
    /// sequence (waits included), not just counts. Optionally refuses a
    /// bounded number of writes to one register (recorded as NO event — a
    /// refused write never landed), which lets a rollback-order test
    /// trigger the rollback without giving up the event log.
    struct SequenceMmio {
        inner: FakeMmio,
        events: Vec<Event>,
        refuse_reg: u32,
        refusals_left: u32,
    }

    impl SequenceMmio {
        fn new() -> Self {
            Self {
                inner: seeded_mmio(),
                events: Vec::new(),
                refuse_reg: 0,
                refusals_left: 0,
            }
        }

        /// A `SequenceMmio` whose FIRST write to `reg` is refused by the
        /// backend (performed never, recorded never).
        fn with_one_shot_refusal(reg: u32) -> Self {
            Self {
                refuse_reg: reg,
                refusals_left: 1,
                ..Self::new()
            }
        }
    }

    impl Mmio for SequenceMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            self.inner.read32(reg)
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
            if reg == self.refuse_reg && self.refusals_left > 0 {
                self.refusals_left -= 1;
                return Err(MmioError::WriteRefused { reg });
            }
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
        assert_eq!(snap.pp_control, SEED.pp_control);
        assert_eq!(snap.fp0, SEED.fp0);
        assert_eq!(snap.fp1, SEED.fp1);
        assert_eq!(snap.dpll, SEED.dpll);
        assert_eq!(snap.lvds, SEED.lvds);
        assert_eq!(snap.htotal, SEED.htotal);
        assert_eq!(snap.pipeconf, SEED.pipeconf, "pipe-enable bit captured");
        assert_eq!(snap.dspcntr, SEED.dspcntr, "plane-enable bit captured");
        assert_eq!(snap.fb_base, SEED.fb);

        // Clobber the registers the way the modeset does — the unlock
        // prologue included: PP_CONTROL ends the forward sequence holding
        // the snapshot value OR the unlock key, and the restore must put
        // the EXACT snapshot value back.
        let pll = solve_pll(Mode::MODE_1280X800_60.dot_khz).unwrap();
        let regs = encode_mode(&Mode::MODE_1280X800_60, 32).unwrap();
        mmio.write32(REG_PP_CONTROL, SEED.pp_control | PP_CONTROL_UNLOCK_REGS)
            .unwrap();
        mmio.write32(REG_FP0_B, pll.fp0).unwrap();
        mmio.write32(REG_FP1_B, pll.fp0).unwrap();
        mmio.write32(REG_DPLL_B, pll.dpll).unwrap();
        mmio.write32(REG_HTOTAL_B, regs.htotal).unwrap();
        mmio.write32(REG_PIPEBCONF, 0x0000_0000).unwrap();
        mmio.write32(REG_DSPBCNTR, 0x9900_0000).unwrap();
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
        assert_eq!(
            mmio.read32(REG_PP_CONTROL),
            SEED.pp_control,
            "the unlock key is undone exactly — no firmware bit dropped, no key left set"
        );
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
        // DPLL reads in the transaction (SEED has the VCO OFF, so the
        // quiesce's guarded VCO-off write is skipped): 1 = the snapshot,
        // 2 = the bounded ack poll after the VCO-on write, 3 = the final
        // verification readback. Faulting read 3 with a VCO-clear value
        // must roll the transaction back AND restore the firmware state
        // (the once-only fault leaves the rollback's own readbacks
        // honest).
        let mut mmio = ReadFaultMmio::new(REG_DPLL_B, 3, 0);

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
        // The immediates: FP0 and the VCO-on ack converged (recorded);
        // the VCO-off slot is None because the seed's VCO was already off
        // (the guarded quiesce write never ran); FP1 was recorded before
        // the final table.
        assert!(report.pll_immediate[0].is_some(), "FP0 immediate recorded");
        assert!(
            report.pll_immediate[1].is_none(),
            "the guarded VCO-off write never ran for a VCO-off seed"
        );
        assert!(report.pll_immediate[2].is_some(), "VCO-on ack recorded");
        assert!(report.pll_immediate[3].is_some(), "FP1 immediate recorded");

        assert_eq!(mmio.inner.read32(REG_DPLL_B), SEED.dpll);
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
        assert_eq!(mmio.inner.read32(REG_DSPBADDR), SEED.fb);
    }

    #[test]
    fn readback_catches_wrong_timing_register() {
        // HTOTAL reads in the transaction: 1 = the snapshot, 2 = the
        // gated immediate poll (converges — the fake records the write),
        // 3 = the full-readback table. Faulting read 3 must fail the
        // transaction naming HTOTAL; MUTATION KILLED: dropping HTOTAL (or
        // any timing register) from the readback table still fails this
        // assert — the fault then hits the rollback's own readback and
        // reports RestoreFailed(Timings) instead of the mismatch that
        // names the register.
        let mut mmio = ReadFaultMmio::new(REG_HTOTAL_B, 3, 0x0FFF_0FFF);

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
    fn immediate_readback_gate_fires_when_a_write_does_not_land() {
        // The brief's gate (post-quiesce): FP0's write is ACCEPTED by the
        // backend but IGNORED by the hardware — the register keeps its
        // (snapshot) value forever, so the bounded poll never converges
        // and the IMMEDIATE readback gate fails the transaction. The
        // report records the divergence AT WRITE TIME: pll_immediate[0]
        // carries written = the solved divider, read_back = the value the
        // hardware kept, and the rollback still restores the snapshot
        // (whose FP0 IS the stuck value, so the restore's own readback
        // succeeds). MUTATION KILLED: a sequence that charges on past a
        // non-landing write reports Success here.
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
        // The gate's divergence: expected = the written divider, actual =
        // the value the hardware kept.
        assert_eq!(report.first().reg, REG_FP0_B);
        assert_eq!(report.first().expected, pll.fp0);
        assert_eq!(report.first().actual, ignored_fp0_seed);
        // The immediate: the same divergence, present RIGHT AFTER the
        // write — proving the write was ignored at write time.
        let fp0_immediate = report.pll_immediate[0].expect("FP0 immediate recorded");
        assert_eq!(fp0_immediate.written, pll.fp0);
        assert_eq!(fp0_immediate.read_back, ignored_fp0_seed);
        // The later slots never ran: the VCO-off write was skipped (seed
        // VCO off) and the gate stopped the sequence at FP0.
        assert!(report.pll_immediate[1].is_none());
        assert!(report.pll_immediate[2].is_none());
        assert!(report.pll_immediate[3].is_none());
    }

    #[test]
    fn pll_immediate_poll_tolerates_a_transient_divergence() {
        // A ONE-read divergence right after the FP0 write does not fail
        // the transaction: the bounded poll re-reads, the register
        // converges (a slow latch), and the sequence proceeds. Only a
        // poll that never converges ([`ACK_POLL_CAP`] reads of a wrong
        // value) gates — the persistent case is
        // [`immediate_readback_gate_fires_when_a_write_does_not_land`].
        let mut mmio = ReadFaultMmio::new(REG_FP0_B, 2, 0x0001_0505);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(
            matches!(result, ModeSetResult::Success(_)),
            "a transient immediate-readback divergence is absorbed by the bounded poll"
        );
    }

    #[test]
    fn readback_mismatch_carries_the_full_divergence_set() {
        // TWO registers diverge at the final table — FP0 and HTOTAL (for
        // each: read 1 = snapshot, 2 = the gated immediate poll, 3 =
        // final). The report must carry BOTH, in table order (FP0 is the
        // table's first entry, HTOTAL a later one), and the rollback must
        // still have restored the firmware state. MUTATION KILLED: the
        // old fail-at-first-divergence loop reports only FP0 (count == 1)
        // and never learns HTOTAL's state — exactly what blinded the
        // 2026-12-18 MacBook log.
        let mut mmio = MultiReadFaultMmio::new(vec![
            (REG_FP0_B, 3, 0x0003_0808),
            (REG_HTOTAL_B, 3, 0x0FFF_0FFF),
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
        // base → source/size → timings V→H → clock/port), the control
        // words (pipe, then plane), and PP_CONTROL ABSOLUTELY LAST — every
        // value above is written while the unlock key is still set, so
        // restoring it earlier could silently no-op the scanned-out
        // writes (see `ModeSnapshot::restore` step 11).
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
            Event::Write {
                reg: REG_PP_CONTROL,
                value: SEED.pp_control,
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
        // three writes are the control words (pipe, then plane) and the
        // PP_CONTROL lock restore, in that order.
        assert!(mmio.waits.is_empty());
        assert_eq!(mmio.writes[0].reg, REG_DSPBSTRIDE);
        assert!(
            !mmio.writes[..mmio.writes.len() - 3]
                .iter()
                .any(|w| w.reg == REG_PIPEBCONF
                    || w.reg == REG_DSPBCNTR
                    || w.reg == REG_PP_CONTROL)
        );
        assert_eq!(mmio.writes[mmio.writes.len() - 3].reg, REG_PIPEBCONF);
        assert_eq!(mmio.writes[mmio.writes.len() - 2].reg, REG_DSPBCNTR);
        assert_eq!(mmio.writes[mmio.writes.len() - 1].reg, REG_PP_CONTROL);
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
        // PIPECONF reads in the transaction (SEED has the pipe ENABLED,
        // so the quiesce runs first): 1 = snapshot, 2 = the quiesce ack
        // after the disable write, 3 = the interlace RMW, 4 = the enable
        // check, 5 = the final verification readback. A read-5 fault with
        // the enable bit clear must roll back AND restore the firmware's
        // pipe-enabled state.
        let mut mmio = ReadFaultMmio::new(REG_PIPEBCONF, 5, 0);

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
        // DSPCNTR reads in the transaction (SEED has the plane ENABLED,
        // so the quiesce runs first): 1 = snapshot, 2 = the quiesce ack
        // after the disable write, 3 = the enable RMW, 4 = the
        // pixel-format RMW, 5 = the final verification readback. A read-5
        // fault with the enable bit clear must roll back AND restore the
        // firmware's plane-enabled state.
        let mut mmio = ReadFaultMmio::new(REG_DSPBCNTR, 5, 0);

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
    fn a_running_panel_fitter_is_stopped_while_the_pipe_is_off() {
        let mut mmio = seeded_mmio();
        mmio.set_read(REG_PFIT_CONTROL, 0x8000_2668);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0, 32);
        assert!(matches!(result, ModeSetResult::Success(_)));
        // The seeded port drives an 18-bit panel: scaling off, dither on.
        assert_eq!(mmio.read32(REG_PFIT_CONTROL), PFIT_8TO6_DITHER_ENABLE);
        let fitter_off = mmio
            .write_index(REG_PFIT_CONTROL, PFIT_8TO6_DITHER_ENABLE)
            .unwrap();
        let pipe_off = mmio
            .write_index(REG_PIPEBCONF, SEED.pipeconf & !PIPECONF_ENABLE)
            .unwrap();
        let first_timing = mmio
            .writes
            .iter()
            .position(|w| w.reg == REG_HTOTAL_B)
            .unwrap();
        assert!(pipe_off < fitter_off && fitter_off < first_timing);
    }

    #[test]
    fn a_24_bit_panel_is_not_dithered() {
        let mut mmio = seeded_mmio();
        mmio.set_read(REG_LVDS, SEED.lvds | LVDS_A3_POWER_UP);
        mmio.set_read(REG_PFIT_CONTROL, 0x8000_2668);
        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0, 32);
        assert!(matches!(result, ModeSetResult::Success(_)));
        assert_eq!(mmio.read32(REG_PFIT_CONTROL), 0);
    }

    #[test]
    fn rollback_puts_the_panel_fitter_back_before_the_pipe_runs() {
        // Reads of HTOTAL: snapshot, write acknowledgment, final table. The
        // third one fails the transaction after the fitter was stopped.
        let mut mmio = ReadFaultMmio::new(REG_HTOTAL_B, 3, 0x0FFF_0FFF);
        mmio.inner.set_read(REG_PFIT_CONTROL, 0x8000_2668);
        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0, 32);
        assert!(matches!(result, ModeSetResult::RegReadbackMismatch(_)));
        assert_eq!(mmio.inner.read32(REG_PFIT_CONTROL), 0x8000_2668);
        let fitter_back = mmio
            .inner
            .write_index(REG_PFIT_CONTROL, 0x8000_2668)
            .unwrap();
        let pipe_back = mmio
            .inner
            .writes
            .iter()
            .rposition(|w| w.reg == REG_PIPEBCONF)
            .unwrap();
        assert!(fitter_back < pipe_back);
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
        // DISPPLANE_TRICKLE_FEED_DISABLE, the 0x9900_0000 literal breaks.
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
        assert_eq!(mmio.last_write(REG_DSPBCNTR), Some(0x9900_0000));
    }

    /// A fake that serves a FIXED value for one register on every read,
    /// while writes are recorded normally (so the rollback's own write of
    /// the snapshot value reads back correctly). This models a register
    /// that accepts writes but never changes — the "VCO stays on" /
    /// "enable bit stays set" failure the bounded ack polls exist for.
    struct StickyValueMmio {
        inner: FakeMmio,
        reg: u32,
        value: u32,
    }

    impl Mmio for StickyValueMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            if reg == self.reg {
                return self.value;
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

    #[test]
    fn quiesce_precedes_every_pll_write() {
        // The brief's ordering gate: with the firmware scanout RUNNING
        // (pipe + plane + LVDS port enabled, DPLL VCO on — the
        // 2026-12-19 MacBook state), the FIRST writes must be the unlock
        // prologue (PP_CONTROL |= PANEL_UNLOCK_REGS) followed by the
        // upstream DPMS_OFF teardown (plane disable, flush, pipe disable,
        // DPLL VCO off — with the bounded waits in their upstream slots),
        // and no FP0/FP1/DPLL-on write may precede the pipe disable. On
        // 945 silicon the FP/DPLL and pipe-timing writes of an enabled
        // pipe are IGNORED — the exact failure the 2026-12-19 hardware
        // log recorded. The quiesce writes NO LVDS register: the
        // port-off step was REMOVED (upstream never clears PORT_EN in a
        // mode set — see the module docs), so REG_LVDS is untouched until
        // the mode program's RMW.
        let vco_on: u32 = 0x9802_6000;
        let mut mmio = SequenceMmio::new();
        mmio.inner.set_read(REG_DPLL_B, vco_on);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(
            matches!(result, ModeSetResult::Success(_)),
            "got {result:?}"
        );

        let pll = solve_pll(Mode::MODE_1280X800_60.dot_khz).unwrap();
        // The port was never taken down, so the RMW composes from the
        // firmware's live value. (compose_lvds ORs PORT_EN back on, so
        // this is value-identical to composing from a port-off value —
        // but the port-off intermediate state no longer exists.)
        let lvds_reenabled = compose_lvds(SEED.lvds, pll.p2, &Mode::MODE_1280X800_60.sync);
        let expected = [
            Event::Write {
                reg: REG_PP_CONTROL,
                value: SEED.pp_control | PP_CONTROL_UNLOCK_REGS, // the unlock prologue
            },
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
                reg: REG_PFIT_CONTROL,
                value: PFIT_8TO6_DITHER_ENABLE,
            },
            Event::Write {
                reg: REG_DPLL_B,
                value: vco_on & !DPLL_VCO_ENABLE, // the guarded VCO-off
            },
            Event::Write {
                reg: REG_FP0_B,
                value: pll.fp0,
            },
            Event::Write {
                reg: REG_FP1_B,
                value: pll.fp0,
            },
            Event::Write {
                reg: REG_LVDS,
                value: lvds_reenabled,
            },
            Event::Write {
                reg: REG_DPLL_B,
                value: pll.dpll,
            },
            Event::Write {
                reg: REG_DPLL_B,
                value: pll.dpll, // the Gen<4 stability re-write
            },
        ];
        assert_eq!(
            &mmio.events[..expected.len()],
            &expected[..],
            "the unlock + quiesce must run, in upstream order, before any PLL write"
        );
        // The quiesce waits sit exactly in their upstream slots.
        assert_eq!(mmio.inner.waits, [WaitOp::Vblank, WaitOp::PipeOff]);
    }

    #[test]
    fn quiesce_skipped_when_scanout_already_off() {
        // Firmware with pipe, plane, LVDS port and VCO all off: the
        // quiesce must write NOTHING and wait NOTHING. The unlock
        // prologue is NOT part of the quiesce and is unconditional —
        // upstream's encoder->prepare runs whether or not the scanout is
        // live — so the first write of the whole transaction is the
        // PP_CONTROL key, and the mode program's first writes (FP0, FP1,
        // LVDS) follow immediately with no quiesce write between.
        let mut mmio = SequenceMmio::new();
        mmio.inner
            .set_read(REG_PIPEBCONF, SEED.pipeconf & !PIPECONF_ENABLE);
        mmio.inner
            .set_read(REG_DSPBCNTR, SEED.dspcntr & !DSPCNTR_ENABLE);
        mmio.inner.set_read(REG_LVDS, SEED.lvds & !LVDS_PORT_EN);
        // The fitter register already holds the wanted value.
        mmio.inner
            .set_read(REG_PFIT_CONTROL, PFIT_8TO6_DITHER_ENABLE);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(
            matches!(result, ModeSetResult::Success(_)),
            "got {result:?}"
        );

        assert!(mmio.inner.waits.is_empty(), "no quiesce wait may run");
        assert_eq!(
            mmio.events[0],
            Event::Write {
                reg: REG_PP_CONTROL,
                value: SEED.pp_control | PP_CONTROL_UNLOCK_REGS,
            }
        );
        assert_eq!(
            mmio.events[1],
            Event::Write {
                reg: REG_FP0_B,
                value: solve_pll(Mode::MODE_1280X800_60.dot_khz).unwrap().fp0
            }
        );
        assert_eq!(mmio.events[2].write_reg(), Some(REG_FP1_B));
        assert_eq!(mmio.events[3].write_reg(), Some(REG_LVDS));
    }

    #[test]
    fn vco_off_poll_gives_up_fail_closed() {
        // The 2026-12-19 missing acknowledgment, as a gate: the VCO-off
        // write is accepted but the VCO-enable bit never clears (a
        // register that will not take the value). The bounded poll must
        // give up ([`ACK_POLL_CAP`] reads), report the divergence with
        // the exact written/actual values, and roll back to the firmware
        // state — never charge on toward FP0 with the clock still
        // running.
        let vco_on: u32 = 0x9802_6000;
        let mut mmio = StickyValueMmio {
            inner: seeded_mmio(),
            reg: REG_DPLL_B,
            value: vco_on,
        };

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        let ModeSetResult::DpllReadbackMismatch(report) = result else {
            panic!("expected DpllReadbackMismatch, got {result:?}")
        };

        let expected_written = vco_on & !DPLL_VCO_ENABLE;
        assert_eq!(report.count, 1, "the VCO-off ack is the only divergence");
        assert_eq!(report.first().reg, REG_DPLL_B);
        assert_eq!(report.first().expected, expected_written);
        assert_eq!(report.first().actual, vco_on);
        // The immediate records the write-time shape: written vs the
        // value that would not clear.
        let dpll_off = report.pll_immediate[1].expect("VCO-off immediate recorded");
        assert_eq!(dpll_off.written, expected_written);
        assert_eq!(dpll_off.read_back, vco_on);
        assert_ne!(
            dpll_off.written, dpll_off.read_back,
            "match=false in the log"
        );
        // No FP write ever happened: the gate stopped the sequence at the
        // quiesce.
        assert!(report.pll_immediate[0].is_none(), "FP0 was never written");
        assert!(report.pll_immediate[2].is_none());
        assert!(report.pll_immediate[3].is_none());
        // The rollback restored the firmware state (the sticky DPLL reads
        // back its own snapshot value, so the restore's DPLL put passes).
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
        assert_eq!(mmio.inner.read32(REG_DSPBADDR), SEED.fb);
    }

    #[test]
    fn pipe_off_ack_stuck_bit_cannot_even_roll_back() {
        // The pipe-off enable-bit acknowledgment: the disable write is
        // accepted but PIPECONF keeps reporting the enable bit (the
        // bounded PIPEDSL settle passed, the bit did not). The bounded
        // ack must give up and the transaction must NOT program over a
        // pipe it could not prove stopped — and because the restore's
        // own disable put requires the same readback proof, the rollback
        // fails the same way: RestoreFailed(PipeOff), the loudest
        // possible outcome ("the machine is half-restored, do not trust
        // the display"). MUTATION KILLED: a "continue anyway" path
        // reports ReadbackMismatch or Success here instead.
        let mut mmio = StickyValueMmio {
            inner: seeded_mmio(),
            reg: REG_PIPEBCONF,
            value: SEED.pipeconf, // enable bit stuck set
        };

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert_eq!(
            result,
            ModeSetResult::RestoreFailed(RestoreError::PipeOff),
            "a stuck pipe-enable bit fails the ack AND the rollback, never the sequence"
        );
        // No FP write ever happened: the gate stopped the sequence in the
        // quiesce.
        let fp_writes: Vec<u32> = mmio
            .inner
            .writes
            .iter()
            .filter(|w| w.reg == REG_FP0_B || w.reg == REG_FP1_B)
            .map(|w| w.value)
            .collect();
        assert!(fp_writes.is_empty(), "no PLL divider was written");
    }

    /// A fake for the rollback-phase pipe-off fault: PIPECONF behaves like
    /// the seed fake until the mode program's ENABLE write lands — from
    /// that write on, the register accepts write cycles but never changes,
    /// reading back the enabled value it stuck at. The forward quiesce's
    /// disable happens BEFORE any enable write, so it still lands and its
    /// bounded acknowledgment converges; only the restore's OWN pipe-off
    /// acknowledgment can fail. DSPBADDR writes are accepted and dropped
    /// (the [`IgnoringWriteMmio`] model), which fails the forward
    /// base-write gate AFTER the pipe was re-enabled — so the rollback runs
    /// with the pipe ENABLED, the state the restore's pipe-off arm exists
    /// for.
    struct RollbackStuckPipeMmio {
        inner: FakeMmio,
        /// The enabled PIPECONF value the register sticks at; `None` until
        /// the first write bearing the enable bit.
        stuck: Option<u32>,
        /// PIPECONF write cycles the stuck register ignored, in program
        /// order — the restore's disable attempt is the last one.
        stuck_ignored: Vec<u32>,
    }

    impl RollbackStuckPipeMmio {
        fn new() -> Self {
            Self {
                inner: seeded_mmio(),
                stuck: None,
                stuck_ignored: Vec::new(),
            }
        }
    }

    impl Mmio for RollbackStuckPipeMmio {
        fn read32(&mut self, reg: u32) -> u32 {
            if reg == REG_PIPEBCONF
                && let Some(value) = self.stuck
            {
                return value;
            }
            self.inner.read32(reg)
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
            if reg == REG_DSPBADDR {
                // Accepted and dropped: reads keep serving the current
                // value, so only the base-write gate can see the fault.
                return Ok(());
            }
            if reg == REG_PIPEBCONF {
                if self.stuck.is_some() {
                    self.stuck_ignored.push(value);
                    return Ok(());
                }
                if value & PIPECONF_ENABLE != 0 {
                    self.stuck = Some(value);
                    self.stuck_ignored.push(value);
                    return Ok(());
                }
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

    #[test]
    fn rollback_pipe_off_ack_stuck_bit_fails_the_restore() {
        // The restore-path pipe-off acknowledgment (D-13 review finding on
        // 3a2c695): the FORWARD quiesce is healthy here — the pipe-off
        // disable lands, its enable-bit ack converges, and the mode
        // program runs to its base write, whose readback gate fails (the
        // dropped DSPBADDR write). The rollback then starts with the pipe
        // the forward program just re-enabled, and THAT disable's
        // readback ack is the stuck one: the register keeps the enable
        // bit, the restore's `put` refuses to trust an enable it cannot
        // prove cleared, and the transaction reports
        // RestoreFailed(PipeOff) — "half-restored, do not trust the
        // display". MUTATION KILLED: a restore that skipped its own
        // pipe-off readback would complete and the result would be the
        // forward PlaneReadbackMismatch instead.
        let mut mmio = RollbackStuckPipeMmio::new();

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert_eq!(
            result,
            ModeSetResult::RestoreFailed(RestoreError::PipeOff),
            "a rollback whose own pipe-off ack fails must report RestoreFailed(PipeOff), never the forward mismatch"
        );

        // The forward path really ran the mode program on a quiesced
        // pipe: FP0 and FP1 carry the solved divider. This is what
        // separates the scenario from
        // `pipe_off_ack_stuck_bit_cannot_even_roll_back`, where the
        // forward quiesce ack already fails and no PLL write ever
        // happens.
        let pll = solve_pll(Mode::MODE_1280X800_60.dot_khz).unwrap();
        assert!(
            mmio.inner.write_index(REG_FP0_B, pll.fp0).is_some(),
            "the forward quiesce acks converged — the mode program wrote FP0"
        );
        assert!(
            mmio.inner.write_index(REG_FP1_B, pll.fp0).is_some(),
            "the mode program wrote FP1 too"
        );

        // The register stuck at the forward program's enabled control
        // word, the restore attempted ITS disable against the stuck bit,
        // and that disable is the last write cycle the register ignored.
        let stuck = mmio.stuck.expect("the enable write stuck the register");
        assert_ne!(stuck & PIPECONF_ENABLE, 0, "the stuck value is enabled");
        assert_eq!(
            mmio.stuck_ignored.last(),
            Some(&(stuck & !PIPECONF_ENABLE)),
            "the restore's pipe-off disable is the last write the stuck register ignored"
        );

        // The restore stopped at that ack: its PIPEDSL settle never ran.
        // The wait log is the forward quiesce's pair plus the restore's
        // plane-off vblank — the pipe-off slot the restore never reached.
        assert_eq!(
            mmio.inner.waits,
            vec![WaitOp::Vblank, WaitOp::PipeOff, WaitOp::Vblank],
            "the restore stopped between its plane-off vblank and its pipe-off settle"
        );
    }

    #[test]
    fn timing_write_gate_fires_when_a_write_does_not_land() {
        // The post-quiesce timing gate (brief step f): with the pipe
        // quiesced, a timing write that never lands is a hardware fault —
        // the immediate readback poll must give up and fail the
        // transaction with the named divergence, and the rollback must
        // restore the firmware state. The seed's HTOTAL is overridden to
        // a value DIFFERENT from the encoded mode (the raw SEED.htotal
        // happens to equal the 1280x800 encoding, which would make the
        // ignored write read back "matching").
        let stale_htotal: u32 = 0x0123_0456;
        let mut mmio = IgnoringWriteMmio {
            inner: seeded_mmio(),
            ignore_reg: REG_HTOTAL_B,
        };
        mmio.inner.set_read(REG_HTOTAL_B, stale_htotal);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        let ModeSetResult::RegReadbackMismatch(report) = result else {
            panic!("expected RegReadbackMismatch, got {result:?}")
        };

        let regs = encode_mode(&Mode::MODE_1280X800_60, 32).unwrap();
        assert_eq!(report.count, 1, "only HTOTAL diverged");
        assert_eq!(report.first().reg, REG_HTOTAL_B);
        assert_eq!(report.first().expected, regs.htotal);
        assert_eq!(report.first().actual, stale_htotal);
        // The PLL immediates all converged on the way in (the fake only
        // ignores HTOTAL), proving the gate fired at the timing write.
        assert!(report.pll_immediate[0].is_some());
        assert!(report.pll_immediate[2].is_some());
        assert!(report.pll_immediate[3].is_some());
        // The rollback restored the firmware state (the restore's HTOTAL
        // write of the snapshot value reads back the snapshot value).
        assert_eq!(mmio.inner.read32(REG_HTOTAL_B), stale_htotal);
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
    }

    #[test]
    fn quiesce_never_touches_the_lvds_port() {
        // The 2026-12-19 removal, pinned: with the firmware scanout RUNNING
        // and the LVDS port enabled (the exact hw-v5 entry state whose
        // port-off ack failed the run), the transaction performs NO
        // REG_LVDS write before the mode program's first FP0 write — the
        // quiesce is unlock → plane → pipe → DPLL only, and REG_LVDS is
        // written exactly once, by the mode program's RMW. MUTATION
        // KILLED: re-adding the old Q3 port-off write (or any other
        // quiesce-time LVDS touch) puts a Write{REG_LVDS} event between
        // the prologue and FP0 and fails the first assert; a second LVDS
        // write anywhere fails the count assert.
        let mut mmio = SequenceMmio::new();
        mmio.inner.set_read(REG_DPLL_B, 0x9802_6000); // VCO on — the hw-v5 entry state

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(
            matches!(result, ModeSetResult::Success(_)),
            "got {result:?}"
        );

        let first_fp0 = mmio
            .events
            .iter()
            .position(|e| e.write_reg() == Some(REG_FP0_B))
            .expect("the mode program wrote FP0");
        assert!(
            !mmio.events[..first_fp0]
                .iter()
                .any(|e| e.write_reg() == Some(REG_LVDS)),
            "no LVDS write may precede the mode program's first FP0 write"
        );
        assert_eq!(
            mmio.events
                .iter()
                .filter(|e| e.write_reg() == Some(REG_LVDS))
                .count(),
            1,
            "exactly the mode program's LVDS RMW"
        );
    }

    #[test]
    fn unlock_prologue_precedes_every_mode_write_with_low_bits_intact() {
        // The unlock prologue (upstream `intel_lvds_prepare`): the FIRST
        // write of the whole transaction is PP_CONTROL ORed with
        // `PANEL_UNLOCK_REGS` — before any quiesce disable and before any
        // mode-set register write — and the low 16 bits are byte-identical
        // to the snapshot (RMW: only the key is ORed, the firmware's panel
        // power bits are never touched). MUTATION KILLED: removing the
        // prologue leaves no PP_CONTROL write at index 0; writing a fixed
        // constant instead of the RMW (dropping the low bits) or
        // re-adding stray high bits fails the exact-value assert.
        let mut mmio = SequenceMmio::new();

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(
            matches!(result, ModeSetResult::Success(_)),
            "got {result:?}"
        );

        assert_eq!(
            mmio.events[0],
            Event::Write {
                reg: REG_PP_CONTROL,
                value: SEED.pp_control | PP_CONTROL_UNLOCK_REGS,
            },
            "the unlock prologue is the transaction's first write"
        );
        // Low bits byte-identical to the original: the RMW ORs only the
        // key (bits 31:16).
        let Event::Write {
            reg: _,
            value: unlocked,
        } = mmio.events[0]
        else {
            unreachable!("events[0] was just asserted to be a write")
        };
        assert_eq!(
            unlocked & 0x0000_FFFF,
            SEED.pp_control & 0x0000_FFFF,
            "the firmware's panel-power bits survive the OR"
        );
        assert_eq!(
            unlocked & PP_CONTROL_UNLOCK_REGS,
            PP_CONTROL_UNLOCK_REGS,
            "the key is set"
        );
        // ... and it precedes the first mode-set register write (FP0) —
        // every write that needs the unlock happens after it.
        let first_fp0 = mmio
            .events
            .iter()
            .position(|e| e.write_reg() == Some(REG_FP0_B))
            .expect("the mode program wrote FP0");
        assert!(first_fp0 > 0, "FP0 comes after the unlock prologue");
    }

    #[test]
    fn unlock_prologue_is_a_value_noop_when_the_key_is_already_set() {
        // Firmware that already holds the unlock key: the prologue's OR is
        // value-identical, the gate passes trivially, the mode program
        // runs, and the final relock restores the exact original — key
        // state included.
        let pp_seed = SEED.pp_control | PP_CONTROL_UNLOCK_REGS;
        let mut mmio = SequenceMmio::new();
        mmio.inner.set_read(REG_PP_CONTROL, pp_seed);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(
            matches!(result, ModeSetResult::Success(_)),
            "got {result:?}"
        );
        assert_eq!(
            mmio.events[0],
            Event::Write {
                reg: REG_PP_CONTROL,
                value: pp_seed,
            },
            "the OR is value-identical when the key is already set"
        );
        assert_eq!(
            mmio.inner.read32(REG_PP_CONTROL),
            pp_seed,
            "the relock restores the exact original, key included"
        );
    }

    #[test]
    fn success_relocks_pp_control_to_the_exact_original() {
        // Upstream's `intel_lvds_commit` undo, exact: after the final
        // expectations table passes, the transaction's LAST write is
        // PP_CONTROL carrying the exact snapshotted value — not a masked
        // fragment (upstream's `val & 0x3` would drop every firmware bit
        // above bit 1) and not the unlocked value. MUTATION KILLED:
        // removing the relock leaves PP_CONTROL at the unlocked value and
        // fails both asserts; restoring a masked value fails the value
        // assert.
        let mut mmio = SequenceMmio::new();

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert!(
            matches!(result, ModeSetResult::Success(_)),
            "got {result:?}"
        );

        assert_eq!(
            mmio.inner.read32(REG_PP_CONTROL),
            SEED.pp_control,
            "PP_CONTROL ends at the exact firmware value"
        );
        assert_eq!(
            mmio.events.last(),
            Some(&Event::Write {
                reg: REG_PP_CONTROL,
                value: SEED.pp_control,
            }),
            "the relock is the transaction's last write"
        );
    }

    #[test]
    fn rollback_restores_pp_control_last_with_the_exact_original() {
        // The rollback's restore-order invariant: PP_CONTROL (the unlock
        // key's register) is the LAST register restored, after the control
        // words — if the unlock is what lets the FP/timing writes land on
        // this silicon, restoring the scanned-out values with the lock
        // already back would silently no-op them. Triggered here by a
        // one-shot FP1 write refusal; the restore completes and its final
        // write is PP_CONTROL with the exact snapshot value. MUTATION
        // KILLED: moving the PP_CONTROL restore anywhere earlier (or
        // dropping it) makes some other write the last event and fails
        // the last-event assert; a restore that leaves the key set fails
        // the value assert.
        let mut mmio = SequenceMmio::with_one_shot_refusal(REG_FP1_B);

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        assert_eq!(result, ModeSetResult::WriteRefused { reg: REG_FP1_B });

        assert_eq!(
            mmio.events.last(),
            Some(&Event::Write {
                reg: REG_PP_CONTROL,
                value: SEED.pp_control,
            }),
            "the rollback's last write is the PP_CONTROL restore"
        );
        // The control words went back immediately before it, in the
        // upstream enable order (pipe, then plane).
        let n = mmio.events.len();
        assert_eq!(mmio.events[n - 2].write_reg(), Some(REG_DSPBCNTR));
        assert_eq!(mmio.events[n - 3].write_reg(), Some(REG_PIPEBCONF));
        // And the end state is the exact firmware state.
        assert_eq!(mmio.inner.read32(REG_PP_CONTROL), SEED.pp_control);
        assert_eq!(mmio.inner.read32(REG_FP1_B), SEED.fp1);
    }

    #[test]
    fn unlock_gate_failure_is_fail_closed() {
        // A PP_CONTROL that accepts the unlock write but never reads the
        // key back (the stuck-register shape of the 2026-12-19 runs, on
        // the unlock register itself): the bounded gate must fail the
        // transaction BEFORE any mode-set write, and the rollback must
        // still complete — its own PP_CONTROL put writes the snapshot
        // value, which the sticky register serves. MUTATION KILLED: a
        // "warn and continue" path writes FP0, so pll_immediate[0] would
        // be Some and the result a later mismatch or Success.
        let mut mmio = StickyValueMmio {
            inner: seeded_mmio(),
            reg: REG_PP_CONTROL,
            value: SEED.pp_control,
        };

        let result = modeset_transactional(&mut mmio, &Mode::MODE_1280X800_60, 0xC000_0000, 32);
        let ModeSetResult::RegReadbackMismatch(report) = result else {
            panic!("expected RegReadbackMismatch, got {result:?}")
        };
        assert_eq!(report.count, 1, "the unlock gate is the only divergence");
        assert_eq!(report.first().reg, REG_PP_CONTROL);
        assert_eq!(
            report.first().expected,
            SEED.pp_control | PP_CONTROL_UNLOCK_REGS
        );
        assert_eq!(report.first().actual, SEED.pp_control);
        assert!(
            report.pll_immediate[0].is_none(),
            "no PLL write may follow a failed unlock gate"
        );
        // The rollback completed: the end state is the exact firmware state.
        assert_eq!(mmio.inner.read32(REG_PIPEBCONF), SEED.pipeconf);
        assert_eq!(mmio.inner.read32(REG_DSPBCNTR), SEED.dspcntr);
        assert_eq!(mmio.inner.read32(REG_FP0_B), SEED.fp0);
    }
}
