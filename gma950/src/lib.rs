//! Intel GMA950 (945GM/Gen3) display driver wire logic for reemplazo.
//!
//! `#![no_std]`, host-testable. No hardware access here: MMIO is abstracted
//! behind the [`Mmio`] trait so the bring-up sequence can be proven against a
//! fake register file (issue #28 M1). The kernel-side consumption pattern is
//! the rev-pinned git dep decided in reemplazo#24.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;

/// PCI identity (Intel 945GM/GME display function = GMA950).
pub const VENDOR_INTEL: u16 = 0x8086;
pub const DEVICE_GMA950: u16 = 0x27A2;
pub const DEVICE_GMA950_MOBILE: u16 = 0x27A6;

pub const fn is_gma950(vendor: u16, device: u16) -> bool {
    vendor == VENDOR_INTEL && matches!(device, DEVICE_GMA950 | DEVICE_GMA950_MOBILE)
}

/// 32-bit MMIO register access (BAR0). Real impl does volatile read/write;
/// tests supply a fake.
pub trait Mmio {
    fn read32(&mut self, reg: u32) -> u32;
    fn write32(&mut self, reg: u32, value: u32);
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
pub const REG_PIPEBSTAT: u32 = 0x71024;
pub const REG_DSPBCNTR: u32 = 0x71180;
pub const REG_DSPBADDR: u32 = 0x71184;
pub const REG_DSPBSTRIDE: u32 = 0x71188;
pub const REG_DSPBSIZE: u32 = 0x71190;
pub const REG_DSPBPOS: u32 = 0x7118C;
pub const REG_FP0_B: u32 = 0x06048;
pub const REG_FP1_B: u32 = 0x0604C;
pub const REG_DPLL_B: u32 = 0x06018;
pub const REG_LVDS: u32 = 0x61180;

/// DPLL bits (Gen3).
pub const DPLL_VCO_ENABLE: u32 = 1 << 31;
pub const DPLL_VGA_MODE_DIS: u32 = 1 << 28;
pub const DPLL_P2_POST_DIVIDE_7: u32 = 1 << 24; // 1 = divide by 7, 0 = divide by 14 (LVDS)
pub const DPLL_MODE_LVDS: u32 = 2 << 26; // DPLLB_MODE_LVDS
pub const DPLL_REFCLK_DEFAULT: u32 = 0 << 13; // 96 MHz default

/// LVDS port bits.
pub const LVDS_PORT_EN: u32 = 1 << 31;
pub const LVDS_PIPE_B_SELECT: u32 = 1 << 30;
/// LVDS A0-A2 + CLKA power bits (bits 9:8).
/// Linux v2.6.39 drivers/gpu/drm/i915/i915_reg.h lines 1462-1464:
///   LVDS_A0A2_CLKA_POWER_MASK = (3 << 8)
///   LVDS_A0A2_CLKA_POWER_DOWN = (0 << 8)
///   LVDS_A0A2_CLKA_POWER_UP = (3 << 8)
pub const LVDS_A0A2_CLKA_POWER_MASK: u32 = 3 << 8;
pub const LVDS_A0A2_CLKA_POWER_DOWN: u32 = 0 << 8;
pub const LVDS_A0A2_CLKA_POWER_UP: u32 = 3 << 8;

/// PIPECONF / plane bits.
pub const PIPECONF_ENABLE: u32 = 1 << 31;
pub const DSPCNTR_ENABLE: u32 = 1 << 31;
/// 32bpp no-alpha: bits 29:26 = 0b0110.
pub const DSPCNTR_32BPP_NO_ALPHA: u32 = 6 << 26;
/// Plane B control bits (DSPBCNTR).
/// Linux v2.6.39 drivers/gpu/drm/i915/intel_display.c lines 4886-4899:
///   DISPPLANE_GAMMA_ENABLE = 1 << 30
///   DISPPLANE_SEL_PIPE_B = 1 << 24
pub const DSPBCNTR_GAMMA_ENABLE: u32 = 1 << 30;
pub const DISPPLANE_SEL_PIPE_B: u32 = 1 << 24;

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
}

impl Mode {
    /// 1280x800@60 (MacBook2,1 panel), VESA-like timings per issue #28.
    /// dot clock 71.885 MHz target -> 72.000 MHz achievable (PLL).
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
    };
}

fn pack_timing(start: u32, end: u32) -> u32 {
    // Gen3: (end-1) << 16 | (start-1), 13-bit fields.
    ((end - 1) & 0x1FFF) << 16 | ((start - 1) & 0x1FFF)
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

pub fn encode_mode(mode: &Mode, bpp: u32) -> Option<ModeRegs> {
    if bpp != 32 {
        return None;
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
        return None;
    }
    let bytes_per_pixel = bpp / 8;
    let stride = mode.hdisplay * bytes_per_pixel;
    Some(ModeRegs {
        htotal: pack_timing(mode.hdisplay, mode.htotal),
        hblank: pack_timing(mode.hdisplay, mode.htotal),
        hsync: pack_timing(mode.hsync_start, mode.hsync_end),
        vtotal: pack_timing(mode.vdisplay, mode.vtotal),
        vblank: pack_timing(mode.vdisplay, mode.vtotal),
        vsync: pack_timing(mode.vsync_start, mode.vsync_end),
        // PIPESRC: (hdisplay-1)<<16 | (vdisplay-1)
        pipesrc: ((mode.hdisplay - 1) & 0x0FFF) << 16 | ((mode.vdisplay - 1) & 0x0FFF),
        dspstride_bytes: stride,
        // DSPSIZE: (vdisplay-1)<<16 | (hdisplay-1)
        dspsize: ((mode.vdisplay - 1) & 0x0FFF) << 16 | ((mode.hdisplay - 1) & 0x0FFF),
    })
}

/// Recorded MMIO write (reg, value) in program order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOp {
    pub reg: u32,
    pub value: u32,
}

/// A fake MMIO that records writes and serves reads from a small register file.
pub struct FakeMmio {
    pub writes: Vec<WriteOp>,
    reads: Vec<(u32, u32)>,
}

impl FakeMmio {
    pub fn new() -> Self {
        Self {
            writes: Vec::new(),
            reads: Vec::new(),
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
    fn write32(&mut self, reg: u32, value: u32) {
        // keep a readable view of the last written value
        self.reads.push((reg, value));
        self.writes.push(WriteOp { reg, value });
    }
}

/// Build the modeset write sequence for pipe B (issue #28 / i915 order).
/// Panel sequencing is issue #7; live-state preservation/order is issue #8.
/// Does NOT write backlight/SMC.
pub fn modeset_pipe_b<M: Mmio>(
    mmio: &mut M,
    mode: &Mode,
    fb_phys: u32,
    bpp: u32,
) -> Option<ModeRegs> {
    let pll = solve_pll(mode.dot_khz)?;
    let regs = encode_mode(mode, bpp)?;

    // 1) LVDS port enable before DPLL (i915 order): PORT_EN | PIPE_B select | power up.
    let lvds = LVDS_PORT_EN | LVDS_PIPE_B_SELECT | LVDS_A0A2_CLKA_POWER_UP;
    mmio.write32(REG_LVDS, lvds);

    // 2) FP then DPLL (VCO off) -> (VCO on).
    mmio.write32(REG_FP0_B, pll.fp0);
    mmio.write32(REG_FP1_B, pll.fp0);
    mmio.write32(REG_DPLL_B, pll.dpll_vco_off);
    // (udelay(150) in real hw; no-op in harness)
    mmio.write32(REG_DPLL_B, pll.dpll);
    // (udelay(150) in real hw)

    // 3) pipe timings + PIPESRC.
    mmio.write32(REG_HTOTAL_B, regs.htotal);
    mmio.write32(REG_HBLANK_B, regs.hblank);
    mmio.write32(REG_HSYNC_B, regs.hsync);
    mmio.write32(REG_VTOTAL_B, regs.vtotal);
    mmio.write32(REG_VBLANK_B, regs.vblank);
    mmio.write32(REG_VSYNC_B, regs.vsync);
    mmio.write32(REG_PIPEBSRC, regs.pipesrc);

    // 4) plane size/pos then pipeconf enable.
    mmio.write32(REG_DSPBSIZE, regs.dspsize);
    mmio.write32(REG_DSPBPOS, 0);
    mmio.write32(REG_PIPEBCONF, PIPECONF_ENABLE);
    // (wait vblank in real hw)

    // 5) plane enable + stride + base (DSPBADDR triggers flip/latch on Gen3).
    // Plane B control: enable + 32bpp-no-alpha + gamma enable + pipe-B select.
    // Linux v2.6.39 intel_display.c lines 4886-4899:
    //   DISPPLANE_GAMMA_ENABLE = 1 << 30
    //   DISPPLANE_SEL_PIPE_B = 1 << 24
    // Combined: bit 31 (enable) | bits 30 (gamma) | bits 29:26 (32bpp-no-alpha=6) | bit 24 (pipe-B select)
    // = 0xd900_0000
    let plane_ctrl =
        DSPCNTR_ENABLE | DSPCNTR_32BPP_NO_ALPHA | DSPBCNTR_GAMMA_ENABLE | DISPPLANE_SEL_PIPE_B;
    mmio.write32(REG_DSPBCNTR, plane_ctrl);
    mmio.write32(REG_DSPBSTRIDE, regs.dspstride_bytes);
    mmio.write32(REG_DSPBADDR, fb_phys);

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
        assert!(encode_mode(&m, 16).is_none()); // only 32bpp
        m.htotal = 1000; // < hsync_end
        assert!(encode_mode(&m, 32).is_none());
    }

    #[test]
    fn modeset_sequence_order_and_values() {
        let mut mmio = FakeMmio::new();
        let mode = Mode::MODE_1280X800_60;
        let fb = 0xC000_0000u32;
        let regs = modeset_pipe_b(&mut mmio, &mode, fb, 32).expect("modeset");

        // Order per issue #28: LVDS before DPLL; FP before DPLL; DPLL off then on;
        // timings before PIPECONF enable; plane enable/stride/addr after PIPECONF.
        let lvds_i = mmio
            .write_index(
                REG_LVDS,
                LVDS_PORT_EN | LVDS_PIPE_B_SELECT | LVDS_A0A2_CLKA_POWER_UP,
            )
            .unwrap();
        let fp0_i = mmio.write_index(REG_FP0_B, 0x0002_0D07).unwrap();
        let dpll_off_i = mmio.write_index(REG_DPLL_B, 0x1802_0000).unwrap();
        let dpll_on_i = mmio.write_index(REG_DPLL_B, 0x9802_0000).unwrap();
        let htotal_i = mmio.write_index(REG_HTOTAL_B, regs.htotal).unwrap();
        let pipeconf_i = mmio.write_index(REG_PIPEBCONF, PIPECONF_ENABLE).unwrap();
        // Plane B: enable + 32bpp-no-alpha + gamma enable + pipe-B select
        let expected_plane =
            DSPCNTR_ENABLE | DSPCNTR_32BPP_NO_ALPHA | DSPBCNTR_GAMMA_ENABLE | DISPPLANE_SEL_PIPE_B;
        let plane_i = mmio.write_index(REG_DSPBCNTR, expected_plane).unwrap();
        let stride_i = mmio
            .write_index(REG_DSPBSTRIDE, regs.dspstride_bytes)
            .unwrap();
        let addr_i = mmio.write_index(REG_DSPBADDR, fb).unwrap();

        assert!(lvds_i < dpll_off_i, "LVDS before DPLL");
        assert!(fp0_i < dpll_off_i, "FP before DPLL off");
        assert!(dpll_off_i < dpll_on_i, "DPLL off before on");
        assert!(dpll_on_i < htotal_i, "DPLL on before timings");
        assert!(htotal_i < pipeconf_i, "timings before PIPECONF enable");
        assert!(pipeconf_i < plane_i, "PIPECONF before plane enable");
        assert!(plane_i < stride_i, "plane enable before stride");
        assert!(stride_i < addr_i, "stride before addr");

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
    fn plane_b_modeset_includes_gamma_and_pipe_select() {
        // Execute modeset_pipe_b and verify actual MMIO write against literal value.
        // Plane B control: enable + 32bpp-no-alpha + gamma enable + pipe-B select.
        // Linux v2.6.39 intel_display.c lines 4886-4899:
        //   DSPCNTR_ENABLE = 1 << 31
        //   DSPCNTR_32BPP_NO_ALPHA = 6 << 26
        //   DSPBCNTR_GAMMA_ENABLE = 1 << 30
        //   DISPPLANE_SEL_PIPE_B = 1 << 24
        // Combined: 0xd900_0000 (bits 31, 30, 29:26=6, 24)
        let mut mmio = FakeMmio::new();
        let mode = Mode::MODE_1280X800_60;
        let fb = 0xC000_0000u32;
        let _regs = modeset_pipe_b(&mut mmio, &mode, fb, 32).expect("modeset");

        // Verify the actual DSPBCNTR write value against source-derived literal
        let expected_plane_ctrl: u32 = 0xd900_0000;
        assert_eq!(
            mmio.last_write(REG_DSPBCNTR),
            Some(expected_plane_ctrl),
            "REG_DSPBCNTR should be 0xd900_0000 (enable + 32bpp + gamma + pipe-B)"
        );

        // Verify the value has correct bit composition
        let plane_ctrl = mmio.last_write(REG_DSPBCNTR).unwrap();
        assert!(plane_ctrl & DSPCNTR_ENABLE != 0, "enable bit set");
        assert!(
            plane_ctrl & DSPBCNTR_GAMMA_ENABLE != 0,
            "gamma enable bit set"
        );
        assert!(
            plane_ctrl & DISPPLANE_SEL_PIPE_B != 0,
            "pipe-B select bit set"
        );
        assert_eq!((plane_ctrl >> 26) & 0xf, 0b0110, "32bpp-no-alpha bits");
    }
}
