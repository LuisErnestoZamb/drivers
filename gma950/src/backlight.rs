//! Panel backlight brightness through the GMCH's own PWM (pre-PCH, Gen3).
//!
//! One register, `BLC_PWM_CTL`, holds both the PWM period and the duty cycle.
//! The firmware programs the period; only the duty cycle is ever changed here.
//!
//! Reference: Linux `drivers/gpu/drm/i915/display/intel_backlight.c`
//! (`i9xx_setup_backlight`, `i9xx_get_backlight`, `i9xx_set_backlight`) and
//! the MacBook2,1 on 2026-12-23: the register read `0x0128_0028` while Linux
//! reported level 20 of 148.

use crate::{Mmio, MmioError};

/// `BLC_PWM_CTL` — backlight PWM control (`i915_reg.h`).
pub const REG_BLC_PWM_CTL: u32 = 0x61254;

/// Bits 31:17: the PWM period, which is also the highest level.
const PERIOD_SHIFT: u32 = 17;
/// Bit 16, `BLM_LEGACY_MODE`: a PCI config byte scales the level as well.
const LEGACY_MODE: u32 = 1 << 16;
/// Bits 15:1: the duty cycle. Bit 0 is not part of it before Gen4.
const DUTY_MASK: u32 = 0xFFFE;
const DUTY_SHIFT: u32 = 1;

/// Key presses from the darkest level to the brightest.
const STEPS: u32 = 16;

/// The current brightness, in PWM units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Backlight {
    pub level: u32,
    pub max: u32,
}

impl Backlight {
    fn step(self) -> u32 {
        self.max.div_ceil(STEPS)
    }

    /// One step brighter, never above the maximum.
    pub fn brighter(self) -> u32 {
        self.level.saturating_add(self.step()).min(self.max)
    }

    /// One step darker, never below one step: the panel must stay readable,
    /// because the user needs it to find the way back. A level the firmware
    /// left lower than that is kept, not raised.
    pub fn darker(self) -> u32 {
        self.level
            .saturating_sub(self.step())
            .max(self.step())
            .min(self.level)
    }
}

/// Why the brightness cannot be controlled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BacklightError {
    /// The firmware programmed no usable PWM, or a level above its own
    /// maximum; nothing is written.
    NotProgrammed { ctl: u32 },
    /// Legacy mode also scales the level through PCI config space, which this
    /// driver does not touch.
    LegacyMode { ctl: u32 },
    /// The requested level is zero or above the maximum.
    OutOfRange,
    /// The backend refused the write.
    Write(MmioError),
    /// The register did not keep the value.
    Readback { wrote: u32, read: u32 },
}

fn decode(ctl: u32) -> Result<Backlight, BacklightError> {
    if ctl & LEGACY_MODE != 0 {
        return Err(BacklightError::LegacyMode { ctl });
    }
    let light = Backlight {
        level: (ctl & DUTY_MASK) >> DUTY_SHIFT,
        max: ctl >> PERIOD_SHIFT,
    };
    // Fewer levels than steps is not a backlight PWM.
    if light.max < STEPS || light.level > light.max {
        return Err(BacklightError::NotProgrammed { ctl });
    }
    Ok(light)
}

/// Read the current brightness.
pub fn read_backlight<M: Mmio>(mmio: &mut M) -> Result<Backlight, BacklightError> {
    decode(mmio.read32(REG_BLC_PWM_CTL))
}

/// Set the brightness level and check that the register kept it. Every bit
/// outside the duty cycle is preserved.
pub fn set_backlight<M: Mmio>(mmio: &mut M, level: u32) -> Result<Backlight, BacklightError> {
    let ctl = mmio.read32(REG_BLC_PWM_CTL);
    let light = decode(ctl)?;
    if level == 0 || level > light.max {
        return Err(BacklightError::OutOfRange);
    }
    let wrote = (ctl & !DUTY_MASK) | (level << DUTY_SHIFT);
    mmio.write32(REG_BLC_PWM_CTL, wrote)
        .map_err(BacklightError::Write)?;
    let read = mmio.read32(REG_BLC_PWM_CTL);
    if read != wrote {
        return Err(BacklightError::Readback { wrote, read });
    }
    decode(read)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuiesceTimeout;

    /// The MacBook2,1's own value.
    const REAL: u32 = 0x0128_0028;

    struct Fake {
        ctl: u32,
        writes: u32,
        stuck: bool,
    }

    impl Fake {
        fn new(ctl: u32) -> Self {
            Fake {
                ctl,
                writes: 0,
                stuck: false,
            }
        }
    }

    impl Mmio for Fake {
        fn read32(&mut self, reg: u32) -> u32 {
            assert_eq!(reg, REG_BLC_PWM_CTL);
            self.ctl
        }
        fn write32(&mut self, reg: u32, value: u32) -> Result<(), MmioError> {
            assert_eq!(reg, REG_BLC_PWM_CTL);
            self.writes += 1;
            if !self.stuck {
                self.ctl = value;
            }
            Ok(())
        }
        fn wait_vblank(&mut self) -> Result<(), QuiesceTimeout> {
            Ok(())
        }
        fn wait_pipe_off(&mut self) -> Result<(), QuiesceTimeout> {
            Ok(())
        }
    }

    #[test]
    fn decodes_the_macbooks_register_like_linux_does() {
        let light = read_backlight(&mut Fake::new(REAL)).unwrap();
        assert_eq!(
            light,
            Backlight {
                level: 20,
                max: 148
            }
        );
    }

    #[test]
    fn setting_a_level_changes_only_the_duty_cycle() {
        let mut fake = Fake::new(REAL | 1);
        let light = set_backlight(&mut fake, 148).unwrap();
        assert_eq!(
            light,
            Backlight {
                level: 148,
                max: 148
            }
        );
        assert_eq!(fake.ctl, 0x0128_0129);
    }

    #[test]
    fn the_keys_cover_the_range_and_never_go_dark() {
        let mut fake = Fake::new(REAL);
        for _ in 0..STEPS + 2 {
            let up = read_backlight(&mut fake).unwrap().brighter();
            set_backlight(&mut fake, up).unwrap();
        }
        assert_eq!(read_backlight(&mut fake).unwrap().level, 148);
        for _ in 0..STEPS + 2 {
            let down = read_backlight(&mut fake).unwrap().darker();
            set_backlight(&mut fake, down).unwrap();
        }
        assert_eq!(read_backlight(&mut fake).unwrap().level, 10);
    }

    #[test]
    fn darker_never_raises_a_low_firmware_level() {
        assert_eq!(Backlight { level: 4, max: 148 }.darker(), 4);
    }

    #[test]
    fn an_unusable_register_is_refused_without_a_write() {
        for (ctl, error) in [
            (0, BacklightError::NotProgrammed { ctl: 0 }),
            (
                0x0128_0200,
                BacklightError::NotProgrammed { ctl: 0x0128_0200 },
            ),
            (0x0129_0028, BacklightError::LegacyMode { ctl: 0x0129_0028 }),
        ] {
            let mut fake = Fake::new(ctl);
            assert_eq!(set_backlight(&mut fake, 10), Err(error));
            assert_eq!(fake.writes, 0);
        }
    }

    #[test]
    fn a_dark_or_too_high_level_is_refused_without_a_write() {
        let mut fake = Fake::new(REAL);
        for level in [0, 149, u32::MAX] {
            assert_eq!(
                set_backlight(&mut fake, level),
                Err(BacklightError::OutOfRange)
            );
        }
        assert_eq!(fake.writes, 0);
    }

    #[test]
    fn a_register_that_ignores_the_write_is_reported() {
        let mut fake = Fake::new(REAL);
        fake.stuck = true;
        assert_eq!(
            set_backlight(&mut fake, 40),
            Err(BacklightError::Readback {
                wrote: 0x0128_0050,
                read: REAL
            })
        );
    }
}
