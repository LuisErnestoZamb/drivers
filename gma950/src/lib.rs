//! Intel GMA950 (945G GMCH) display driver — placeholder scaffold.
//!
//! Status: research issue in flight; this crate exists so the workspace,
//! the build rules and the kernel-consumption mechanism are proven before
//! any register-level code lands. Nothing here touches hardware yet.
//!
//! House rules for this repository (see `README.md`):
//! - `#![no_std]` — these crates link into the kernel (`x86_64-unknown-none`).
//! - `forbid(unsafe_code)` is NOT required here (unlike `mmpolicy`): MMIO
//!   access will need `unsafe`. Every `unsafe` block MUST carry a concrete
//!   `// SAFETY:` comment stating the exact invariant it relies on.
//! - Baseline is x86-64-v1: never `-C target-cpu=native`, never SSE4+/POPCNT/
//!   AVX — the target is a Core2 Duo T7400 (ISA ceiling SSSE3).
//! - Fail closed: a refusal is a loud `panic` or an explicit error, never a
//!   silent best-effort.

#![no_std]

/// PCI vendor ID: Intel.
pub const VENDOR_ID_INTEL: u16 = 0x8086;

/// The 945G/GMCH Express Chipset family device IDs that map to GMA950
/// graphics (Intel 82945G/GZ Express Chipset and the mobile variant).
pub const GMA950_DEVICE_IDS: [u16; 2] = [0x27a2, 0x27a6];

/// True when a PCI `(vendor, device)` pair names the GMA950 display function.
pub const fn is_gma950(vendor: u16, device: u16) -> bool {
    vendor == VENDOR_ID_INTEL && matches!(device, 0x27a2 | 0x27a6)
}

/// Decode the aperture BAR as a 32-bit physical address: bits 31..4 are
/// the address, bit 3 flags a 64-bit BAR (unsupported here), bits 2..0 are
/// type flags. Fail-closed: a 64-bit or I/O BAR yields `None` rather than a
/// bogus address.
pub const fn bar32_address(bar: u32) -> Option<u32> {
    if bar & 0b111 == 0b100 || bar & 0b111 == 0b001 {
        // 64-bit memory BAR or I/O BAR: not the flat aperture we expect.
        return None;
    }
    Some(bar & !0xf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_gma950_only() {
        assert!(is_gma950(VENDOR_ID_INTEL, 0x27a2));
        assert!(is_gma950(VENDOR_ID_INTEL, 0x27a6));
        assert!(!is_gma950(VENDOR_ID_INTEL, 0x1234));
        assert!(!is_gma950(0x11ab, 0x4362));
    }

    #[test]
    fn decodes_aperture_bar_and_refuses_the_others() {
        assert_eq!(bar32_address(0xf000_0000), Some(0xf000_0000));
        assert_eq!(bar32_address(0xf000_0007), Some(0xf000_0000));
        // 64-bit memory BAR (type 0b100) and I/O BAR (0b001) are refused.
        assert_eq!(bar32_address(0xf000_0004), None);
        assert_eq!(bar32_address(0xf000_0001), None);
    }
}
