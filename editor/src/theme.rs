// Color palette for the editor (dark, Zed-inspired).
use gpui::{rgb, Rgba};

pub const BG_APP: u32 = 0x111317;
pub const BG_PANEL: u32 = 0x15191f;
pub const BG_PANEL_HEADER: u32 = 0x1a1f27;
pub const BG_TOOLBAR: u32 = 0x161a21;
pub const BG_INPUT: u32 = 0x0e1115;
pub const BG_HOVER: u32 = 0x222833;
pub const BG_SELECTED: u32 = 0x1d2a3a;
pub const BG_TAB_ACTIVE: u32 = 0x222833;
pub const BORDER: u32 = 0x252b35;
pub const BORDER_STRONG: u32 = 0x323a47;
pub const TEXT: u32 = 0xd6dbe3;
pub const TEXT_DIM: u32 = 0x8a93a2;
pub const TEXT_FAINT: u32 = 0x5b6472;
pub const ACCENT: u32 = 0x4c9eff;
pub const ACCENT_MUTED: u32 = 0x2b4a6f;
pub const GREEN: u32 = 0x3fb950;
pub const YELLOW: u32 = 0xd29922;
pub const RED: u32 = 0xf85149;
pub const PURPLE: u32 = 0xbc8cff;
pub const ORANGE: u32 = 0xe8a657;
pub const VIEWPORT_BG: u32 = 0x0b0d11;
pub const VIEWPORT_GRID: u32 = 0x151a22;
pub const VIEWPORT_GRID_MAJOR: u32 = 0x202834;

pub fn c(hex: u32) -> Rgba {
    rgb(hex)
}
