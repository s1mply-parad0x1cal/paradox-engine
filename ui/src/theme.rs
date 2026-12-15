//! Alpine palette for the native, opaque Wayland surfaces.
use tiny_skia::Color;

pub type Ink = [u8; 4];
pub const OBSIDIAN_RGBA: Ink = [15, 21, 26, 255];
pub const PLATE_ALT_RGBA: Ink = [21, 28, 33, 255];
pub const RAISED: Ink = [30, 40, 46, 255];
pub const BONE_RGBA: Ink = [243, 241, 233, 255];
pub const BODY: Ink = [208, 218, 221, 255];
pub const SLATE_RGBA: Ink = [157, 171, 178, 255];
pub const SEAM_RGBA: Ink = [44, 55, 60, 255];
pub const CYAN_RGBA: Ink = [153, 228, 210, 255];
pub const CYAN_DIM_RGBA: Ink = [35, 50, 53, 255];
pub const AMBER_RGBA: Ink = [255, 192, 140, 255];
pub const AMBER_AFTERIMAGE_RGBA: Ink = [255, 184, 121, 255];
pub const WARM_PLATE: Ink = [45, 43, 41, 255];
pub const CRIMSON_RGBA: Ink = [255, 134, 122, 255];
pub const INVERT_BG_RGBA: Ink = [237, 236, 227, 255];
pub const INVERT_INK_RGBA: Ink = [22, 35, 42, 255];
pub const INVERT_SLATE_RGBA: Ink = [71, 96, 104, 255];
pub const INVERT_SEAM_RGBA: Ink = [203, 210, 206, 255];
pub const INVERT_CYAN_RGBA: Ink = [5, 97, 85, 255];
pub const INVERT_AMBER_RGBA: Ink = [159, 67, 17, 255];
pub const HUD_HEIGHT_PX: u32 = 32;

#[inline]
pub fn color([r, g, b, a]: Ink) -> Color {
    Color::from_rgba8(r, g, b, a)
}
