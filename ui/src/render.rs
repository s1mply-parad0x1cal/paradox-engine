//! Pure-CPU tiny-skia + cosmic-text renderer for the Aperture HUD and Bistable Workbench.
//! Renders premultiplied RGBA into tiny_skia::Pixmap and converts cleanly to Wayland ARGB8888 (BGRA LE).

use crate::state::{AppState, InstanceState, ProbeState, ReasoningEffort, TurnReceipt};
use crate::theme::*;
use cosmic_text::{Attrs, Buffer, Color as CtColor, Family, FontSystem, Metrics, Shaping, SwashCache};
use tiny_skia::{Paint, PathBuilder, Pixmap, PixmapMut, Rect, Stroke, Transform};

mod alpine;
mod chrome;
mod probe;
mod telemetry;
mod turns;

use cosmic_text::Weight;
use std::collections::HashMap;
use tiny_skia::FillRule;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Drag,
    ToggleHud,
    Diagnostics,
    Probe,
    Think,
    Receipts,
    Next,
    Picker,
    Pick(usize),
    HarnessPicker,
    PickHarness(usize),
    Copy,
    Focus(u32),
    Effort(u32),
    SetEffort(u32, ReasoningEffort),
    Submit(u32),
    Stop(u32),
    Invert(u32, u64),
}

/// Logical pixels. Both painting and pointer handling use the same rectangles.
#[derive(Debug, Clone, Copy)]
struct Area {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

fn area(x: i32, y: i32, w: i32, h: i32) -> Area {
    Area { x, y, w, h }
}
impl Area {
    fn contains(self, x: f64, y: f64) -> bool {
        x >= self.x as f64 && x < (self.x + self.w) as f64 && y >= self.y as f64 && y < (self.y + self.h) as f64
    }
    fn inset(self, n: i32) -> Self {
        area(self.x + n, self.y + n, self.w - 2 * n, self.h - 2 * n)
    }
}

struct Viewport {
    pid: u32,
    bounds: Area,
    max_scroll: f32,
}

#[derive(Default)]
pub struct HitTargets {
    viewports: Vec<Viewport>,
    actions: Vec<(Area, Action)>,
}

impl HitTargets {
    pub fn at(&self, x: f64, y: f64) -> Option<Action> {
        self.actions.iter().rev().find(|(bounds, _)| bounds.contains(x, y)).map(|(_, a)| *a)
    }

    pub fn clamp_scroll(&self, state: &mut AppState) {
        for view in &self.viewports {
            if let Some(inst) = state.instances.iter_mut().find(|i| i.beacon.pid == view.pid) {
                inst.scroll_y = inst.scroll_y.filter(|y| *y < view.max_scroll);
            }
        }
    }

    pub fn scroll_turns(&self, state: &mut AppState, x: f64, y: f64, delta: f32) -> bool {
        let Some(view) = self.viewports.iter().find(|v| v.bounds.contains(x, y)) else { return false };
        // Tab may have changed selection since the last Wayland frame.
        if self.viewports.len() == 1 && state.selected_instance().map(|i| i.beacon.pid) != Some(view.pid) {
            return false;
        }
        let Some(inst) = state.instances.iter_mut().find(|i| i.beacon.pid == view.pid) else { return false };
        let current = inst.scroll_y.unwrap_or(view.max_scroll).min(view.max_scroll);
        let next = (current + delta).clamp(0.0, view.max_scroll);
        inst.scroll_y = (next < view.max_scroll).then_some(next);
        next != current
    }
}

#[derive(Clone, Copy)]
enum Face {
    Sans,
    Strong,
    Serif,
    Mono,
}
use Face::*;

pub struct Renderer {
    font_system: FontSystem,
    swash_cache: SwashCache,
    sans_family: String,
    mono_family: String,
    serif_family: String,
    scale: i32,
    landscape: Option<Pixmap>,
    pub(crate) hover: Option<Action>,
    heights: HashMap<turns::LayoutKey, i32>,
}

impl Renderer {
    pub fn new() -> Self {
        let font_system = FontSystem::new();
        let swash_cache = SwashCache::new();
        let db = font_system.db();

        let pick = |candidates: &[&str], fallback: &str| -> String {
            for &name in candidates {
                if db.faces().any(|f| f.families.iter().any(|(fam, _)| fam.eq_ignore_ascii_case(name))) {
                    return name.to_string();
                }
            }
            fallback.to_string()
        };

        let sans_family = pick(&["Adwaita Sans", "Inter", "DejaVu Sans", "Liberation Sans", "Cantarell"], "sans-serif");
        let mono_family = pick(
            &["Adwaita Mono", "JetBrains Mono", "MesloLGS Nerd Font Mono", "DejaVu Sans Mono", "Liberation Mono"],
            "monospace",
        );

        let serif_family = pick(&["Liberation Serif", "Georgia", "Noto Serif", "DejaVu Serif"], "serif");

        let mut renderer = Self {
            serif_family,
            scale: 1,
            landscape: None,
            hover: None,
            heights: HashMap::new(),
            font_system,
            swash_cache,
            sans_family,
            mono_family,
        };
        // Resolve the lazy font matches during startup, before the first HUD frame.
        for face in [Sans, Strong, Mono] {
            renderer.layout_text("Paradox 0", 160., None, 13., face);
        }
        renderer
    }

    fn fill_rect(pm: &mut PixmapMut<'_>, x: i32, y: i32, w: i32, h: i32, rgba: [u8; 4]) {
        if w <= 0 || h <= 0 {
            return;
        }
        let Some(rect) = Rect::from_xywh(x as f32, y as f32, w as f32, h as f32) else {
            return;
        };
        let mut paint = Paint::default();
        paint.set_color(color(rgba));
        paint.anti_alias = false;
        pm.fill_rect(rect, &paint, Transform::identity(), None);
    }

    fn draw_hline(pm: &mut PixmapMut<'_>, x: i32, y: i32, w: i32, rgba: [u8; 4]) {
        Self::fill_rect(pm, x, y, w, 1, rgba);
    }

    fn draw_vline(pm: &mut PixmapMut<'_>, x: i32, y: i32, h: i32, rgba: [u8; 4]) {
        Self::fill_rect(pm, x, y, 1, h, rgba);
    }

    fn draw_box_outline(pm: &mut PixmapMut<'_>, x: i32, y: i32, w: i32, h: i32, rgba: [u8; 4]) {
        Self::draw_hline(pm, x, y, w, rgba);
        Self::draw_hline(pm, x, y + h - 1, w, rgba);
        Self::draw_vline(pm, x, y, h, rgba);
        Self::draw_vline(pm, x + w - 1, y, h, rgba);
    }

    fn draw_text(
        &mut self,
        pm: &mut PixmapMut<'_>,
        text: &str,
        x: i32,
        y: i32,
        max_w: f32,
        max_h: f32,
        size: f32,
        mono: bool,
        rgba: [u8; 4],
    ) -> i32 {
        if text.is_empty() || max_w <= 4.0 || max_h <= 4.0 {
            return 0;
        }
        let (buffer, height) = self.layout_text(text, max_w, Some(max_h), size, if mono { Mono } else { Sans });
        self.paint_text(pm, &buffer, x, y, rgba);
        height
    }

    fn layout_text(&mut self, text: &str, max_w: f32, max_h: Option<f32>, size: f32, face: Face) -> (Buffer, i32) {
        let line_h = (size * 1.32).round();
        let mut buffer = Buffer::new(&mut self.font_system, Metrics::new(size, line_h));
        buffer.set_size(&mut self.font_system, Some(max_w), max_h);
        let fam = match face {
            Mono => &self.mono_family,
            Serif => &self.serif_family,
            _ => &self.sans_family,
        };
        let attrs = Attrs::new().family(Family::Name(fam)).weight(if matches!(face, Strong) {
            Weight::SEMIBOLD
        } else {
            Weight::NORMAL
        });
        buffer.set_text(&mut self.font_system, text, attrs, Shaping::Advanced);
        buffer.shape_until_scroll(&mut self.font_system, false);

        let lines = buffer.layout_runs().count().max(1) as i32;
        (buffer, lines * line_h as i32)
    }

    fn paint_text(&mut self, pm: &mut PixmapMut<'_>, buffer: &Buffer, x: i32, y: i32, rgba: [u8; 4]) {
        let pw = pm.width() as i32;
        let ph = pm.height() as i32;
        let data = pm.data_mut();
        let color = CtColor::rgba(rgba[0], rgba[1], rgba[2], rgba[3]);
        let mut blend = |px: i32, py: i32, c: CtColor| {
            let ca = c.a() as u32;
            if ca == 0 || px < 0 || py < 0 || px >= pw || py >= ph {
                return;
            }
            // Premultiplied source-over blend on tiny-skia RGBA8888 buffer
            let sr = (c.r() as u32 * ca + 127) / 255;
            let sg = (c.g() as u32 * ca + 127) / 255;
            let sb = (c.b() as u32 * ca + 127) / 255;
            let inv_a = 255 - ca;
            let idx = ((py as usize) * (pw as usize) + (px as usize)) * 4;
            let dr = data[idx] as u32;
            let dg = data[idx + 1] as u32;
            let db = data[idx + 2] as u32;
            let da = data[idx + 3] as u32;
            data[idx] = (sr + (dr * inv_a + 127) / 255).min(255) as u8;
            data[idx + 1] = (sg + (dg * inv_a + 127) / 255).min(255) as u8;
            data[idx + 2] = (sb + (db * inv_a + 127) / 255).min(255) as u8;
            data[idx + 3] = (ca + (da * inv_a + 127) / 255).min(255) as u8;
        };

        // Long live replies can span many screens. Only rasterize visible lines.
        for run in buffer.layout_runs() {
            let top = y + run.line_top as i32;
            if top >= ph {
                break;
            }
            if top + run.line_height as i32 <= 0 {
                continue;
            }
            for glyph in run.glyphs {
                let g = glyph.physical((0., 0.), 1.0);
                self.swash_cache.with_pixels(
                    &mut self.font_system,
                    g.cache_key,
                    glyph.color_opt.unwrap_or(color),
                    |dx, dy, c| blend(x + g.x + dx, y + run.line_y as i32 + g.y + dy, c),
                );
            }
        }
    }
}

/// Convert premultiplied RGBA8888 tiny-skia Pixmap into Wayland wl_shm ARGB8888 (little-endian BGRA8888).
pub fn copy_pixmap_to_wl_shm_argb8888(pm: &Pixmap, dst: &mut [u8]) {
    let src = pm.data();
    let len = src.len().min(dst.len());
    for (s_px, d_px) in src[..len].chunks_exact(4).zip(dst[..len].chunks_exact_mut(4)) {
        d_px[0] = s_px[2]; // B
        d_px[1] = s_px[1]; // G
        d_px[2] = s_px[0]; // R
        d_px[3] = s_px[3]; // A
    }
}

impl Renderer {
    fn rect(&self, pm: &mut PixmapMut<'_>, a: Area, c: Ink) {
        let s = self.scale;
        Self::fill_rect(pm, a.x * s, a.y * s, a.w * s, a.h * s, c);
    }

    fn rounded(&self, pm: &mut PixmapMut<'_>, a: Area, radius: i32, c: Ink) {
        let s = self.scale as f32;
        let (x, y, u, v) = (a.x as f32 * s, a.y as f32 * s, (a.x + a.w) as f32 * s, (a.y + a.h) as f32 * s);
        let r = radius.min(a.w / 2).min(a.h / 2) as f32 * s;
        if r <= 0.0 {
            return;
        }
        let mut path = PathBuilder::new();
        path.move_to(x + r, y);
        path.line_to(u - r, y);
        path.quad_to(u, y, u, y + r);
        path.line_to(u, v - r);
        path.quad_to(u, v, u - r, v);
        path.line_to(x + r, v);
        path.quad_to(x, v, x, v - r);
        path.line_to(x, y + r);
        path.quad_to(x, y, x + r, y);
        path.close();
        let mut paint = Paint::default();
        paint.set_color(color(c));
        pm.fill_path(&path.finish().unwrap(), &paint, FillRule::Winding, Transform::identity(), None);
    }

    // One-line labels never wrap over adjacent controls. A negative alignment is left.
    fn label(&mut self, pm: &mut PixmapMut<'_>, a: Area, text: &str, size: f32, face: Face, c: Ink, align: i32) -> i32 {
        if a.w <= 0 || text.is_empty() {
            return 0;
        }
        let s = self.scale;
        let font = size * s as f32;
        let (buf, _) = self.layout_text(text, (a.w * s) as f32, Some((font * 1.32).round()), font, face);
        let width = buf.layout_runs().next().map(|r| r.line_w.ceil() as i32).unwrap_or(0);
        let dx = match align {
            0 => (a.w * s - width) / 2,
            1 => a.w * s - width,
            _ => 0,
        };
        let x = a.x * s + dx.max(0);
        let y = a.y * s + (a.h * s - buf.metrics().line_height as i32) / 2;
        self.paint_text(pm, &buf, x, y, c);
        (width + s - 1) / s
    }

    fn button(
        &mut self,
        pm: &mut PixmapMut<'_>,
        hits: &mut HitTargets,
        a: Area,
        title: &str,
        action: Action,
        active: bool,
    ) {
        if self.hover == Some(action) {
            self.rounded(pm, a, 6, SLATE_RGBA);
            self.rounded(pm, a.inset(1), 5, if active { CYAN_DIM_RGBA } else { RAISED });
        } else if active {
            self.rounded(pm, a, 6, CYAN_DIM_RGBA);
        }
        self.label(pm, a, title, 13., Strong, if active { CYAN_RGBA } else { BODY }, 0);
        hits.actions.push((a, action));
    }
}

fn short_name(id: &str) -> String {
    let base = id.split("-idp-").next().unwrap_or(id);
    base.strip_suffix("-pdx").unwrap_or(base).replacen('-', " ", 1)
}
