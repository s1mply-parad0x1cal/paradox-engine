//! Static Alpine engraving. The cache key is the physical width, including output scale.
use super::*;
use crate::state::Client;
use tiny_skia::{LineJoin, PixmapPaint};

const PEAKS: &[(&[(f32, f32)], usize, f32, f32, f32, f32)] = &[
    (
        &[
            (0., 173.),
            (148., 135.),
            (205., 99.),
            (234., 114.),
            (286., 74.),
            (328., 99.),
            (380., 79.),
            (410., 105.),
            (481., 79.),
            (524., 97.),
            (573., 63.),
            (622., 110.),
            (656., 94.),
            (737., 147.),
            (810., 172.),
        ],
        23,
        180.,
        0.46,
        55.,
        2.,
    ),
    (
        &[
            (0., 178.),
            (125., 155.),
            (198., 128.),
            (237., 135.),
            (271., 114.),
            (294., 99.),
            (314., 93.),
            (350., 43.),
            (366., 62.),
            (374., 58.),
            (421., 112.),
            (439., 103.),
            (478., 134.),
            (522., 126.),
            (588., 93.),
            (626., 125.),
            (704., 143.),
            (810., 180.),
        ],
        24,
        177.,
        1.,
        -52.,
        8.,
    ),
    (
        &[
            (0., 182.),
            (128., 155.),
            (197., 137.),
            (225., 148.),
            (273., 127.),
            (295., 133.),
            (344., 111.),
            (370., 127.),
            (393., 126.),
            (442., 155.),
            (465., 146.),
            (528., 132.),
            (581., 100.),
            (597., 106.),
            (618., 94.),
            (661., 124.),
            (727., 154.),
            (810., 170.),
        ],
        19,
        189.,
        0.81,
        39.,
        13.,
    ),
    (
        &[
            (0., 178.),
            (178., 160.),
            (233., 151.),
            (253., 154.),
            (300., 143.),
            (363., 166.),
            (404., 167.),
            (475., 155.),
            (520., 162.),
            (582., 138.),
            (624., 148.),
            (667., 142.),
            (743., 161.),
            (810., 181.),
        ],
        10,
        198.,
        0.48,
        52.,
        25.,
    ),
];

fn engraving(width: u32) -> Pixmap {
    let scale = width as f32 / 810.;
    let mut pic = Pixmap::new(width, (210. * scale).ceil() as u32).unwrap();
    pic.fill(color(OBSIDIAN_RGBA));
    let transform = Transform::from_scale(scale, scale);
    let mut paint = Paint::default();
    let mut seed = 417_u64;
    let mut random = || {
        seed = seed * 16807 % 2147483647;
        seed as f32 / 2147483647.
    };
    let noise: [f32; 512] = std::array::from_fn(|_| random() - 0.5);
    let wave = |t: f32| {
        let i = t as usize;
        noise[i & 511] * (1. - t.fract()) + noise[(i + 1) & 511] * t.fract()
    };
    for _ in 0..180 {
        let (x, y) = (58. + random() * 690., 12. + random() * 130.);
        let mut c = CYAN_RGBA;
        c[3] = (random() * 72.) as u8;
        paint.set_color(color(c));
        pic.fill_rect(Rect::from_xywh(x, y, 1., 1.).unwrap(), &paint, transform, None);
    }
    let mut stars = PathBuilder::new();
    for (x, y, r) in
        [(270., 43., 3.), (390., 24., 2.), (553., 26., 3.), (652., 78., 2.), (149., 94., 2.), (327., 14., 1.3)]
    {
        stars.move_to(x - r, y);
        stars.line_to(x + r, y);
        stars.move_to(x, y - r);
        stars.line_to(x, y + r);
    }
    paint.set_color_rgba8(153, 228, 210, 150);
    pic.stroke_path(&stars.finish().unwrap(), &paint, &Stroke::default(), transform, None);
    paint.set_color_rgba8(255, 181, 126, 110);
    pic.stroke_path(
        &PathBuilder::from_circle(462., 79., 49.).unwrap(),
        &paint,
        &Stroke { width: 0.7, ..Default::default() },
        transform,
        None,
    );
    paint.set_color_rgba8(255, 181, 126, 255);
    for j in (0..86).step_by(3) {
        let y = j as f32;
        let dx = (43f32.powi(2) - (y + 1.5 - 43.).powi(2)).sqrt();
        pic.fill_rect(
            Rect::from_xywh(462. - dx, 36. + y, 2. * dx, 3.1 - (y / 86.).powf(1.35) * 2.).unwrap(),
            &paint,
            transform,
            None,
        );
    }

    // Occlude the previous contour with the nearer slope before stroking its crest.
    for &(points, rows, depth, opacity, drift, phase) in PEAKS {
        for row in 0..rows {
            let t = row as f32 / (rows - 1) as f32;
            let mut path = PathBuilder::new();
            path.move_to(0., 210.);
            for i in 0..=540 {
                let x = i as f32 * 1.5;
                let u = (x + drift * t + 6. * t * (x * 0.045 + phase + t * 4.).sin()).clamp(0., 810.);
                let idx = points.partition_point(|p| p.0 < u).clamp(1, points.len() - 1);
                let (a, b) = (points[idx - 1], points[idx]);
                let n = wave(u * 0.026 + phase) * 11.
                    + wave(u * 0.096 + phase) * 6.
                    + wave(u * 0.26 + phase) * 3.
                    + wave(u * 0.76 + phase) * 1.55;
                let h = a.1 + (u - a.0) / (b.0 - a.0) * (b.1 - a.1) + n;
                let y = h
                    + (depth - h) * t
                    + (t * std::f32::consts::PI).sin() * ((u * 0.051 + phase).sin() * 5. + (u * 0.013).cos() * 10.);
                path.line_to(x, y);
            }
            path.line_to(810., 210.);
            let path = path.finish().unwrap();
            paint.set_color(color(OBSIDIAN_RGBA));
            pic.fill_path(&path, &paint, FillRule::Winding, transform, None);
            let mut c = CYAN_RGBA;
            c[3] = (255. * opacity * if row == 0 { 1. } else { (-t * 1.6).exp() * 0.8 }) as u8;
            paint.set_color(color(c));
            let pen =
                Stroke { width: if row == 0 { 1.4 } else { 0.84 }, line_join: LineJoin::Round, ..Default::default() };
            pic.stroke_path(&path, &paint, &pen, transform, None);
        }
    }
    for (i, pixel) in pic.data_mut().chunks_exact_mut(4).enumerate() {
        let x = (i % width as usize) as f32 / scale;
        let y = (i / width as usize) as f32 / scale;
        let fade = (x.min(810. - x) / 170.).clamp(0., 1.) * ((202. - y) / 60.).clamp(0., 1.);
        for k in 0..3 {
            pixel[k] = (OBSIDIAN_RGBA[k] as f32 * (1. - fade) + pixel[k] as f32 * fade).round() as u8;
        }
    }
    pic
}

impl Renderer {
    pub(super) fn mark(&self, pm: &mut PixmapMut<'_>, x: i32, y: i32, width: i32) {
        let mut path = PathBuilder::new();
        path.move_to(0., 19.);
        path.line_to(11., 1.);
        path.line_to(14., 5.5);
        path.line_to(6., 19.);
        path.close();
        path.move_to(9., 19.);
        path.line_to(17.5, 5.);
        path.line_to(26., 19.);
        path.line_to(20.5, 19.);
        path.line_to(17.5, 14.);
        path.line_to(14., 19.);
        path.close();
        let mut paint = Paint::default();
        paint.set_color(color(CYAN_RGBA));
        let k = (width * self.scale) as f32 / 26.;
        pm.fill_path(
            &path.finish().unwrap(),
            &paint,
            FillRule::Winding,
            Transform::from_row(k, 0., 0., k, (x * self.scale) as f32, (y * self.scale) as f32),
            None,
        );
    }

    pub(super) fn standby(&mut self, pm: &mut PixmapMut<'_>, a: Area, state: &AppState, hits: &mut HitTargets) {
        let h = a.h - 60;
        if state.diagnostics {
            let w = 480.min(a.w - 40);
            let x = (a.w - w) / 2;
            let rows = [
                ("Runtime", state.runtime_dir_display.as_str()),
                ("Engines", "instances/*.json"),
                ("Probes", "probes/*.ndjson"),
                ("Display", state.hud_mode_label.as_str()),
            ];
            let y = a.y + (h - 218).max(0) / 2;
            self.label(pm, area(x, y, w, 38), "Connection details", 28., Serif, BONE_RGBA, -1);
            for (i, (name, value)) in rows.into_iter().enumerate() {
                let row = y + 46 + i as i32 * 30;
                self.label(pm, area(x, row, 95, 28), name, 14., Sans, SLATE_RGBA, -1);
                self.label(pm, area(x + 95, row, w - 95, 28), value, 12., Mono, BODY, -1);
            }
            if h >= 210 {
                self.button(pm, hits, area(x, y + 176, 152, 32), "←  Back to standby", Action::Diagnostics, true);
            }
        } else {
            let width = (a.w - 48).min(760).min((h - 134) * 810 / 210).max(0);
            let height = width * 210 / 810;
            let y = a.y + (h - height - 118).max(0) / 2;
            if width > 60 {
                let pw = (width * self.scale) as u32;
                if self.landscape.as_ref().map(Pixmap::width) != Some(pw) {
                    self.landscape = Some(engraving(pw));
                }
                if let Some(pic) = &self.landscape {
                    pm.draw_pixmap(
                        (a.w - width) * self.scale / 2,
                        y * self.scale,
                        pic.as_ref(),
                        &PixmapPaint::default(),
                        Transform::identity(),
                        None,
                    );
                }
            }
            let t = y + height + 12;
            self.label(
                pm,
                area(0, t, a.w, 45),
                "Waiting for a local model",
                if a.w >= 800 { 36. } else { 30. },
                Serif,
                BONE_RGBA,
                0,
            );
            self.label(
                pm,
                area(0, t + 54, a.w, 22),
                "Send a prompt from your local client.",
                15.,
                Sans,
                SLATE_RGBA,
                0,
            );
            self.label(
                pm,
                area(0, t + 77, a.w, 22),
                "New turns will appear here automatically.",
                15.,
                Sans,
                SLATE_RGBA,
                0,
            );
        }
        let y = a.y + h;
        self.rect(pm, area(0, y, a.w, 60), PLATE_ALT_RGBA);
        self.rect(pm, area(0, y, a.w, 1), SEAM_RGBA);
        let Some(cmd) = state.launch_command() else {
            self.label(
                pm,
                area(20, y, a.w - 40, 60),
                "Local discovery on   ·   Waiting for paradox-run --serve",
                13.,
                Mono,
                SLATE_RGBA,
                -1,
            );
            return;
        };
        let client = Client::HARNESSES[state.harness_index];
        let arrow = if state.harness_picker { "⌃" } else { "⌄" };
        self.button(
            pm, hits, area(16, y + 13, 122, 34), &format!(">_  {}  {arrow}", client.label()),
            Action::HarnessPicker, true,
        );
        let picker = area(148, y + 13, 174, 34);
        self.rounded(
            pm,
            picker,
            6,
            if state.pi_picker || self.hover == Some(Action::Picker) { SLATE_RGBA } else { SEAM_RGBA },
        );
        self.rounded(pm, picker.inset(1), 6, PLATE_ALT_RGBA);
        let name = short_name(&state.pi_models[state.pi_index]);
        self.label(pm, area(159, y, 140, 60), &name, 13., Strong, BONE_RGBA, -1);
        self.label(pm, area(294, y, 22, 60), if state.pi_picker { "⌃" } else { "⌄" }, 15., Sans, SLATE_RGBA, 0);
        hits.actions.push((picker, Action::Picker));
        // Keep the selected model visible even for long commands. Copy always uses the full command.
        let room = (a.w - 442).max(0);
        let compact = room < cmd.len() as i32 * 8;
        let len = (room / 7) as usize;
        let preview = if compact && len >= 12 && cmd.len() > len {
            let left = len / 2;
            format!("{}…{}", &cmd[..left], &cmd[cmd.len() - (len - left - 1)..])
        } else {
            cmd
        };
        self.label(pm, area(332, y, room, 60), &preview, if compact { 11. } else { 13. }, Mono, BODY, 1);
        self.button(pm, hits, area(a.w - 98, y + 14, 80, 32), state.copy_status, Action::Copy, true);
        if state.harness_picker {
            let rows = Client::HARNESSES.len().div_ceil(2) as i32;
            let py = y - rows * 32 - 6;
            self.rounded(pm, area(16, py - 4, 368, rows * 32 + 8), 7, RAISED);
            for (idx, harness) in Client::HARNESSES.iter().enumerate() {
                let x = 20 + 180 * (idx as i32 / rows);
                let row = py + 32 * (idx as i32 % rows);
                let label = if *harness == Client::Pdxh { "Paradox Harness (pdxh)" } else { harness.label() };
                self.button(pm, hits, area(x, row, 180, 32), label,
                            Action::PickHarness(idx), idx == state.harness_index);
            }
        } else if state.pi_picker {
            let count = state.pi_models.len().min(((h - 10).max(0) / 32) as usize);
            let start = (state.pi_index + 1).saturating_sub(count);
            let py = y - 32 * count as i32 - 6;
            self.rounded(pm, area(148, py - 4, 210, 32 * count as i32 + 8), 7, RAISED);
            for n in 0..count {
                let idx = start + n;
                self.button(
                    pm,
                    hits,
                    area(152, py + 32 * n as i32, 202, 32),
                    &short_name(&state.pi_models[idx]),
                    Action::Pick(idx),
                    idx == state.pi_index,
                );
            }
        }
    }
}
