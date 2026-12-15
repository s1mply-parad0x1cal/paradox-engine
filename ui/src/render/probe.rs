use super::*;

impl Renderer {
    /// Render the Live paradox-probe Cache-Cliff Interferometer (stage0..stage4 badges + bandwidth sweep polyline).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_probe_interferometer(
        &mut self,
        pm: &mut PixmapMut<'_>,
        probe: &ProbeState,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        s: i32,
        mono_sm: f32,
    ) {
        let title = format!("Probe   {}   ·   {} / {}   ·   {}", probe.run_id, probe.backend, probe.arch, probe.status);
        self.draw_text(pm, &title, x, y, w as f32, 18.0 * s as f32, mono_sm, true, BONE_RGBA);

        // Left column: stage0..stage4 badges
        let badge_w = 240 * s;
        let mut by = y + 20 * s;
        for (sname, sst) in &probe.stages {
            let scol = match sst.as_str() {
                "PASS" => CYAN_RGBA,
                "RUNNING" => AMBER_RGBA,
                "FAIL" | "ENV_ERROR" | "TIMEOUT" => CRIMSON_RGBA,
                _ => SLATE_RGBA,
            };
            let line = format!("{:<18} [{}]", sname, sst);
            self.draw_text(pm, &line, x, by, badge_w as f32, 16.0 * s as f32, mono_sm * 0.92, true, scol);
            by += 15 * s;
            if by + 12 * s > y + h {
                break;
            }
        }

        // Right plot: memory-bandwidth cache-cliff curve (16 MiB -> 128 MiB+ L2/Infinity Cache -> GDDR step)
        let gx = x + badge_w + 16 * s;
        let gy = y + 20 * s;
        let gw = (w - badge_w - 20 * s).max(80);
        let gh = (h - 24 * s).max(40);
        Self::fill_rect(pm, gx, gy, gw, gh, OBSIDIAN_RGBA);
        Self::draw_box_outline(pm, gx, gy, gw, gh, SEAM_RGBA);

        if probe.microbench_points.is_empty() {
            self.draw_text(
                pm,
                "Waiting for cache sweep…",
                gx + 10 * s,
                gy + gh / 2 - 6 * s,
                (gw - 20 * s) as f32,
                18.0 * s as f32,
                mono_sm,
                true,
                SLATE_RGBA,
            );
            return;
        }
        let mut pts = probe.microbench_points.clone();
        pts.sort_by_key(|(sz, _)| *sz);
        let max_gbps = pts.iter().map(|(_, g)| *g).fold(100.0_f64, f64::max) * 1.1;
        let min_log = (pts.first().map(|(sz, _)| *sz).unwrap_or(1) as f64).log2();
        let max_log = ((pts.last().map(|(sz, _)| *sz).unwrap_or(2) as f64).log2()).max(min_log + 1.0);

        let mut pb = PathBuilder::new();
        for (i, &(sz, gbps)) in pts.iter().enumerate() {
            let fx = (((sz as f64).log2() - min_log) / (max_log - min_log)).clamp(0.0, 1.0);
            let fy = (gbps / max_gbps).clamp(0.0, 1.0);
            let px = gx as f32 + 12.0 * s as f32 + fx as f32 * (gw - 24 * s) as f32;
            let py = gy as f32 + (gh - 12 * s) as f32 - fy as f32 * (gh - 24 * s) as f32;
            if i == 0 {
                pb.move_to(px, py);
            } else {
                pb.line_to(px, py);
            }
            Self::fill_rect(pm, px as i32 - 2, py as i32 - 2, 5, 5, AMBER_RGBA);
        }
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(color(CYAN_RGBA));
            paint.anti_alias = true;
            let mut stroke = Stroke::default();
            stroke.width = 1.5 * s as f32;
            pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
        let peak_str = format!(
            "PEAK {:.0} GB/s -> TAIL {:.0} GB/s",
            pts.first().map(|p| p.1).unwrap_or(0.0),
            pts.last().map(|p| p.1).unwrap_or(0.0)
        );
        self.draw_text(
            pm,
            &peak_str,
            gx + 8 * s,
            gy + 4 * s,
            (gw - 16 * s) as f32,
            16.0 * s as f32,
            mono_sm * 0.9,
            true,
            CYAN_RGBA,
        );
    }
}
