use super::*;

const GIB: f64 = 1073741824.;

pub(super) fn values(i: &InstanceState) -> (String, String, String) {
    if i.encoder() {
        if let Some(t) = i.turns.iter().rev().find(|t| !t.aborted) {
            let cost = if t.metered { format!("{:.3} J/vec", t.j_per_vec) } else { "—".into() };
            return (format!("{:.1}", t.vectors_s), format!("p95 {:.1} ms", t.p95_ms), cost);
        }
        return ("—".into(), "—".into(), "—".into());
    }
    let (speed, energy) = if i.busy {
        (i.inst_tok_s, i.inst_j_per_tok)
    } else {
        i.turns.last().map_or((0., 0.), |t| (t.tg_tok_s, t.j_per_tok))
    };
    let rate = if speed > 0. { format!("{speed:.1}") } else { "—".into() };
    // The tap only samples device power during inference.
    let power = if i.busy && i.power_w > 0. { format!("{:.1} W", i.power_w) } else { "—".into() };
    let cost = if energy > 0. { format!("{energy:.2} J/tok") } else { "—".into() };
    (rate, power, cost)
}

fn speculation(i: &InstanceState) -> (usize, String, bool) {
    let last = i.turns.last();
    let dflash = i.beacon.spec_mode == "MTP_DFLASH_16";
    let k = i
        .active_turn
        .as_ref()
        .map(|a| a.spec_k)
        .or_else(|| last.map(|t| t.spec_k))
        .unwrap_or(i.beacon.spec_k)
        .min(15);
    let samples = &i.recent_drafts;
    let (accepted, count) = if !samples.is_empty() {
        (samples.iter().map(|&n| n as u64).sum::<u64>(), samples.len() as u64)
    } else if let Some(t) = last.filter(|_| !i.busy) {
        (
            t.k_hist.iter().enumerate().map(|(n, &freq)| n as u64 * freq as u64).sum(),
            t.k_hist.iter().map(|&n| n as u64).sum(),
        )
    } else {
        (0, 0)
    };
    let mean = if k == 0 {
        "Off".into()
    } else if count == 0 {
        "—".into()
    } else {
        format!("{:.1} / {k}", accepted as f64 / count as f64)
    };
    (k as usize, mean, dflash)
}

impl Renderer {
    pub(super) fn meter(&self, pm: &mut PixmapMut<'_>, a: Area, parts: &[(f32, Ink)]) {
        self.rect(pm, a, SEAM_RGBA);
        let mut left = a.x;
        for &(ratio, tone) in parts {
            let n = ((a.w as f32 * ratio.clamp(0., 1.)).round() as i32).min(a.x + a.w - left);
            if n > 0 {
                self.rect(pm, area(left, a.y, n, a.h), tone);
                left += n + 1;
            }
        }
    }

    fn grid(&self, pm: &mut PixmapMut<'_>, a: Area, i: &InstanceState, k: usize) {
        if k == 0 {
            return;
        }
        let blanks = 24usize.saturating_sub(i.recent_drafts.len());
        for (x, value) in std::iter::repeat_n(0, blanks).chain(i.recent_drafts.iter().copied()).enumerate() {
            let left = a.x + a.w * x as i32 / 24;
            let right = a.x + a.w * (x + 1) as i32 / 24;
            for y in 0..k as i32 {
                let bottom = a.y + a.h - a.h * y / k as i32;
                let top = a.y + a.h - a.h * (y + 1) / k as i32;
                let fill = if y < value as i32 { CYAN_RGBA } else { SEAM_RGBA };
                self.rect(pm, area(left, top, (right - left - 2).max(1), (bottom - top - 1).max(1)), fill);
            }
        }
    }

    fn fact(&mut self, pm: &mut PixmapMut<'_>, a: Area, name: &str, value: &str) {
        let used = self.label(pm, a, value, 12., Mono, BONE_RGBA, 1);
        self.label(pm, area(a.x, a.y, a.w - used - 4, a.h), name, 13., Sans, SLATE_RGBA, -1);
    }

    fn memories(&mut self, pm: &mut PixmapMut<'_>, a: Area, i: &InstanceState, horizontal: bool) {
        let b = &i.beacon;
        let total = b.vram_total_bytes.max(b.arena_bytes).max(1);
        let w = if horizontal { (a.w - 22) / 2 } else { a.w };
        let v = if horizontal { area(a.x + w + 22, a.y, w, 20) } else { area(a.x, a.y + 47, w, 20) };
        let g = |n: u64| n as f64 / GIB;
        let arena = if b.vram_total_bytes > 0 {
            format!("{:.2} / {:.0} GiB", g(b.arena_bytes), g(total))
        } else {
            format!("{:.2} GiB", g(b.arena_bytes))
        };
        self.fact(pm, area(a.x, a.y, w, 20), "Arena", &arena);
        let part = |n| n as f32 / total as f32;
        self.meter(
            pm,
            area(a.x, a.y + 26, w, 6),
            &[
                (part(b.weight_bytes), CYAN_RGBA),
                (part(b.state_bytes), [108, 163, 152, 255]),
                (part(b.scratch_bytes), [76, 116, 112, 255]),
            ],
        );
        let pos = if i.ring_pos >= 1000 {
            format!("{},{:03}", i.ring_pos / 1000, i.ring_pos % 1000)
        } else {
            i.ring_pos.to_string()
        };
        let context = if b.max_ctx % 1024 == 0 {
            format!("{pos} / {}K", b.max_ctx / 1024)
        } else {
            format!("{pos} / {}", b.max_ctx)
        };
        self.fact(pm, v, if i.encoder() { "Packed" } else { "Context" }, &context);
        self.meter(pm, area(v.x, v.y + 26, w, 6), &[(i.ring_pos as f32 / b.max_ctx.max(1) as f32, BODY)]);
    }

    pub(super) fn rail(&mut self, pm: &mut PixmapMut<'_>, a: Area, i: &InstanceState) {
        self.rect(pm, a, PLATE_ALT_RGBA);
        self.rect(pm, area(a.x, a.y, 1, a.h), SEAM_RGBA);
        let x = a.x + 22;
        let w = a.w - 44;
        let first = a.y + a.h * 35 / 100;
        let second = a.y + a.h * 65 / 100;
        for y in [first, second] {
            self.rect(pm, area(x, y, w, 1), SEAM_RGBA);
        }
        let (rate, power, cost) = values(i);
        let mut y = a.y + (first - a.y - 123) / 2;
        self.label(pm, area(x, y, w - 70, 18), &i.gpu_label.to_uppercase(), 12., Mono, CYAN_RGBA, -1);
        self.label(pm, area(x, y, w, 18), &i.beacon.arch, 12., Mono, SLATE_RGBA, 1);
        let l = self.label(pm, area(x, y + 24, w - 80, 42), &rate, 32., Strong, BONE_RGBA, -1);
        self.label(
            pm,
            area(x + l + 8, y + 38, 92, 22),
            if i.encoder() { "vectors/s" } else if i.busy { "tok/s" } else { "last tok/s" },
            13.,
            Sans,
            SLATE_RGBA,
            -1,
        );
        self.fact(pm, area(x, y + 74, w, 22), if i.encoder() { "Latency" } else { "Power" }, &power);
        self.fact(pm, area(x, y + 103, w, 22), "Energy", &cost);
        y = first + (second - first - 98) / 2;
        if i.encoder() {
            self.label(pm, area(x, y, w, 18), "ENCODER", 12., Mono, CYAN_RGBA, -1);
            if let Some(t) = i.turns.last() {
                self.fact(pm, area(x, y + 26, w, 20), "Dimensions", &i.active_dim.to_string());
                self.fact(pm, area(x, y + 52, w, 20), "Last batch", &format!("{} inputs", t.batch));
                self.fact(pm, area(x, y + 78, w, 20), "Duration", &format!("{:.2} ms", t.ms));
            }
        } else {
            let (k, mean, dflash) = speculation(i);
            self.label(pm, area(x, y, w, 18), "SPECULATION", 12., Mono, CYAN_RGBA, -1);
            let k_lbl = if dflash { format!("DFlash K={k}") } else { format!("Hot K={k}") };
            self.label(pm, area(x, y, w, 18), &k_lbl, 12., Mono, SLATE_RGBA, 1);
            if i.recent_drafts.is_empty() || k == 0 {
                self.label(
                    pm,
                    area(x, y + 28, w, 43),
                    if k == 0 { "Greedy decoding" } else { "No recent steps" },
                    13.,
                    Sans,
                    SLATE_RGBA,
                    -1,
                );
            } else {
                self.grid(pm, area(x, y + 28, w, 43), i, k);
            }
            self.fact(pm, area(x, y + 80, w, 20), if dflash { "Block accepted" } else { "Drafts accepted" }, &mean);
        }
        let extra = (i.beacon.engram_bytes > 0 || i.beacon.vision_enabled) && a.h >= 490;
        y = second + (a.y + a.h - second - if extra { 143 } else { 107 }) / 2;
        self.label(pm, area(x, y, w, 18), "MEMORY", 12., Mono, CYAN_RGBA, -1);
        self.memories(pm, area(x, y + 27, w, 80), i, false);
        if extra {
            if i.beacon.vision_enabled {
                let vis_val = if i.beacon.vision_offload {
                    format!("Offload {:.2} GiB", i.beacon.vision_arena_bytes as f64 / GIB)
                } else {
                    format!("{:.2} GiB", i.beacon.vision_arena_bytes as f64 / GIB)
                };
                self.fact(pm, area(x, y + 118, w, 20), "Vision (.pdxv)", &vis_val);
            } else {
                self.fact(pm, area(x, y + 118, w, 20), "Engram H2D", &format!("{} B", i.pdxe_pulse_bytes));
            }
        }
    }

    pub(super) fn overview(&mut self, pm: &mut PixmapMut<'_>, a: Area, i: &InstanceState, show_device: bool) {
        let (rate, power, cost) = values(i);
        let (k, mean, dflash) = speculation(i);
        self.rect(pm, area(a.x, a.y, a.w, 1), SEAM_RGBA);
        self.rect(pm, area(a.x, a.y + a.h - 1, a.w, 1), SEAM_RGBA);
        let y = a.y + (a.h - 102) / 2;
        let used = self.label(pm, area(a.x, y, 120, 36), &rate, 28., Strong, BONE_RGBA, -1);
        self.label(
            pm,
            area(a.x + used + 7, y + 8, 88, 24),
            if i.encoder() { "vectors/s" } else if i.busy { "tok/s" } else { "last tok/s" },
            13.,
            Sans,
            SLATE_RGBA,
            -1,
        );
        if show_device && a.w > 540 {
            self.label(
                pm,
                area(a.x + 185, y, 200, 36),
                &format!("{}   {}", i.gpu_label, i.beacon.arch),
                13.,
                Sans,
                BODY,
                -1,
            );
        }
        if i.encoder() {
            let label = if i.active_dim == 0 { "Encoder".into() } else { format!("Encoder   {}d", i.active_dim) };
            self.label(pm, area(a.x + a.w - 158, y + 5, 158, 27), &label, 13., Mono, CYAN_RGBA, 1);
            self.label(pm, area(a.x, y + 39, 140, 18), &power, 12., Mono, SLATE_RGBA, -1);
            self.label(pm, area(a.x + 140, y + 39, a.w - 140, 18), &cost, 12., Mono, SLATE_RGBA, 1);
            self.memories(pm, area(a.x, y + 65, a.w, 36), i, true);
            return;
        }
        let grid_w = if show_device { 148 } else { (a.w * 2 / 5).min(230) };
        self.grid(pm, area(a.x + a.w - grid_w, y + 5, grid_w, 27), i, k);
        self.label(pm, area(a.x, y + 39, 98, 18), &power, 12., Mono, SLATE_RGBA, -1);
        self.label(pm, area(a.x + a.w / 3, y + 39, 112, 18), &cost, 12., Mono, SLATE_RGBA, -1);
        let spec_lbl = if dflash { format!("DFlash K={k}   ·   {mean}") } else { format!("Hot K={k}   ·   {mean}") };
        self.label(
            pm,
            area(a.x + 216, y + 39, a.w - 216, 18),
            &spec_lbl,
            12.,
            Mono,
            SLATE_RGBA,
            1,
        );
        self.memories(pm, area(a.x, y + 65, a.w, 36), i, true);
    }
}
