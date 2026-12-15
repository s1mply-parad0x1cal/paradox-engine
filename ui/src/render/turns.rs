use super::*;
use crate::state::ActiveTurn;

#[derive(Hash, PartialEq, Eq)]
pub(super) struct LayoutKey {
    pid: u32,
    turn: u64,
    seq: u64,
    width: i32,
    scale: i32,
    think: bool,
}

#[derive(Clone, Copy)]
enum Turn<'a> {
    Done(&'a TurnReceipt),
    Live(&'a ActiveTurn),
}

struct Layout {
    height: i32,
    blocks: Vec<(i32, Buffer, Ink)>,
}

impl Renderer {
    fn turn_layout(&mut self, turn: Turn<'_>, width: i32, think: bool) -> Layout {
        let (question, thought, answer, tail) = match turn {
            Turn::Done(t) => (t.user_preview.as_str(), t.reasoning.as_str(), t.content.as_str(), ""),
            Turn::Live(t) => (
                t.user_preview.as_str(),
                t.committed_reasoning.as_str(),
                t.committed_content.as_str(),
                if t.thinking && !think { "" } else { t.drafted_afterimage.as_str() },
            ),
        };
        let s = self.scale;
        let w = (width * s) as f32;
        let mut y = 45;
        let mut blocks = Vec::new();
        if !question.trim().is_empty() {
            let (title, h) = self.layout_text(question.trim(), w, Some(58. * s as f32), 22. * s as f32, Serif);
            blocks.push((y, title, BONE_RGBA));
            y += (h + s - 1) / s + 7;
        }
        if think && !thought.is_empty() {
            let (body, h) = self.layout_text(thought.trim(), w, None, 13. * s as f32, Sans);
            blocks.push((y, body, SLATE_RGBA));
            y += (h + s - 1) / s + 10;
        }
        let hint = match turn {
            Turn::Done(t) if t.aborted => "Stopped",
            Turn::Done(_) => "No response text",
            Turn::Live(t) if t.in_prefill => "Processing prompt…",
            Turn::Live(t) if t.thinking => "Thinking…",
            _ => "Generating…",
        };
        let empty = answer.trim().is_empty() && tail.is_empty();
        let body = if empty { hint } else { answer.trim_start() };
        let mut buf = Buffer::new(&mut self.font_system, Metrics::new(15. * s as f32, 23. * s as f32));
        buf.set_size(&mut self.font_system, Some(w), None);
        let attrs = Attrs::new().family(Family::Name(&self.sans_family));
        let [r, g, b, a] = AMBER_AFTERIMAGE_RGBA;
        if tail.is_empty() {
            buf.set_text(&mut self.font_system, body, attrs, Shaping::Advanced);
        } else {
            buf.set_rich_text(
                &mut self.font_system,
                [(body, attrs), (tail, attrs.color(CtColor::rgba(r, g, b, a)))],
                attrs,
                Shaping::Advanced,
            );
        }
        buf.shape_until_scroll(&mut self.font_system, false);
        let lines = buf.layout_runs().count().max(1) as i32;
        blocks.push((y, buf, if empty { SLATE_RGBA } else { BODY }));
        Layout { height: y + 23 * lines + 22, blocks }
    }

    /// Only retain heights between frames. Keeping shaped copies of an entire
    /// long conversation would consume far more memory than the tap itself.
    pub(super) fn history(
        &mut self,
        pm: &mut PixmapMut<'_>,
        a: Area,
        inst: &InstanceState,
        state: &AppState,
        hits: &mut HitTargets,
    ) {
        let s = self.scale;
        let pad = if a.w > 710 { 32 } else { 23 };
        let width = a.w - pad * 2;
        let pid = inst.beacon.pid;
        let think = state.think_expanded;
        let mut rows = Vec::new();
        let mut total = 0;
        for t in &inst.turns {
            let turn = Turn::Done(t);
            let key = LayoutKey { pid, turn: t.turn_id, seq: t.end_seq, width, scale: s, think };
            let h = if t.inverted {
                188
            } else if inst.encoder() {
                83
            } else if let Some(h) = self.heights.get(&key) {
                *h
            } else {
                let measured = self.turn_layout(turn, width, think).height;
                self.heights.insert(key, measured);
                measured
            };
            rows.push((turn, h, None));
            total += h;
        }
        if let Some(at) = &inst.active_turn {
            let turn = Turn::Live(at);
            let layout = if state.global_invert { None } else { Some(self.turn_layout(turn, width, think)) };
            let h = layout.as_ref().map_or(188, |l| l.height);
            rows.push((turn, h, layout));
            total += h;
        }
        let max_scroll = (total - a.h).max(0) as f32;
        hits.viewports.push(Viewport { pid, bounds: a, max_scroll });
        let mut y = -(inst.scroll_y.unwrap_or(max_scroll).clamp(0., max_scroll).round() as i32);

        // The pixmap slice prevents partially visible cards and glyphs from
        // overwriting the header, compositor controls, or probe panel.
        let stride = pm.width() as usize;
        let first = (a.y * s) as usize * stride * 4;
        let end = ((a.y + a.h) * s) as usize * stride * 4;
        let pm = &mut PixmapMut::from_bytes(&mut pm.data_mut()[first..end], stride as u32, (a.h * s) as u32).unwrap();
        if rows.is_empty() {
            self.label(
                pm,
                area(a.x, 0, a.w, a.h),
                if inst.encoder() { "Waiting for embeddings" } else if inst.busy { "Receiving turn…" } else { "Ready for a prompt" },
                22.,
                Serif,
                SLATE_RGBA,
                0,
            );
            return;
        }
        let x = a.x + pad;
        let count = rows.len();
        let space = ((a.h - total) / count as i32).clamp(0, 56);
        for (idx, (turn, h, layout)) in rows.into_iter().enumerate() {
            let top = y;
            y += h + space;
            if y <= 0 {
                continue;
            }
            if top >= a.h {
                break;
            }
            let (id, invert, active, aborted) = match turn {
                Turn::Done(t) => (t.turn_id, t.inverted, false, t.aborted),
                Turn::Live(t) => (t.turn_id, state.global_invert, true, false),
            };
            let text_y = top + space / 2;
            if invert {
                self.rect(pm, area(a.x, top, a.w, h + space), INVERT_BG_RGBA);
            }
            if idx > 0 {
                self.rect(pm, area(x, top, width, 1), if invert { INVERT_SEAM_RGBA } else { SEAM_RGBA });
            }
            let tone = match (aborted, active, invert) {
                (true, _, true) => [160, 40, 36, 255],
                (true, _, _) => CRIMSON_RGBA,
                (_, true, true) => INVERT_AMBER_RGBA,
                (_, true, _) => AMBER_RGBA,
                (_, _, true) => INVERT_CYAN_RGBA,
                _ => CYAN_RGBA,
            };
            let kind = if inst.encoder() { "BATCH" } else { "TURN" };
            let tag = if aborted { "   STOPPED" } else { "" };
            self.label(pm, area(x, text_y + 14, 158, 20), &format!("{kind}  {id:02}{tag}"), 12., Mono, tone, -1);
            let stats = match turn {
                Turn::Done(t) if inst.encoder() => format!("{} inputs   ·   {}d", t.batch, t.dim),
                Turn::Done(t) => format!("{} tokens   ·   {:.1} t/s", t.completion_tokens, t.tg_tok_s),
                Turn::Live(t) if t.in_prefill => format!("Prefill   {} / {}", t.prefill_pos, t.prefill_total),
                Turn::Live(t) => format!("{} tokens   ·   {:.1} t/s", t.committed_tokens, inst.inst_tok_s),
            };
            self.label(
                pm,
                area(x + 144, text_y + 14, width - 144, 20),
                &stats,
                12.,
                Mono,
                if invert { INVERT_SLATE_RGBA } else { SLATE_RGBA },
                1,
            );
            let action = if active { Action::Receipts } else { Action::Invert(pid, id) };
            let hit_top = (text_y + 6).max(0);
            let hit_bottom = (text_y + 40).min(a.h);
            if hit_top < hit_bottom {
                hits.actions.push((area(x, a.y + hit_top, width, hit_bottom - hit_top), action));
            }
            if let Turn::Done(t) = turn {
                if inst.encoder() {
                    if invert {
                        let values = [
                            ("Input", format!("{} tokens", t.prompt_tokens)),
                            ("Duration", format!("{:.2} ms", t.ms)),
                            ("Latency p95", format!("{:.2} ms", t.p95_ms)),
                            ("Throughput", format!("{:.2} vectors/s", t.vectors_s)),
                            ("Energy", if t.metered && !aborted { format!("{:.4} J/vec", t.j_per_vec) } else { "—".into() }),
                        ];
                        for (n, (name, value)) in values.iter().enumerate() {
                            let row = area(x, text_y + 42 + 27 * n as i32, width, 26);
                            self.label(pm, row, name, 13., Sans, INVERT_SLATE_RGBA, -1);
                            self.label(pm, row, value, 12., Mono, INVERT_INK_RGBA, 1);
                        }
                    } else {
                        let line = format!("{} tokens   ·   {:.2} ms   ·   {:.1} vectors/s", t.prompt_tokens, t.ms, t.vectors_s);
                        self.label(pm, area(x, text_y + 38, width, 26), &line, 15., Sans, BODY, -1);
                    }
                    continue;
                }
            }
            if invert {
                self.receipt(pm, area(x, text_y + 41, width, 140), turn, inst);
            } else {
                let layout = layout.unwrap_or_else(|| self.turn_layout(turn, width, think));
                for (dy, buf, ink) in &layout.blocks {
                    if active && *ink == BODY {
                        self.draft_highlight(pm, buf, x * s, (text_y + dy) * s);
                    }
                    self.paint_text(pm, buf, x * s, (text_y + dy) * s, *ink);
                }
            }
        }
        if max_scroll > 0. {
            let thumb = (a.h * a.h / total).max(18);
            let pos = (inst.scroll_y.unwrap_or(max_scroll).min(max_scroll) * (a.h - thumb) as f32 / max_scroll) as i32;
            self.rect(pm, area(a.x + a.w - 5, pos, 2, thumb), SLATE_RGBA);
        }
    }

    // Use the shaped draft glyphs so the highlight wraps with the speculative text.
    fn draft_highlight(&self, pm: &mut PixmapMut<'_>, buf: &Buffer, x: i32, y: i32) {
        let mut caret = None;
        let s = self.scale;
        for run in buf.layout_runs() {
            let top = y + run.line_top.round() as i32 + 3 * s;
            if top >= pm.height() as i32 {
                break;
            }
            if top + 17 * s <= 0 {
                continue;
            }
            for glyph in run.glyphs.iter().filter(|g| g.color_opt.is_some()) {
                let start = x + glyph.x.floor() as i32;
                let end = x + (glyph.x + glyph.w).ceil() as i32;
                Self::fill_rect(pm, start, top, end - start, 17 * s, WARM_PLATE);
                caret = Some((end, top));
            }
        }
        if let Some((end, top)) = caret {
            Self::fill_rect(pm, end + s, top, 2 * s, 17 * s, AMBER_RGBA);
        }
    }

    fn receipt(&mut self, pm: &mut PixmapMut<'_>, a: Area, turn: Turn<'_>, inst: &InstanceState) {
        let (prompt, prefix, output, energy, info, hist, k) = match turn {
            Turn::Done(t) => (
                format!("{} tokens  ·  {:.0} t/s", t.prompt_tokens, t.pp_tok_s),
                format!("{} cached  ·  {:.1}%", t.cached_tokens, t.prefix_reuse_pct),
                format!("{} steps  ·  {}", t.steps, t.finish_reason),
                format!("{:.1} J  ·  {:.2} J/tok", t.total_joules, t.j_per_tok),
                format!("{}  ·  {} B", t.ring_pos, t.pdxe_h2d_bytes),
                t.k_hist,
                t.spec_k,
            ),
            Turn::Live(t) => (
                format!("{} tokens", t.prompt_tokens),
                "Pending".into(),
                format!("{} steps", t.steps),
                format!("{:.2} J/tok", inst.inst_j_per_tok),
                format!("{}  ·  {} B", inst.ring_pos, t.pdxe_h2d_total),
                t.k_hist,
                t.spec_k,
            ),
        };
        let w = if a.w > 545 { a.w - 196 } else { a.w };
        for (idx, (name, value)) in [
            ("Prompt", prompt),
            ("Prefix reused", prefix),
            ("Output", output),
            ("Energy", energy),
            ("Ring  /  Engram H2D", info),
        ]
        .into_iter()
        .enumerate()
        {
            let y = a.y + idx as i32 * 27;
            self.label(pm, area(a.x, y, 132, 26), name, 13., Sans, INVERT_SLATE_RGBA, -1);
            self.label(pm, area(a.x + 130, y, w - 130, 26), &value, 12., Mono, INVERT_INK_RGBA, 1);
            if idx < 4 {
                self.rect(pm, area(a.x, y + 26, w, 1), INVERT_SEAM_RGBA);
            }
        }
        if w != a.w {
            let x = a.x + w + 26;
            self.label(pm, area(x, a.y, 170, 24), "Drafts per step", 12., Sans, INVERT_SLATE_RGBA, -1);
            let max = hist.iter().max().copied().unwrap_or(0).max(1);
            let step = 168 / (k.min(8) + 1) as i32;
            for (n, value) in hist.iter().take(k.min(8) as usize + 1).enumerate() {
                let h = (*value as f32 / max as f32 * 74.) as i32;
                self.rect(pm, area(x + n as i32 * step, a.y + 107 - h, step - 3, h), INVERT_CYAN_RGBA);
                self.label(
                    pm,
                    area(x + n as i32 * step, a.y + 110, step - 3, 18),
                    &n.to_string(),
                    11.,
                    Mono,
                    INVERT_SLATE_RGBA,
                    0,
                );
            }
        }
    }
}
