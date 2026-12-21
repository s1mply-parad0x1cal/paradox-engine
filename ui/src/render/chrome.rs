use super::*;

impl Renderer {
    fn phase(&mut self, pm: &mut PixmapMut<'_>, a: Area, i: &InstanceState) {
        let (title, c) = if i.busy {
            let t = if i.encoder() { "Encoding" } else if i.active_turn.as_ref().is_some_and(|t| t.in_prefill) { "Prefill" } else { "Decoding" };
            (t.to_owned(), AMBER_RGBA)
        } else if i.pstate >= 0 {
            (format!("Idle P{}", i.pstate), CYAN_RGBA)
        } else {
            ("Idle".into(), CYAN_RGBA)
        };
        if i.busy {
            for (n, h) in [5, 12, 8].iter().enumerate() {
                self.rect(pm, area(a.x + n as i32 * 4, a.y + (a.h - h) / 2, 2, *h), c);
            }
        } else {
            self.rounded(pm, area(a.x + 2, a.y + (a.h - 6) / 2, 6, 6), 3, c);
        }
        self.label(pm, area(a.x + 17, a.y, a.w - 17, a.h), &title, 13., Strong, c, -1);
    }

    pub fn render_hud(&mut self, pm: &mut Pixmap, state: &AppState, scale: i32) {
        let s = scale.max(1);
        self.scale = s;
        let (w, h) = (pm.width() as i32 / s, pm.height() as i32 / s);
        pm.fill(color(OBSIDIAN_RGBA));
        let pm = &mut pm.as_mut();
        self.rect(pm, area(0, h - 1, w, 1), SEAM_RGBA);
        self.mark(pm, 16, (h - 16) / 2, 21);
        self.label(pm, area(45, 0, 82, h), "Paradox", 14., Strong, BONE_RGBA, -1);
        let mut right = w - 130;
        self.label(pm, area(right, 0, 96, h), "Workbench", 13., Strong, BODY, 1);
        for j in 0..3 {
            let y = if state.client_visible { j } else { 2 - j };
            self.rect(pm, area(right + 106 - j, h / 2 - 1 + y, 1 + 2 * j, 1), BODY);
        }
        if let Some(probe) = &state.probe {
            if w >= 1080 {
                right -= 180;
                let tone = match probe.status.as_str() {
                    "FAIL" | "ENV_ERROR" | "TIMEOUT" => CRIMSON_RGBA,
                    "RUNNING" => AMBER_RGBA,
                    _ => CYAN_RGBA,
                };
                self.label(
                    pm,
                    area(right, 0, 175, h),
                    &format!("Probe  {}  {}", probe.arch, probe.status),
                    11.,
                    Mono,
                    tone,
                    0,
                );
            }
        }
        if state.instances.is_empty() {
            let m = w / 2;
            self.rounded(pm, area(m - 33, h / 2 - 3, 6, 6), 3, CYAN_RGBA);
            self.label(pm, area(m - 19, 0, 72, h), "Standby", 13., Strong, CYAN_RGBA, -1);
            if w > 580 {
                for x in [m - 138, m + 58] {
                    self.rect(pm, area(x, h / 2, 80, 1), SEAM_RGBA);
                }
            }
            return;
        }
        let count = state.instances.len().min(4) as i32;
        let slot = ((right - 125) / count).max(1);
        for (index, inst) in state.instances.iter().take(count as usize).enumerate() {
            let start = 125 + index as i32 * slot;
            if index != 0 {
                self.rect(pm, area(start, 6, 1, h - 12), SEAM_RGBA);
            }
            let model = short_name(&inst.beacon.model_id);
            let device = if slot > 705 {
                format!("{}  /  {}", inst.gpu_label, inst.beacon.arch)
            } else {
                inst.gpu_label.clone()
            };
            let progress = inst.active_turn.as_ref().filter(|at| at.in_prefill);
            let rate = if let Some(at) = progress {
                format!("{}/{}", at.prefill_pos, at.prefill_total)
            } else if inst.busy && inst.inst_tok_s > 0. {
                format!("{:.1} t/s", inst.inst_tok_s)
            } else {
                String::new()
            };
            let energy = if inst.busy && inst.inst_j_per_tok > 0. {
                format!("{:.2} J/t", inst.inst_j_per_tok)
            } else {
                String::new()
            };
            let power = if inst.busy && inst.power_w > 0. { format!("{:.1} W", inst.power_w) } else { String::new() };
            let media = match &inst.active_turn {
                Some(t) => t.media.summary(t.visual_tokens),
                None => inst.turns.last().and_then(|t| t.media.summary(t.visual_tokens)),
            };
            let media_w = if media.is_some() && slot >= 1220 { 380 } else { 0 };
            // Keep the readout near the middle of an ultrawide monitor.
            let width = if slot > 850 {
                812
            } else if slot > 705 {
                647
            } else if slot > 635 {
                582
            } else if slot > 505 {
                502
            } else if slot > 350 {
                330
            } else {
                slot - 12
            };
            let x = start + (slot - width - media_w) / 2;
            let name_w = if slot > 350 { 140 } else { (width - 90).max(54) };
            self.label(pm, area(x, 0, name_w, h), &model, 13., Strong, BONE_RGBA, -1);
            let mut at = x + name_w;
            if slot > 505 {
                let dw = if slot > 705 { 155 } else { 90 };
                self.label(pm, area(at, 0, dw - 6, h), &device, 12., Sans, SLATE_RGBA, -1);
                at += dw;
            }
            self.phase(pm, area(at, 0, 90, h), inst);
            at += 90;
            if inst.encoder() {
                let (v, p95, energy) = telemetry::values(inst);
                let mut summary = format!("{}d   {v} vec/s", inst.active_dim);
                if inst.active_dim == 0 {
                    summary = "Encoder".into();
                } else if slot > 635 {
                    summary += &format!("   {p95}");
                    if slot > 705 {
                        summary += &format!("   {energy}");
                    }
                }
                self.label(pm, area(at, 0, start + slot - at - 6, h), &summary, 12., Mono, BODY, -1);
                continue;
            }
            if slot > 350 {
                self.label(pm, area(at, 0, 95, h), &rate, 13., Mono, BONE_RGBA, -1);
                at += 100;
            }
            if let Some(summary) = media.as_deref().filter(|_| slot > 850) {
                let left = if media_w > 0 { x + width + 14 } else { at };
                self.label(pm, area(left, 0, start + slot - left - 6, h), summary, 11., Mono, CYAN_RGBA, -1);
                if media_w == 0 {
                    continue;
                }
            }
            if slot > 505 {
                self.label(pm, area(at, 0, 75, h), &power, 12., Mono, BODY, -1);
                at += 82;
            }
            if slot > 850 {
                self.label(pm, area(at, 0, 84, h), &energy, 12., Mono, BODY, -1);
                at += 90;
            }
            if slot > 635 {
                let pct = inst.ring_pos as f32 / inst.beacon.max_ctx.max(1) as f32;
                self.meter(pm, area(at, h / 2 - 3, 80, 6), &[(pct, CYAN_RGBA)]);
                if slot > 850 {
                    self.label(
                        pm,
                        area(at + 90, 0, 100, h),
                        &format!("{}K ctx", inst.beacon.max_ctx / 1024),
                        12.,
                        Mono,
                        SLATE_RGBA,
                        -1,
                    );
                }
            }
        }
    }

    pub fn render_workbench(&mut self, pm: &mut Pixmap, state: &AppState, scale: i32) -> HitTargets {
        let s = scale.max(1);
        self.scale = s;
        let (w, h) = (pm.width() as i32 / s, pm.height() as i32 / s);
        pm.fill(color(OBSIDIAN_RGBA));
        let pm = &mut pm.as_mut();
        let mut hits = HitTargets::default();
        let top = 60;
        let probe_h = if state.probe_panel_open && state.probe.is_some() && h >= 410 { 116 } else { 0 };
        let bottom = h - probe_h;
        let dual = state.instances.len() == 2 && w >= 880 && bottom >= 494;
        let tiny = w < 760;
        self.rect(pm, area(0, 0, w, top), PLATE_ALT_RGBA);
        self.rect(pm, area(0, top - 1, w, 1), SEAM_RGBA);
        hits.actions.push((area(0, 0, w, top), Action::Drag));
        self.mark(pm, 20, 19, 26);
        let mut rx = w - 16;
        let mut tool = |this: &mut Self, width: i32, title: &str, action: Action, active: bool| {
            rx -= width;
            this.button(pm, &mut hits, area(rx, 14, width, 32), title, action, active);
            rx -= 6;
        };
        tool(self, 57, "HUD", Action::ToggleHud, state.hud_visible);
        if state.probe.is_some() {
            tool(self, 66, "Probe", Action::Probe, state.probe_panel_open);
        }
        if state.instances.is_empty() {
            tool(self, 117, ">_  Diagnostics", Action::Diagnostics, state.diagnostics);
        } else {
            if dual || state.selected_instance().is_some_and(|i| !i.encoder()) {
                tool(self, 62, "Think", Action::Think, state.think_expanded);
            }
            tool(
                self,
                if tiny { 80 } else { 125 },
                if tiny { "Receipts" } else { "Receipts   Ctrl I" },
                Action::Receipts,
                state.global_invert,
            );
            if !dual && state.instances.len() > 1 {
                tool(self, 74, "Switch", Action::Next, false);
            }
        }
        let title = if dual {
            "Parallel sessions".into()
        } else {
            state.selected_instance().map(|i| short_name(&i.beacon.model_id)).unwrap_or_else(|| "Workbench".to_string())
        };
        let used = self.label(pm, area(58, 0, rx - 62, top), &title, 17., Strong, BONE_RGBA, -1);
        if !dual && rx - 58 - used >= 106 {
            if let Some(inst) = state.selected_instance() {
                self.phase(pm, area(74 + used, 0, 90, top), inst);
            }
        }
        if self.heights.len() > 96 {
            self.heights.clear();
        }
        if state.instances.is_empty() {
            self.standby(pm, area(0, top, w, bottom - top), state, &mut hits);
        } else {
            self.landscape = None;
            let count = if dual { 2 } else { 1 };
            for col in 0..count {
                let index = if dual { col as usize } else { state.selected_idx.min(state.instances.len() - 1) };
                let inst = &state.instances[index];
                let selected = index == state.selected_idx;
                let x = col * w / count;
                let width = (col + 1) * w / count - x;
                let mut lane = area(x, top, width, bottom - top);
                if dual {
                    hits.actions.push((lane, Action::Focus(inst.beacon.pid)));
                    if selected {
                        self.rect(pm, area(x, top, width, 2), CYAN_RGBA);
                    }
                    self.label(
                        pm,
                        area(x + 24, top + 17, width - 156, 28),
                        &short_name(&inst.beacon.model_id),
                        18.,
                        Strong,
                        BONE_RGBA,
                        -1,
                    );
                    self.phase(pm, area(x + width - 110, top + 16, 90, 28), inst);
                    self.label(pm, area(x + 24, top + 45, width - 150, 18), &inst.gpu_label, 13., Sans, SLATE_RGBA, -1);
                    self.label(
                        pm,
                        area(x + width - 130, top + 45, 106, 18),
                        &inst.beacon.arch,
                        12.,
                        Mono,
                        SLATE_RGBA,
                        1,
                    );
                    let metrics = area(x + 24, top + 76, width - 48, 130);
                    self.overview(pm, metrics, inst, false);
                    lane.y += 206;
                    lane.h -= 206;
                } else if w >= 840 && lane.h >= 410 {
                    let rail = (w * 27 / 100).clamp(256, 310);
                    self.rail(pm, area(w - rail, top, rail, lane.h), inst);
                    lane.w -= rail;
                } else if lane.h >= 300 {
                    self.overview(pm, area(20, top, w - 40, 113), inst, true);
                    lane.y += 113;
                    lane.h -= 113;
                }
                if inst.encoder() {
                    if lane.h > 0 {
                        self.history(pm, lane, inst, state, &mut hits);
                    }
                    continue;
                }
                let composer = area(lane.x + 18, bottom - 71, lane.w - 36, 53);
                lane.h -= 72;
                if lane.h > 0 {
                    self.history(pm, lane, inst, state, &mut hits);
                }
                self.composer(pm, composer, inst, selected, state.effort_picker == Some(inst.beacon.pid), &mut hits);
            }
            if dual {
                self.rect(pm, area(w / 2, top, 1, bottom - top), SEAM_RGBA);
            }
        }
        if let Some(probe) = state.probe.as_ref().filter(|_| probe_h > 0) {
            self.rect(pm, area(0, bottom, w, probe_h), PLATE_ALT_RGBA);
            self.rect(pm, area(0, bottom, w, 1), SEAM_RGBA);
            self.render_probe_interferometer(
                pm,
                probe,
                16 * s,
                (bottom + 6) * s,
                (w - 32) * s,
                (probe_h - 12) * s,
                s,
                11. * s as f32,
            );
        }
        hits
    }

    fn composer(
        &mut self,
        pm: &mut PixmapMut<'_>,
        a: Area,
        inst: &InstanceState,
        selected: bool,
        menu: bool,
        hits: &mut HitTargets,
    ) {
        let pid = inst.beacon.pid;
        let border = if selected && !inst.input_text.is_empty() { CYAN_RGBA } else { SEAM_RGBA };
        self.rounded(pm, a, 9, border);
        self.rounded(pm, a.inset(1), 8, PLATE_ALT_RGBA);
        hits.actions.push((a, Action::Focus(pid)));
        let action = area(a.x + a.w - 79, a.y + 10, 68, 33);
        let effort = area(action.x - 111, a.y + 10, 102, 33);
        self.rounded(
            pm,
            effort,
            6,
            if menu || self.hover == Some(Action::Effort(pid)) { SLATE_RGBA } else { SEAM_RGBA },
        );
        self.rounded(pm, effort.inset(1), 5, PLATE_ALT_RGBA);
        let effort_text = format!("{}  {}", inst.reasoning_effort.label(), if menu { "⌃" } else { "⌄" });
        self.label(pm, effort, &effort_text, 12., Strong, BODY, 0);
        hits.actions.push((effort, Action::Effort(pid)));
        if menu {
            let list = area(effort.x - 12, effort.y - 172, effort.w + 24, 168);
            self.rounded(pm, list, 7, SEAM_RGBA);
            self.rounded(pm, list.inset(1), 6, RAISED);
            use ReasoningEffort::*;
            for (n, level) in [Off, Low, Medium, High, XHigh].into_iter().enumerate() {
                self.button(
                    pm,
                    hits,
                    area(list.x + 4, list.y + 4 + 32 * n as i32, list.w - 8, 32),
                    level.label(),
                    Action::SetEffort(pid, level),
                    inst.reasoning_effort == level,
                );
            }
        }
        if inst.busy {
            self.rounded(pm, action, 6, if self.hover == Some(Action::Stop(pid)) { AMBER_RGBA } else { WARM_PLATE });
            self.rounded(pm, action.inset(1), 5, WARM_PLATE);
            self.label(pm, action, "■  Stop", 13., Strong, AMBER_RGBA, 0);
            hits.actions.push((action, Action::Stop(pid)));
        } else {
            self.button(pm, hits, action, "Send ↑", Action::Submit(pid), !inst.input_text.trim().is_empty());
        }
        let field = area(a.x + 15, a.y, effort.x - a.x - 24, a.h);
        if !inst.status.is_empty() {
            self.label(pm, field, &inst.status, 13., Sans, AMBER_RGBA, -1);
        } else if inst.input_text.is_empty() {
            let hint = if field.w > 242 {
                format!("Draft a prompt for {}…", short_name(&inst.beacon.model_id))
            } else {
                "Draft a prompt…".into()
            };
            self.label(pm, field, &hint, 14., Sans, SLATE_RGBA, -1);
        } else {
            let draft = format!("{}{}", inst.input_text, if selected { "│" } else { "" });
            let s = self.scale;
            let (buffer, height) = self.layout_text(&draft, (field.w * s) as f32, None, 14. * s as f32, Sans);
            let last = buffer.layout_runs().last().map_or(0, |r| r.line_i);
            let last_line = buffer.lines.get(last).map(|l| l.text()).unwrap_or_default();
            if height > buffer.metrics().line_height as i32 {
                let start = buffer.layout_runs().last().and_then(|r| r.glyphs.first()).map_or(0, |g| g.start);
                self.label(pm, field, &last_line[start..], 14., Sans, BONE_RGBA, -1);
            } else {
                self.paint_text(pm, &buffer, field.x * s, field.y * s + (field.h * s - height) / 2, BONE_RGBA);
            }
        }
    }
}
