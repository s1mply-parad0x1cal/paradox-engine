//! Native Alpine raster, input geometry, and render budget regressions.
use paradox_ui::render::{Action, HitTargets, Renderer};
use paradox_ui::state::{ActiveTurn, AppState, BeaconInfo, InstanceState, ProbeState, TurnReceipt};
use paradox_ui::theme::*;
use std::time::Instant;
use tiny_skia::Pixmap;

fn sample_instance() -> InstanceState {
    let beacon = BeaconInfo {
        schema_version: 1,
        topology: "DECODER".into(),
        pid: 4242,
        listen_addr: "127.0.0.1:19999".to_string(),
        backend: "hip".to_string(),
        arch: "gfx1030".to_string(),
        device_bdf: "0000:0a:00.0".to_string(),
        device_pseudonym: "a1b2c3d4e5f6".to_string(),
        model_id: "Qwen4-35B-A3B-idp-v2-v0.5".to_string(),
        engram_mode: "PDXE_HOST_Q6".to_string(),
        arena_bytes: 13_675_626_496,
        weight_bytes: 12_418_711_552,
        state_bytes: 1_055_588_352,
        scratch_bytes: 201_326_592,
        vram_total_bytes: 17_163_091_968,
        engram_bytes: 16_640_376_832,
        max_ctx: 65536,
        spec_k: 6,
        ..BeaconInfo::default()
    };
    let mut inst = InstanceState::from_beacon(beacon);
    inst.ring_pos = 16384;
    inst.cached_prefix = 8192;
    inst.power_w = 188.4;
    inst.inst_tok_s = 148.9;
    inst.inst_j_per_tok = 1.34;
    inst.pdxe_pulse_bytes = 28672;
    inst.busy = true;
    inst.turns.push(TurnReceipt {
        turn_id: 1,
        prompt_tokens: 1024,
        cached_tokens: 960,
        completion_tokens: 128,
        steps: 32,
        spec_k: 6,
        ring_pos: 1152,
        pp_tok_s: 525.7,
        tg_tok_s: 148.9,
        total_joules: 171.5,
        j_per_tok: 1.34,
        prefix_reuse_pct: 93.75,
        pdxe_h2d_bytes: 917504,
        finish_reason: "stop".to_string(),
        k_hist: vec![1, 2, 4, 6, 8, 5, 6, 0, 0],
        user_preview: "Explain static arena invariants.".to_string(),
        content: "A single contiguous static VRAM allocation eliminates fragmentation and GTT spills.".to_string(),
        reasoning: "Checking single-arena invariants.".to_string(),
        ..TurnReceipt::default()
    });
    inst
}

fn pixel_at(pm: &Pixmap, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * pm.width() + x) * 4) as usize;
    let d = pm.data();
    [d[idx], d[idx + 1], d[idx + 2], d[idx + 3]]
}

fn count_color_approx(pm: &Pixmap, target: [u8; 4], tol: u8) -> usize {
    pm.data()
        .chunks_exact(4)
        .filter(|px| {
            px[0].abs_diff(target[0]) <= tol && px[1].abs_diff(target[1]) <= tol && px[2].abs_diff(target[2]) <= tol
        })
        .count()
}

#[test]
fn golden_hud_and_workbench_invariants_and_frame_budget() {
    let mut renderer = Renderer::new();
    let mut state = AppState::new(true, true);
    state.instances.push(sample_instance());

    // The physical HUD stays 32px at 1x and reserves amber for active work.
    let mut hud_pm = Pixmap::new(1920, 32).unwrap();
    let t0 = Instant::now();
    renderer.render_hud(&mut hud_pm, &state, 1);
    let hud_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(pixel_at(&hud_pm, 0, 0), OBSIDIAN_RGBA, "HUD background");
    assert_eq!(pixel_at(&hud_pm, 100, 31), SEAM_RGBA, "1px bottom hairline seam missing");
    assert!(count_color_approx(&hud_pm, CYAN_RGBA, 4) > 100, "missing glacier mark and context meter");
    assert!(count_color_approx(&hud_pm, AMBER_RGBA, 6) > 20, "missing decoding indicator");
    assert!(hud_ms < 4.0, "HUD raster exceeded 4ms budget: {hud_ms:.2}ms");

    // 2. Workbench 1920x1080 render with active Speculative Hot K Afterimage
    state.instances[0].active_turn = Some(ActiveTurn {
        turn_id: 2,
        spec_k: 6,
        committed_content: "Committed bone ink tokens".to_string(),
        drafted_afterimage: " speculative lookahead tail".to_string(),
        steps: 4,
        committed_tokens: 16,
        ..ActiveTurn::default()
    });
    // Also attach active probe interferometer curve
    let mut ps = ProbeState::default();
    ps.run_id = "probe-golden-gfx1030".to_string();
    ps.backend = "hip".to_string();
    ps.arch = "gfx1030".to_string();
    ps.status = "RUNNING".to_string();
    ps.active = true;
    ps.stages.insert("stage0_inventory".to_string(), "PASS".to_string());
    ps.stages.insert("stage1_primitives".to_string(), "PASS".to_string());
    ps.stages.insert("stage2_microbench".to_string(), "RUNNING".to_string());
    ps.microbench_points =
        vec![(16 << 20, 1450.0), (32 << 20, 1380.0), (64 << 20, 1290.0), (128 << 20, 1120.0), (256 << 20, 485.0)];
    state.probe = Some(ps);
    state.probe_panel_open = true;

    let mut wb_pm = Pixmap::new(1920, 1080).unwrap();
    // Warm font atlas once, then time steady-state 1920x1080 frame raster
    let _ = renderer.render_workbench(&mut wb_pm, &state, 1);
    let t1 = Instant::now();
    let _ = renderer.render_workbench(&mut wb_pm, &state, 1);
    let wb_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // Verify obsidian semantic plane background inside turn 0 card
    let bone_before = count_color_approx(&wb_pm, INVERT_BG_RGBA, 2);
    let amber_with_afterimage = count_color_approx(&wb_pm, AMBER_AFTERIMAGE_RGBA, 3);
    assert!(amber_with_afterimage > 0, "inline amber draft text missing");

    // 3. Snap afterimage away (commit complete) and trigger Ctrl+I Bistable Figure-Ground Receipt Inversion
    state.instances[0].active_turn = None;
    state.instances[0].busy = false;
    state.toggle_global_invert();
    let mut wb_inv = Pixmap::new(1920, 1080).unwrap();
    let _ = renderer.render_workbench(&mut wb_inv, &state, 1);
    let bone_after = count_color_approx(&wb_inv, INVERT_BG_RGBA, 2);
    assert!(
        bone_after > bone_before + 50_000,
        "Ctrl+I figure-ground inversion did not invert turn plate ({bone_before} -> {bone_after})"
    );
    let amber_after_snap = count_color_approx(&wb_inv, AMBER_AFTERIMAGE_RGBA, 3);
    assert_eq!(amber_after_snap, 0, "Amber afterimage did not clear after turn commit");

    eprintln!("GOLDEN_RASTER_OK hud_ms={hud_ms:.2} wb_1080p_ms={wb_ms:.2} bone_inv_delta={}", bone_after - bone_before);
    assert!(wb_ms < 25.0, "1080p workbench raster unexpectedly slow: {wb_ms:.2}ms");
}

#[test]
fn scroll_clips_turn_pixels_and_clicks_at_both_edges() {
    let mut renderer = Renderer::new();
    for s in [1, 2] {
        let mut state = AppState::new(true, true);
        let mut inst = sample_instance();
        inst.turns = vec![inst.turns[0].clone(); 9];
        for (idx, t) in inst.turns.iter_mut().enumerate() {
            t.turn_id = idx as u64 + 1;
        }
        inst.turns[0].inverted = true;
        state.instances.push(inst);
        state.probe = Some(ProbeState::default());
        state.probe_panel_open = true;
        let mut pm = Pixmap::new(960 * s as u32, 600 * s as u32).unwrap();
        let hits = renderer.render_workbench(&mut pm, &state, s);
        let fixed = pm.data().to_vec();
        let stride = pm.width() as usize * 4;
        let header_end = (60 * s) as usize * stride;
        let probe_start = ((600 - 116 - 72) * s) as usize * stride;
        assert!(turn_ids(&hits, 90., 600).contains(&9));
        assert!(!hits.scroll_turns(&mut state, 90., 59.0, -100.0));
        assert!(!hits.scroll_turns(&mut state, 90., 412.0, -100.0));
        assert!(hits.scroll_turns(&mut state, 90., 120.0, -10000.0));
        for offset in [0, 20, 80, 130, 145, 195] {
            let delta = offset as f32 - state.instances[0].scroll_y.unwrap();
            hits.scroll_turns(&mut state, 90., 120.0, delta);
            let frame = renderer.render_workbench(&mut pm, &state, s);
            assert!(pm.data()[..header_end] == fixed[..header_end], "header changed at {offset}");
            assert!(pm.data()[probe_start..] == fixed[probe_start..], "footer changed at {offset}");
            assert!((0..60).chain(412..600).all(|y| !matches!(frame.at(90., y as f64), Some(Action::Invert(..)))));
            if offset == 20 {
                assert_eq!(frame.at(90., 60.), Some(Action::Invert(4242, 1)));
                assert!(!matches!(frame.at(90., 80.), Some(Action::Invert(..))));
            }
        }
        assert!(hits.scroll_turns(&mut state, 90., 120.0, 10000.0));
        assert_eq!(state.instances[0].scroll_y, None);
        assert!(!hits.scroll_turns(&mut state, 90., 120.0, 10000.0));
    }
}

#[test]
fn external_turns_are_visible_after_switching_from_a_scrolled_history() {
    let mut renderer = Renderer::new();
    let mut state = AppState::new(true, true);
    let mut first = sample_instance();
    first.turns = vec![first.turns[0].clone(); 12];
    state.instances.push(first);
    let mut pm = Pixmap::new(860, 650).unwrap();
    let old = renderer.render_workbench(&mut pm, &state, 1);
    assert!(old.scroll_turns(&mut state, 90., 150.0, -120.0));
    let reading = state.instances[0].scroll_y.unwrap();
    assert!(reading > 300.0);

    let mut second = sample_instance();
    second.beacon.pid += 1;
    second.turns.clear();
    for id in [1, 2] {
        assert!(second.apply_event_json(&format!(r#"{{"type":"turn_start","turn_id":{id},"detached":false}}"#)));
        assert!(second.apply_event_json(r#"{"type":"decode_step","committed_text":"Pi reply"}"#));
        assert!(second.apply_event_json(&format!(r#"{{"type":"turn_receipt","turn_id":{id}}}"#)));
    }
    state.instances.insert(1, second);
    state.selected_idx = 1;
    assert!(!old.scroll_turns(&mut state, 90., 150.0, -100.0));
    let short = renderer.render_workbench(&mut pm, &state, 1);
    assert_eq!(turn_ids(&short, 90., 650), vec![1, 2]);
    assert!(state.instances[1].turns.iter().all(|tr| tr.content == "Pi reply"));
    assert!(!short.scroll_turns(&mut state, 90., 150.0, 10000.0));
    assert_eq!(state.instances[0].scroll_y, Some(reading));

    // Follow a long reasoning trace, then collapse it when the answer arrives.
    state.think_expanded = true;
    state.instances[1].active_turn = Some(ActiveTurn {
        committed_reasoning: "thinking\n".repeat(50),
        committed_content: "answer".into(),
        drafted_afterimage: "next".into(),
        ..ActiveTurn::default()
    });
    let live = renderer.render_workbench(&mut pm, &state, 1);
    assert!(count_color_approx(&pm, AMBER_AFTERIMAGE_RGBA, 3) > 0);
    assert!(live.scroll_turns(&mut state, 90., 150.0, -100.0));
    state.instances[1].apply_event_json(r#"{"type":"turn_receipt","turn_id":3}"#);
    state.think_expanded = false;
    let done = renderer.render_workbench(&mut pm, &state, 1);
    done.clamp_scroll(&mut state);
    assert_eq!(turn_ids(&done, 90., 650), vec![1, 2, 3]);
    assert_eq!(state.instances[1].scroll_y, None);
}

fn turn_ids(hits: &HitTargets, x: f64, h: i32) -> Vec<u64> {
    let mut ids = Vec::new();
    for y in 0..h {
        if let Some(Action::Invert(_, id)) = hits.at(x, y as f64) {
            if ids.last() != Some(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

#[test]
fn standby_is_stable_and_only_offers_configured_pi_models() {
    let mut renderer = Renderer::new();
    let mut state = AppState::new(true, true);
    let mut pm = Pixmap::new(1280, 800).unwrap();
    let hits = renderer.render_workbench(&mut pm, &state, 1);
    assert_eq!(hits.at(1140., 30.), Some(Action::Diagnostics));
    assert_eq!(hits.at(100., 770.), None);
    assert!(count_color_approx(&pm, [255, 181, 126, 255], 3) > 400);
    let before = pm.clone();
    renderer.render_workbench(&mut pm, &state, 1);
    assert!(pm.data() == before.data());
    state.pi_models = vec!["Qwen3.5-2B-pdx".into(), "Qwen3.5-9B-pdx".into()];
    let hits = renderer.render_workbench(&mut pm, &state, 1);
    assert_eq!(hits.at(100., 770.), Some(Action::HarnessPicker));
    assert_eq!(hits.at(198., 770.), Some(Action::Picker));
    assert_eq!(hits.at(1240., 770.), Some(Action::Copy));
    state.pi_picker = true;
    let hits = renderer.render_workbench(&mut pm, &state, 1);
    assert_eq!(hits.at(198., 722.), Some(Action::Pick(1)));
    state.pi_index = 1;
    assert_eq!(state.launch_command().as_deref(), Some("PDXH_ENGINE_PORT=18080 pdxh chat Qwen3.5-9B-pdx"));
    state.pi_picker = false;
    state.diagnostics = true;
    renderer.render_workbench(&mut pm, &state, 1);
    assert_eq!(count_color_approx(&pm, [255, 181, 126, 255], 3), 0);
}

#[test]
fn split_view_keeps_focus_drafts_controls_and_scroll_local() {
    let mut renderer = Renderer::new();
    let mut state = AppState::new(true, true);
    for i in 0..2 {
        let mut inst = sample_instance();
        inst.beacon.pid += i;
        inst.busy = i == 0;
        inst.turns = vec![inst.turns[0].clone(); 12];
        inst.input_text = format!("For GPU {i}");
        state.instances.push(inst);
    }
    let mut pm = Pixmap::new(1280, 800).unwrap();
    let hits = renderer.render_workbench(&mut pm, &state, 1);
    assert_eq!(hits.at(580., 750.), Some(Action::Stop(4242)));
    assert_eq!(hits.at(1220., 750.), Some(Action::Submit(4243)));
    assert_eq!(hits.at(1150., 750.), Some(Action::Effort(4243)));
    assert!(hits.scroll_turns(&mut state, 812., 320., -90.));
    assert_eq!(state.instances[0].scroll_y, None);
    assert!(state.instances[1].scroll_y.is_some());
    assert!(!hits.scroll_turns(&mut state, 812., 139., -90.));
    assert!(state.select_pid(4243));
    assert_eq!(state.selected_instance().unwrap().input_text, "For GPU 1");
    state.effort_picker = Some(4243);
    let expanded = renderer.render_workbench(&mut pm, &state, 1);
    assert_eq!(expanded.at(1150., 680.), Some(Action::SetEffort(4243, paradox_ui::state::ReasoningEffort::High)));
    assert!(!matches!(expanded.at(510., 680.), Some(Action::SetEffort(..))));
    state.effort_picker = None;
    state.toggle_global_invert();
    assert!(state.instances.iter().flat_map(|i| &i.turns).all(|t| t.inverted));
    state.instances.remove(0);
    assert!(!state.select_pid(4242));
    assert!(!hits.scroll_turns(&mut state, 250., 320., -10.));
}

#[test]
fn grid_tracks_last_24_verifications_and_resets_at_next_turn() {
    let mut inst = sample_instance();
    inst.apply_event_json(r#"{"type":"turn_start","turn_id":2}"#);
    for n in 0..27 {
        inst.apply_event_json(&format!(r#"{{"type":"decode_step","accepted_count":{}}}"#, n % 7));
    }
    assert_eq!(inst.recent_drafts.iter().copied().collect::<Vec<_>>(), (3..27).map(|n| n % 7).collect::<Vec<_>>());
    inst.apply_event_json(r#"{"type":"turn_receipt","turn_id":2}"#);
    assert_eq!(inst.recent_drafts.len(), 24);
    inst.apply_event_json(r#"{"type":"turn_start","turn_id":3}"#);
    assert!(inst.recent_drafts.is_empty());
}

#[test]
fn encoder_receipts_and_dual_lane() {
    let mut renderer = Renderer::new();
    let mut state = AppState::new(true, true);
    let mut b = sample_instance().beacon;
    b.topology = "ENCODER".into();
    b.pid += 1;
    b.model_id = "EmbeddingGemma-2-270M-idp-v2-v0.7".into();
    let mut i = InstanceState::from_beacon(b);
    assert!(i.apply_event_json(r#"{"seq":1,"type":"batch_start","turn_id":1,"dim":512,"batch":7,"prompt_tokens":48}"#));
    assert!(i.busy && i.active_dim == 512);
    let done = r#"{"seq":2,"type":"batch","turn_id":1,"dim":512,"batch":7,"prompt_tokens":48,"ms":25,"p95_ms":31.2,"vectors_s":280,"metered":true,"j_per_vec":0.03}"#;
    assert!(i.apply_event_json(done));
    assert!(!i.apply_event_json(done));
    assert!(!i.busy && i.turns.len() == 1 && i.turns[0].end_seq == 2);
    state.instances.push(i);
    let mut pm = Pixmap::new(1280, 800).unwrap();
    let hits = renderer.render_workbench(&mut pm, &state, 1);
    assert!((0..1280).all(|x| hits.at(x as f64, 32.) != Some(Action::Think)));
    let initial = pm.clone();
    state.toggle_global_invert();
    renderer.render_workbench(&mut pm, &state, 1);
    assert!(initial.data() != pm.data());
    assert!(state.instances[0].turns[0].inverted);
    state.instances.push(sample_instance());
    renderer.render_hud(&mut Pixmap::new(3440, 32).unwrap(), &state, 1);
    let both = renderer.render_workbench(&mut pm, &state, 1);
    assert_eq!(both.at(1220., 750.), Some(Action::Stop(4242)));
    assert_eq!(both.at(580., 750.), Some(Action::Focus(4243)));
}

#[test]
fn multimodal_pdxv_and_dflash_atem_receipts() {
    let mut renderer = Renderer::new();
    let mut state = AppState::new(true, true);
    state.global_invert = true;
    let beacon = BeaconInfo {
        schema_version: 1,
        topology: "DECODER".into(),
        pid: 8080,
        listen_addr: "127.0.0.1:19998".to_string(),
        backend: "hip".to_string(),
        arch: "gfx1030".to_string(),
        device_bdf: "0000:0a:00.0".to_string(),
        device_pseudonym: "muse1234abcd".to_string(),
        model_id: "Muse-Glimmer-30B-idp-v2-v0.8".to_string(),
        engram_mode: "NONE".to_string(),
        vision_enabled: true,
        vision_local_arena: false,
        vision_offload: true,
        vision_operator: "PE_VIT".to_string(),
        vision_device_bdf: "0000:05:00.0".to_string(),
        vision_arena_bytes: 1_187_332_096,
        spec_mode: "MTP_DFLASH_16".to_string(),
        chat_family: "muse_atem".to_string(),
        arena_bytes: 13_522_272_256,
        weight_bytes: 12_947_632_128,
        state_bytes: 500_000_000,
        scratch_bytes: 74_640_128,
        vram_total_bytes: 17_163_091_968,
        engram_bytes: 0,
        max_ctx: 65536,
        spec_k: 4,
    };
    let mut inst = InstanceState::from_beacon(beacon);
    inst.turns.push(TurnReceipt {
        turn_id: 1,
        prompt_tokens: 256,
        cached_tokens: 0,
        completion_tokens: 64,
        steps: 18,
        spec_k: 4,
        ring_pos: 320,
        pp_tok_s: 150.0,
        tg_tok_s: 28.0,
        total_joules: 450.0,
        j_per_tok: 7.03,
        prefix_reuse_pct: 0.0,
        visual_tokens: 100,
        images_encoded: 1,
        vit_ms: 42.5,
        j_per_image: 1.85,
        reasoning_effort: "xhigh".to_string(),
        atem_to_self: true,
        finish_reason: "stop".to_string(),
        k_hist: vec![1, 3, 5, 4, 5],
        user_preview: "[image] Analyze chart.".to_string(),
        content: "Chart peak observed.".to_string(),
        inverted: true,
        ..TurnReceipt::default()
    });
    state.instances.push(inst);
    let mut pm = Pixmap::new(1920, 1080).unwrap();
    let t0 = Instant::now();
    let _hits = renderer.render_workbench(&mut pm, &state, 1);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(ms < 250.0, "cold 1080p render unexpectedly slow: {ms:.2}ms");
    let t1 = Instant::now();
    let _hits2 = renderer.render_workbench(&mut pm, &state, 1);
    let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(warm_ms < 4.0, "warm 1080p render exceeded 4.0ms budget: {warm_ms:.2}ms");
}
