use paradox_ui::render::{Action, Renderer};
use paradox_ui::state::{AppState, BeaconInfo, Client, InstanceState, TurnReceipt, WireSurface};
use tiny_skia::Pixmap;

#[test]
fn launchers_follow_the_selected_route_and_reject_shell_syntax() {
    let mut state = AppState::new(true, true);
    let mut renderer = Renderer::new();
    state.pi_models = vec!["gemma-4-12b-it-pdx".into(), "Qwen3.5-9B-pdx".into()];
    state.harness_picker = true;
    let mut pm = Pixmap::new(640, 420).unwrap();
    let hits = renderer.render_workbench(&mut pm, &state, 1);
    let commands = ["pdxh", "pi", "codex", "opencode", "freehand", "hermes", "cline", "aider", "goose"];
    assert_eq!(commands.len(), Client::HARNESSES.len());
    for (i, cmd) in commands.iter().enumerate() {
        let x = 60. + (i / 5) as f64 * 180.;
        let y = 208. + (i % 5) as f64 * 32.;
        assert_eq!(hits.at(x, y), Some(Action::PickHarness(i)));
        state.harness_index = i;
        for model in 0..2 {
            state.pi_index = model;
            let full = state.launch_command().unwrap();
            assert!(full.split_whitespace().any(|arg| arg == *cmd));
            assert!(full.contains(&state.pi_models[model]));
            assert!(!full.contains(&state.pi_models[1 - model]));
            assert!(full.is_ascii());
            renderer.render_workbench(&mut pm, &state, 1);
        }
    }
    for invalid in ["-flag-pdx", "a;rm-pdx", "one two-pdx", "$(id)-pdx", "bad\narg-pdx", "EmbeddingGemma-2-pdx"] {
        state.pi_models[1] = invalid.into();
        assert!(state.launch_command().is_none());
    }
}

#[test]
fn observer_cache_belongs_to_its_turn_and_matches_the_snapshot() {
    let mut app = AppState::new(true, true);
    app.instances.push(InstanceState::from_beacon(BeaconInfo::default()));
    let mut renderer = Renderer::new();
    let mut pm = Pixmap::new(1280, 800).unwrap();
    let start = r#"{"type":"turn_start","turn_id":1,"client_tag":"codex","wire_surface":"responses","prompt_tokens":1234,"queued_requests":2}"#;
    let receipt = r#"{"type":"turn_receipt","turn_id":1,"client_tag":"codex","wire_surface":"responses","prompt_tokens":1234,"cached_tokens":1024,"queued_requests":2}"#;
    assert!(app.instances[0].apply_event_json(start));
    renderer.render_workbench(&mut pm, &app, 1);
    let pending = pm.clone();
    let i = &mut app.instances[0];
    assert!(!i.apply_event_json(r#"{"type":"turn_cache","turn_id":9,"cached_tokens":888}"#));
    assert!(i.active_turn.as_ref().unwrap().cached_tokens.is_none());
    assert!(i.apply_event_json(r#"{"type":"turn_cache","turn_id":1,"cached_tokens":1024}"#));
    let at = i.active_turn.as_ref().unwrap();
    assert_eq!(at.cached_tokens, Some(1024));
    assert_eq!(at.source.label(), "Codex CLI · Responses");
    assert_eq!(at.source.queued_requests, 2);
    renderer.render_workbench(&mut pm, &app, 1);
    assert!(pending.data() != pm.data());
    let i = &mut app.instances[0];
    assert!(i.apply_event_json(receipt));
    let t: TurnReceipt = serde_json::from_str(receipt).unwrap();
    assert_eq!(i.turns[0].source, t.source);
    assert_eq!(i.turns[0].cached_tokens, t.cached_tokens);
    let old: TurnReceipt = serde_json::from_str(r#"{"turn_id":2,"client_tag":"unexpected"}"#).unwrap();
    assert_eq!(old.source.client_tag, Client::Http);
    assert_eq!(old.source.wire_surface, WireSurface::ChatCompletions);
    let batch: TurnReceipt = serde_json::from_str(r#"{"turn_id":3,"client_tag":"openai-sdk","wire_surface":"embeddings"}"#).unwrap();
    assert_eq!(batch.source.label(), "OpenAI SDK · Embeddings");
    let pdxh: TurnReceipt = serde_json::from_str(r#"{"turn_id":4,"client_tag":"pdxh","wire_surface":"chat_completions"}"#).unwrap();
    assert_eq!(pdxh.source.client_tag, Client::Pdxh);
    assert_eq!(pdxh.source.label(), "PDXH · Chat");
    let mut live_app = AppState::new(true, true);
    live_app.instances.push(InstanceState::from_beacon(BeaconInfo::default()));
    assert!(live_app.instances[0].apply_event_json(
        r#"{"type":"turn_start","turn_id":5,"client_tag":"pdxh","wire_surface":"chat_completions","prompt_tokens":64}"#
    ));
    let pdxh_active = live_app.instances[0].active_turn.as_ref().unwrap();
    assert_eq!(pdxh_active.source.client_tag, Client::Pdxh);
    assert_eq!(pdxh_active.source.label(), "PDXH · Chat");
}
