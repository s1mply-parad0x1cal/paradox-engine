//! The UI only receives numeric media summaries. No image or audio bytes are needed.
use paradox_ui::render::Renderer;
use paradox_ui::state::{AppState, BeaconInfo, InstanceState, TurnReceipt};
use tiny_skia::Pixmap;

fn decoder() -> InstanceState {
    InstanceState::from_beacon(BeaconInfo {
        model_id: "Gemma-4-12B-it-idp-v2-v0.9".into(),
        max_ctx: 4096,
        ..BeaconInfo::default()
    })
}

#[test]
fn media_survives_disconnect_and_snapshot_replay() {
    let mut i = decoder();
    let start = r#"{"type":"turn_start","seq":1,"turn_id":7,"visual_tokens":64,"visual_token_budget":70,"audio_frames":3,"audio_ms":120}"#;
    let end = r#"{"type":"turn_receipt","seq":3,"turn_id":7,"visual_tokens":64,"visual_token_budget":70,"audio_frames":3,"audio_ms":120,"audio_embed_ms":0.812,"aborted":true,"completion_tokens":1,"steps":1}"#;
    assert!(i.apply_event_json(start));
    let live = i.active_turn.as_ref().unwrap();
    assert_eq!(
        live.media.summary(live.visual_tokens).unwrap(),
        "Vision 64/70  ·  Audio 3 fr  120.0 ms"
    );
    assert!(i.apply_event_json(r#"{"type":"decode_step","seq":2,"committed_text":"partial"}"#));
    assert!(i.apply_event_json(end));
    assert!(!i.apply_event_json(end));
    assert!(!i.busy && i.active_turn.is_none());
    assert_eq!(i.turns.len(), 1);
    assert!(i.turns[0].aborted);
    assert_eq!(i.turns[0].content, "partial");
    // Snapshot turns deserialize directly instead of using the SSE event handler.
    let snapshot: TurnReceipt = serde_json::from_str(end).unwrap();
    assert_eq!(snapshot.media, i.turns[0].media);
    assert_eq!(snapshot.media.audio_embed_ms, 0.812);
    assert_eq!(snapshot.media.audio_ms, 120.);
}

#[test]
fn audio_only_and_legacy_turns_are_distinct() {
    let mut i = decoder();
    assert!(i.apply_event_json(r#"{"type":"turn_receipt","turn_id":1,"audio_frames":2,"audio_ms":41.25}"#));
    assert!(i.apply_event_json(r#"{"type":"turn_receipt","turn_id":2,"visual_tokens":98}"#));
    assert_eq!(i.turns[0].media.audio_ms, 41.25);
    assert!(i.turns[0].media.summary(0).unwrap().contains("2 frames"));
    assert_eq!(i.turns[1].media.summary(98), None);
}

#[test]
fn budget_changes_hud_live_turn_and_inverted_receipt_pixels() {
    let mut app = AppState::new(true, true);
    app.instances.push(decoder());
    let mut renderer = Renderer::new();
    let mut hud = Pixmap::new(1920, 32).unwrap();
    let mut workbench = Pixmap::new(1080, 740).unwrap();
    let mut prior = None;
    for budget in [70, 140, 280, 560, 1120] {
        let turn = format!(
            r#""turn_id":1,"visual_tokens":64,"visual_token_budget":{budget},"audio_frames":2,"audio_ms":80"#
        );
        let i = &mut app.instances[0];
        *i = decoder();
        assert!(i.apply_event_json(&format!(r#"{{"type":"turn_start",{turn}}}"#)));
        renderer.render_hud(&mut hud, &app, 1);
        renderer.render_workbench(&mut workbench, &app, 1);
        let live = workbench.data().to_vec();
        assert!(app.instances[0].apply_event_json(&format!(r#"{{"type":"turn_receipt",{turn}}}"#)));
        app.toggle_turn_invert(0);
        renderer.render_workbench(&mut workbench, &app, 1);
        if let Some((h, w, r)) = prior {
            assert!(hud.data() != h);
            assert!(live != w);
            assert!(workbench.data() != r);
        }
        prior = Some((hud.data().to_vec(), live, workbench.data().to_vec()));
    }
}
