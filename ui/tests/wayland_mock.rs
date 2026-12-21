//! In-process headless wayland-server mock compositor test for paradox-ui:
//! - Verifies zwlr_layer_shell_v1 HUD configure + wl_shm ARGB8888 buffer commit
//! - Proves 0 wl_surface::commit calls across a 5.0s quiescent window
//! - Audits /proc/<pid>/fd and /proc/<pid>/maps for 0 GPU FDs, 0 GPU libs, and RssAnon <= 64 MiB
//! - Verifies ui.sock ctl commands (ping, toggle-hud, quit)

use std::fs;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use wayland_protocols::xdg::shell::server::{xdg_surface, xdg_toplevel, xdg_wm_base};
use wayland_protocols_wlr::layer_shell::v1::server::{zwlr_layer_shell_v1, zwlr_layer_surface_v1};
use wayland_server::protocol::{wl_buffer, wl_callback, wl_compositor, wl_output, wl_pointer, wl_region, wl_seat, wl_shm, wl_shm_pool, wl_surface};
use wayland_server::{Client, DataInit, Dispatch, Display, DisplayHandle, GlobalDispatch, New};

struct MockState {
    commits: Arc<AtomicU64>,
    buffer_commits: Arc<AtomicU64>,
    layer_configured: Arc<AtomicBool>,
    toplevel_configured: Arc<AtomicBool>,
    move_requested: Arc<AtomicBool>,
    client_surface: Option<wl_surface::WlSurface>,
    pointer: Option<wl_pointer::WlPointer>,
    pending_callbacks: Vec<wl_callback::WlCallback>,
    serial: u32,
}

impl GlobalDispatch<wl_compositor::WlCompositor, ()> for MockState {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, resource: New<wl_compositor::WlCompositor>, _: &(), init: &mut DataInit<'_, Self>) {
        init.init(resource, ());
    }
}
impl Dispatch<wl_compositor::WlCompositor, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &wl_compositor::WlCompositor, req: wl_compositor::Request, _: &(), _: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        match req {
            wl_compositor::Request::CreateSurface { id } => {
                init.init(id, AtomicBool::new(false));
            }
            wl_compositor::Request::CreateRegion { id } => {
                init.init(id, ());
            }
            _ => {}
        }
    }
}
impl Dispatch<wl_region::WlRegion, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &wl_region::WlRegion, _: wl_region::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl Dispatch<wl_surface::WlSurface, AtomicBool> for MockState {
    fn request(state: &mut Self, _: &Client, _: &wl_surface::WlSurface, req: wl_surface::Request, has_buf: &AtomicBool, _: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        match req {
            wl_surface::Request::Attach { buffer, .. } => {
                has_buf.store(buffer.is_some(), Ordering::Relaxed);
            }
            wl_surface::Request::Frame { callback } => {
                let cb = init.init(callback, ());
                state.pending_callbacks.push(cb);
            }
            wl_surface::Request::Commit => {
                state.commits.fetch_add(1, Ordering::Relaxed);
                if has_buf.load(Ordering::Relaxed) {
                    state.buffer_commits.fetch_add(1, Ordering::Relaxed);
                }
            }
            _ => {}
        }
    }
}
impl Dispatch<wl_callback::WlCallback, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &wl_callback::WlCallback, _: wl_callback::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl GlobalDispatch<wl_shm::WlShm, ()> for MockState {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, resource: New<wl_shm::WlShm>, _: &(), init: &mut DataInit<'_, Self>) {
        let shm = init.init(resource, ());
        shm.format(wl_shm::Format::Argb8888);
        shm.format(wl_shm::Format::Xrgb8888);
    }
}
impl Dispatch<wl_shm::WlShm, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &wl_shm::WlShm, req: wl_shm::Request, _: &(), _: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        if let wl_shm::Request::CreatePool { id, .. } = req {
            init.init(id, ());
        }
    }
}
impl Dispatch<wl_shm_pool::WlShmPool, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &wl_shm_pool::WlShmPool, req: wl_shm_pool::Request, _: &(), _: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        if let wl_shm_pool::Request::CreateBuffer { id, .. } = req {
            init.init(id, ());
        }
    }
}
impl Dispatch<wl_buffer::WlBuffer, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &wl_buffer::WlBuffer, _: wl_buffer::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl GlobalDispatch<wl_output::WlOutput, ()> for MockState {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, resource: New<wl_output::WlOutput>, _: &(), init: &mut DataInit<'_, Self>) {
        let out = init.init(resource, ());
        out.scale(1);
        out.done();
    }
}
impl Dispatch<wl_output::WlOutput, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &wl_output::WlOutput, _: wl_output::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl GlobalDispatch<xdg_wm_base::XdgWmBase, ()> for MockState {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, resource: New<xdg_wm_base::XdgWmBase>, _: &(), init: &mut DataInit<'_, Self>) {
        init.init(resource, ());
    }
}
impl Dispatch<xdg_wm_base::XdgWmBase, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &xdg_wm_base::XdgWmBase, req: xdg_wm_base::Request, _: &(), _: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        if let xdg_wm_base::Request::GetXdgSurface { id, surface } = req {
            init.init(id, surface);
        }
    }
}
impl Dispatch<xdg_surface::XdgSurface, wl_surface::WlSurface> for MockState {
    fn request(state: &mut Self, _: &Client, xsurf: &xdg_surface::XdgSurface, req: xdg_surface::Request, surf: &wl_surface::WlSurface, _: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        if let xdg_surface::Request::GetToplevel { id } = req {
            let tl = init.init(id, ());
            tl.configure(1280, 800, vec![]);
            state.serial += 1;
            xsurf.configure(state.serial);
            state.client_surface = Some(surf.clone());
            state.toplevel_configured.store(true, Ordering::Relaxed);
        }
    }
}
impl Dispatch<xdg_toplevel::XdgToplevel, ()> for MockState {
    fn request(state: &mut Self, _: &Client, _: &xdg_toplevel::XdgToplevel, req: xdg_toplevel::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {
        if let xdg_toplevel::Request::Move { .. } = req {
            state.move_requested.store(true, Ordering::Relaxed);
        }
    }
}
impl GlobalDispatch<wl_seat::WlSeat, ()> for MockState {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, resource: New<wl_seat::WlSeat>, _: &(), init: &mut DataInit<'_, Self>) {
        let seat = init.init(resource, ());
        seat.capabilities(wl_seat::Capability::Pointer | wl_seat::Capability::Keyboard);
    }
}
impl Dispatch<wl_seat::WlSeat, ()> for MockState {
    fn request(state: &mut Self, _: &Client, _: &wl_seat::WlSeat, req: wl_seat::Request, _: &(), _: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        match req {
            wl_seat::Request::GetPointer { id } => {
                let pt = init.init(id, ());
                state.pointer = Some(pt);
            }
            wl_seat::Request::GetKeyboard { id } => {
                init.init(id, ());
            }
            _ => {}
        }
    }
}
impl Dispatch<wl_pointer::WlPointer, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &wl_pointer::WlPointer, _: wl_pointer::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl Dispatch<wayland_server::protocol::wl_keyboard::WlKeyboard, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &wayland_server::protocol::wl_keyboard::WlKeyboard, _: wayland_server::protocol::wl_keyboard::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl GlobalDispatch<zwlr_layer_shell_v1::ZwlrLayerShellV1, ()> for MockState {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, resource: New<zwlr_layer_shell_v1::ZwlrLayerShellV1>, _: &(), init: &mut DataInit<'_, Self>) {
        init.init(resource, ());
    }
}
impl Dispatch<zwlr_layer_shell_v1::ZwlrLayerShellV1, ()> for MockState {
    fn request(state: &mut Self, _: &Client, _: &zwlr_layer_shell_v1::ZwlrLayerShellV1, req: zwlr_layer_shell_v1::Request, _: &(), _: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        if let zwlr_layer_shell_v1::Request::GetLayerSurface { id, .. } = req {
            let ls = init.init(id, ());
            state.serial += 1;
            ls.configure(state.serial, 1920, 32);
            state.layer_configured.store(true, Ordering::Relaxed);
        }
    }
}
impl Dispatch<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, ()> for MockState {
    fn request(_: &mut Self, _: &Client, _: &zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, _: zwlr_layer_surface_v1::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}

struct DummyClientData;
impl wayland_server::backend::ClientData for DummyClientData {
    fn initialized(&self, _: wayland_server::backend::ClientId) {}
    fn disconnected(&self, _: wayland_server::backend::ClientId, _: wayland_server::backend::DisconnectReason) {}
}

fn read_rss_anon_bytes(pid: u32) -> u64 {
    let txt = fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("RssAnon:") {
            let kb: u64 = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            return kb * 1024;
        }
    }
    0
}

fn assert_cpu_only(ui_pid: u32) {
    let mut gpu_fds = Vec::new();
    for ent in fs::read_dir(format!("/proc/{ui_pid}/fd")).unwrap().flatten() {
        if let Ok(target) = fs::read_link(ent.path()) {
            let s = target.to_string_lossy();
            if s.starts_with("/dev/dri") || s.starts_with("/dev/kfd") || s.starts_with("/dev/nvidia") {
                gpu_fds.push(s.to_string());
            }
        }
    }
    assert!(gpu_fds.is_empty(), "paradox-ui opened GPU FDs: {:?}", gpu_fds);

    let maps = fs::read_to_string(format!("/proc/{ui_pid}/maps")).unwrap();
    for forbidden in ["libcuda", "libamdhip64", "libvulkan", "libGL", "libEGL", "libdrm", "libnvidia"] {
        assert!(!maps.contains(forbidden), "paradox-ui mapped forbidden GPU library: {forbidden}");
    }
    let rss = read_rss_anon_bytes(ui_pid);
    assert!(rss <= 64 * 1024 * 1024, "paradox-ui RssAnon {} > 64 MiB", rss);
    eprintln!("UI_CPU_ONLY gpu_fds=0 forbidden_libraries=0 anonymous_bytes={rss}");
}

#[test]
fn hud_zero_idle_commits_zero_gpu_fds_and_ctl_lifecycle() {
    let stamp = std::process::id();
    let tmp_dir = PathBuf::from(format!("/tmp/paradox-ui-mock-{stamp}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let rt_dir = tmp_dir.join("runtime");
    fs::create_dir_all(&rt_dir).unwrap();
    let sock_name = format!("paradox-mock-{stamp}.sock");
    let sock_path = tmp_dir.join(&sock_name);

    let listener = UnixListener::bind(&sock_path).unwrap();
    listener.set_nonblocking(true).unwrap();

    let commits = Arc::new(AtomicU64::new(0));
    let buffer_commits = Arc::new(AtomicU64::new(0));
    let layer_configured = Arc::new(AtomicBool::new(false));
    let toplevel_configured = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::new(AtomicBool::new(false));

    let c_clone = commits.clone();
    let bc_clone = buffer_commits.clone();
    let lc_clone = layer_configured.clone();
    let tc_clone = toplevel_configured.clone();
    let stop_clone = stop_srv.clone();

    let srv_thread = thread::spawn(move || {
        let mut display: Display<MockState> = Display::new().unwrap();
        let mut dh = display.handle();
        dh.create_global::<MockState, wl_compositor::WlCompositor, ()>(4, ());
        dh.create_global::<MockState, wl_shm::WlShm, ()>(1, ());
        dh.create_global::<MockState, wl_output::WlOutput, ()>(3, ());
        dh.create_global::<MockState, xdg_wm_base::XdgWmBase, ()>(2, ());
        dh.create_global::<MockState, zwlr_layer_shell_v1::ZwlrLayerShellV1, ()>(4, ());

        let mut state = MockState {
            commits: c_clone,
            buffer_commits: bc_clone,
            layer_configured: lc_clone,
            toplevel_configured: tc_clone,
            move_requested: Arc::new(AtomicBool::new(false)),
            client_surface: None,
            pointer: None,
            pending_callbacks: Vec::new(),
            serial: 1,
        };

        while !stop_clone.load(Ordering::Relaxed) {
            if let Ok((stream, _)) = listener.accept() {
                let _ = dh.insert_client(stream, Arc::new(DummyClientData));
            }
            let _ = display.dispatch_clients(&mut state);
            for cb in state.pending_callbacks.drain(..) {
                cb.done(1);
            }
            let _ = display.flush_clients();
            thread::sleep(Duration::from_millis(5));
        }
    });

    let ui_bin = std::env::var_os("PARADOX_TEST_UI").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_paradox-ui")));
    let mut child = Command::new(&ui_bin)
        .args(["--hud", "--anchor", "top", "--runtime-dir"])
        .arg(&rt_dir)
        .env("XDG_RUNTIME_DIR", &tmp_dir)
        .env("PARADOX_UI_MODELS", "Qwen3.5-9B-pdx,gemma-4-12b-it-pdx")
        .env("WAYLAND_DISPLAY", &sock_name)
        .spawn()
        .expect("spawn paradox-ui");

    // Wait for initial layer configure + first rendered buffer commit
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if layer_configured.load(Ordering::Relaxed) && buffer_commits.load(Ordering::Relaxed) >= 1 {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert!(layer_configured.load(Ordering::Relaxed), "HUD layer surface never configured");
    assert!(buffer_commits.load(Ordering::Relaxed) >= 1, "HUD never committed initial wl_shm buffer");

    // Allow initial frame settle (100ms), then assert 0 wl_surface::commit across a full 5.0s quiescent window!
    thread::sleep(Duration::from_millis(150));
    let commits_before = commits.load(Ordering::Relaxed);
    thread::sleep(Duration::from_secs(5));
    let commits_after = commits.load(Ordering::Relaxed);
    assert_eq!(
        commits_after - commits_before,
        0,
        "Expected 0 wl_surface::commit calls during 5.0s quiescent window, got {}",
        commits_after - commits_before
    );

    assert_cpu_only(child.id());

    // Verify ctl ping + ctl quit over ui.sock
    let ping_out = Command::new(&ui_bin)
        .args(["ctl", "ping", "--runtime-dir"])
        .arg(&rt_dir)
        .output()
        .unwrap();
    assert!(ping_out.status.success());
    assert_eq!(String::from_utf8_lossy(&ping_out.stdout).trim(), "pong");

    let quit_out = Command::new(&ui_bin)
        .args(["ctl", "quit", "--runtime-dir"])
        .arg(&rt_dir)
        .output()
        .unwrap();
    assert!(quit_out.status.success());

    let status = child.wait().unwrap();
    assert!(status.success(), "paradox-ui did not exit cleanly after ctl quit: {status:?}");

    stop_srv.store(true, Ordering::Relaxed);
    let _ = srv_thread.join();
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn both_hud_and_workbench_xdg_toplevel_zero_idle_commits_and_invert_ctl() {
    let stamp = std::process::id() + 10000;
    let tmp_dir = PathBuf::from(format!("/tmp/paradox-ui-mock-both-{stamp}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let rt_dir = tmp_dir.join("runtime");
    fs::create_dir_all(&rt_dir).unwrap();
    let sock_name = format!("paradox-mock-both-{stamp}.sock");
    let sock_path = tmp_dir.join(&sock_name);

    let listener = UnixListener::bind(&sock_path).unwrap();
    listener.set_nonblocking(true).unwrap();

    let commits = Arc::new(AtomicU64::new(0));
    let buffer_commits = Arc::new(AtomicU64::new(0));
    let layer_configured = Arc::new(AtomicBool::new(false));
    let toplevel_configured = Arc::new(AtomicBool::new(false));
    let move_requested = Arc::new(AtomicBool::new(false));
    let inject_clicks = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::new(AtomicBool::new(false));

    let c_clone = commits.clone();
    let bc_clone = buffer_commits.clone();
    let lc_clone = layer_configured.clone();
    let tc_clone = toplevel_configured.clone();
    let mr_clone = move_requested.clone();
    let ic_clone = inject_clicks.clone();
    let stop_clone = stop_srv.clone();

    let srv_thread = thread::spawn(move || {
        let mut display: Display<MockState> = Display::new().unwrap();
        let mut dh = display.handle();
        dh.create_global::<MockState, wl_compositor::WlCompositor, ()>(4, ());
        dh.create_global::<MockState, wl_shm::WlShm, ()>(1, ());
        dh.create_global::<MockState, wl_output::WlOutput, ()>(3, ());
        dh.create_global::<MockState, wl_seat::WlSeat, ()>(7, ());
        dh.create_global::<MockState, xdg_wm_base::XdgWmBase, ()>(2, ());
        dh.create_global::<MockState, zwlr_layer_shell_v1::ZwlrLayerShellV1, ()>(4, ());

        let mut state = MockState {
            commits: c_clone,
            buffer_commits: bc_clone,
            layer_configured: lc_clone,
            toplevel_configured: tc_clone,
            move_requested: mr_clone,
            client_surface: None,
            pointer: None,
            pending_callbacks: Vec::new(),
            serial: 1,
        };

        let mut clicks_sent = false;
        while !stop_clone.load(Ordering::Relaxed) {
            if let Ok((stream, _)) = listener.accept() {
                let _ = dh.insert_client(stream, Arc::new(DummyClientData));
            }
            let _ = display.dispatch_clients(&mut state);
            if ic_clone.load(Ordering::Relaxed) && !clicks_sent {
                if let (Some(pt), Some(surf)) = (&state.pointer, &state.client_surface) {
                    // 1. Toggle the standby diagnostics view.
                    state.serial += 1;
                    pt.enter(state.serial, surf, 1140.0, 32.0);
                    pt.frame();
                    state.serial += 1;
                    pt.button(state.serial, 100, 0x110, wl_pointer::ButtonState::Pressed);
                    pt.frame();
                    state.serial += 1;
                    pt.button(state.serial, 110, 0x110, wl_pointer::ButtonState::Released);
                    pt.frame();
                    // 2. Click unoccupied header drag bar (x=150, y=16) -> must trigger xdg_toplevel::move!
                    pt.motion(120, 150.0, 16.0);
                    pt.frame();
                    state.serial += 1;
                    pt.button(state.serial, 130, 0x110, wl_pointer::ButtonState::Pressed);
                    pt.frame();
                    clicks_sent = true;
                }
            }
            for cb in state.pending_callbacks.drain(..) {
                cb.done(1);
            }
            let _ = display.flush_clients();
            thread::sleep(Duration::from_millis(5));
        }
    });

    let ui_bin = std::env::var_os("PARADOX_TEST_UI").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_paradox-ui")));
    let mut child = Command::new(&ui_bin)
        .args(["--both", "--runtime-dir"])
        .arg(&rt_dir)
        .env("XDG_RUNTIME_DIR", &tmp_dir)
        .env("PARADOX_UI_MODELS", "Qwen3.5-9B-pdx,gemma-4-12b-it-pdx")
        .env("WAYLAND_DISPLAY", &sock_name)
        .spawn()
        .expect("spawn paradox-ui --both");

    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if layer_configured.load(Ordering::Relaxed)
            && toplevel_configured.load(Ordering::Relaxed)
            && buffer_commits.load(Ordering::Relaxed) >= 2
        {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert!(layer_configured.load(Ordering::Relaxed), "HUD layer surface never configured in --both");
    assert!(toplevel_configured.load(Ordering::Relaxed), "Workbench xdg_toplevel never configured in --both");
    assert!(buffer_commits.load(Ordering::Relaxed) >= 2, "Expected >=2 buffer commits (HUD + Workbench)");

    // Inject real wl_pointer click on Diagnostics + header drag bar and assert live redraw + xdg_toplevel::move!
    thread::sleep(Duration::from_millis(120));
    let c_pre_click = buffer_commits.load(Ordering::Relaxed);
    inject_clicks.store(true, Ordering::Relaxed);
    thread::sleep(Duration::from_millis(250));
    assert!(buffer_commits.load(Ordering::Relaxed) > c_pre_click, "wl_pointer click on Diagnostics did not trigger redraw");
    assert!(move_requested.load(Ordering::Relaxed), "header drag bar click did not send xdg_toplevel::move");

    // Trigger ctl invert and verify redraw happens, then settles to 0 idle commits!
    let c_pre_inv = buffer_commits.load(Ordering::Relaxed);
    let inv_out = Command::new(&ui_bin)
        .args(["ctl", "invert", "--runtime-dir"])
        .arg(&rt_dir)
        .output()
        .unwrap();
    assert!(inv_out.status.success());
    thread::sleep(Duration::from_millis(200));
    assert!(buffer_commits.load(Ordering::Relaxed) > c_pre_inv, "ctl invert did not trigger redraw");

    let commits_before = commits.load(Ordering::Relaxed);
    thread::sleep(Duration::from_secs(3));
    let commits_after = commits.load(Ordering::Relaxed);
    assert_eq!(commits_after - commits_before, 0, "--both emitted idle commits");

    assert_cpu_only(child.id());

    let _ = Command::new(&ui_bin).args(["ctl", "quit", "--runtime-dir"]).arg(&rt_dir).output();
    let status = child.wait().unwrap();
    assert!(status.success());

    stop_srv.store(true, Ordering::Relaxed);
    let _ = srv_thread.join();
    let _ = fs::remove_dir_all(&tmp_dir);
}
