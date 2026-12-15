//! Minimal headless wayland-server mock compositor for automated V7-P1/V7-P2 offscreen verification.
//! Usage: mock_compositor <socket_path> <stats_json_out>

use std::fs;
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use wayland_protocols::xdg::shell::server::{xdg_surface, xdg_toplevel, xdg_wm_base};
use wayland_protocols_wlr::layer_shell::v1::server::{zwlr_layer_shell_v1, zwlr_layer_surface_v1};
use wayland_server::protocol::{
    wl_buffer, wl_callback, wl_compositor, wl_output, wl_region, wl_shm, wl_shm_pool, wl_surface,
};
use wayland_server::{Client, DataInit, Dispatch, Display, DisplayHandle, GlobalDispatch, New};

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn on_sig(_: libc::c_int) {
    STOP.store(true, Ordering::Release);
}

struct State {
    commits: Arc<AtomicU64>,
    buffer_commits: Arc<AtomicU64>,
    layer_configured: Arc<AtomicBool>,
    toplevel_configured: Arc<AtomicBool>,
    pending_cbs: Vec<wl_callback::WlCallback>,
    serial: u32,
}

impl GlobalDispatch<wl_compositor::WlCompositor, ()> for State {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, r: New<wl_compositor::WlCompositor>, _: &(), i: &mut DataInit<'_, Self>) {
        i.init(r, ());
    }
}
impl Dispatch<wl_compositor::WlCompositor, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &wl_compositor::WlCompositor, req: wl_compositor::Request, _: &(), _: &DisplayHandle, i: &mut DataInit<'_, Self>) {
        match req {
            wl_compositor::Request::CreateSurface { id } => { i.init(id, AtomicBool::new(false)); }
            wl_compositor::Request::CreateRegion { id } => { i.init(id, ()); }
            _ => {}
        }
    }
}
impl Dispatch<wl_region::WlRegion, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &wl_region::WlRegion, _: wl_region::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl Dispatch<wl_surface::WlSurface, AtomicBool> for State {
    fn request(s: &mut Self, _: &Client, _: &wl_surface::WlSurface, req: wl_surface::Request, has_buf: &AtomicBool, _: &DisplayHandle, i: &mut DataInit<'_, Self>) {
        match req {
            wl_surface::Request::Attach { buffer, .. } => { has_buf.store(buffer.is_some(), Ordering::Relaxed); }
            wl_surface::Request::Frame { callback } => { s.pending_cbs.push(i.init(callback, ())); }
            wl_surface::Request::Commit => {
                s.commits.fetch_add(1, Ordering::Relaxed);
                if has_buf.load(Ordering::Relaxed) {
                    s.buffer_commits.fetch_add(1, Ordering::Relaxed);
                }
            }
            _ => {}
        }
    }
}
impl Dispatch<wl_callback::WlCallback, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &wl_callback::WlCallback, _: wl_callback::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl GlobalDispatch<wl_shm::WlShm, ()> for State {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, r: New<wl_shm::WlShm>, _: &(), i: &mut DataInit<'_, Self>) {
        let shm = i.init(r, ());
        shm.format(wl_shm::Format::Argb8888);
        shm.format(wl_shm::Format::Xrgb8888);
    }
}
impl Dispatch<wl_shm::WlShm, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &wl_shm::WlShm, req: wl_shm::Request, _: &(), _: &DisplayHandle, i: &mut DataInit<'_, Self>) {
        if let wl_shm::Request::CreatePool { id, .. } = req { i.init(id, ()); }
    }
}
impl Dispatch<wl_shm_pool::WlShmPool, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &wl_shm_pool::WlShmPool, req: wl_shm_pool::Request, _: &(), _: &DisplayHandle, i: &mut DataInit<'_, Self>) {
        if let wl_shm_pool::Request::CreateBuffer { id, .. } = req { i.init(id, ()); }
    }
}
impl Dispatch<wl_buffer::WlBuffer, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &wl_buffer::WlBuffer, _: wl_buffer::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl GlobalDispatch<wl_output::WlOutput, ()> for State {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, r: New<wl_output::WlOutput>, _: &(), i: &mut DataInit<'_, Self>) {
        let out = i.init(r, ());
        out.scale(1);
        out.done();
    }
}
impl Dispatch<wl_output::WlOutput, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &wl_output::WlOutput, _: wl_output::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl GlobalDispatch<xdg_wm_base::XdgWmBase, ()> for State {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, r: New<xdg_wm_base::XdgWmBase>, _: &(), i: &mut DataInit<'_, Self>) {
        i.init(r, ());
    }
}
impl Dispatch<xdg_wm_base::XdgWmBase, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &xdg_wm_base::XdgWmBase, req: xdg_wm_base::Request, _: &(), _: &DisplayHandle, i: &mut DataInit<'_, Self>) {
        if let xdg_wm_base::Request::GetXdgSurface { id, .. } = req { i.init(id, ()); }
    }
}
impl Dispatch<xdg_surface::XdgSurface, ()> for State {
    fn request(s: &mut Self, _: &Client, xs: &xdg_surface::XdgSurface, req: xdg_surface::Request, _: &(), _: &DisplayHandle, i: &mut DataInit<'_, Self>) {
        if let xdg_surface::Request::GetToplevel { id } = req {
            let tl = i.init(id, ());
            tl.configure(1280, 800, vec![]);
            s.serial += 1;
            xs.configure(s.serial);
            s.toplevel_configured.store(true, Ordering::Relaxed);
        }
    }
}
impl Dispatch<xdg_toplevel::XdgToplevel, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &xdg_toplevel::XdgToplevel, _: xdg_toplevel::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}
impl GlobalDispatch<zwlr_layer_shell_v1::ZwlrLayerShellV1, ()> for State {
    fn bind(_: &mut Self, _: &DisplayHandle, _: &Client, r: New<zwlr_layer_shell_v1::ZwlrLayerShellV1>, _: &(), i: &mut DataInit<'_, Self>) {
        i.init(r, ());
    }
}
impl Dispatch<zwlr_layer_shell_v1::ZwlrLayerShellV1, ()> for State {
    fn request(s: &mut Self, _: &Client, _: &zwlr_layer_shell_v1::ZwlrLayerShellV1, req: zwlr_layer_shell_v1::Request, _: &(), _: &DisplayHandle, i: &mut DataInit<'_, Self>) {
        if let zwlr_layer_shell_v1::Request::GetLayerSurface { id, .. } = req {
            let ls = i.init(id, ());
            s.serial += 1;
            ls.configure(s.serial, 1920, 32);
            s.layer_configured.store(true, Ordering::Relaxed);
        }
    }
}
impl Dispatch<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, ()> for State {
    fn request(_: &mut Self, _: &Client, _: &zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, _: zwlr_layer_surface_v1::Request, _: &(), _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
}

struct DummyClient;
impl wayland_server::backend::ClientData for DummyClient {
    fn initialized(&self, _: wayland_server::backend::ClientId) {}
    fn disconnected(&self, _: wayland_server::backend::ClientId, _: wayland_server::backend::DisconnectReason) {}
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: mock_compositor <socket_path> <stats_json_out>");
        std::process::exit(2);
    }
    let sock_path = PathBuf::from(&args[0]);
    let stats_path = PathBuf::from(&args[1]);
    let _ = fs::remove_file(&sock_path);

    unsafe {
        libc::signal(libc::SIGTERM, on_sig as *const () as usize);
        libc::signal(libc::SIGINT, on_sig as *const () as usize);
    }

    let listener = UnixListener::bind(&sock_path).expect("bind mock socket");
    listener.set_nonblocking(true).unwrap();

    let mut display: Display<State> = Display::new().unwrap();
    let mut dh = display.handle();
    dh.create_global::<State, wl_compositor::WlCompositor, ()>(4, ());
    dh.create_global::<State, wl_shm::WlShm, ()>(1, ());
    dh.create_global::<State, wl_output::WlOutput, ()>(3, ());
    dh.create_global::<State, xdg_wm_base::XdgWmBase, ()>(2, ());
    dh.create_global::<State, zwlr_layer_shell_v1::ZwlrLayerShellV1, ()>(4, ());

    let mut state = State {
        commits: Arc::new(AtomicU64::new(0)),
        buffer_commits: Arc::new(AtomicU64::new(0)),
        layer_configured: Arc::new(AtomicBool::new(false)),
        toplevel_configured: Arc::new(AtomicBool::new(false)),
        pending_cbs: Vec::new(),
        serial: 1,
    };

    let mut tick = 0u64;
    while !STOP.load(Ordering::Acquire) {
        if let Ok((stream, _)) = listener.accept() {
            let _ = dh.insert_client(stream, Arc::new(DummyClient));
        }
        let _ = display.dispatch_clients(&mut state);
        for cb in state.pending_cbs.drain(..) {
            cb.done(1);
        }
        let _ = display.flush_clients();
        tick += 1;
        if tick % 20 == 0 {
            let js = format!(
                "{{\"commits\":{},\"buffer_commits\":{},\"layer_configured\":{},\"toplevel_configured\":{}}}\n",
                state.commits.load(Ordering::Relaxed),
                state.buffer_commits.load(Ordering::Relaxed),
                state.layer_configured.load(Ordering::Relaxed),
                state.toplevel_configured.load(Ordering::Relaxed),
            );
            let tmp = stats_path.with_extension("tmp");
            if fs::write(&tmp, &js).is_ok() {
                let _ = fs::rename(&tmp, &stats_path);
            }
        }
        thread::sleep(Duration::from_millis(5));
    }
    let js = format!(
        "{{\"commits\":{},\"buffer_commits\":{},\"layer_configured\":{},\"toplevel_configured\":{}}}\n",
        state.commits.load(Ordering::Relaxed),
        state.buffer_commits.load(Ordering::Relaxed),
        state.layer_configured.load(Ordering::Relaxed),
        state.toplevel_configured.load(Ordering::Relaxed),
    );
    let _ = fs::write(&stats_path, &js);
    let _ = fs::remove_file(&sock_path);
}
