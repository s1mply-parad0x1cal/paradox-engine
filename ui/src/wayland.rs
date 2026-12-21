//! Pure-CPU wl_shm Wayland client (smithay-client-toolkit 0.19 + calloop).
//! Strict zero-VRAM contract: zero GPU FDs, zero GPU libraries, zero idle wl_surface::commit calls.

use crate::render::{copy_pixmap_to_wl_shm_argb8888, Action, HitTargets, Renderer};
use crate::state::AppState;
use crate::tap::TapManager;
use crate::theme::HUD_HEIGHT_PX;
use smithay_client_toolkit::compositor::{CompositorHandler, CompositorState};
use smithay_client_toolkit::data_device_manager::data_device::DataDeviceHandler;
use smithay_client_toolkit::data_device_manager::data_offer::DataOfferHandler;
use smithay_client_toolkit::data_device_manager::data_source::DataSourceHandler;
use smithay_client_toolkit::data_device_manager::{
    DataDeviceManagerState, WritePipe, data_device::DataDevice, data_source::CopyPasteSource,
};
use smithay_client_toolkit::delegate_compositor;
use smithay_client_toolkit::delegate_data_device;
use smithay_client_toolkit::delegate_keyboard;
use smithay_client_toolkit::delegate_layer;
use smithay_client_toolkit::delegate_output;
use smithay_client_toolkit::delegate_pointer;
use smithay_client_toolkit::delegate_registry;
use smithay_client_toolkit::delegate_seat;
use smithay_client_toolkit::delegate_shm;
use smithay_client_toolkit::delegate_xdg_shell;
use smithay_client_toolkit::delegate_xdg_window;
use smithay_client_toolkit::output::{OutputHandler, OutputState};
use smithay_client_toolkit::reexports::calloop::timer::{TimeoutAction, Timer};
use smithay_client_toolkit::reexports::calloop::EventLoop;
use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::{
    wl_keyboard, wl_output, wl_pointer, wl_seat, wl_shm, wl_surface,
};
use smithay_client_toolkit::reexports::client::{Connection, QueueHandle};
use smithay_client_toolkit::registry::{ProvidesRegistryState, RegistryState};
use smithay_client_toolkit::registry_handlers;
use smithay_client_toolkit::seat::keyboard::{KeyEvent, KeyboardHandler, Keysym, Modifiers};
use smithay_client_toolkit::seat::pointer::{PointerEvent, PointerEventKind, PointerHandler, BTN_LEFT};
use smithay_client_toolkit::seat::{Capability, SeatHandler, SeatState};
use smithay_client_toolkit::shell::wlr_layer::{
    Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface, LayerSurfaceConfigure,
};
use smithay_client_toolkit::shell::xdg::window::{Window, WindowConfigure, WindowDecorations, WindowHandler};
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shm::slot::SlotPool;
use smithay_client_toolkit::shm::{Shm, ShmHandler};
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tiny_skia::Pixmap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudAnchor {
    Top,
    Bottom,
}

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub show_hud: bool,
    pub show_client: bool,
    pub hud_anchor: HudAnchor,
    pub runtime_dir: PathBuf,
}

struct HudSurface {
    layer: Option<LayerSurface>,
    fallback_window: Option<Window>,
    pool: SlotPool,
    width: u32,
    height: u32,
    scale: i32,
    configured: bool,
    frame_pending: bool,
    last_commit: Instant,
}

impl HudSurface {
    fn wl_surface(&self) -> Option<&wl_surface::WlSurface> {
        if let Some(l) = &self.layer {
            Some(l.wl_surface())
        } else {
            self.fallback_window.as_ref().map(|w| w.wl_surface())
        }
    }
}

struct ClientSurface {
    window: Window,
    pool: SlotPool,
    width: u32,
    height: u32,
    scale: i32,
    configured: bool,
    frame_pending: bool,
    last_commit: Instant,
    hits: HitTargets,
}

struct WaylandApp {
    registry_state: RegistryState,
    seat_state: SeatState,
    output_state: OutputState,
    compositor_state: CompositorState,
    shm: Shm,
    xdg_shell: XdgShell,
    layer_shell: Option<LayerShell>,

    hud_anchor: HudAnchor,
    hud: Option<HudSurface>,
    client: Option<ClientSurface>,

    seat: Option<wl_seat::WlSeat>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    pointer: Option<wl_pointer::WlPointer>,
    modifiers: Modifiers,
    clipboard_text: String,
    clipboard: Option<DataDeviceManagerState>,
    selection: Option<(DataDevice, CopyPasteSource, String)>,

    state: AppState,
    tap: TapManager,
    renderer: Renderer,
}

impl WaylandApp {
    fn create_hud(&mut self, qh: &QueueHandle<Self>) {
        if self.hud.is_some() {
            return;
        }
        let surface = self.compositor_state.create_surface(qh);
        let init_w = 1920u32;
        let init_h = HUD_HEIGHT_PX;
        let Ok(pool) = SlotPool::new((init_w * init_h * 4 * 2) as usize, &self.shm) else {
            return;
        };

        if let Some(ls) = &self.layer_shell {
            let layer = ls.create_layer_surface(qh, surface, Layer::Top, Some("paradox-hud"), None);
            let anchor = match self.hud_anchor {
                HudAnchor::Top => Anchor::TOP | Anchor::LEFT | Anchor::RIGHT,
                HudAnchor::Bottom => Anchor::BOTTOM | Anchor::LEFT | Anchor::RIGHT,
            };
            layer.set_anchor(anchor);
            layer.set_size(0, init_h);
            layer.set_exclusive_zone(init_h as i32);
            layer.set_keyboard_interactivity(KeyboardInteractivity::None);
            layer.commit();
            self.state.hud_mode_label = match self.hud_anchor {
                HudAnchor::Top => "HUD: LAYER-SHELL TOP 32px".to_string(),
                HudAnchor::Bottom => "HUD: LAYER-SHELL BOTTOM 32px".to_string(),
            };
            self.hud = Some(HudSurface {
                layer: Some(layer),
                fallback_window: None,
                pool,
                width: init_w,
                height: init_h,
                scale: 1,
                configured: false,
                frame_pending: false,
                last_commit: Instant::now(),
            });
        } else {
            // Graceful fallback to compact xdg_toplevel strip if compositor lacks zwlr_layer_shell_v1
            let win = self.xdg_shell.create_window(surface, WindowDecorations::RequestServer, qh);
            win.set_title("Paradox Aperture HUD");
            win.set_app_id("paradox-ui-hud");
            win.set_min_size(Some((640, init_h)));
            win.set_max_size(Some((4096, init_h)));
            win.commit();
            self.state.hud_mode_label = "HUD: XDG FALLBACK STRIP".to_string();
            self.hud = Some(HudSurface {
                layer: None,
                fallback_window: Some(win),
                pool,
                width: init_w,
                height: init_h,
                scale: 1,
                configured: false,
                frame_pending: false,
                last_commit: Instant::now(),
            });
        }
    }

    fn destroy_hud(&mut self) {
        self.hud = None;
        self.state.hud_mode_label = "HUD: HIDDEN".to_string();
    }

    fn create_client(&mut self, qh: &QueueHandle<Self>) {
        if self.client.is_some() {
            return;
        }
        let surface = self.compositor_state.create_surface(qh);
        let init_w = 1280u32;
        let init_h = 800u32;
        let Ok(pool) = SlotPool::new((init_w * init_h * 4 * 2) as usize, &self.shm) else {
            return;
        };
        // Request server-side decorations (native draggable/resizable/closable titlebar on KWin)
        // The workbench header also supports interactive window drag.
        let win = self.xdg_shell.create_window(surface, WindowDecorations::RequestServer, qh);
        win.set_title("Paradox Workbench");
        win.set_app_id("paradox-ui");
        win.set_min_size(Some((640, 420)));
        win.commit();
        self.client = Some(ClientSurface {
            window: win,
            pool,
            width: init_w,
            height: init_h,
            scale: 1,
            configured: false,
            frame_pending: false,
            last_commit: Instant::now(),
            hits: HitTargets::default(),
        });
    }

    fn destroy_client(&mut self) {
        self.client = None;
    }

    fn sync_surface_visibility(&mut self, qh: &QueueHandle<Self>) {
        if !self.state.client_visible {
            self.state.effort_picker = None;
            self.state.pi_picker = false;
            self.state.harness_picker = false;
            self.renderer.hover = None;
        }
        if self.state.hud_visible && self.hud.is_none() {
            self.create_hud(qh);
        } else if !self.state.hud_visible && self.hud.is_some() {
            self.destroy_hud();
        }
        if self.state.client_visible && self.client.is_none() {
            self.create_client(qh);
        } else if !self.state.client_visible && self.client.is_some() {
            self.destroy_client();
        }
    }

    /// Commit HUD surface ONLY when `state.dirty_hud == true`, configured, and no frame callback in flight.
    /// Quiescent frames emit ZERO `wl_surface::commit` calls.
    fn draw_hud_if_dirty(&mut self, qh: &QueueHandle<Self>) {
        if !self.state.dirty_hud {
            return;
        }
        let Some(hud) = self.hud.as_mut() else {
            return;
        };
        if hud.frame_pending && hud.last_commit.elapsed() >= Duration::from_millis(100) {
            hud.frame_pending = false;
        }
        if !hud.configured || hud.frame_pending || hud.width == 0 || hud.height == 0 {
            return;
        }
        let scale = hud.scale.max(1);
        let pw = hud.width * scale as u32;
        let ph = hud.height * scale as u32;
        let stride = (pw * 4) as i32;
        let Ok((buffer, canvas)) = hud.pool.create_buffer(pw as i32, ph as i32, stride, wl_shm::Format::Argb8888) else {
            return;
        };
        if let Some(mut pm) = Pixmap::new(pw, ph) {
            self.renderer.render_hud(&mut pm, &self.state, scale);
            copy_pixmap_to_wl_shm_argb8888(&pm, canvas);
        }
        if let Some(surf) = hud.wl_surface() {
            surf.set_buffer_scale(scale);
            surf.damage_buffer(0, 0, pw as i32, ph as i32);
            let _ = buffer.attach_to(surf);
            surf.frame(qh, surf.clone());
            surf.commit();
            hud.frame_pending = true;
            hud.last_commit = Instant::now();
            self.state.dirty_hud = false;
        }
    }

    /// Commit Workbench surface ONLY when `state.dirty_client == true`, configured, and no frame callback in flight.
    fn draw_client_if_dirty(&mut self, qh: &QueueHandle<Self>) {
        if !self.state.dirty_client {
            return;
        }
        let Some(cli) = self.client.as_mut() else {
            return;
        };
        if cli.frame_pending && cli.last_commit.elapsed() >= Duration::from_millis(100) {
            cli.frame_pending = false;
        }
        if !cli.configured || cli.frame_pending || cli.width == 0 || cli.height == 0 {
            return;
        }
        let scale = cli.scale.max(1);
        let pw = cli.width * scale as u32;
        let ph = cli.height * scale as u32;
        let stride = (pw * 4) as i32;
        let Ok((buffer, canvas)) = cli.pool.create_buffer(pw as i32, ph as i32, stride, wl_shm::Format::Argb8888) else {
            return;
        };
        if let Some(mut pm) = Pixmap::new(pw, ph) {
            cli.hits = self.renderer.render_workbench(&mut pm, &self.state, scale);
            cli.hits.clamp_scroll(&mut self.state);
            copy_pixmap_to_wl_shm_argb8888(&pm, canvas);
        }
        let surf = cli.window.wl_surface();
        surf.set_buffer_scale(scale);
        surf.damage_buffer(0, 0, pw as i32, ph as i32);
        let _ = buffer.attach_to(surf);
        surf.frame(qh, surf.clone());
        surf.commit();
        cli.frame_pending = true;
        cli.last_commit = Instant::now();
        self.state.dirty_client = false;
    }

    fn handle_pointer_click(
        &mut self,
        qh: &QueueHandle<Self>,
        surface: &wl_surface::WlSurface,
        lx: f64,
        ly: f64,
        serial: u32,
    ) {
        // Clicking the Aperture HUD toggles the Workbench open/closed
        if let Some(hud) = &self.hud {
            if hud.wl_surface() == Some(surface) {
                self.state.client_visible = !self.state.client_visible;
                self.state.dirty_hud = true;
                self.state.dirty_client = self.state.client_visible;
                self.sync_surface_visibility(qh);
                return;
            }
        }
        let Some(cli) = self.client.as_ref() else {
            return;
        };
        if cli.window.wl_surface() != surface {
            return;
        }
        let action = cli.hits.at(lx, ly);
        self.state.dirty_client = true;
        if self.state.pi_picker && !matches!(action, Some(Action::Pick(_))) {
            self.state.pi_picker = false;
            if action != Some(Action::HarnessPicker) {
                return;
            }
        }
        if self.state.harness_picker && !matches!(action, Some(Action::PickHarness(_))) {
            self.state.harness_picker = false;
            if action != Some(Action::Picker) {
                return;
            }
        }
        if self.state.effort_picker.take().is_some() && !matches!(action, Some(Action::SetEffort(..))) {
            return;
        }
        let Some(action) = action else { return };
        match action {
            Action::Drag => {
                if let Some(seat) = &self.seat {
                    cli.window.xdg_toplevel()._move(seat, serial);
                }
            }
            Action::ToggleHud => {
                self.state.hud_visible = !self.state.hud_visible;
                self.state.dirty_hud = self.state.hud_visible;
                self.sync_surface_visibility(qh);
            }
            Action::Diagnostics => self.state.diagnostics = !self.state.diagnostics,
            Action::Probe => self.state.probe_panel_open = !self.state.probe_panel_open,
            Action::Think => self.state.think_expanded = !self.state.think_expanded,
            Action::Receipts => self.state.toggle_global_invert(),
            Action::Next => self.next_instance(),
            Action::Picker => self.state.pi_picker = true,
            Action::HarnessPicker => self.state.harness_picker = true,
            Action::PickHarness(idx) => {
                self.state.harness_index = idx;
                self.state.copy_status = "Copy";
                self.state.harness_picker = false;
            }
            Action::Pick(idx) => {
                self.state.pi_index = idx;
                self.state.copy_status = "Copy";
                self.state.pi_picker = false;
            }
            Action::Copy => {
                if let (Some(text), Some(manager), Some(seat)) = (self.state.launch_command(), &self.clipboard, &self.seat)
                {
                    let device = manager.get_data_device(qh, seat);
                    let source = manager.create_copy_paste_source(qh, ["text/plain;charset=utf-8", "text/plain"]);
                    source.set_selection(&device, serial);
                    self.selection = Some((device, source, text));
                    self.state.copy_status = "Copied";
                } else {
                    self.state.copy_status = "Unavailable";
                }
            }
            Action::Focus(pid) => {
                self.state.select_pid(pid);
            }
            Action::Effort(pid) => {
                if self.state.select_pid(pid) {
                    self.state.effort_picker = Some(pid);
                }
            }
            Action::SetEffort(pid, level) => {
                if self.state.select_pid(pid) {
                    self.state.instances[self.state.selected_idx].reasoning_effort = level;
                }
            }
            Action::Submit(pid) => {
                if self.state.select_pid(pid) {
                    self.submit();
                }
            }
            Action::Stop(pid) => {
                if self.state.select_pid(pid) {
                    self.abort();
                }
            }
            Action::Invert(pid, turn) => {
                if self.state.select_pid(pid) {
                    if let Some(t) =
                        self.state.instances[self.state.selected_idx].turns.iter_mut().find(|t| t.turn_id == turn)
                    {
                        t.inverted = !t.inverted;
                    }
                }
            }
        }
    }

    fn next_instance(&mut self) {
        if !self.state.instances.is_empty() {
            self.state.selected_idx = (self.state.selected_idx + 1) % self.state.instances.len();
        }
    }

    fn submit(&mut self) {
        let error = self.tap.submit_detached_turn(&mut self.state).err();
        if let Some(inst) = self.state.selected_instance_mut() {
            inst.status = error.unwrap_or_default();
        }
        self.state.dirty_client = true;
    }

    fn abort(&mut self) {
        if let Err(e) = self.tap.abort_active_turn(&self.state) {
            if let Some(inst) = self.state.selected_instance_mut() {
                inst.status = e;
            }
        }
        self.state.dirty_client = true;
    }
}

impl CompositorHandler for WaylandApp {
    fn scale_factor_changed(&mut self, _conn: &Connection, qh: &QueueHandle<Self>, surface: &wl_surface::WlSurface, new_factor: i32) {
        if let Some(hud) = self.hud.as_mut() {
            if hud.wl_surface() == Some(surface) {
                hud.scale = new_factor.max(1);
                self.state.dirty_hud = true;
                self.draw_hud_if_dirty(qh);
                return;
            }
        }
        if let Some(cli) = self.client.as_mut() {
            if cli.window.wl_surface() == surface {
                cli.scale = new_factor.max(1);
                self.state.dirty_client = true;
                self.draw_client_if_dirty(qh);
            }
        }
    }

    fn transform_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: wl_output::Transform) {}

    fn frame(&mut self, _conn: &Connection, qh: &QueueHandle<Self>, surface: &wl_surface::WlSurface, _time: u32) {
        if let Some(hud) = self.hud.as_mut() {
            if hud.wl_surface() == Some(surface) {
                hud.frame_pending = false;
                self.draw_hud_if_dirty(qh);
                return;
            }
        }
        if let Some(cli) = self.client.as_mut() {
            if cli.window.wl_surface() == surface {
                cli.frame_pending = false;
                self.draw_client_if_dirty(qh);
            }
        }
    }

    fn surface_enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
    fn surface_leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
}

impl OutputHandler for WaylandApp {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.output_state
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
}

impl LayerShellHandler for WaylandApp {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        self.state.hud_visible = false;
        self.hud = None;
        if !self.state.client_visible {
            self.state.quit_requested = true;
        }
    }

    fn configure(&mut self, _: &Connection, qh: &QueueHandle<Self>, _: &LayerSurface, configure: LayerSurfaceConfigure, _: u32) {
        if let Some(hud) = self.hud.as_mut() {
            if configure.new_size.0 > 0 {
                hud.width = configure.new_size.0;
            }
            if configure.new_size.1 > 0 {
                hud.height = configure.new_size.1;
            }
            hud.configured = true;
            self.state.hud_mode_label = format!(
                "HUD: LAYER-SHELL {} ({}x{})",
                match self.hud_anchor {
                    HudAnchor::Top => "TOP",
                    HudAnchor::Bottom => "BOTTOM",
                },
                hud.width,
                hud.height
            );
            self.state.dirty_hud = true;
            self.state.dirty_client = true;
        }
        self.draw_hud_if_dirty(qh);
        self.draw_client_if_dirty(qh);
    }
}

impl WindowHandler for WaylandApp {
    fn request_close(&mut self, _: &Connection, _: &QueueHandle<Self>, window: &Window) {
        // Closing client window detaches cleanly without interrupting engine generation!
        if let Some(cli) = &self.client {
            if cli.window.wl_surface() == window.wl_surface() {
                self.state.client_visible = false;
                self.state.dirty_hud = self.state.hud_visible;
                self.state.effort_picker = None;
                self.state.pi_picker = false;
                self.state.harness_picker = false;
                self.renderer.hover = None;
                self.client = None;
                if !self.state.hud_visible {
                    self.state.quit_requested = true;
                }
                return;
            }
        }
        if let Some(hud) = &self.hud {
            if hud.wl_surface() == Some(window.wl_surface()) {
                self.state.hud_visible = false;
                self.hud = None;
                if !self.state.client_visible {
                    self.state.quit_requested = true;
                }
            }
        }
    }

    fn configure(&mut self, _: &Connection, qh: &QueueHandle<Self>, window: &Window, configure: WindowConfigure, _: u32) {
        if let Some(cli) = self.client.as_mut() {
            if cli.window.wl_surface() == window.wl_surface() {
                if let Some(w) = configure.new_size.0 {
                    cli.width = w.get().max(320);
                }
                if let Some(h) = configure.new_size.1 {
                    cli.height = h.get().max(240);
                }
                cli.configured = true;
                self.state.dirty_client = true;
                self.draw_client_if_dirty(qh);
                return;
            }
        }
        if let Some(hud) = self.hud.as_mut() {
            if hud.wl_surface() == Some(window.wl_surface()) {
                if let Some(w) = configure.new_size.0 {
                    hud.width = w.get().max(320);
                }
                if let Some(h) = configure.new_size.1 {
                    hud.height = h.get().max(HUD_HEIGHT_PX);
                }
                hud.configured = true;
                self.state.dirty_hud = true;
                self.draw_hud_if_dirty(qh);
            }
        }
    }
}

impl SeatHandler for WaylandApp {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seat_state
    }
    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, seat: wl_seat::WlSeat) {
        if self.seat.is_none() {
            self.seat = Some(seat);
        }
    }
    fn new_capability(&mut self, _: &Connection, qh: &QueueHandle<Self>, seat: wl_seat::WlSeat, capability: Capability) {
        if self.seat.is_none() {
            self.seat = Some(seat.clone());
        }
        if capability == Capability::Keyboard && self.keyboard.is_none() {
            if let Ok(kb) = self.seat_state.get_keyboard(qh, &seat, None) {
                self.keyboard = Some(kb);
            }
        }
        if capability == Capability::Pointer && self.pointer.is_none() {
            if let Ok(pt) = self.seat_state.get_pointer(qh, &seat) {
                self.pointer = Some(pt);
            }
        }
    }
    fn remove_capability(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat, capability: Capability) {
        if capability == Capability::Keyboard {
            if let Some(kb) = self.keyboard.take() {
                kb.release();
            }
        }
        if capability == Capability::Pointer {
            if let Some(pt) = self.pointer.take() {
                pt.release();
            }
        }
    }
    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_seat::WlSeat) {}
}

impl KeyboardHandler for WaylandApp {
    fn enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_keyboard::WlKeyboard, _: &wl_surface::WlSurface, _: u32, _: &[u32], _: &[Keysym]) {}
    fn leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_keyboard::WlKeyboard, _: &wl_surface::WlSurface, _: u32) {}
    fn press_key(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        _: &wl_keyboard::WlKeyboard,
        _: u32,
        event: KeyEvent,
    ) {
        if self.state.selected_instance().is_some_and(|i| i.encoder())
            && !(self.modifiers.ctrl && matches!(event.keysym, Keysym::i | Keysym::I | Keysym::q | Keysym::Q))
        {
            return;
        }
        if self.modifiers.ctrl {
            match event.keysym {
                Keysym::i | Keysym::I => {
                    self.state.toggle_global_invert();
                    self.draw_client_if_dirty(qh);
                    return;
                }
                Keysym::BackSpace => {
                    self.abort();
                    return;
                }
                Keysym::q | Keysym::Q => {
                    self.state.quit_requested = true;
                    return;
                }
                Keysym::c | Keysym::C => {
                    if let Some(inst) = self.state.selected_instance() {
                        if let Some(last) = inst.turns.last() {
                            self.clipboard_text = last.content.clone();
                        }
                    }
                    return;
                }
                Keysym::v | Keysym::V => {
                    if !self.clipboard_text.is_empty() {
                        if let Some(inst) = self.state.selected_instance_mut() {
                            inst.input_text.push_str(&self.clipboard_text);
                            inst.status.clear();
                        }
                        self.state.dirty_client = true;
                        self.draw_client_if_dirty(qh);
                    }
                    return;
                }
                _ => {}
            }
        }
        if self.state.effort_picker.take().is_some() {
            // Closing the menu with Escape or Enter must not erase or submit a draft.
            self.state.dirty_client = true;
            self.draw_client_if_dirty(qh);
            return;
        }
        if self.state.pi_picker || self.state.harness_picker {
            let (index, picker, n) = if self.state.harness_picker {
                (&mut self.state.harness_index, &mut self.state.harness_picker, crate::state::Client::HARNESSES.len())
            } else {
                (&mut self.state.pi_index, &mut self.state.pi_picker, self.state.pi_models.len())
            };
            match event.keysym {
                Keysym::Up if n > 0 => *index = (*index + n - 1) % n,
                Keysym::Down if n > 0 => *index = (*index + 1) % n,
                _ => *picker = false,
            }
            self.state.copy_status = "Copy";
        } else {
            match event.keysym {
                Keysym::Return | Keysym::KP_Enter => self.submit(),
                Keysym::Escape => {
                    self.state.diagnostics = false;
                    if let Some(inst) = self.state.selected_instance_mut() {
                        inst.input_text.clear();
                        inst.status.clear();
                    }
                }
                Keysym::BackSpace => {
                    if let Some(inst) = self.state.selected_instance_mut() {
                        inst.input_text.pop();
                        inst.status.clear();
                    }
                }
                Keysym::Tab => self.next_instance(),
                _ => {
                    if let (Some(txt), Some(inst)) = (event.utf8, self.state.selected_instance_mut()) {
                        if !txt.chars().any(|c| c.is_control()) {
                            inst.input_text.push_str(&txt);
                            inst.status.clear();
                        }
                    }
                }
            }
        }
        self.state.dirty_client = true;
        self.draw_client_if_dirty(qh);
    }
    fn release_key(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_keyboard::WlKeyboard, _: u32, _: KeyEvent) {}
    fn update_modifiers(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_keyboard::WlKeyboard, _: u32, modifiers: Modifiers, _: u32) {
        self.modifiers = modifiers;
    }
}

impl PointerHandler for WaylandApp {
    fn pointer_frame(
        &mut self,
        _: &Connection,
        qh: &QueueHandle<Self>,
        _: &wl_pointer::WlPointer,
        events: &[PointerEvent],
    ) {
        for ev in events {
            match ev.kind {
                PointerEventKind::Motion { .. } | PointerEventKind::Enter { .. } | PointerEventKind::Leave { .. } => {
                    let target = self
                        .client
                        .as_ref()
                        .filter(|c| {
                            c.window.wl_surface() == &ev.surface && !matches!(ev.kind, PointerEventKind::Leave { .. })
                        })
                        .and_then(|c| c.hits.at(ev.position.0, ev.position.1))
                        .filter(|a| !matches!(a, Action::Drag | Action::Focus(_) | Action::Invert(..)));
                    if self.renderer.hover != target {
                        self.renderer.hover = target;
                        self.state.dirty_client = self.state.client_visible;
                        self.draw_client_if_dirty(qh);
                    }
                }
                PointerEventKind::Press { button: BTN_LEFT, serial, .. } => {
                    self.handle_pointer_click(qh, &ev.surface, ev.position.0, ev.position.1, serial);
                    self.draw_client_if_dirty(qh);
                    self.draw_hud_if_dirty(qh);
                }
                PointerEventKind::Axis { vertical, .. } => {
                    if self.state.effort_picker.is_some() {
                        continue;
                    }
                    let Some(cli) = self.client.as_ref().filter(|c| c.window.wl_surface() == &ev.surface) else {
                        continue;
                    };
                    let delta = if vertical.absolute.abs() > 0.0 {
                        vertical.absolute as f32
                    } else {
                        (vertical.discrete as f32) * 24.0
                    };
                    if cli.hits.scroll_turns(&mut self.state, ev.position.0, ev.position.1, delta) {
                        self.state.dirty_client = true;
                        self.draw_client_if_dirty(qh);
                    }
                }
                _ => {}
            }
        }
    }
}

impl ShmHandler for WaylandApp {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl DataDeviceHandler for WaylandApp {
    fn enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice, _: f64, _: f64, _: &wl_surface::WlSurface) {}
    fn leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice) {}
    fn motion(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice, _: f64, _: f64) {}
    fn selection(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice) {}
    fn drop_performed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice) {}
}

impl DataOfferHandler for WaylandApp {
    fn source_actions(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &mut smithay_client_toolkit::data_device_manager::data_offer::DragOffer, _: smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction) {}
    fn selected_action(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &mut smithay_client_toolkit::data_device_manager::data_offer::DragOffer, _: smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction) {}
}

impl DataSourceHandler for WaylandApp {
    fn accept_mime(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource, _: Option<String>) {}
    fn send_request(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        source: &smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource,
        _: String,
        mut fd: WritePipe,
    ) {
        if let Some((_, current, text)) = &self.selection {
            if source == current.inner() {
                let _ = fd.write_all(text.as_bytes());
            }
        }
    }
    fn cancelled(
        &mut self,
        _: &Connection,
        _: &QueueHandle<Self>,
        source: &smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource,
    ) {
        if self.selection.as_ref().is_some_and(|(_, current, _)| current.inner() == source) {
            self.selection = None;
            self.state.copy_status = "Copy";
            self.state.dirty_client = self.state.client_visible;
        }
    }
    fn dnd_dropped(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource) {}
    fn dnd_finished(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource) {}
    fn action(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource, _: smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction) {}
}

impl ProvidesRegistryState for WaylandApp {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers![OutputState, SeatState];
}

delegate_compositor!(WaylandApp);
delegate_output!(WaylandApp);
delegate_shm!(WaylandApp);
delegate_seat!(WaylandApp);
delegate_keyboard!(WaylandApp);
delegate_pointer!(WaylandApp);
delegate_layer!(WaylandApp);
delegate_xdg_shell!(WaylandApp);
delegate_xdg_window!(WaylandApp);
delegate_data_device!(WaylandApp);
delegate_registry!(WaylandApp);

static SIG_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
extern "C" fn handle_signal(_sig: libc::c_int) {
    SIG_STOP.store(true, std::sync::atomic::Ordering::Release);
}

pub fn run(cfg: RunConfig) -> Result<(), String> {
    unsafe {
        libc::signal(libc::SIGTERM, handle_signal as *const () as usize);
        libc::signal(libc::SIGINT, handle_signal as *const () as usize);
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }

    let conn = Connection::connect_to_env().map_err(|e| format!("Wayland connect failed: {e}"))?;
    let (globals, event_queue) = registry_queue_init::<WaylandApp>(&conn).map_err(|e| format!("registry init failed: {e}"))?;
    let qh = event_queue.handle();

    let compositor_state = CompositorState::bind(&globals, &qh).map_err(|e| format!("wl_compositor: {e}"))?;
    let shm = Shm::bind(&globals, &qh).map_err(|e| format!("wl_shm: {e}"))?;
    let xdg_shell = XdgShell::bind(&globals, &qh).map_err(|e| format!("xdg_wm_base: {e}"))?;
    let layer_shell = LayerShell::bind(&globals, &qh).ok();
    let tap = TapManager::new(cfg.runtime_dir.clone()).map_err(|e| format!("tap init failed: {e}"))?;

    let mut init_state = AppState::new(cfg.show_hud, cfg.show_client);
    init_state.pi_models = crate::tap::pi_routes();
    init_state.pi_index = init_state.pi_models.iter().position(|id| id == "Qwen3.5-9B-pdx").unwrap_or(0);
    init_state.runtime_dir_display = cfg.runtime_dir.to_string_lossy().to_string();

    let mut app = WaylandApp {
        registry_state: RegistryState::new(&globals),
        seat_state: SeatState::new(&globals, &qh),
        output_state: OutputState::new(&globals, &qh),
        compositor_state,
        shm,
        xdg_shell,
        layer_shell,
        hud_anchor: cfg.hud_anchor,
        hud: None,
        client: None,
        seat: None,
        keyboard: None,
        pointer: None,
        modifiers: Modifiers::default(),
        clipboard_text: String::new(),
        clipboard: DataDeviceManagerState::bind(&globals, &qh).ok(),
        selection: None,
        state: init_state,
        tap,
        renderer: Renderer::new(),
    };

    // Initial scan before creating surfaces
    app.tap.refresh_instances(&mut app.state);
    app.tap.poll_probe_journal(&mut app.state);
    app.sync_surface_visibility(&qh);

    let mut event_loop: EventLoop<WaylandApp> = EventLoop::try_new().map_err(|e| format!("calloop: {e}"))?;
    let loop_handle = event_loop.handle();
    WaylandSource::new(conn.clone(), event_queue)
        .insert(loop_handle.clone())
        .map_err(|e| format!("WaylandSource insert failed: {e}"))?;

    // Lightweight 33ms (~30 Hz max) non-blocking poll timer for inotify, SSE streams, and ui.sock ctl.
    // IMPORTANT: Never marks surfaces dirty or commits unless actual state changed (0 idle commits!).
    let qh_timer = qh.clone();
    loop_handle
        .insert_source(Timer::from_duration(Duration::from_millis(33)), move |_, _, app: &mut WaylandApp| {
            if app.tap.drain_inotify() {
                app.tap.refresh_instances(&mut app.state);
                app.tap.poll_probe_journal(&mut app.state);
            }
            app.tap.poll_sse_events(&mut app.state);
            let ctl_actions = app.tap.poll_ctl_commands(&mut app.state);
            if !ctl_actions.is_empty() {
                app.sync_surface_visibility(&qh_timer);
            }
            app.draw_hud_if_dirty(&qh_timer);
            app.draw_client_if_dirty(&qh_timer);
            TimeoutAction::ToDuration(Duration::from_millis(33))
        })
        .map_err(|e| format!("timer insert failed: {e}"))?;

    while !app.state.quit_requested && !SIG_STOP.load(std::sync::atomic::Ordering::Acquire) {
        event_loop
            .dispatch(Some(Duration::from_millis(50)), &mut app)
            .map_err(|e| format!("event loop dispatch: {e}"))?;
        let _ = conn.flush();
    }

    Ok(())
}
