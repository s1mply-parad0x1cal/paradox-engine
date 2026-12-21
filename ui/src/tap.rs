//! Non-blocking runtime discovery (inotify), HTTP/SSE tap client, probe NDJSON tailer, and ui.sock control server.
//! Strictly zero GPU file descriptors and zero blocking calls on the Wayland event loop.

use crate::state::{AppState, BeaconInfo, InstanceState, ParadoxStateSnapshot, ProbeState};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Read only route IDs. No provider commands are evaluated and no Pi credentials are used.
pub fn pi_routes() -> Vec<String> {
    if let Ok(list) = std::env::var("PARADOX_UI_MODELS") {
        return routes(list.split(',').map(str::trim));
    }
    let dir = std::env::var_os("PI_CODING_AGENT_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".pi/agent")));
    let Some(data) = dir.and_then(|p| fs::read(p.join("models.json")).ok()) else { return vec![] };
    pi_model_ids(&data)
}

fn pi_model_ids(data: &[u8]) -> Vec<String> {
    let Ok(config) = serde_json::from_slice::<serde_json::Value>(data) else { return vec![] };
    let Some(models) = config.pointer("/providers/llama-local/models").and_then(|v| v.as_array()) else {
        return vec![];
    };
    routes(models.iter().filter_map(|m| m.get("id")?.as_str()))
}

pub(crate) fn safe_route(id: &str) -> bool {
    id.len() <= 96
        && id.ends_with("-pdx")
        && id.as_bytes()[0].is_ascii_alphanumeric()
        && !id.to_ascii_lowercase().starts_with("embeddinggemma")
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

fn routes<'a>(ids: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut routes: Vec<_> = ids.filter(|id| safe_route(id)).map(str::to_owned).collect();
    routes.sort();
    routes.dedup();
    routes
}

// Architecture alone cannot distinguish e.g. a 6800 from a 6900 XT. Read the
// PCI IDs once at discovery. Keep the backend and architecture for unknown boards.
fn gpu_label(b: &BeaconInfo) -> String {
    let fallback = b.backend.to_ascii_uppercase();
    if b.device_bdf.len() != 12 || !b.device_bdf.bytes().all(|v| v.is_ascii_hexdigit() || b":.".contains(&v)) {
        return fallback;
    }
    let dir = Path::new("/sys/bus/pci/devices").join(&b.device_bdf);
    let id = |name| fs::read_to_string(dir.join(name)).unwrap_or_default().trim().to_owned();
    match (id("vendor").as_str(), id("device").as_str()) {
        ("0x10de", "0x1b81") => "GTX 1070".into(),
        ("0x1002", "0x73bf") if id("subsystem_vendor") == "0x1849" && id("subsystem_device") == "0x5212" => {
            "RX 6900 XT".into()
        }
        _ => fallback,
    }
}

pub fn resolve_runtime_dir(explicit: Option<&str>) -> PathBuf {
    if let Some(d) = explicit {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    if let Ok(d) = std::env::var("PARADOX_RUNTIME_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("paradox");
        }
    }
    let uid = unsafe { libc::geteuid() };
    PathBuf::from(format!("/tmp/paradox-{uid}"))
}

pub fn ensure_runtime_dirs(root: &Path) -> std::io::Result<()> {
    for d in [root.to_path_buf(), root.join("instances"), root.join("probes")] {
        fs::create_dir_all(&d)?;
        let _ = fs::set_permissions(&d, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Pure-stdlib minimal loopback HTTP/1.1 helper (no TLS, no external HTTP crate, zero GPU deps).
pub fn http_json_request(
    listen_addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
    timeout_ms: u64,
) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(listen_addr).map_err(|e| e.to_string())?;
    let dur = Some(Duration::from_millis(timeout_ms));
    let _ = stream.set_read_timeout(dur);
    let _ = stream.set_write_timeout(dur);

    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {listen_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {listen_addr}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;

    let mut raw = Vec::with_capacity(4096);
    let _ = stream.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw);
    let Some((hdr, resp_body)) = text.split_once("\r\n\r\n") else {
        return Err("incomplete HTTP response".to_string());
    };
    let status = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((status, resp_body.to_string()))
}

/// Non-blocking SSE observer stream for one paradox-run instance (`GET /v1/paradox/events?since=<seq>`).
pub struct SseConnection {
    pub pid: u32,
    pub listen_addr: String,
    stream: TcpStream,
    buf: Vec<u8>,
    headers_done: bool,
}

impl SseConnection {
    pub fn connect(pid: u32, listen_addr: &str, since_seq: u64) -> std::io::Result<Self> {
        let mut stream = TcpStream::connect(listen_addr)?;
        let req = format!(
            "GET /v1/paradox/events?since={since_seq} HTTP/1.1\r\nHost: {listen_addr}\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(req.as_bytes())?;
        stream.set_nonblocking(true)?;
        Ok(Self {
            pid,
            listen_addr: listen_addr.to_string(),
            stream,
            buf: Vec::with_capacity(4096),
            headers_done: false,
        })
    }

    pub fn raw_fd(&self) -> RawFd {
        self.stream.as_raw_fd()
    }

    /// Drain available non-blocking bytes and return complete JSON event lines.
    /// Returns `Err(())` if EOF or socket error occurred.
    pub fn drain_events(&mut self) -> Result<Vec<String>, ()> {
        let mut tmp = [0u8; 4096];
        loop {
            match self.stream.read(&mut tmp) {
                Ok(0) => return Err(()),
                Ok(n) => self.buf.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(()),
            }
        }
        if !self.headers_done {
            if let Some(pos) = self.buf.windows(4).position(|w| w == b"\r\n\r\n") {
                self.buf.drain(..pos + 4);
                self.headers_done = true;
            } else {
                return Ok(Vec::new());
            }
        }
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes).trim().to_string();
            if let Some(json_str) = line.strip_prefix("data:") {
                let trimmed = json_str.trim();
                if !trimmed.is_empty() && trimmed != "[DONE]" {
                    out.push(trimmed.to_string());
                }
            }
        }
        Ok(out)
    }
}

/// Manages inotify watches on `<runtime_dir>/instances` and `<runtime_dir>/probes`,
/// persistent non-blocking SSE connections, probe NDJSON tailing, and `<runtime_dir>/ui.sock`.
pub struct TapManager {
    pub runtime_dir: PathBuf,
    inotify_fd: RawFd,
    ctl_listener: Option<UnixListener>,
    ctl_sock_path: PathBuf,
    pub sse: HashMap<u32, SseConnection>,
    probe_file: Option<PathBuf>,
    probe_offset: u64,
    encoder_tick: u8,
}

impl TapManager {
    pub fn new(runtime_dir: PathBuf) -> std::io::Result<Self> {
        ensure_runtime_dirs(&runtime_dir)?;
        let ifd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
        if ifd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        for sub in ["instances", "probes"] {
            let p = runtime_dir.join(sub);
            let cstr = std::ffi::CString::new(p.to_string_lossy().as_bytes()).unwrap();
            let mask = libc::IN_CREATE | libc::IN_MOVED_TO | libc::IN_DELETE | libc::IN_MODIFY | libc::IN_CLOSE_WRITE;
            unsafe {
                libc::inotify_add_watch(ifd, cstr.as_ptr(), mask);
            }
        }

        let ctl_sock_path = runtime_dir.join("ui.sock");
        let _ = fs::remove_file(&ctl_sock_path);
        let ctl_listener = match UnixListener::bind(&ctl_sock_path) {
            Ok(l) => {
                let _ = fs::set_permissions(&ctl_sock_path, fs::Permissions::from_mode(0o600));
                let _ = l.set_nonblocking(true);
                Some(l)
            }
            Err(_) => None,
        };

        Ok(Self {
            runtime_dir,
            inotify_fd: ifd,
            ctl_listener,
            ctl_sock_path,
            sse: HashMap::new(),
            probe_file: None,
            probe_offset: 0,
            encoder_tick: 0,
        })
    }

    pub fn inotify_fd(&self) -> RawFd {
        self.inotify_fd
    }

    pub fn ctl_fd(&self) -> Option<RawFd> {
        self.ctl_listener.as_ref().map(|l| l.as_raw_fd())
    }

    pub fn drain_inotify(&self) -> bool {
        let mut buf = [0u8; 4096];
        let mut saw_any = false;
        loop {
            let n = unsafe { libc::read(self.inotify_fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
            if n <= 0 {
                break;
            }
            saw_any = true;
        }
        saw_any
    }

    /// Scan `<runtime_dir>/instances/*.json`, reconcile alive instances, fetch initial state snapshot & connect SSE.
    pub fn refresh_instances(&mut self, state: &mut AppState) -> bool {
        let mut changed = false;
        let inst_dir = self.runtime_dir.join("instances");
        let mut found_pids = HashSet::new();
        let mut beacons: Vec<BeaconInfo> = Vec::new();

        if let Ok(rd) = fs::read_dir(&inst_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) != Some("json") {
                    continue;
                }
                let Ok(txt) = fs::read_to_string(&p) else {
                    continue;
                };
                let Ok(b) = serde_json::from_str::<BeaconInfo>(&txt) else {
                    continue;
                };
                if !pid_alive(b.pid) {
                    continue;
                }
                found_pids.insert(b.pid);
                beacons.push(b);
            }
        }

        // Sort deterministically by PCI BDF then PID so dual-silicon split horizon never jitters
        beacons.sort_by(|a, b| a.device_bdf.cmp(&b.device_bdf).then(a.pid.cmp(&b.pid)));

        // Remove dead instances
        let selected = state.selected_instance().map(|i| i.beacon.pid);
        let before_len = state.instances.len();
        state.instances.retain(|inst| found_pids.contains(&inst.beacon.pid));
        if state.instances.len() != before_len {
            changed = true;
        }
        self.sse.retain(|pid, _| found_pids.contains(pid));

        // Add newly discovered instances and hydrate from GET /v1/paradox/state
        for b in beacons {
            let pid = b.pid;
            let addr = b.listen_addr.clone();
            if !state.instances.iter().any(|i| i.beacon.pid == pid) {
                let mut inst = InstanceState::from_beacon(b);
                inst.gpu_label = gpu_label(&inst.beacon);
                if let Ok((200, body)) = http_json_request(&addr, "GET", "/v1/paradox/state", None, 1500) {
                    if let Ok(snap) = serde_json::from_str::<ParadoxStateSnapshot>(&body) {
                        inst.apply_snapshot(snap);
                    }
                }
                let since = inst.last_seq;
                for t in &mut inst.turns {
                    t.inverted = state.global_invert;
                }
                if let Ok(conn) = SseConnection::connect(pid, &addr, since) {
                    self.sse.insert(pid, conn);
                }
                state.instances.push(inst);
                changed = true;
            } else if !self.sse.contains_key(&pid) {
                if let Some(inst) = state.instances.iter().find(|i| i.beacon.pid == pid) {
                    if let Ok(conn) = SseConnection::connect(pid, &addr, inst.last_seq) {
                        self.sse.insert(pid, conn);
                    }
                }
            }
        }
        state.instances.sort_by(|a, b| {
            a.beacon
                .device_bdf
                .cmp(&b.beacon.device_bdf)
                .then(a.beacon.pid.cmp(&b.beacon.pid))
        });
        state.selected_idx = state.instances.iter().position(|i| Some(i.beacon.pid) == selected).unwrap_or(0);
        if changed {
            state.pi_picker = false;
            state.harness_picker = false;
            state.effort_picker = None;
            state.diagnostics = false;
            state.copy_status = "Copy";
            state.mark_dirty();
        }
        changed
    }

    /// Drain non-blocking SSE events for all connected instances.
    pub fn poll_sse_events(&mut self, state: &mut AppState) -> bool {
        let mut any_changed = false;
        let mut dead_pids = Vec::new();
        // The 33 ms Wayland timer remains live for decoder events and controls.
        // Drain every encoder receipt together at ~10 Hz to bound raster work
        // during bursts of short queries. No event or sequence is discarded.
        self.encoder_tick = (self.encoder_tick + 1) % 3;
        for (&pid, conn) in self.sse.iter_mut() {
            if self.encoder_tick != 0 && state.instances.iter().any(|i| i.beacon.pid == pid && i.encoder()) {
                continue;
            }
            match conn.drain_events() {
                Ok(lines) => {
                    if !lines.is_empty() {
                        if let Some(inst) = state.instances.iter_mut().find(|i| i.beacon.pid == pid) {
                            for l in lines {
                                if inst.apply_event_json(&l) {
                                    if let Some(t) = inst.turns.last_mut().filter(|t| t.end_seq == inst.last_seq) {
                                        t.inverted = state.global_invert;
                                    }
                                    any_changed = true;
                                }
                            }
                        }
                    }
                }
                Err(()) => dead_pids.push(pid),
            }
        }
        for pid in dead_pids {
            self.sse.remove(&pid);
        }
        if any_changed {
            state.mark_dirty();
        }
        any_changed
    }

    /// Tail the newest `<runtime_dir>/probes/*.ndjson` journal without touching any network sockets.
    pub fn poll_probe_journal(&mut self, state: &mut AppState) -> bool {
        let probes_dir = self.runtime_dir.join("probes");
        let Ok(rd) = fs::read_dir(&probes_dir) else {
            return false;
        };
        let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) != Some("ndjson") {
                continue;
            }
            if let Ok(meta) = ent.metadata() {
                let mt = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                if newest.as_ref().map(|(t, _)| mt > *t).unwrap_or(true) {
                    newest = Some((mt, p));
                }
            }
        }
        let Some((_, path)) = newest else {
            return false;
        };
        if self.probe_file.as_ref() != Some(&path) {
            self.probe_file = Some(path.clone());
            self.probe_offset = 0;
            state.probe = Some(ProbeState::default());
        }
        let Ok(mut f) = File::open(&path) else {
            return false;
        };
        if f.seek(SeekFrom::Start(self.probe_offset)).is_err() {
            return false;
        }
        let mut reader = BufReader::new(f);
        let mut line = String::new();
        let mut changed = false;
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(n) => {
                    if !line.ends_with('\n') {
                        break; // wait for full newline-terminated record
                    }
                    self.probe_offset += n as u64;
                    let ps = state.probe.get_or_insert_with(ProbeState::default);
                    if ps.apply_line(line.trim()) {
                        changed = true;
                        if ps.active {
                            state.probe_panel_open = true;
                        }
                    }
                }
                Err(_) => break,
            }
        }
        if changed {
            state.mark_dirty();
        }
        changed
    }

    /// Handle incoming `paradox-ui ctl <cmd>` commands on `<runtime_dir>/ui.sock`.
    pub fn poll_ctl_commands(&mut self, state: &mut AppState) -> Vec<String> {
        let mut actions = Vec::new();
        let Some(listener) = self.ctl_listener.as_ref() else {
            return actions;
        };
        loop {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                    let mut buf = [0u8; 256];
                    if let Ok(n) = stream.read(&mut buf) {
                        let cmd = String::from_utf8_lossy(&buf[..n]).trim().to_string();
                        let reply = match cmd.as_str() {
                            "ping" => "pong\n".to_string(),
                            "toggle-hud" => {
                                state.hud_visible = !state.hud_visible;
                                state.dirty_hud = state.hud_visible;
                                state.dirty_client = state.client_visible;
                                actions.push("toggle-hud".to_string());
                                format!("hud={}\n", state.hud_visible)
                            }
                            "toggle-client" => {
                                state.client_visible = !state.client_visible;
                                state.dirty_hud = state.hud_visible;
                                state.dirty_client = state.client_visible;
                                actions.push("toggle-client".to_string());
                                format!("client={}\n", state.client_visible)
                            }
                            "invert" => {
                                state.toggle_global_invert();
                                actions.push("invert".to_string());
                                format!("inverted={}\n", state.global_invert)
                            }
                            "abort" => {
                                if let Some(inst) = state.selected_instance().filter(|i| !i.encoder()) {
                                    let _ = http_json_request(&inst.beacon.listen_addr, "POST", "/v1/paradox/abort", Some("{}"), 1000);
                                }
                                actions.push("abort".to_string());
                                "aborted\n".to_string()
                            }
                            "quit" => {
                                state.quit_requested = true;
                                actions.push("quit".to_string());
                                "quitting\n".to_string()
                            }
                            _ => "unknown\n".to_string(),
                        };
                        let _ = stream.write_all(reply.as_bytes());
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        actions
    }

    pub fn submit_detached_turn(&self, state: &mut AppState) -> Result<(), String> {
        let Some(inst) = state.selected_instance() else {
            return Err("no active paradox-run instance".to_string());
        };
        if inst.encoder() {
            return Err("Use /v1/embeddings for this model.".into());
        }
        let text = inst.input_text.trim();
        if text.is_empty() {
            return Ok(());
        }
        if inst.busy {
            return Err("Wait for this turn to finish or choose Stop.".into());
        }
        let addr = inst.beacon.listen_addr.clone();
        let model_id = inst.beacon.model_id.clone();
        let effort = inst.reasoning_effort.as_str();
        // Build multi-turn messages from recent turns + new user message
        let mut msgs = Vec::new();
        for t in inst.turns.iter().rev().take(6).rev() {
            if !t.user_preview.is_empty() && !t.content.is_empty() {
                msgs.push(serde_json::json!({"role": "user", "content": t.user_preview}));
                msgs.push(serde_json::json!({"role": "assistant", "content": t.content}));
            }
        }
        msgs.push(serde_json::json!({"role": "user", "content": text}));
        let payload = serde_json::json!({
            "model": model_id,
            "messages": msgs,
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": effort,
        })
        .to_string();
        let (st, resp) = http_json_request(&addr, "POST", "/v1/paradox/turns", Some(&payload), 2000)?;
        if st == 202 {
            if let Some(inst) = state.selected_instance_mut() {
                inst.input_text.clear();
                inst.scroll_y = None;
            }
            state.mark_dirty();
            Ok(())
        } else {
            Err(format!("HTTP {st}: {resp}"))
        }
    }

    pub fn abort_active_turn(&self, state: &AppState) -> Result<(), String> {
        let Some(inst) = state.selected_instance() else {
            return Ok(());
        };
        if !inst.encoder() {
            let _ = http_json_request(&inst.beacon.listen_addr, "POST", "/v1/paradox/abort", Some("{}"), 1000)?;
        }
        Ok(())
    }
}

impl Drop for TapManager {
    fn drop(&mut self) {
        if self.inotify_fd >= 0 {
            unsafe {
                libc::close(self.inotify_fd);
            }
        }
        let _ = fs::remove_file(&self.ctl_sock_path);
    }
}

/// CLI client helper for `paradox-ui ctl <cmd>`.
pub fn send_ctl_command(runtime_dir: &Path, cmd: &str) -> Result<String, String> {
    let sock_path = runtime_dir.join("ui.sock");
    let mut stream = UnixStream::connect(&sock_path).map_err(|e| format!("failed to connect ui.sock: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    stream.write_all(cmd.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(b"\n").map_err(|e| e.to_string())?;
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    Ok(resp.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::pi_model_ids;
    #[test]
    fn commands_only_use_safe_local_pdx_ids() {
        let json = br#"{"providers":{"llama-local":{"models":[{"id":"Qwen3.5-9B-pdx"},{"id":"Qwen3.5-9B-pdx"},{"id":"bad;echo-pdx"},{"id":"gguf"},{"id":"EmbeddingGemma-2-pdx"}]},"elsewhere":{"models":[{"id":"remote-pdx"}]}}}"#;
        assert_eq!(pi_model_ids(json), ["Qwen3.5-9B-pdx"]);
        assert!(pi_model_ids(b"not JSON").is_empty());
    }
}
