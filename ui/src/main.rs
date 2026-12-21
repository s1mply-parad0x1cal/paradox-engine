//! paradox-ui: Native Rust Wayland Aperture HUD (`--hud`) and Bistable Workbench (`--client` / `--both`).

use paradox_ui::tap::{resolve_runtime_dir, send_ctl_command};
use paradox_ui::wayland::{run, HudAnchor, RunConfig};
use std::process::ExitCode;

fn sanitize_inherited_fds() {
    let keep_wl_fd = std::env::var("WAYLAND_SOCKET").ok().and_then(|s| s.parse::<i32>().ok());
    let mut fds = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/proc/self/fd") {
        for ent in entries.flatten() {
            if let Some(fd) = ent.file_name().to_str().and_then(|s| s.parse::<i32>().ok()) {
                if fd >= 3 && Some(fd) != keep_wl_fd {
                    fds.push(fd);
                }
            }
        }
    }
    for fd in fds {
        unsafe {
            libc::close(fd);
        }
    }
}

fn usage() {
    eprintln!(
        "paradox-ui v{} — Zero-VRAM Native Wayland Aperture HUD & Bistable Workbench\n\
         Usage:\n\
           paradox-ui [--hud | --client | --both] [--anchor top|bottom] [--runtime-dir DIR]\n\
           paradox-ui ctl <ping|toggle-hud|toggle-client|invert|abort|quit> [--runtime-dir DIR]",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    sanitize_inherited_fds();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("paradox-ui {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    let mut runtime_dir_arg: Option<String> = None;
    let mut i = 0;
    if args[0] == "ctl" {
        if args.len() < 2 {
            usage();
            return ExitCode::from(2);
        }
        let cmd = args[1].clone();
        i = 2;
        while i < args.len() {
            if args[i] == "--runtime-dir" && i + 1 < args.len() {
                runtime_dir_arg = Some(args[i + 1].clone());
                i += 2;
            } else {
                eprintln!("Unknown ctl option: {}", args[i]);
                return ExitCode::from(2);
            }
        }
        let rt = resolve_runtime_dir(runtime_dir_arg.as_deref());
        match send_ctl_command(&rt, &cmd) {
            Ok(resp) => {
                println!("{resp}");
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("ctl error: {e}");
                return ExitCode::from(1);
            }
        }
    }

    let mut show_hud = false;
    let mut show_client = false;
    let mut anchor = HudAnchor::Top;
    while i < args.len() {
        match args[i].as_str() {
            "--hud" => {
                show_hud = true;
                i += 1;
            }
            "--client" => {
                show_client = true;
                i += 1;
            }
            "--both" => {
                show_hud = true;
                show_client = true;
                i += 1;
            }
            "--anchor" if i + 1 < args.len() => {
                anchor = match args[i + 1].as_str() {
                    "top" => HudAnchor::Top,
                    "bottom" => HudAnchor::Bottom,
                    other => {
                        eprintln!("Invalid --anchor '{other}' (expected top or bottom)");
                        return ExitCode::from(2);
                    }
                };
                i += 2;
            }
            "--runtime-dir" if i + 1 < args.len() => {
                runtime_dir_arg = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                eprintln!("Unknown option: {other}");
                usage();
                return ExitCode::from(2);
            }
        }
    }
    if !show_hud && !show_client {
        show_hud = true;
    }

    let cfg = RunConfig {
        show_hud,
        show_client,
        hud_anchor: anchor,
        runtime_dir: resolve_runtime_dir(runtime_dir_arg.as_deref()),
    };
    match run(cfg) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("paradox-ui error: {e}");
            ExitCode::from(1)
        }
    }
}
