//! Linux: use the CUDA 12 NVRTC and cuBLAS of the CrowdGPT Python venv when it has them.
//!
//! cudarc opens `libnvrtc.so` and `libcublas.so` by name, so the first match on the loader's
//! path wins, and a CUDA 13 toolkit there no longer compiles for Pascal. The loader reads
//! `LD_LIBRARY_PATH` once, when the program starts, so the program links the venv's libraries
//! into a shim directory and starts itself again with that directory first. `run.sh` does the
//! same for a source checkout and sets `CROWDGPT_RS_CUDA_LIBS`, which also turns this off.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Set once the libraries are on the path (or to `0` to keep the loader's own search).
pub const DONE_ENV: &str = "CROWDGPT_RS_CUDA_LIBS";

/// The venv libraries the shim points at, by the names cudarc tries first.
#[derive(Debug, PartialEq, Eq)]
pub struct VenvLibs {
    pub nvrtc: PathBuf,
    pub cublas: PathBuf,
    pub cublas_lt: PathBuf,
}

impl VenvLibs {
    /// `nvidia` is a `site-packages/nvidia` directory. None unless all three libraries are there.
    pub fn in_dir(nvidia: &Path) -> Option<VenvLibs> {
        let libs = VenvLibs {
            nvrtc: nvidia.join("cuda_nvrtc/lib/libnvrtc.so.12"),
            cublas: nvidia.join("cublas/lib/libcublas.so.12"),
            cublas_lt: nvidia.join("cublas/lib/libcublasLt.so.12"),
        };
        [&libs.nvrtc, &libs.cublas, &libs.cublas_lt]
            .iter()
            .all(|p| p.is_file())
            .then_some(libs)
    }

    fn links(&self) -> [(&'static str, &Path); 3] {
        [
            ("libnvrtc.so", self.nvrtc.as_path()),
            ("libcublas.so", self.cublas.as_path()),
            ("libcublasLt.so", self.cublas_lt.as_path()),
        ]
    }
}

/// The venv's `site-packages/nvidia` with the libraries: `CROWDGPT_VENV_NVIDIA` or
/// `CROWDGPT_NVIDIA_DIR` when set, else the first `python3.*` of the CrowdGPT venv under `home`.
pub fn find(home: &Path, explicit: Option<OsString>) -> Option<VenvLibs> {
    if let Some(dir) = explicit.filter(|d| !d.is_empty()) {
        return VenvLibs::in_dir(Path::new(&dir));
    }
    let lib = home.join(".local/share/crowdgpt/.venv/lib");
    let mut pythons: Vec<PathBuf> = std::fs::read_dir(&lib)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("python3."))
        .map(|e| e.path())
        .collect();
    pythons.sort();
    pythons
        .iter()
        .find_map(|py| VenvLibs::in_dir(&py.join("site-packages/nvidia")))
}

/// The new `LD_LIBRARY_PATH`: the shim, the libraries' own directories (for the files they
/// load themselves, such as `libnvrtc-builtins`), then what was there before.
pub fn library_path(shim: &Path, libs: &VenvLibs, old: Option<OsString>) -> OsString {
    let mut dirs: Vec<&Path> = vec![shim];
    for lib in [&libs.nvrtc, &libs.cublas, &libs.cublas_lt] {
        if let Some(d) = lib.parent()
            && !dirs.contains(&d)
        {
            dirs.push(d);
        }
    }
    let mut out = OsString::new();
    for (i, d) in dirs.iter().enumerate() {
        if i > 0 {
            out.push(":");
        }
        out.push(d.as_os_str());
    }
    if let Some(old) = old.filter(|o| !o.is_empty()) {
        out.push(":");
        out.push(old);
    }
    out
}

/// Point the shim's links at the venv libraries. Each link is replaced in one rename, so
/// two programs starting at once never see a missing one.
fn link_shim(shim: &Path, libs: &VenvLibs) -> std::io::Result<()> {
    std::fs::create_dir_all(shim)?;
    for (name, target) in libs.links() {
        let link = shim.join(name);
        if std::fs::read_link(&link).ok().as_deref() == Some(target) {
            continue;
        }
        let tmp = shim.join(format!(".{name}.{}", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        std::os::unix::fs::symlink(target, &tmp)?;
        std::fs::rename(&tmp, &link)?;
    }
    Ok(())
}

/// Start this program again with the venv libraries first on the loader's path.
/// Returns only when there is nothing to do or the new start failed (the loader's own
/// search is then used, as before).
pub fn reexec_with_venv_libs() {
    if std::env::var_os(DONE_ENV).is_some() {
        return;
    }
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return;
    };
    let explicit = std::env::var_os("CROWDGPT_VENV_NVIDIA")
        .or_else(|| std::env::var_os("CROWDGPT_NVIDIA_DIR"));
    let Some(libs) = find(&home, explicit) else {
        return;
    };
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| home.join(".cache"));
    let shim = cache.join("crowdgpt-rs").join("libshim");
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(_) => return,
    };
    if let Err(e) = link_shim(&shim, &libs) {
        eprintln!(
            "[crowdgpt-rs] could not link the venv CUDA libraries in {}: {e}",
            shim.display()
        );
        return;
    }
    use std::os::unix::process::CommandExt;
    let err = std::process::Command::new(&exe)
        .args(std::env::args_os().skip(1))
        .env(
            "LD_LIBRARY_PATH",
            library_path(&shim, &libs, std::env::var_os("LD_LIBRARY_PATH")),
        )
        .env(DONE_ENV, "1")
        .exec();
    eprintln!("[crowdgpt-rs] could not restart with the venv CUDA libraries: {err}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("crowdgpt-cuda-libs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn fake_venv(home: &Path, py: &str, with_cublas: bool) -> PathBuf {
        let nv = home.join(format!(
            ".local/share/crowdgpt/.venv/lib/{py}/site-packages/nvidia"
        ));
        let mut files = vec!["cuda_nvrtc/lib/libnvrtc.so.12"];
        if with_cublas {
            files.extend(["cublas/lib/libcublas.so.12", "cublas/lib/libcublasLt.so.12"]);
        }
        for f in files {
            let p = nv.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"").unwrap();
        }
        nv
    }

    #[test]
    fn finds_the_crowdgpt_venv_libraries() {
        let home = scratch("find");
        let nv = fake_venv(&home, "python3.11", true);
        let libs = find(&home, None).expect("venv libraries");
        assert_eq!(libs.nvrtc, nv.join("cuda_nvrtc/lib/libnvrtc.so.12"));
        assert_eq!(libs.cublas, nv.join("cublas/lib/libcublas.so.12"));
        assert_eq!(libs.cublas_lt, nv.join("cublas/lib/libcublasLt.so.12"));
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn needs_all_three_libraries() {
        let home = scratch("partial");
        fake_venv(&home, "python3.11", false);
        assert_eq!(find(&home, None), None);
        assert_eq!(find(&scratch("none"), None), None);
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn an_explicit_directory_wins() {
        let home = scratch("explicit");
        fake_venv(&home, "python3.11", true);
        let other = fake_venv(&home.join("other"), "python3.12", true);
        let libs = find(&home, Some(other.clone().into_os_string())).expect("explicit libraries");
        assert_eq!(libs.nvrtc, other.join("cuda_nvrtc/lib/libnvrtc.so.12"));
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn shim_and_library_dirs_go_first() {
        let libs = VenvLibs {
            nvrtc: PathBuf::from("/v/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"),
            cublas: PathBuf::from("/v/nvidia/cublas/lib/libcublas.so.12"),
            cublas_lt: PathBuf::from("/v/nvidia/cublas/lib/libcublasLt.so.12"),
        };
        let shim = Path::new("/c/crowdgpt-rs/libshim");
        assert_eq!(
            library_path(shim, &libs, Some("/opt/x".into())),
            OsString::from(
                "/c/crowdgpt-rs/libshim:/v/nvidia/cuda_nvrtc/lib:/v/nvidia/cublas/lib:/opt/x"
            )
        );
        assert_eq!(
            library_path(shim, &libs, Some("".into())),
            OsString::from("/c/crowdgpt-rs/libshim:/v/nvidia/cuda_nvrtc/lib:/v/nvidia/cublas/lib")
        );
    }

    #[test]
    fn shim_links_point_at_the_venv() {
        let home = scratch("shim");
        fake_venv(&home, "python3.11", true);
        let libs = find(&home, None).unwrap();
        let shim = home.join("shim");
        link_shim(&shim, &libs).unwrap();
        link_shim(&shim, &libs).unwrap();
        assert_eq!(
            std::fs::read_link(shim.join("libnvrtc.so")).unwrap(),
            libs.nvrtc
        );
        assert_eq!(
            std::fs::read_link(shim.join("libcublasLt.so")).unwrap(),
            libs.cublas_lt
        );
        assert_eq!(std::fs::read_dir(&shim).unwrap().count(), 3);
        std::fs::remove_dir_all(&home).unwrap();
    }
}
