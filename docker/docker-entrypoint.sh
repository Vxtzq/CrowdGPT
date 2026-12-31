#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${CROWDGPT_APP_DIR:-/app}"
DATA_DIR="${CROWDGPT_DATA_DIR:-/data}"
USER_NAME=crowd
SELF=/usr/local/bin/docker-entrypoint.sh

log() { printf '[entrypoint] %s\n' "$*" >&2; }
# True for 1, true, yes or on in any case, the same words the client accepts.
is_on() {
    case "$(printf '%s' "${1:-}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')" in
        1|true|yes|on) return 0 ;;
    esac
    return 1
}
# False only for 0, false, no or off in any case, so a switch that defaults on stays on otherwise.
not_off() {
    case "$(printf '%s' "${1:-}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')" in
        0|false|no|off) return 1 ;;
    esac
    return 0
}

# Unset empty hardware-selector variables so CUDA/HIP/SYCL/OpenMP do not treat "" as 0 devices/threads.
for _var in CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES \
            HSA_OVERRIDE_GFX_VERSION ONEAPI_DEVICE_SELECTOR ZE_AFFINITY_MASK OMP_NUM_THREADS; do
    if [ -z "${!_var:-}" ]; then
        unset "$_var"
    fi
done
unset _var

# NOTE: The following variables are consumed directly by client.py and are NOT
# translated into CLI flags below:
#   CROWDGPT_ENGRAM      - enables/disables engram training (default: 1)
#   CROWDGPT_PASSWORD    - password for --user login
#   CROWDGPT_TOKEN       - pre-existing bearer token
#   CROWDGPT_ROCM_AUTOUPDATE - deprecated; on ROCm the client reads 0 as CROWDGPT_NO_UPDATE=1

if [ "$(id -u)" = "0" ]; then
    # 1. Optional NVIDIA device node creation for hosts without nvidia-container-toolkit.
    if [ "${CROWDGPT_MKNOD_NVIDIA:-0}" = "1" ] && [ -e /proc/driver/nvidia/version ]; then
        nv_major=$(awk '$2=="nvidia" {print $1; exit}' /proc/devices)
        uvm_major=$(awk '$2=="nvidia-uvm" {print $1; exit}' /proc/devices)
        if [ -n "$nv_major" ]; then
            [ -e /dev/nvidiactl ] || mknod -m 666 /dev/nvidiactl c "$nv_major" 255 || true
            [ -e /dev/nvidia0 ]   || mknod -m 666 /dev/nvidia0 c "$nv_major" 0 || true
        fi
        if [ -n "$uvm_major" ]; then
            [ -e /dev/nvidia-uvm ]       || mknod -m 666 /dev/nvidia-uvm c "$uvm_major" 0 || true
            [ -e /dev/nvidia-uvm-tools ] || mknod -m 666 /dev/nvidia-uvm-tools c "$uvm_major" 1 || true
        fi
    fi

    # 2. Match host GPU device GIDs (/dev/kfd, /dev/dri/*) so `gosu` preserves device access.
    for dev in /dev/kfd /dev/dri/renderD* /dev/dri/card*; do
        [ -e "$dev" ] || continue
        gid=$(stat -c '%g' "$dev" 2>/dev/null || true)
        [ -n "$gid" ] && [ "$gid" != "0" ] || continue
        grp=$(getent group "$gid" | cut -d: -f1 || true)
        if [ -z "$grp" ]; then
            grp="hostgpu_${gid}"
            groupadd -g "$gid" "$grp" 2>/dev/null || true
        fi
        usermod -aG "$grp" "$USER_NAME" 2>/dev/null || true
    done

    # 3. Ensure persistent directories and /app/checkpoints -> /data/checkpoints symlink exist.
    mkdir -p "$DATA_DIR/checkpoints" "$DATA_DIR/hf_home" \
             "$DATA_DIR/torch_home" "$DATA_DIR/cuda_cache" "$DATA_DIR/cache"
    if [ ! -L "$APP_DIR/checkpoints" ]; then
        rm -rf "$APP_DIR/checkpoints"
        ln -sfn "$DATA_DIR/checkpoints" "$APP_DIR/checkpoints"
    fi

    chown -R "$USER_NAME:$USER_NAME" "$DATA_DIR" "/home/$USER_NAME" 2>/dev/null || true

    exec gosu "$USER_NAME" "$SELF" "$@"
fi

# Updates are on unless CROWDGPT_NO_UPDATE=1. CROWDGPT_ROCM_AUTOUPDATE is deprecated and no longer set
# here: the client warns whenever it is set and, on a ROCm build of PyTorch only, reads 0 as
# CROWDGPT_NO_UPDATE=1 (the entrypoint cannot tell the backend, so it leaves that to the client).
# An empty value from Compose counts as unset.
[ -z "${CROWDGPT_ROCM_AUTOUPDATE:-}" ] && unset CROWDGPT_ROCM_AUTOUPDATE

# What the client's signed updater replaces: client.py and client.html, and the crowdgpt package
# whose client code client.py brings to its own version at start. Everything else comes from the image.
UPDATABLE=(client.html crowdgpt client.py)

# Prints nothing when the file is missing or has no version.
client_version() {
    [ -f "$1" ] || return 0
    sed -n "s/^CLIENT_VERSION = [\"']\([^\"']*\)[\"'].*/\1/p" "$1" | head -n 1
}

# The client runs from $DATA_DIR/client so that updates it installs survive a new container.
# A newer image replaces an older client there; a client the updater installed that is newer
# than the image is kept.
prepare_client_dir() {
    local dir="$1" image_v data_v name src
    mkdir -p "$dir"
    image_v=$(client_version "$APP_DIR/client.py")
    data_v=$(client_version "$dir/client.py")
    if [ -z "$data_v" ] || { [ "$image_v" != "$data_v" ] &&
         [ "$(printf '%s\n%s\n' "$image_v" "$data_v" | sort -V | tail -n 1)" = "$image_v" ]; }; then
        log "installing client ${image_v:-?} from the image into $dir"
        # Stage every copy into *.new first so a failed copy leaves the existing install intact.
        for name in "${UPDATABLE[@]}"; do
            rm -rf "$dir/$name.new" "$dir/$name.old"
            if [ -e "$APP_DIR/$name" ]; then
                cp -r "$APP_DIR/$name" "$dir/$name.new"
            fi
        done
        # Swap each staged entry into place, updating client.py last so its CLIENT_VERSION commits the upgrade.
        for name in "${UPDATABLE[@]}"; do
            if [ -e "$dir/$name.new" ]; then
                if [ -L "$dir/$name" ]; then
                    rm -f "$dir/$name"
                    mv -f "$dir/$name.new" "$dir/$name"
                elif [ -e "$dir/$name" ] && { [ -d "$dir/$name" ] || [ -d "$dir/$name.new" ]; }; then
                    mv -f "$dir/$name" "$dir/$name.old"
                    if ! mv -f "$dir/$name.new" "$dir/$name"; then
                        mv -f "$dir/$name.old" "$dir/$name" || true
                        return 1
                    fi
                    rm -rf "$dir/$name.old"
                else
                    mv -f "$dir/$name.new" "$dir/$name"
                fi
            else
                rm -rf "$dir/$name"
            fi
        done
    else
        log "running client $data_v from $dir (the image has ${image_v:-?})"
    fi

    # Link the rest of the image, replacing the links an older image left.
    find "$dir" -maxdepth 1 -type l -delete
    for src in "$APP_DIR"/*; do
        name=${src##*/}
        case " ${UPDATABLE[*]} checkpoints __pycache__ " in
            *" $name "*) continue ;;
        esac
        # -f replaces regular files an older container may have auto-downloaded via _ensure_extra_modules
        ln -sfn "$src" "$dir/$name"
    done
    ln -s "$DATA_DIR/checkpoints" "$dir/checkpoints"
}

if is_on "${CROWDGPT_NO_UPDATE:-0}"; then
    cd "$APP_DIR"
else
    prepare_client_dir "$DATA_DIR/client"
    cd "$DATA_DIR/client"
fi

# If the caller passed an executable command (python, bash, nvidia-smi, rocminfo, ...), run it.
if [ "$#" -gt 0 ] && [ "${1#-}" = "$1" ] && command -v "$1" >/dev/null 2>&1; then
    exec "$@"
fi

# Non-fatal device sanity check.
backend="${CROWDGPT_BACKEND:-auto}"
case "$backend" in
    cuda) [ -e /dev/nvidia0 ] || log "WARNING: /dev/nvidia0 missing; CUDA may not be available" ;;
    rocm)
        [ -e /dev/kfd ] || log "WARNING: /dev/kfd missing; ROCm will not work"
        [ -e /dev/dri ] || log "WARNING: /dev/dri missing; ROCm will not work"
        ;;
    xpu)  [ -e /dev/dri ] || log "WARNING: /dev/dri missing; XPU will not work" ;;
esac

args=(python client.py --headless)

[ -n "${CROWDGPT_SERVER:-}" ] && args+=(--server "$CROWDGPT_SERVER")
if [ -n "${CROWDGPT_BACKEND:-}" ] && [ "$CROWDGPT_BACKEND" != "auto" ]; then
    args+=(--backend "$CROWDGPT_BACKEND")
fi
[ -n "${CROWDGPT_VRAM_GB:-}" ]          && args+=(--vram-gb "$CROWDGPT_VRAM_GB")
[ -n "${CROWDGPT_ROUNDS:-}" ]           && args+=(--rounds "$CROWDGPT_ROUNDS")
[ -n "${CROWDGPT_USER:-}" ]             && args+=(--user "$CROWDGPT_USER")
is_on "${CROWDGPT_NO_UPDATE:-0}"        && args+=(--no-update)
not_off "${CROWDGPT_NO_TOKENIZER:-1}"   && args+=(--no-tokenizer)
is_on "${CROWDGPT_NO_TUI:-0}"           && args+=(--no-tui)
is_on "${CROWDGPT_DEBUG:-0}"            && args+=(--debug)
is_on "${CROWDGPT_WEB:-0}"              && args+=(--web --no-tui)

# Fall back to anonymous training only when no token, user, or saved session exists.
if [ -z "${CROWDGPT_TOKEN:-}" ] && [ -z "${CROWDGPT_USER:-}" ] \
   && not_off "${CROWDGPT_ANON:-1}" \
   && [ ! -f "$DATA_DIR/checkpoints/auth_token.json" ]; then
    args+=(--anon)
fi

if [ -n "${CROWDGPT_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    args+=(${CROWDGPT_EXTRA_ARGS})
fi

exec "${args[@]}" "$@"
