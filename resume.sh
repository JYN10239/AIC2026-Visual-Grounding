# A stage can resume only if that stage has a checkpoint.
stage_args() {
    local dir="$OUT/$1"
    RESUME_ARGS=()
    [[ "${RESUME:-0}" == 1 ]] || return 0
    if [[ "$1" == v5 ]]; then
        if [[ -s "$dir/predictions.json" ]]; then RESUME_ARGS+=(--resume); fi
    elif [[ -s "$dir/state.json" && -s "$dir/manifest.json" ]]; then
        RESUME_ARGS+=(--resume)
    elif [[ -e "$dir/state.json" || -e "$dir/manifest.json" ]]; then
        echo "Incomplete checkpoint in $dir. Inspect files or use a fresh OUT." >&2
        return 2
    fi
}
