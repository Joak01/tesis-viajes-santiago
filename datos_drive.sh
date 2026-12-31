#!/usr/bin/env bash
# Copia los datos entre este equipo y Google Drive, con las mismas carpetas. Se puede interrumpir: retoma lo que falte.
# Uso: ./datos_drive.sh subir|bajar|revisar [--modelos]
set -euo pipefail
cd "$(dirname "$0")"

RAIZ="${DATOS_TESIS:-/data/jortega}"
DRIVE="${DRIVE_TESIS:-gdrive:datos_tesis}"
PATH="$HOME/.local/bin:$PATH"

local_="$RAIZ" remoto="$DRIVE" extra=(--filter-from datos_drive.txt)
[ "${2:-}" = "--modelos" ] && { local_="modelos_autogluon"; remoto="$DRIVE/modelos_autogluon"; extra=(); }
opciones=(--transfers 8 --drive-chunk-size 64M --progress --stats-one-line)

case "${1:-}" in
    subir) rclone copy "$local_" "$remoto" "${extra[@]}" "${opciones[@]}" ;;
    bajar) rclone copy "$remoto" "$local_" "${extra[@]}" "${opciones[@]}" ;;
    revisar) rclone check "$local_" "$remoto" "${extra[@]}" --one-way ;;
    *) sed -n 2,3p "$0"; exit 1 ;;
esac
