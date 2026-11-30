#!/usr/bin/env bash
set -euo pipefail
ROOT="${FLASHVSR_POD_DIR:-/opt/flashvsr-pod}"
[[ -x "$ROOT/venv/bin/python" && -f "$ROOT/target.json" && -f "$ROOT/restart-comfyui.sh" ]] || { echo 'Existing FlashVSR Pod installation not found; use the new full installer on a new Pod.'; exit 1; }
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
BASE='https://raw.githubusercontent.com/yoko85yoko85yoko85-debug/flashvsr-runpod/dd913a7501a89d9fb7ef4847b68608122a04428d/pod'
for file in node.py media.py engine.py FlashVSR-Pod-Turbo.json; do
 curl -fL --retry 3 "$BASE/$file" -o "$TMP/$file"
done
"$ROOT/venv/bin/python" -m py_compile "$TMP/node.py" "$TMP/media.py" "$TMP/engine.py"
"$ROOT/venv/bin/python" - "$ROOT" "$TMP" <<'UPDATE'
import json,shutil,sys,time
from pathlib import Path
root=Path(sys.argv[1]);tmp=Path(sys.argv[2])
comfy=Path(json.loads((root/'target.json').read_text())['comfy'])
module=comfy/'custom_nodes/flashvsr_pod_turbo'
if not (module/'__init__.py').is_file():raise SystemExit('FlashVSR node not found')
backup=root/'backups'/('4k-3x-'+str(time.time_ns()));backup.mkdir(parents=True)
for source,name in [(module/'__init__.py','node.py'),(root/'media.py','media.py'),(root/'engine.py','engine.py')]:
 if source.exists():shutil.copy2(source,backup/name)
text=(tmp/'node.py').read_text().replace("RUNTIME=Path(os.environ.get('FLASHVSR_POD_DIR','/opt/flashvsr-pod'))",'RUNTIME=Path('+repr(str(root))+')')
(module/'__init__.py').write_text(text)
(root/'node.py').write_text(text)
for name in ['media.py','engine.py']:shutil.copy2(tmp/name,root/name)
dest=comfy/'user/default/workflows';dest.mkdir(parents=True,exist_ok=True)
shutil.copy2(tmp/'FlashVSR-Pod-Turbo.json',dest/'FlashVSR-Pod-Turbo-4K.json')
print('Updated: 1.5x/2x/3x/4x,4K output,5-minute inputs,120-minute default timeout (adjustable1-720).')
print('Old code backup:',backup,'; no models or packages downloaded.')
UPDATE
bash "$ROOT/restart-comfyui.sh"
echo 'Reload ComfyUI, then open FlashVSR-Pod-Turbo-4K.json.'
echo '4K/long-clip GPU inference is not yet verified; first test a short clip.'
