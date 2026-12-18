#!/usr/bin/env python3
# tu_codegen_id.py <output header> <mesa source root>: a hash of the sources that decide what Turnip's shader compiles produce and how its pipeline cache stores
# them (nx2android). It names the pipeline cache (tu_device.cc tu_device_get_build_id) instead of the whole library's build id, so a driver build that changes
# none of these keeps the cache (no warm pass again), and one that changes any of them gets a new one (no stale binaries). The header is rewritten only when
# the hash changes, so an unrelated edit rebuilds nothing.
import hashlib, os, sys
out, root = sys.argv[1], sys.argv[2]
DIRS = ['src/compiler', 'src/freedreno/ir3', 'src/freedreno/common', 'src/freedreno/registers', 'src/vulkan/runtime', 'src/util']
FILES = ['tu_shader.cc', 'tu_shader.h', 'tu_pipeline.cc', 'tu_pipeline.h', 'tu_descriptor_set.cc', 'tu_descriptor_set.h', 'tu_device.cc', 'tu_device.h',
         'tu_common.h', 'tu_nir_lower_demote_samples.cc', 'tu_nir_lower_multiview.cc', 'tu_nir_lower_ray_query.cc', 'tu_mesh.cc', 'tu_mesh.h', 'tu_util.cc', 'tu_util.h',
         'tu_formats.cc', 'tu_formats.h', 'tu_cs.cc', 'tu_cs.h', 'meson.build']
EXT = ('.c', '.cc', '.cpp', '.h', '.hpp', '.py', '.xml', '.y', '.l', '.build')
paths = []
for d in DIRS:
    for base, dirs, files in os.walk(os.path.join(root, d)):
        dirs[:] = sorted(x for x in dirs if x not in ('tests', 'ci', '__pycache__'))
        paths += [os.path.join(base, f) for f in sorted(files) if f.endswith(EXT)]
paths += [os.path.join(root, 'src/freedreno/vulkan', f) for f in FILES]
h = hashlib.sha256()
for p in sorted(paths):
    if not os.path.isfile(p): continue
    h.update(os.path.relpath(p, root).encode() + b'\0'); h.update(open(p, 'rb').read()); h.update(b'\0')
line = '#define TU_CODEGEN_ID "%s"\n' % h.hexdigest()[:40]
try: old = open(out).read()
except OSError: old = ''
if old != line: open(out, 'w').write(line)
