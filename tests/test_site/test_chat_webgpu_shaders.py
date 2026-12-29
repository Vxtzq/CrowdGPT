"""Guards against WGSL shared-memory vector data races in the chat WebGPU shaders.

In WGSL (section 12.3.1), a `vec4<f32>` is a single memory location. Concurrent dynamic
component writes such as `tileA[idx][r & 3u] = val` from sibling threads in a workgroup
are undefined behaviour and lower to racy 128-bit read-modify-writes on Apple Metal MSL
(macOS Firefox and Chromium), corrupting every odd column of tiled matmul outputs.
"""
from __future__ import annotations

import hashlib
import pathlib
import re
import unittest

DOCS = pathlib.Path(__file__).resolve().parents[2] / "docs"
CHAT_STATIC = DOCS / "static" / "chat"
CHAT_PAGES = [
    DOCS / "chat" / "index.html",
    DOCS / "de" / "chat" / "index.html",
    DOCS / "es" / "chat" / "index.html",
    DOCS / "fr" / "chat" / "index.html",
    DOCS / "ja" / "chat" / "index.html",
    DOCS / "pt" / "chat" / "index.html",
    DOCS / "zh" / "chat" / "index.html",
]


class ChatWebGPUShadersTest(unittest.TestCase):
    def test_no_vector_workgroup_arrays_in_chat_wgsl(self):
        vec_wg = re.compile(r"var<workgroup>[^;]*\bvec[234]\s*<")
        for name in ("webgpu_kernels.js", "webgpu_v17.js"):
            src = (CHAT_STATIC / name).read_text(encoding="utf-8")
            matches = vec_wg.findall(src)
            self.assertEqual(
                matches,
                [],
                f"{name} uses vector-typed var<workgroup> storage (data race on Apple Metal): {matches}",
            )

    def test_chat_pages_cache_bust_webgpu_kernels(self):
        lf_bytes = (CHAT_STATIC / "webgpu_kernels.js").read_bytes().replace(b"\r\n", b"\n")
        want_hash = hashlib.sha256(lf_bytes).hexdigest()[:12]
        pat = re.compile(r'static/chat/webgpu_kernels\.js\?v=([0-9a-f]{12})"')
        for page in CHAT_PAGES:
            html = page.read_text(encoding="utf-8")
            m = pat.search(html)
            self.assertIsNotNone(m, f"missing webgpu_kernels.js?v= script tag in {page}")
            self.assertEqual(
                m.group(1),
                want_hash,
                f"stale cache-buster in {page.relative_to(DOCS)}: got {m.group(1)}, expected {want_hash}",
            )


if __name__ == "__main__":
    unittest.main()
