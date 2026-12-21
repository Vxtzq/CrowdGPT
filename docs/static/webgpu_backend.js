/* WebGPU backend for the browser trainer.
   Always fp32: no optional shader-f16 feature is requested, and no bf16 type exists in WGSL. */
{
const WebGpuBackend = {
  async init(opts = {}) {
    if (!('gpu' in navigator)) throw new Error('WebGPU is not available in this browser.')
    let adapter = await navigator.gpu.requestAdapter({ powerPreference: opts.powerPreference || 'high-performance' })
    if (!adapter) adapter = await navigator.gpu.requestAdapter()
    if (!adapter) throw new Error('No WebGPU adapter found.')
    let info = {}
    try {
      info = adapter.info || (typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo() : {}) || {}
    } catch {}
    const requiredLimits = {}
    for (const key of ['maxBufferSize', 'maxStorageBufferBindingSize']) {
      const v = Number(adapter.limits?.[key] || 0)
      if (v > 0) requiredLimits[key] = v
    }
    const device = await adapter.requestDevice(Object.keys(requiredLimits).length ? { requiredLimits } : {})
    const name = [info.description, info.device, info.vendor, info.architecture].filter(Boolean).join(' ').trim() || 'WebGPU adapter'
    let vramTotal = opts.vramGb || 12
    try {
      const saved = Number(localStorage.getItem('crowdgpt_vram_gb') || 0)
      if (saved > 0) vramTotal = saved
      else if (!opts.vramGb) {
        const param = Number(new URLSearchParams(location.search).get('vram_gb') || 0)
        if (param > 0) vramTotal = param
      }
    } catch {}
    const limits = adapter.limits
    return {
      kind: 'webgpu',
      backend: 'WEBGPU',
      precision: 'fp32',
      name,
      info,
      adapter,
      device,
      features: new Set(adapter.features || []),
      shaderF16: adapter.features ? adapter.features.has('shader-f16') : false,
      limits: {
        maxBufferSize: Number(limits?.maxBufferSize || 0),
        maxStorageBufferBindingSize: Number(limits?.maxStorageBufferBindingSize || 0),
        maxComputeWorkgroupStorageSize: Number(limits?.maxComputeWorkgroupStorageSize || 0),
      },
      vramTotal,
      createBuffer(bytesOrView, usage) {
        const view = bytesOrView instanceof ArrayBuffer ? new Uint8Array(bytesOrView) : bytesOrView
        const size = Math.ceil(Math.max(4, view.byteLength) / 4) * 4
        const buffer = device.createBuffer({ size, usage: usage || (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) })
        device.queue.writeBuffer(buffer, 0, view)
        return buffer
      },
    }
  },
}
window.CrowdGPTWebGPU = WebGpuBackend
}
