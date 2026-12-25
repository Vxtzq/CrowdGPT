/* WebGPU backend for the browser trainer.
   Always fp32: no optional shader-f16 feature is requested, and no bf16 type exists in WGSL. */
{
const WebGpuBackend = {
  async init(opts = {}) {
    if (!('gpu' in navigator)) throw new Error('WebGPU is not available in this browser.')
    let adapter = await navigator.gpu.requestAdapter({ powerPreference: opts.powerPreference || 'high-performance' })
    if (!adapter) adapter = await navigator.gpu.requestAdapter()
    if (!adapter) throw new Error('No WebGPU adapter found. On Linux Chrome, retry with --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan.')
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
    const software = /swiftshader|llvmpipe|software/i.test(name) || /swiftshader/i.test(String(info.architecture || ''))
    let vramTotal = opts.vramGb || 12
    try {
      const saved = Number(localStorage.getItem('crowdgpt_vram_gb') || 0)
      if (saved > 0) vramTotal = saved
      else if (!opts.vramGb) {
        const param = Number(new URLSearchParams(location.search).get('vram_gb') || 0)
        if (param > 0) vramTotal = param
      }
    } catch {}
    try {
      device.lost.then(info => {
        const message = info?.message || info?.reason || 'unknown reason'
        console.error('WebGPU device lost:', info)
        window.dispatchEvent(new CustomEvent('crowdgpt-gpu-lost', { detail: { message } }))
      })
    } catch {}
    const limits = adapter.limits
    const vram = { allocated: 0, peak: 0, buffers: 0 }
    const rawCreateBuffer = device.createBuffer.bind(device)
    device.createBuffer = (desc = {}) => {
      const size = Math.max(4, Number(desc?.size) || 0)
      const buffer = rawCreateBuffer(desc)
      vram.allocated += size
      vram.buffers += 1
      if (vram.allocated > vram.peak) vram.peak = vram.allocated
      let released = false
      const rawDestroy = buffer.destroy.bind(buffer)
      try {
        Object.defineProperty(buffer, 'destroy', {
          configurable: true,
          value() {
            if (!released) {
              released = true
              vram.allocated = Math.max(0, vram.allocated - size)
              vram.buffers = Math.max(0, vram.buffers - 1)
            }
            rawDestroy()
          },
        })
      } catch {}
      return buffer
    }
    return {
      kind: 'webgpu',
      backend: 'WEBGPU',
      precision: 'fp32',
      name,
      software,
      info,
      adapter,
      device,
      features: new Set(adapter.features || []),
      shaderF16: adapter.features ? adapter.features.has('shader-f16') : false,
      limits: {
        maxBufferSize: Number(device.limits?.maxBufferSize || limits?.maxBufferSize || 0),
        maxStorageBufferBindingSize: Number(device.limits?.maxStorageBufferBindingSize || limits?.maxStorageBufferBindingSize || 0),
        maxComputeWorkgroupStorageSize: Number(device.limits?.maxComputeWorkgroupStorageSize || limits?.maxComputeWorkgroupStorageSize || 0),
      },
      vramTotal,
      vramStats: vram,
      get vramUsedGb() { return vram.allocated / 1073741824 },
      get vramPeakGb() { return vram.peak / 1073741824 },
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
