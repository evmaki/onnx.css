import {
  bindInputs,
  compileOnnx,
  decodeTensor,
  readOutputs,
  type CompiledModel,
} from './compiler.ts'

const engine = document.querySelector<HTMLDivElement>('[data-onnx-css-engine]')!
const modelStyles = document.querySelector<HTMLStyleElement>('#model-styles')!
const toast = document.querySelector<HTMLDivElement>('#toast')!

let mnistModel: CompiledModel | null = null
let vaeModel: CompiledModel | null = null
let vadModel: CompiledModel | null = null
type DemoName = 'classifier' | 'vae' | 'vad'
let activeDemo: DemoName | null = null
let renderVae: (() => void) | null = null

function showToast(message: string, isError = false): void {
  toast.textContent = message
  toast.className = isError ? 'visible error' : 'visible'
  window.setTimeout(() => { toast.className = '' }, 3200)
}

function installModel(model: CompiledModel): void {
  modelStyles.textContent = model.css
  engine.removeAttribute('style')
}

function hideCompiledDemos(): void {
  document.querySelector<HTMLElement>('#compiled-demo')!.hidden = true
  document.querySelector<HTMLElement>('#compiled-vae')!.hidden = true
  document.querySelector<HTMLElement>('#compiled-vad')!.hidden = true
}

async function compileMnistDemo(): Promise<void> {
  const button = document.querySelector<HTMLButtonElement>('#compile-model')!
  const status = document.querySelector<HTMLElement>('#compile-status')!
  const select = document.querySelector<HTMLSelectElement>('#demo-model')!
  button.disabled = true
  select.disabled = true
  button.classList.add('compiling')
  button.querySelector('span')!.textContent = 'Compiling…'
  status.textContent = 'Loading ONNX and generating CSS properties'
  hideCompiledDemos()
  modelStyles.textContent = ''
  await new Promise((resolve) => window.setTimeout(resolve, 0))
  try {
    if (!mnistModel) {
      const response = await fetch('./examples/mnist-8.onnx')
      if (!response.ok) throw new Error('Could not load the MNIST model.')
      mnistModel = compileOnnx(await response.arrayBuffer())
      renderDemoCss(mnistModel, 'mnist-8.onnx')
    }
    installModel(mnistModel)
    setupCanvas()
    document.querySelector<HTMLElement>('#compiled-demo')!.hidden = false
    document.querySelector('#model-summary')!.textContent = `${mnistModel.nodeCount} nodes · ${mnistModel.propertyCount.toLocaleString()} CSS properties`
    button.classList.remove('compiling')
    button.classList.add('compiled')
    button.querySelector('span')!.textContent = 'Compiled'
    status.textContent = `${formatBytes(mnistModel.css.length)} stylesheet ready · draw a digit below`
    select.disabled = false
    activeDemo = 'classifier'
    showToast('MNIST compiled to CSS')
    document.querySelector('#compiled-demo')!.scrollIntoView({ behavior: 'smooth', block: 'start' })
  } catch (error) {
    button.disabled = false
    select.disabled = false
    button.classList.remove('compiling')
    button.querySelector('span')!.textContent = 'Try again'
    status.textContent = 'Compilation failed'
    showToast(error instanceof Error ? error.message : 'Could not compile MNIST.', true)
  }
}

async function compileVaeDemo(): Promise<void> {
  const button = document.querySelector<HTMLButtonElement>('#compile-model')!
  const status = document.querySelector<HTMLElement>('#compile-status')!
  const select = document.querySelector<HTMLSelectElement>('#demo-model')!
  button.disabled = true
  select.disabled = true
  button.classList.add('compiling')
  button.querySelector('span')!.textContent = 'Compiling…'
  status.textContent = 'Loading the pretrained decoder and generating CSS properties'
  hideCompiledDemos()
  modelStyles.textContent = ''
  await new Promise((resolve) => window.setTimeout(resolve, 0))
  try {
    if (!vaeModel) {
      const response = await fetch('./examples/mnist-vae-decoder.onnx')
      if (!response.ok) throw new Error('Could not load the MNIST VAE decoder.')
      vaeModel = compileOnnx(await response.arrayBuffer())
      renderVaeCss(vaeModel)
    }
    installModel(vaeModel)
    setupVaeControls(vaeModel)
    document.querySelector<HTMLElement>('#compiled-vae')!.hidden = false
    document.querySelector('#vae-model-summary')!.textContent = `${vaeModel.nodeCount} nodes · ${vaeModel.propertyCount.toLocaleString()} CSS properties`
    button.classList.remove('compiling')
    button.classList.add('compiled')
    button.querySelector('span')!.textContent = 'Compiled'
    status.textContent = `${formatBytes(vaeModel.css.length)} stylesheet ready · move through latent space below`
    select.disabled = false
    activeDemo = 'vae'
    showToast('MNIST VAE compiled to CSS')
    document.querySelector('#compiled-vae')!.scrollIntoView({ behavior: 'smooth', block: 'start' })
  } catch (error) {
    button.disabled = false
    select.disabled = false
    button.classList.remove('compiling')
    button.querySelector('span')!.textContent = 'Try again'
    status.textContent = 'Compilation failed'
    showToast(error instanceof Error ? error.message : 'Could not compile the MNIST VAE.', true)
  }
}

async function compileVadDemo(): Promise<void> {
  const button = document.querySelector<HTMLButtonElement>('#compile-model')!
  const status = document.querySelector<HTMLElement>('#compile-status')!
  const select = document.querySelector<HTMLSelectElement>('#demo-model')!
  button.disabled = true
  select.disabled = true
  button.classList.add('compiling')
  button.querySelector('span')!.textContent = 'Compiling…'
  status.textContent = 'Loading fixed Silero VAD and generating CSS properties'
  hideCompiledDemos()
  modelStyles.textContent = ''
  await new Promise((resolve) => window.setTimeout(resolve, 0))
  try {
    if (!vadModel) {
      const response = await fetch('./examples/silero-vad-v6.2.1-8k-fixed.onnx')
      if (!response.ok) throw new Error('Could not load the fixed Silero VAD model.')
      vadModel = compileOnnx(await response.arrayBuffer())
      renderVadCss(vadModel)
    }
    installModel(vadModel)
    setupVadControls(vadModel)
    document.querySelector<HTMLElement>('#compiled-vad')!.hidden = false
    document.querySelector('#vad-model-summary')!.textContent = `${vadModel.nodeCount} nodes · ${vadModel.propertyCount.toLocaleString()} CSS properties`
    button.classList.remove('compiling')
    button.classList.add('compiled')
    button.querySelector('span')!.textContent = 'Compiled'
    status.textContent = `${formatBytes(vadModel.css.length)} stylesheet ready · load audio below`
    select.disabled = false
    activeDemo = 'vad'
    showToast('Silero VAD compiled to CSS')
    document.querySelector('#compiled-vad')!.scrollIntoView({ behavior: 'smooth', block: 'start' })
  } catch (error) {
    button.disabled = false
    select.disabled = false
    button.classList.remove('compiling')
    button.querySelector('span')!.textContent = 'Try again'
    status.textContent = 'Compilation failed'
    showToast(error instanceof Error ? error.message : 'Could not compile Silero VAD.', true)
  }
}

function setupCompiler(): void {
  const fileInput = document.querySelector<HTMLInputElement>('#model-file')
  const dropZone = document.querySelector<HTMLLabelElement>('#drop-zone')
  if (!fileInput || !dropZone) return

  const load = async (file: File): Promise<void> => {
    try {
      document.querySelector('#model-status')!.textContent = `Compiling ${file.name}…`
      const model = compileOnnx(await file.arrayBuffer())
      installModel(model)
      showCompilerResult(model, file.name)
      showToast(`${file.name} compiled to CSS`)
    } catch (error) {
      document.querySelector('#model-status')!.textContent = 'Compilation failed'
      showToast(error instanceof Error ? error.message : 'Could not compile this model.', true)
    }
  }

  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0]
    if (file) void load(file)
  })
  for (const eventName of ['dragenter', 'dragover']) dropZone.addEventListener(eventName, (event) => {
    event.preventDefault()
    dropZone.classList.add('dragging')
  })
  for (const eventName of ['dragleave', 'drop']) dropZone.addEventListener(eventName, (event) => {
    event.preventDefault()
    dropZone.classList.remove('dragging')
  })
  dropZone.addEventListener('drop', (event) => {
    const file = event.dataTransfer?.files[0]
    if (file) void load(file)
  })
}

function modelSummary(model: CompiledModel): string {
  return `${model.nodeCount} nodes · ${model.propertyCount.toLocaleString()} properties · ${model.inputDims.join('×')} → ${model.outputVars.length}`
}

function showCompilerResult(model: CompiledModel, label: string): void {
  document.querySelector<HTMLElement>('#compile-empty')!.hidden = true
  document.querySelector<HTMLElement>('#compile-result')!.hidden = false
  document.querySelector('#model-status')!.textContent = `${label} · ${modelSummary(model)}`
  document.querySelector('#stat-nodes')!.textContent = String(model.nodeCount)
  document.querySelector('#stat-properties')!.textContent = model.propertyCount.toLocaleString()
  document.querySelector('#stat-size')!.textContent = formatBytes(model.css.length)
  const previewLength = 18_000
  const truncated = model.css.length > previewLength
  document.querySelector('#css-output')!.textContent = `${model.css.slice(0, previewLength)}${truncated ? '\n\n/* … PREVIEW TRUNCATED — COPY OR DOWNLOAD THE FULL STYLESHEET … */' : ''}`
  document.querySelector('#preview-note')!.textContent = truncated ? `· truncated at ${formatBytes(previewLength)}` : '· complete file'
  document.querySelector<HTMLButtonElement>('#copy-button')!.onclick = async () => {
    await navigator.clipboard.writeText(model.css)
    showToast('Generated CSS copied')
  }
  document.querySelector<HTMLButtonElement>('#download-button')!.onclick = () => downloadCss(model.css, label)
  renderGenericInput(model)
}

function renderGenericInput(model: CompiledModel): void {
  const host = document.querySelector<HTMLDivElement>('#generic-input')!
  if (model.inputSize > 32) {
    host.innerHTML = `<div class="generic-inference"><div><strong>Optional inference</strong><span>Bind a serialized ONNX TensorProto.</span></div><label for="tensor-file">Load .pb<input id="tensor-file" type="file" accept=".pb,application/octet-stream"></label><div id="generic-output"></div></div>`
    host.querySelector<HTMLInputElement>('#tensor-file')!.addEventListener('change', async (event) => {
      const file = (event.currentTarget as HTMLInputElement).files?.[0]
      if (!file) return
      try {
        const tensor = decodeTensor(await file.arrayBuffer())
        bindInputs(engine, model, tensor.values)
        renderGenericOutputs(readOutputs(engine, model))
      } catch (error) {
        showToast(error instanceof Error ? error.message : 'Could not bind input tensor.', true)
      }
    })
    return
  }
  host.innerHTML = `<div class="generic-inference"><div><strong>Live inputs</strong><span>Values bind to CSS custom properties.</span></div><div class="mini-inputs">${Array.from({ length: model.inputSize }, (_, index) => `<label>${index}<input type="number" step="0.01" value="0" data-input="${index}"></label>`).join('')}</div><div id="generic-output"></div></div>`
  const update = (): void => {
    const values = [...host.querySelectorAll<HTMLInputElement>('[data-input]')].map((input) => Number(input.value))
    bindInputs(engine, model, values)
    renderGenericOutputs(readOutputs(engine, model))
  }
  host.querySelectorAll<HTMLInputElement>('[data-input]').forEach((input) => input.addEventListener('input', update))
  update()
}

function renderGenericOutputs(values: number[]): void {
  const output = document.querySelector<HTMLDivElement>('#generic-output')
  if (output) output.innerHTML = `<span>CSS output</span><code>${values.map((value) => value.toFixed(5)).join(', ')}</code>`
}

function formatBytes(bytes: number): string {
  return bytes > 1_000_000 ? `${(bytes / 1_000_000).toFixed(1)} MB` : `${(bytes / 1_000).toFixed(1)} KB`
}

function downloadCss(css: string, label: string): void {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([css], { type: 'text/css' }))
  link.download = `${label.replace(/\.onnx$/i, '')}.css`
  link.click()
  URL.revokeObjectURL(link.href)
}

function renderDemoCss(model: CompiledModel, label: string): void {
  const previewLength = 18_000
  const truncated = model.css.length > previewLength
  document.querySelector('#demo-css-output')!.textContent = `${model.css.slice(0, previewLength)}${truncated ? '\n\n/* … PREVIEW TRUNCATED — DOWNLOAD THE FULL STYLESHEET … */' : ''}`
  document.querySelector('#demo-css-summary')!.textContent = `${formatBytes(model.css.length)} total · ${model.propertyCount.toLocaleString()} typed properties · ${formatBytes(Math.min(previewLength, model.css.length))} visible`
  document.querySelector<HTMLButtonElement>('#demo-copy-css')!.onclick = async () => {
    await navigator.clipboard.writeText(model.css)
    showToast('Full demo CSS copied')
  }
  document.querySelector<HTMLButtonElement>('#demo-download-css')!.onclick = () => downloadCss(model.css, label)
}

function renderVaeCss(model: CompiledModel): void {
  const previewLength = 18_000
  const truncated = model.css.length > previewLength
  document.querySelector('#vae-css-output')!.textContent = `${model.css.slice(0, previewLength)}${truncated ? '\n\n/* … PREVIEW TRUNCATED — DOWNLOAD THE FULL STYLESHEET … */' : ''}`
  document.querySelector('#vae-css-summary')!.textContent = `${formatBytes(model.css.length)} total · ${model.propertyCount.toLocaleString()} typed properties · ${formatBytes(Math.min(previewLength, model.css.length))} visible`
  document.querySelector<HTMLButtonElement>('#vae-copy-css')!.onclick = async () => {
    await navigator.clipboard.writeText(model.css)
    showToast('Full decoder CSS copied')
  }
  document.querySelector<HTMLButtonElement>('#vae-download-css')!.onclick = () => downloadCss(model.css, 'mnist-vae-decoder.onnx')
}

function renderVadCss(model: CompiledModel): void {
  const previewLength = 18_000
  const truncated = model.css.length > previewLength
  document.querySelector('#vad-css-output')!.textContent = `${model.css.slice(0, previewLength)}${truncated ? '\n\n/* … PREVIEW TRUNCATED — DOWNLOAD THE FULL STYLESHEET … */' : ''}`
  document.querySelector('#vad-css-summary')!.textContent = `${formatBytes(model.css.length)} total · ${model.propertyCount.toLocaleString()} typed properties · ${formatBytes(Math.min(previewLength, model.css.length))} visible`
  document.querySelector<HTMLButtonElement>('#vad-copy-css')!.onclick = async () => {
    await navigator.clipboard.writeText(model.css)
    showToast('Full VAD CSS copied')
  }
  document.querySelector<HTMLButtonElement>('#vad-download-css')!.onclick = () => downloadCss(model.css, 'silero-vad-v6.2.1-8k-fixed.css')
}

function setupVadControls(model: CompiledModel): void {
  const sampleRate = 8_000
  const frameSize = 256
  const contextSize = 32
  const modelInputSize = contextSize + frameSize
  const input = document.querySelector<HTMLInputElement>('#vad-audio')!
  if (input.dataset.ready) return
  input.dataset.ready = 'true'
  const position = document.querySelector<HTMLInputElement>('#vad-position')!
  const analyze = document.querySelector<HTMLButtonElement>('#analyze-audio')!
  const canvas = document.querySelector<HTMLCanvasElement>('#vad-waveform')!
  const context = canvas.getContext('2d')!
  let samples = new Float32Array(0)
  let playbackContext: AudioContext | null = null
  let playbackSource: AudioBufferSourceNode | null = null

  const selectedWindow = (): Float32Array => {
    const start = Number(position.value)
    const modelInput = new Float32Array(modelInputSize)
    const contextStart = Math.max(0, start - contextSize)
    const availableContext = start - contextStart
    modelInput.set(samples.subarray(contextStart, start), contextSize - availableContext)
    modelInput.set(samples.subarray(start, start + frameSize), contextSize)
    return modelInput
  }

  const drawWindow = (): void => {
    const chunk = selectedWindow().subarray(contextSize)
    context.clearRect(0, 0, canvas.width, canvas.height)
    context.fillStyle = '#111418'
    context.fillRect(0, 0, canvas.width, canvas.height)
    context.strokeStyle = '#c9ff33'
    context.lineWidth = 2
    context.beginPath()
    chunk.forEach((value, index) => {
      const x = index / (chunk.length - 1) * canvas.width
      const y = canvas.height / 2 - value * canvas.height * .44
      if (index) context.lineTo(x, y)
      else context.moveTo(x, y)
    })
    context.stroke()
    document.querySelector('#vad-time')!.textContent = `${(Number(position.value) / sampleRate).toFixed(3)} s`
  }

  const playSelectedWindow = (): void => {
    playbackSource?.stop()
    playbackContext ??= new AudioContext()
    if (playbackContext.state === 'suspended') void playbackContext.resume()
    const chunk = selectedWindow().subarray(contextSize)
    const buffer = playbackContext.createBuffer(1, chunk.length, sampleRate)
    buffer.getChannelData(0).set(chunk)
    const source = playbackContext.createBufferSource()
    source.buffer = buffer
    source.connect(playbackContext.destination)
    source.onended = () => {
      if (playbackSource === source) playbackSource = null
    }
    playbackSource = source
    source.start()
  }

  position.addEventListener('input', drawWindow)
  input.addEventListener('change', async () => {
    const file = input.files?.[0]
    if (!file) return
    try {
      const audioContext = new AudioContext()
      const decoded = await audioContext.decodeAudioData(await file.arrayBuffer())
      const mono = new Float32Array(decoded.length)
      for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
        const channelData = decoded.getChannelData(channel)
        for (let index = 0; index < mono.length; index++) mono[index] += channelData[index] / decoded.numberOfChannels
      }
      const targetLength = Math.max(1, Math.round(mono.length * sampleRate / decoded.sampleRate))
      samples = Float32Array.from({ length: targetLength }, (_, index) => {
        const source = index * decoded.sampleRate / sampleRate
        const before = Math.min(Math.floor(source), mono.length - 1)
        const after = Math.min(before + 1, mono.length - 1)
        return mono[before] + (mono[after] - mono[before]) * (source - before)
      })
      await audioContext.close()
      position.max = String(Math.max(0, samples.length - frameSize))
      position.value = '0'
      position.disabled = samples.length <= frameSize
      analyze.disabled = false
      document.querySelector('#vad-file-name')!.textContent = `${file.name} · ${(samples.length / sampleRate).toFixed(2)} s`
      document.querySelector('#vad-status')!.textContent = 'Audio ready · choose a window and analyze'
      drawWindow()
    } catch (error) {
      showToast(error instanceof Error ? error.message : 'Could not decode this audio file.', true)
    }
  })

  analyze.addEventListener('click', () => {
    analyze.disabled = true
    analyze.textContent = 'Analyzing…'
    document.querySelector('#vad-status')!.textContent = 'Resolving STFT, convolutions, and recurrent state in CSS'
    try {
      playSelectedWindow()
    } catch (error) {
      showToast(error instanceof Error ? error.message : 'Could not play this audio window.', true)
    }
    window.setTimeout(() => {
      const start = performance.now()
      bindInputs(engine, model, [...selectedWindow(), ...new Float32Array(256)])
      const output = readOutputs(engine, model)
      const probability = Math.max(0, Math.min(1, output[0]))
      const elapsed = performance.now() - start
      document.querySelector('#vad-verdict')!.textContent = probability >= .5 ? 'Speech' : 'No speech'
      document.querySelector('#vad-probability')!.textContent = `${(probability * 100).toFixed(2)}%`
      document.querySelector<HTMLElement>('#vad-meter-fill')!.style.width = `${probability * 100}%`
      document.querySelector('#vad-status')!.textContent = `257 CSS outputs · ${elapsed.toFixed(0)} ms · state reset for this window`
      analyze.disabled = false
      analyze.textContent = 'Analyze selected window'
    }, 0)
  })

  drawWindow()
}

function setupVaeControls(model: CompiledModel): void {
  if (renderVae) {
    renderVae()
    return
  }
  const latentX = document.querySelector<HTMLInputElement>('#latent-x')!
  const latentY = document.querySelector<HTMLInputElement>('#latent-y')!
  const canvas = document.querySelector<HTMLCanvasElement>('#generated-digit')!
  const context = canvas.getContext('2d')!
  let pendingUpdate = 0

  const render = (): void => {
    pendingUpdate = 0
    const x = Number(latentX.value)
    const y = Number(latentY.value)
    document.querySelector('#latent-x-value')!.textContent = x.toFixed(2)
    document.querySelector('#latent-y-value')!.textContent = y.toFixed(2)
    document.querySelector('#latent-coordinate')!.textContent = `(${x.toFixed(2)}, ${y.toFixed(2)})`
    bindInputs(engine, model, [x, y])
    const pixels = readOutputs(engine, model)
    const image = context.createImageData(28, 28)
    for (let index = 0; index < pixels.length; index++) {
      const intensity = Math.round(Math.max(0, Math.min(1, pixels[index])) * 255)
      image.data[index * 4] = intensity
      image.data[index * 4 + 1] = intensity
      image.data[index * 4 + 2] = intensity
      image.data[index * 4 + 3] = 255
    }
    context.putImageData(image, 0, 0)
    const average = pixels.reduce((sum, value) => sum + value, 0) / pixels.length
    document.querySelector('#generation-status')!.textContent = `${pixels.length} CSS outputs · ${(average * 100).toFixed(1)}% mean intensity`
  }
  renderVae = render

  const scheduleRender = (): void => {
    if (!pendingUpdate) pendingUpdate = window.setTimeout(render, 0)
  }
  latentX.addEventListener('input', scheduleRender)
  latentY.addEventListener('input', scheduleRender)
  document.querySelectorAll<HTMLButtonElement>('[data-latent]').forEach((button) => button.addEventListener('click', () => {
    const [x, y] = button.dataset.latent!.split(',')
    latentX.value = x
    latentY.value = y
    scheduleRender()
  }))
  document.querySelector<HTMLButtonElement>('#random-latent')!.addEventListener('click', () => {
    latentX.value = (Math.random() * 6 - 3).toFixed(2)
    latentY.value = (Math.random() * 6 - 3).toFixed(2)
    scheduleRender()
  })
  render()
}

function setupCanvas(): void {
  const canvas = document.querySelector<HTMLCanvasElement>('#digit-canvas')!
  if (canvas.dataset.ready) return
  canvas.dataset.ready = 'true'
  const context = canvas.getContext('2d', { willReadFrequently: true })!
  context.fillStyle = '#000'
  context.fillRect(0, 0, canvas.width, canvas.height)
  context.strokeStyle = '#fff'
  context.lineWidth = 24
  context.lineCap = 'round'
  context.lineJoin = 'round'
  let drawing = false

  const point = (event: PointerEvent): [number, number] => {
    const rect = canvas.getBoundingClientRect()
    return [(event.clientX - rect.left) * canvas.width / rect.width, (event.clientY - rect.top) * canvas.height / rect.height]
  }
  canvas.addEventListener('pointerdown', (event) => {
    drawing = true
    if (event.isTrusted) canvas.setPointerCapture(event.pointerId)
    const [x, y] = point(event)
    context.beginPath()
    context.moveTo(x, y)
    context.lineTo(x + .01, y + .01)
    context.stroke()
  })
  canvas.addEventListener('pointermove', (event) => {
    if (!drawing) return
    const [x, y] = point(event)
    context.lineTo(x, y)
    context.stroke()
  })
  const finish = (): void => {
    if (!drawing) return
    drawing = false
    inferCanvas(canvas)
  }
  canvas.addEventListener('pointerup', finish)
  canvas.addEventListener('pointercancel', finish)
  document.querySelector<HTMLButtonElement>('#clear-canvas')!.addEventListener('click', () => {
    context.fillStyle = '#000'
    context.fillRect(0, 0, canvas.width, canvas.height)
    document.querySelector('#predicted-digit')!.textContent = '—'
    document.querySelector('#prediction-confidence')!.textContent = 'Waiting for a stroke'
    document.querySelectorAll<HTMLElement>('.logit-row').forEach((row) => {
      row.classList.remove('winner')
      row.querySelector('i')!.style.width = '0'
      row.querySelector('code')!.textContent = '—'
    })
  })
}

function canvasValues(canvas: HTMLCanvasElement): number[] {
  const sample = document.createElement('canvas')
  sample.width = 28
  sample.height = 28
  const context = sample.getContext('2d', { willReadFrequently: true })!
  context.drawImage(canvas, 0, 0, 28, 28)
  const pixels = context.getImageData(0, 0, 28, 28).data
  return Array.from({ length: 784 }, (_, index) => pixels[index * 4] / 255)
}

function inferCanvas(canvas: HTMLCanvasElement): void {
  if (!mnistModel) return
  installModel(mnistModel)
  bindInputs(engine, mnistModel, canvasValues(canvas))
  const logits = readOutputs(engine, mnistModel)
  const prediction = logits.indexOf(Math.max(...logits))
  const probabilities = softmax(logits)
  document.querySelector('#predicted-digit')!.textContent = String(prediction)
  document.querySelector('#prediction-confidence')!.textContent = `${(probabilities[prediction] * 100).toFixed(1)}% softmax confidence`
  const min = Math.min(...logits)
  const span = Math.max(...logits) - min || 1
  document.querySelectorAll<HTMLElement>('.logit-row').forEach((row, digit) => {
    row.classList.toggle('winner', digit === prediction)
    row.querySelector('i')!.style.width = `${Math.max(2, ((logits[digit] - min) / span) * 100)}%`
    row.querySelector('code')!.textContent = logits[digit].toFixed(2)
  })
}

function softmax(values: number[]): number[] {
  const max = Math.max(...values)
  const exponentials = values.map((value) => Math.exp(value - max))
  const total = exponentials.reduce((sum, value) => sum + value, 0)
  return exponentials.map((value) => value / total)
}

const demoModel = document.querySelector<HTMLSelectElement>('#demo-model')
const demoCompileButton = document.querySelector<HTMLButtonElement>('#compile-model')

demoCompileButton?.addEventListener('click', () => {
  void (demoModel?.value === 'vae' ? compileVaeDemo() : demoModel?.value === 'vad' ? compileVadDemo() : compileMnistDemo())
})
const syncDemoSelection = (): void => {
  if (!demoModel || !demoCompileButton) return
  const selectedDemo = demoModel.value as DemoName
  demoCompileButton.disabled = selectedDemo === activeDemo
  demoCompileButton.classList.remove('compiled', 'compiling')
  demoCompileButton.querySelector('span')!.textContent = selectedDemo === activeDemo ? 'Compiled' : 'Compile'
  demoCompileButton.querySelector('small')!.textContent = selectedDemo === 'vae'
    ? 'mnist-vae-decoder.onnx'
    : selectedDemo === 'vad' ? 'silero-vad-v6.2.1-8k-fixed.onnx' : 'mnist-8.onnx'
  document.querySelector('#compile-status')!.textContent = selectedDemo === activeDemo
    ? 'Selected model is active'
    : `${selectedDemo === 'vae' ? 'Generator' : selectedDemo === 'vad' ? 'Voice detector' : 'Classifier'} ready to compile`
}
demoModel?.addEventListener('change', syncDemoSelection)
window.addEventListener('pageshow', syncDemoSelection)
syncDemoSelection()
setupCompiler()
