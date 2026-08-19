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

function showToast(message: string, isError = false): void {
  toast.textContent = message
  toast.className = isError ? 'visible error' : 'visible'
  window.setTimeout(() => { toast.className = '' }, 3200)
}

function installModel(model: CompiledModel): void {
  modelStyles.textContent = model.css
  engine.removeAttribute('style')
}

async function compileMnistDemo(): Promise<void> {
  const button = document.querySelector<HTMLButtonElement>('#compile-model')!
  const status = document.querySelector<HTMLElement>('#compile-status')!
  button.disabled = true
  button.classList.add('compiling')
  button.querySelector('span')!.textContent = 'Compiling…'
  status.textContent = 'Loading ONNX and generating CSS properties'
  await new Promise((resolve) => window.setTimeout(resolve, 0))
  try {
    const response = await fetch('./examples/mnist-8.onnx')
    if (!response.ok) throw new Error('Could not load the MNIST model.')
    mnistModel = compileOnnx(await response.arrayBuffer())
    installModel(mnistModel)
    renderDemoCss(mnistModel, 'mnist-8.onnx')
    setupCanvas()
    document.querySelector<HTMLElement>('#compiled-demo')!.hidden = false
    document.querySelector('#model-summary')!.textContent = `${mnistModel.nodeCount} nodes · ${mnistModel.propertyCount.toLocaleString()} CSS properties`
    button.classList.remove('compiling')
    button.classList.add('compiled')
    button.querySelector('span')!.textContent = 'Compiled'
    status.textContent = `${formatBytes(mnistModel.css.length)} stylesheet ready · draw a digit below`
    showToast('MNIST compiled to CSS')
    document.querySelector('#compiled-demo')!.scrollIntoView({ behavior: 'smooth', block: 'start' })
  } catch (error) {
    button.disabled = false
    button.classList.remove('compiling')
    button.querySelector('span')!.textContent = 'Try again'
    status.textContent = 'Compilation failed'
    showToast(error instanceof Error ? error.message : 'Could not compile MNIST.', true)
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

function setupCanvas(): void {
  const canvas = document.querySelector<HTMLCanvasElement>('#digit-canvas')!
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

document.querySelector<HTMLButtonElement>('#compile-model')?.addEventListener('click', () => { void compileMnistDemo() })
setupCompiler()
