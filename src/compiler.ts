import { onnx } from 'onnx-proto'

type Tensor = { dims: number[]; values?: number[]; vars?: string[] }

export type CompiledInput = {
  name: string
  dims: number[]
  size: number
  vars: string[]
}

export type CompiledModel = {
  css: string
  inputs: CompiledInput[]
  inputName: string
  inputDims: number[]
  inputSize: number
  inputVars: string[]
  outputName: string
  outputVars: string[]
  nodeCount: number
  propertyCount: number
  operations: string[]
}

export const supportedOperators = [
  'Abs', 'Add', 'ArgMax', 'ArgMin', 'AveragePool', 'BatchNormalization', 'Cast',
  'Clip', 'Concat', 'Constant', 'Conv', 'ConvTranspose', 'Div', 'Elu', 'Equal', 'Exp', 'Expand', 'Flatten',
  'Gather', 'Gemm', 'GlobalAveragePool', 'Greater', 'GreaterOrEqual', 'HardSigmoid',
  'HardSwish', 'InstanceNormalization', 'LayerNormalization', 'LeakyRelu', 'Log', 'MatMul', 'Max', 'MaxPool', 'Min', 'Mul',
  'Identity', 'Less', 'LessOrEqual', 'Neg', 'Not', 'Pad', 'Pow', 'Reciprocal', 'ReduceL1', 'ReduceL2', 'ReduceMax', 'ReduceMean',
  'ReduceMin', 'ReduceProd', 'ReduceSum', 'Relu', 'Reshape', 'Sigmoid', 'Softmax',
  'Shape', 'Size', 'Softplus', 'Softsign', 'Sqrt', 'Squeeze', 'Sub', 'Sum', 'Tanh',
  'Tile', 'Transpose', 'Unsqueeze', 'Slice', 'Where',
] as const

function numberValue(value: number | { toNumber(): number }): number {
  return typeof value === 'number' ? value : value.toNumber()
}

function cssNumber(value: number): string {
  if (!Number.isFinite(value) || Number.isInteger(value)) return String(value)
  const floatValue = Math.fround(value)
  for (let precision = 1; precision <= 9; precision++) {
    const candidate = Number(floatValue.toPrecision(precision))
    if (Math.fround(candidate) === floatValue) return String(candidate)
  }
  return String(floatValue)
}

function minifyCss(css: string): string {
  return css
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/[ \t]+/g, ' ')
    .replace(/ *([{}:;,]) */g, '$1')
    .replace(/^[ \t]+|[ \t]+$/gm, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

export function tensorValues(tensor: onnx.ITensorProto): number[] {
  if (tensor.floatData?.length) return [...tensor.floatData]
  if (tensor.int32Data?.length) return [...tensor.int32Data]
  if (tensor.int64Data?.length) return tensor.int64Data.map(numberValue)
  if (tensor.rawData?.length) {
    const view = new DataView(tensor.rawData.buffer, tensor.rawData.byteOffset, tensor.rawData.byteLength)
    if (tensor.dataType === onnx.TensorProto.DataType.FLOAT) return Array.from({ length: tensor.rawData.byteLength / 4 }, (_, index) => view.getFloat32(index * 4, true))
    if (tensor.dataType === onnx.TensorProto.DataType.INT32) return Array.from({ length: tensor.rawData.byteLength / 4 }, (_, index) => view.getInt32(index * 4, true))
    if (tensor.dataType === onnx.TensorProto.DataType.INT64) return Array.from({ length: tensor.rawData.byteLength / 8 }, (_, index) => Number(view.getBigInt64(index * 8, true)))
  }
  throw new Error(`Unsupported initializer data type: ${tensor.dataType}.`)
}

export function decodeTensor(buffer: ArrayBuffer | Uint8Array): { name: string; dims: number[]; values: number[] } {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer)
  const tensor = onnx.TensorProto.decode(bytes)
  return { name: tensor.name ?? '', dims: (tensor.dims ?? []).map(numberValue), values: tensorValues(tensor) }
}

function valueShape(value: onnx.IValueInfoProto): number[] {
  return (value.type?.tensorType?.shape?.dim ?? []).map((dimension) => dimension.dimValue ? numberValue(dimension.dimValue) : 1)
}

function tensorSize(dims: number[]): number {
  return dims.reduce((total, dimension) => total * dimension, 1)
}

function coordinatesFor(index: number, dims: number[]): number[] {
  const coordinates = new Array(dims.length).fill(0)
  for (let axis = dims.length - 1; axis >= 0; axis--) {
    coordinates[axis] = index % dims[axis]
    index = Math.floor(index / dims[axis])
  }
  return coordinates
}

function indexFor(coordinates: number[], dims: number[]): number {
  return coordinates.reduce((index, coordinate, axis) => index * dims[axis] + coordinate, 0)
}

function remapTensor(tensor: Tensor, dims: number[], indices: number[]): Tensor {
  return {
    dims,
    vars: tensor.vars ? indices.map((index) => tensor.vars![index]) : undefined,
    values: tensor.values ? indices.map((index) => tensor.values![index]) : undefined,
  }
}

function expression(tensor: Tensor, index: number): string {
  if (tensor.vars) return `var(${tensor.vars[index]})`
  if (tensor.values) return cssNumber(tensor.values[index] ?? 0)
  throw new Error('Tensor has no CSS variables or constant values.')
}

function broadcastIndex(tensor: Tensor, outputDims: number[], index: number): number {
  if (tensorSize(tensor.dims) === 1) return 0
  const outputCoordinates = new Array(outputDims.length).fill(0)
  let remainder = index
  for (let axis = outputDims.length - 1; axis >= 0; axis--) {
    outputCoordinates[axis] = remainder % outputDims[axis]
    remainder = Math.floor(remainder / outputDims[axis])
  }
  const offset = outputDims.length - tensor.dims.length
  let tensorIndex = 0
  for (let axis = 0; axis < tensor.dims.length; axis++) {
    tensorIndex *= tensor.dims[axis]
    tensorIndex += tensor.dims[axis] === 1 ? 0 : outputCoordinates[axis + offset]
  }
  return tensorIndex
}

function attributeInts(node: onnx.INodeProto, name: string, fallback: number[]): number[] {
  const values = node.attribute?.find((attribute) => attribute.name === name)?.ints
  return values?.length ? values.map(numberValue) : fallback
}

function attributeFloat(node: onnx.INodeProto, name: string, fallback: number): number {
  return node.attribute?.find((attribute) => attribute.name === name)?.f ?? fallback
}

function attributeInt(node: onnx.INodeProto, name: string, fallback: number): number {
  const value = node.attribute?.find((attribute) => attribute.name === name)?.i
  return value === null || value === undefined ? fallback : numberValue(value)
}

function normalizeAxis(axis: number, rank: number): number {
  const normalized = axis < 0 ? axis + rank : axis
  if (normalized < 0 || normalized >= rank) throw new Error(`Axis ${axis} is out of range for rank ${rank}.`)
  return normalized
}

function attributeString(node: onnx.INodeProto, name: string): string {
  const value = node.attribute?.find((attribute) => attribute.name === name)?.s
  return value ? new TextDecoder().decode(value) : ''
}

function constantTensor(node: onnx.INodeProto): Tensor {
  const attribute = node.attribute?.[0]
  if (!attribute) throw new Error('Constant requires a value attribute.')
  if (attribute.name === 'value' && attribute.t) {
    return { dims: (attribute.t.dims ?? []).map(numberValue), values: tensorValues(attribute.t) }
  }
  if (attribute.name === 'value_float' && attribute.f !== null && attribute.f !== undefined) {
    return { dims: [], values: [attribute.f] }
  }
  if (attribute.name === 'value_floats' && attribute.floats) {
    return { dims: [attribute.floats.length], values: [...attribute.floats] }
  }
  if (attribute.name === 'value_int' && attribute.i !== null && attribute.i !== undefined) {
    return { dims: [], values: [numberValue(attribute.i)] }
  }
  if (attribute.name === 'value_ints' && attribute.ints) {
    return { dims: [attribute.ints.length], values: attribute.ints.map(numberValue) }
  }
  throw new Error(`Constant attribute ${attribute.name || '(unnamed)'} is not a numeric tensor, scalar, or vector.`)
}

function spatialShape(inputSize: number, kernelSize: number, stride: number, dilation: number, padStart: number, padEnd: number): number {
  return Math.floor((inputSize + padStart + padEnd - dilation * (kernelSize - 1) - 1) / stride) + 1
}

function samePadding(inputSize: number, kernelSize: number, stride: number, dilation: number): [number, number, number] {
  const outputSize = Math.ceil(inputSize / stride)
  const total = Math.max((outputSize - 1) * stride + dilation * (kernelSize - 1) + 1 - inputSize, 0)
  const start = Math.floor(total / 2)
  return [start, total - start, outputSize]
}

function reshapeDims(inputDims: number[], requested: number[]): number[] {
  const dims = requested.map((dimension, index) => dimension === 0 ? inputDims[index] : dimension)
  const inferredIndex = dims.indexOf(-1)
  if (inferredIndex >= 0) {
    const knownSize = dims.reduce((total, dimension) => dimension === -1 ? total : total * dimension, 1)
    dims[inferredIndex] = tensorSize(inputDims) / knownSize
  }
  if (tensorSize(dims) !== tensorSize(inputDims)) throw new Error('Reshape changes the number of tensor elements.')
  return dims
}

export function compileOnnx(buffer: ArrayBuffer | Uint8Array): CompiledModel {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer)
  return compileModel(onnx.ModelProto.decode(bytes))
}

export function compileModel(model: onnx.IModelProto): CompiledModel {
  const graph = model.graph
  if (!graph) throw new Error('The model does not contain a graph.')
  const tensors = new Map<string, Tensor>()
  let nextVariable = 0
  const varsFor = (_name: string, size: number): string[] => Array.from({ length: size }, () => `--x${(nextVariable++).toString(36)}`)
  const initializers = new Set((graph.initializer ?? []).map((tensor) => tensor.name ?? ''))
  for (const initializer of graph.initializer ?? []) {
    if (!initializer.name) continue
    tensors.set(initializer.name, { dims: (initializer.dims ?? []).map(numberValue), values: tensorValues(initializer) })
  }
  const inputs: CompiledInput[] = (graph.input ?? []).flatMap((candidate) => {
    if (!candidate.name || initializers.has(candidate.name)) return []
    const dims = valueShape(candidate).filter((dimension) => dimension > 0)
    const size = tensorSize(dims)
    const vars = varsFor(`input-${candidate.name}`, size)
    tensors.set(candidate.name, { dims, vars })
    return [{ name: candidate.name, dims, size, vars }]
  })
  const input = inputs[0]
  if (!input) throw new Error('No runtime graph input was found.')
  const inputSize = inputs.reduce((size, current) => size + current.size, 0)
  const inputVars = inputs.flatMap((current) => current.vars)
  const declarations: string[] = []
  const operations: string[] = []

  for (const node of graph.node ?? []) {
    const op = node.opType ?? ''
    const outputName = node.output?.[0]
    if (!outputName) throw new Error(`${op || 'Unnamed'} node has no output.`)
    const inputNames = node.input ?? []
    const inputs = inputNames.map((name) => name ? tensors.get(name) : undefined)
    if (inputNames.some((name, index) => name && !inputs[index])) throw new Error(`${op} references an unavailable tensor.`)
    const [a, b, c] = inputs as Tensor[]
    let output: Tensor
    const outputDeclarations: string[] = []

    if (op === 'Constant') {
      output = constantTensor(node)
    } else if (op === 'Identity' || op === 'Cast') {
      output = { dims: a.dims, values: a.values, vars: a.vars }
    } else if (op === 'Shape') {
      const start = normalizeAxis(attributeInt(node, 'start', 0), a.dims.length)
      const rawEnd = attributeInt(node, 'end', a.dims.length)
      const end = rawEnd < 0 ? rawEnd + a.dims.length : Math.min(rawEnd, a.dims.length)
      output = { dims: [Math.max(0, end - start)], values: a.dims.slice(start, end) }
    } else if (op === 'Size') {
      output = { dims: [], values: [tensorSize(a.dims)] }
    } else if (op === 'Reshape') {
      if (!b?.values) throw new Error('Reshape requires a constant shape tensor.')
      output = { dims: reshapeDims(a.dims, b.values), values: a.values, vars: a.vars }
    } else if (op === 'Flatten') {
      const axis = attributeInt(node, 'axis', 1)
      const normalizedAxis = axis < 0 ? axis + a.dims.length : axis
      if (normalizedAxis < 0 || normalizedAxis > a.dims.length) throw new Error(`Flatten axis ${axis} is out of range.`)
      output = { dims: [tensorSize(a.dims.slice(0, normalizedAxis)), tensorSize(a.dims.slice(normalizedAxis))], values: a.values, vars: a.vars }
    } else if (op === 'Transpose') {
      const permutation = attributeInts(node, 'perm', [...a.dims.keys()].reverse())
      if (permutation.length !== a.dims.length) throw new Error('Transpose permutation must match the input rank.')
      const outputDims = permutation.map((axis) => a.dims[axis])
      const indices = Array.from({ length: tensorSize(outputDims) }, (_, outputIndex) => {
        const outputCoordinates = coordinatesFor(outputIndex, outputDims)
        const inputCoordinates = new Array(a.dims.length).fill(0)
        permutation.forEach((inputAxis, outputAxis) => { inputCoordinates[inputAxis] = outputCoordinates[outputAxis] })
        return indexFor(inputCoordinates, a.dims)
      })
      output = remapTensor(a, outputDims, indices)
    } else if (op === 'Squeeze') {
      const axes = (b?.values ?? attributeInts(node, 'axes', a.dims.flatMap((dimension, axis) => dimension === 1 ? [axis] : []))).map((axis) => normalizeAxis(axis, a.dims.length))
      if (axes.some((axis) => a.dims[axis] !== 1)) throw new Error('Squeeze axes must refer to dimensions of size 1.')
      output = { dims: a.dims.filter((_, axis) => !axes.includes(axis)), values: a.values, vars: a.vars }
    } else if (op === 'Unsqueeze') {
      if (!b?.values && !node.attribute?.some((attribute) => attribute.name === 'axes')) throw new Error('Unsqueeze requires constant axes.')
      const rawAxes = b?.values ?? attributeInts(node, 'axes', [])
      const outputRank = a.dims.length + rawAxes.length
      const axes = rawAxes.map((axis) => normalizeAxis(axis, outputRank)).sort((left, right) => left - right)
      const outputDims = [...a.dims]
      axes.forEach((axis) => outputDims.splice(axis, 0, 1))
      output = { dims: outputDims, values: a.values, vars: a.vars }
    } else if (op === 'Concat') {
      const concatInputs = inputs as Tensor[]
      const axis = normalizeAxis(attributeInt(node, 'axis', 0), a.dims.length)
      if (concatInputs.some((tensor) => tensor.dims.length !== a.dims.length || tensor.dims.some((dimension, currentAxis) => currentAxis !== axis && dimension !== a.dims[currentAxis]))) throw new Error('Concat input shapes do not align.')
      const outputDims = [...a.dims]
      outputDims[axis] = concatInputs.reduce((size, tensor) => size + tensor.dims[axis], 0)
      const outputVars = varsFor(outputName, tensorSize(outputDims))
      output = { dims: outputDims, vars: outputVars }
      for (let outputIndex = 0; outputIndex < outputVars.length; outputIndex++) {
        const coordinates = coordinatesFor(outputIndex, outputDims)
        let axisCoordinate = coordinates[axis]
        let source = concatInputs[0]
        for (const tensor of concatInputs) {
          if (axisCoordinate < tensor.dims[axis]) { source = tensor; break }
          axisCoordinate -= tensor.dims[axis]
        }
        const sourceCoordinates = [...coordinates]
        sourceCoordinates[axis] = axisCoordinate
        outputDeclarations.push(`  ${outputVars[outputIndex]}: ${expression(source, indexFor(sourceCoordinates, source.dims))};`)
      }
    } else if (op === 'Gather') {
      if (!b?.values) throw new Error('Gather currently requires constant indices.')
      const axis = normalizeAxis(attributeInt(node, 'axis', 0), a.dims.length)
      const outputDims = [...a.dims.slice(0, axis), ...b.dims, ...a.dims.slice(axis + 1)]
      const indices = Array.from({ length: tensorSize(outputDims) }, (_, outputIndex) => {
        const outputCoordinates = coordinatesFor(outputIndex, outputDims)
        const indexCoordinates = outputCoordinates.slice(axis, axis + b.dims.length)
        let gathered = b.values![indexFor(indexCoordinates, b.dims)]
        if (gathered < 0) gathered += a.dims[axis]
        const inputCoordinates = [...outputCoordinates.slice(0, axis), gathered, ...outputCoordinates.slice(axis + b.dims.length)]
        return indexFor(inputCoordinates, a.dims)
      })
      output = remapTensor(a, outputDims, indices)
    } else if (op === 'Slice') {
      const starts = b?.values ?? attributeInts(node, 'starts', [])
      const ends = c?.values ?? attributeInts(node, 'ends', [])
      const axesTensor = inputs[3]
      const stepsTensor = inputs[4]
      const axes = (axesTensor?.values ?? attributeInts(node, 'axes', starts.map((_, axis) => axis))).map((axis) => normalizeAxis(axis, a.dims.length))
      const steps = stepsTensor?.values ?? attributeInts(node, 'steps', starts.map(() => 1))
      if (!starts.length || starts.length !== ends.length) throw new Error('Slice requires constant starts and ends.')
      const selections = a.dims.map((dimension) => Array.from({ length: dimension }, (_, index) => index))
      axes.forEach((axis, index) => {
        const step = steps[index]
        if (step === 0) throw new Error('Slice step cannot be zero.')
        const normalize = (value: number, fallback: number): number => value === undefined ? fallback : value < 0 ? Math.max(0, dimension + value) : Math.min(dimension, value)
        const dimension = a.dims[axis]
        const start = normalize(starts[index], step > 0 ? 0 : dimension - 1)
        const end = normalize(ends[index], step > 0 ? dimension : -1)
        selections[axis] = []
        if (step > 0) for (let coordinate = start; coordinate < end; coordinate += step) selections[axis].push(coordinate)
        else for (let coordinate = start; coordinate > end; coordinate += step) selections[axis].push(coordinate)
      })
      const outputDims = selections.map((selection) => selection.length)
      const indices = Array.from({ length: tensorSize(outputDims) }, (_, outputIndex) => indexFor(coordinatesFor(outputIndex, outputDims).map((coordinate, axis) => selections[axis][coordinate]), a.dims))
      output = remapTensor(a, outputDims, indices)
    } else if (op === 'Expand') {
      if (!b?.values) throw new Error('Expand requires a constant shape tensor.')
      const outputDims = b.values
      const indices = Array.from({ length: tensorSize(outputDims) }, (_, index) => broadcastIndex(a, outputDims, index))
      output = remapTensor(a, outputDims, indices)
    } else if (op === 'Tile') {
      if (!b?.values || b.values.length !== a.dims.length) throw new Error('Tile requires one constant repeat per input axis.')
      const outputDims = a.dims.map((dimension, axis) => dimension * b.values![axis])
      const indices = Array.from({ length: tensorSize(outputDims) }, (_, index) => indexFor(coordinatesFor(index, outputDims).map((coordinate, axis) => coordinate % a.dims[axis]), a.dims))
      output = remapTensor(a, outputDims, indices)
    } else if (op === 'Pad') {
      const pads = b?.values ?? attributeInts(node, 'pads', [])
      if (pads.length !== a.dims.length * 2) throw new Error('Pad requires constant begin and end pads for every axis.')
      if (attributeString(node, 'mode') && attributeString(node, 'mode') !== 'constant') throw new Error('Only constant Pad mode is supported.')
      const outputDims = a.dims.map((dimension, axis) => dimension + pads[axis] + pads[axis + a.dims.length])
      const outputVars = varsFor(outputName, tensorSize(outputDims))
      const constantValue = inputs[2] ? expression(inputs[2]!, 0) : '0'
      output = { dims: outputDims, vars: outputVars }
      for (let outputIndex = 0; outputIndex < outputVars.length; outputIndex++) {
        const inputCoordinates = coordinatesFor(outputIndex, outputDims).map((coordinate, axis) => coordinate - pads[axis])
        const inside = inputCoordinates.every((coordinate, axis) => coordinate >= 0 && coordinate < a.dims[axis])
        outputDeclarations.push(`  ${outputVars[outputIndex]}: ${inside ? expression(a, indexFor(inputCoordinates, a.dims)) : constantValue};`)
      }
    } else if (op === 'BatchNormalization') {
      const mean = inputs[3]
      const variance = inputs[4]
      if (!b || !c || !mean || !variance || a.dims.length < 2) throw new Error('BatchNormalization requires scale, bias, mean, variance, and a channel axis.')
      const channels = a.dims[1]
      if ([b, c, mean, variance].some((tensor) => tensorSize(tensor.dims) !== channels)) throw new Error('BatchNormalization parameters must match the channel count.')
      const epsilon = attributeFloat(node, 'epsilon', 1e-5)
      const channelStride = tensorSize(a.dims.slice(2))
      const outputVars = varsFor(outputName, tensorSize(a.dims))
      output = { dims: a.dims, vars: outputVars }
      for (let index = 0; index < outputVars.length; index++) {
        const channel = Math.floor(index / channelStride) % channels
        const normalized = `calc((${expression(a, index)} - ${expression(mean, channel)}) / sqrt(${expression(variance, channel)} + ${epsilon}))`
        outputDeclarations.push(`  ${outputVars[index]}: calc(${normalized} * ${expression(b, channel)} + ${expression(c, channel)});`)
      }
    } else if (op === 'InstanceNormalization') {
      if (!b || !c || a.dims.length < 3) throw new Error('InstanceNormalization requires scale, bias, and at least one spatial axis.')
      const [batch, channels] = a.dims
      if (tensorSize(b.dims) !== channels || tensorSize(c.dims) !== channels) throw new Error('InstanceNormalization parameters must match the channel count.')
      const epsilon = attributeFloat(node, 'epsilon', 1e-5)
      const spatialSize = tensorSize(a.dims.slice(2))
      const outputVars = varsFor(outputName, tensorSize(a.dims))
      output = { dims: a.dims, vars: outputVars }
      for (let n = 0; n < batch; n++) for (let channel = 0; channel < channels; channel++) {
        const indices = Array.from({ length: spatialSize }, (_, spatial) => (n * channels + channel) * spatialSize + spatial)
        const mean = `calc((${indices.map((index) => expression(a, index)).join(' + ')}) / ${spatialSize})`
        const variance = `calc((${indices.map((index) => `(${expression(a, index)} - ${mean}) * (${expression(a, index)} - ${mean})`).join(' + ')}) / ${spatialSize})`
        for (const index of indices) {
          const normalized = `calc((${expression(a, index)} - ${mean}) / sqrt(${variance} + ${epsilon}))`
          outputDeclarations.push(`  ${outputVars[index]}: calc(${normalized} * ${expression(b, channel)} + ${expression(c, channel)});`)
        }
      }
    } else if (op === 'LayerNormalization') {
      if (!b) throw new Error('LayerNormalization requires a scale tensor.')
      const axis = normalizeAxis(attributeInt(node, 'axis', -1), a.dims.length)
      const groupSize = tensorSize(a.dims.slice(axis))
      const groupCount = tensorSize(a.dims.slice(0, axis))
      if (tensorSize(b.dims) !== groupSize || (c && tensorSize(c.dims) !== groupSize)) throw new Error('LayerNormalization scale and bias must match the normalized dimensions.')
      const epsilon = attributeFloat(node, 'epsilon', 1e-5)
      const outputVars = varsFor(outputName, tensorSize(a.dims))
      output = { dims: a.dims, vars: outputVars }
      for (let group = 0; group < groupCount; group++) {
        const indices = Array.from({ length: groupSize }, (_, offset) => group * groupSize + offset)
        const mean = `calc((${indices.map((index) => expression(a, index)).join(' + ')}) / ${groupSize})`
        const variance = `calc((${indices.map((index) => `(${expression(a, index)} - ${mean}) * (${expression(a, index)} - ${mean})`).join(' + ')}) / ${groupSize})`
        for (let offset = 0; offset < groupSize; offset++) {
          const index = group * groupSize + offset
          const normalized = `calc((${expression(a, index)} - ${mean}) / sqrt(${variance} + ${epsilon}))`
          const bias = c ? ` + ${expression(c, offset)}` : ''
          outputDeclarations.push(`  ${outputVars[index]}: calc(${normalized} * ${expression(b, offset)}${bias});`)
        }
      }
    } else if (op === 'Conv') {
      if (!b?.values || a.dims.length !== 4 || b.dims.length !== 4) throw new Error('Conv requires NCHW input and constant MCHW weights.')
      const [batch, inputChannels, inputHeight, inputWidth] = a.dims
      const [outputChannels, weightChannels, kernelHeight, kernelWidth] = b.dims
      if (weightChannels !== inputChannels) throw new Error('Grouped convolution is not supported.')
      const [strideHeight, strideWidth] = attributeInts(node, 'strides', [1, 1])
      const [dilationHeight, dilationWidth] = attributeInts(node, 'dilations', [1, 1])
      let [padTop, padLeft, padBottom, padRight] = attributeInts(node, 'pads', [0, 0, 0, 0])
      let outputHeight: number
      let outputWidth: number
      if (attributeString(node, 'auto_pad').startsWith('SAME')) {
        [padTop, padBottom, outputHeight] = samePadding(inputHeight, kernelHeight, strideHeight, dilationHeight)
        ;[padLeft, padRight, outputWidth] = samePadding(inputWidth, kernelWidth, strideWidth, dilationWidth)
      } else {
        outputHeight = spatialShape(inputHeight, kernelHeight, strideHeight, dilationHeight, padTop, padBottom)
        outputWidth = spatialShape(inputWidth, kernelWidth, strideWidth, dilationWidth, padLeft, padRight)
      }
      const outputDims = [batch, outputChannels, outputHeight, outputWidth]
      const outputVars = varsFor(outputName, tensorSize(outputDims))
      output = { dims: outputDims, vars: outputVars }
      for (let n = 0; n < batch; n++) for (let channel = 0; channel < outputChannels; channel++) {
        for (let y = 0; y < outputHeight; y++) for (let x = 0; x < outputWidth; x++) {
          const terms: string[] = []
          for (let inputChannel = 0; inputChannel < inputChannels; inputChannel++) {
            for (let kernelY = 0; kernelY < kernelHeight; kernelY++) for (let kernelX = 0; kernelX < kernelWidth; kernelX++) {
              const inputY = y * strideHeight + kernelY * dilationHeight - padTop
              const inputX = x * strideWidth + kernelX * dilationWidth - padLeft
              if (inputY < 0 || inputY >= inputHeight || inputX < 0 || inputX >= inputWidth) continue
              const inputIndex = ((n * inputChannels + inputChannel) * inputHeight + inputY) * inputWidth + inputX
              const weightIndex = ((channel * inputChannels + inputChannel) * kernelHeight + kernelY) * kernelWidth + kernelX
              terms.push(`${expression(a, inputIndex)} * ${expression(b, weightIndex)}`)
            }
          }
          const outputIndex = ((n * outputChannels + channel) * outputHeight + y) * outputWidth + x
          outputDeclarations.push(`  ${outputVars[outputIndex]}: calc(${terms.join(' + ')});`)
        }
      }
    } else if (op === 'ConvTranspose') {
      if (!b?.values || a.dims.length !== 4 || b.dims.length !== 4) throw new Error('ConvTranspose requires NCHW input and constant CMHW weights.')
      const [batch, inputChannels, inputHeight, inputWidth] = a.dims
      const [weightChannels, outputChannels, kernelHeight, kernelWidth] = b.dims
      if (weightChannels !== inputChannels || attributeInt(node, 'group', 1) !== 1) throw new Error('Grouped transposed convolution is not supported.')
      if (attributeString(node, 'auto_pad')) throw new Error('ConvTranspose auto padding is not supported.')
      const [strideHeight, strideWidth] = attributeInts(node, 'strides', [1, 1])
      const [dilationHeight, dilationWidth] = attributeInts(node, 'dilations', [1, 1])
      const [padTop, padLeft, padBottom, padRight] = attributeInts(node, 'pads', [0, 0, 0, 0])
      const [outputPadHeight, outputPadWidth] = attributeInts(node, 'output_padding', [0, 0])
      const outputHeight = strideHeight * (inputHeight - 1) + outputPadHeight + dilationHeight * (kernelHeight - 1) + 1 - padTop - padBottom
      const outputWidth = strideWidth * (inputWidth - 1) + outputPadWidth + dilationWidth * (kernelWidth - 1) + 1 - padLeft - padRight
      const outputDims = [batch, outputChannels, outputHeight, outputWidth]
      const outputVars = varsFor(outputName, tensorSize(outputDims))
      output = { dims: outputDims, vars: outputVars }
      for (let n = 0; n < batch; n++) for (let channel = 0; channel < outputChannels; channel++) {
        for (let y = 0; y < outputHeight; y++) for (let x = 0; x < outputWidth; x++) {
          const terms: string[] = []
          for (let inputChannel = 0; inputChannel < inputChannels; inputChannel++) {
            for (let kernelY = 0; kernelY < kernelHeight; kernelY++) for (let kernelX = 0; kernelX < kernelWidth; kernelX++) {
              const sourceY = y + padTop - kernelY * dilationHeight
              const sourceX = x + padLeft - kernelX * dilationWidth
              if (sourceY % strideHeight || sourceX % strideWidth) continue
              const inputY = sourceY / strideHeight
              const inputX = sourceX / strideWidth
              if (inputY < 0 || inputY >= inputHeight || inputX < 0 || inputX >= inputWidth) continue
              const inputIndex = ((n * inputChannels + inputChannel) * inputHeight + inputY) * inputWidth + inputX
              const weightIndex = ((inputChannel * outputChannels + channel) * kernelHeight + kernelY) * kernelWidth + kernelX
              terms.push(`${expression(a, inputIndex)} * ${expression(b, weightIndex)}`)
            }
          }
          if (c) terms.push(expression(c, channel))
          const outputIndex = ((n * outputChannels + channel) * outputHeight + y) * outputWidth + x
          outputDeclarations.push(`  ${outputVars[outputIndex]}: calc(${terms.join(' + ')});`)
        }
      }
    } else if (op === 'MaxPool' || op === 'AveragePool') {
      if (a.dims.length !== 4) throw new Error(`${op} requires an NCHW tensor.`)
      const [batch, channels, inputHeight, inputWidth] = a.dims
      const [kernelHeight, kernelWidth] = attributeInts(node, 'kernel_shape', [])
      const [strideHeight, strideWidth] = attributeInts(node, 'strides', [1, 1])
      let [padTop, padLeft, padBottom, padRight] = attributeInts(node, 'pads', [0, 0, 0, 0])
      let outputHeight: number
      let outputWidth: number
      if (attributeString(node, 'auto_pad').startsWith('SAME')) {
        [padTop, padBottom, outputHeight] = samePadding(inputHeight, kernelHeight, strideHeight, 1)
        ;[padLeft, padRight, outputWidth] = samePadding(inputWidth, kernelWidth, strideWidth, 1)
      } else {
        outputHeight = spatialShape(inputHeight, kernelHeight, strideHeight, 1, padTop, padBottom)
        outputWidth = spatialShape(inputWidth, kernelWidth, strideWidth, 1, padLeft, padRight)
      }
      const outputDims = [batch, channels, outputHeight, outputWidth]
      const outputVars = varsFor(outputName, tensorSize(outputDims))
      output = { dims: outputDims, vars: outputVars }
      for (let n = 0; n < batch; n++) for (let channel = 0; channel < channels; channel++) {
        for (let y = 0; y < outputHeight; y++) for (let x = 0; x < outputWidth; x++) {
          const terms: string[] = []
          for (let kernelY = 0; kernelY < kernelHeight; kernelY++) for (let kernelX = 0; kernelX < kernelWidth; kernelX++) {
            const inputY = y * strideHeight + kernelY - padTop
            const inputX = x * strideWidth + kernelX - padLeft
            if (inputY < 0 || inputY >= inputHeight || inputX < 0 || inputX >= inputWidth) continue
            terms.push(expression(a, ((n * channels + channel) * inputHeight + inputY) * inputWidth + inputX))
          }
          const outputIndex = ((n * channels + channel) * outputHeight + y) * outputWidth + x
          const operation = op === 'MaxPool'
            ? `max(${terms.join(', ')})`
            : `calc((${terms.join(' + ')}) / ${attributeInt(node, 'count_include_pad', 0) ? kernelHeight * kernelWidth : terms.length})`
          outputDeclarations.push(`  ${outputVars[outputIndex]}: ${operation};`)
        }
      }
    } else if (op === 'GlobalAveragePool') {
      if (a.dims.length < 3) throw new Error('GlobalAveragePool requires at least one spatial dimension.')
      const [batch, channels] = a.dims
      const spatialSize = tensorSize(a.dims.slice(2))
      const outputDims = [batch, channels, ...a.dims.slice(2).map(() => 1)]
      const outputVars = varsFor(outputName, batch * channels)
      output = { dims: outputDims, vars: outputVars }
      for (let n = 0; n < batch; n++) for (let channel = 0; channel < channels; channel++) {
        const terms = Array.from({ length: spatialSize }, (_, spatial) => expression(a, (n * channels + channel) * spatialSize + spatial))
        outputDeclarations.push(`  ${outputVars[n * channels + channel]}: calc((${terms.join(' + ')}) / ${spatialSize});`)
      }
    } else if (op === 'Gemm' || op === 'MatMul') {
      if (!b || a.dims.length > 2 || b.dims.length !== 2) throw new Error(`${op} currently supports vectors or rank-2 matrices.`)
      const rows = a.dims.length === 1 ? 1 : a.dims[0]
      const inner = a.dims[a.dims.length - 1]
      const columns = b.dims[1]
      if (b.dims[0] !== inner) throw new Error(`${op} tensor dimensions do not align.`)
      const outputVars = varsFor(outputName, rows * columns)
      output = { dims: a.dims.length === 1 ? [columns] : [rows, columns], vars: outputVars }
      for (let row = 0; row < rows; row++) for (let column = 0; column < columns; column++) {
        const terms = Array.from({ length: inner }, (_, k) => `${expression(a, row * inner + k)} * ${expression(b, k * columns + column)}`)
        if (op === 'Gemm' && c) terms.push(expression(c, broadcastIndex(c, output.dims, row * columns + column)))
        outputDeclarations.push(`  ${outputVars[row * columns + column]}: calc(${terms.join(' + ')});`)
      }
    } else if (['Add', 'Sub', 'Mul', 'Div', 'Pow'].includes(op)) {
      if (!b) throw new Error('Add requires two inputs.')
      const size = Math.max(tensorSize(a.dims), tensorSize(b.dims))
      const dims = tensorSize(a.dims) >= tensorSize(b.dims) ? a.dims : b.dims
      const outputVars = varsFor(outputName, size)
      output = { dims, vars: outputVars }
      const operator = { Add: '+', Sub: '-', Mul: '*', Div: '/' }[op]
      for (let index = 0; index < size; index++) {
        const left = expression(a, broadcastIndex(a, dims, index))
        const right = expression(b, broadcastIndex(b, dims, index))
        const value = op === 'Pow' ? `pow(${left}, ${right})` : `calc(${left} ${operator} ${right})`
        outputDeclarations.push(`  ${outputVars[index]}: ${value};`)
      }
    } else if (['Equal', 'Greater', 'GreaterOrEqual', 'Less', 'LessOrEqual'].includes(op)) {
      if (!b) throw new Error(`${op} requires two inputs.`)
      const dims = tensorSize(a.dims) >= tensorSize(b.dims) ? a.dims : b.dims
      const outputVars = varsFor(outputName, tensorSize(dims))
      output = { dims, vars: outputVars }
      for (let index = 0; index < outputVars.length; index++) {
        const left = expression(a, broadcastIndex(a, dims, index))
        const right = expression(b, broadcastIndex(b, dims, index))
        const difference = `sign(calc(${left} - ${right}))`
        const value = {
          Equal: `calc(1 - abs(${difference}))`,
          Greater: `max(0, ${difference})`,
          GreaterOrEqual: `calc(1 - max(0, calc(-1 * ${difference})))`,
          Less: `max(0, calc(-1 * ${difference}))`,
          LessOrEqual: `calc(1 - max(0, ${difference}))`,
        }[op]!
        outputDeclarations.push(`  ${outputVars[index]}: ${value};`)
      }
    } else if (op === 'Not') {
      const outputVars = varsFor(outputName, tensorSize(a.dims))
      output = { dims: a.dims, vars: outputVars }
      for (let index = 0; index < outputVars.length; index++) outputDeclarations.push(`  ${outputVars[index]}: calc(1 - clamp(0, ${expression(a, index)}, 1));`)
    } else if (op === 'Where') {
      if (!b || !c) throw new Error('Where requires condition, true, and false tensors.')
      const dims = [a, b, c].reduce((largest, tensor) => tensorSize(tensor.dims) > tensorSize(largest.dims) ? tensor : largest).dims
      const outputVars = varsFor(outputName, tensorSize(dims))
      output = { dims, vars: outputVars }
      for (let index = 0; index < outputVars.length; index++) {
        const condition = expression(a, broadcastIndex(a, dims, index))
        const whenTrue = expression(b, broadcastIndex(b, dims, index))
        const whenFalse = expression(c, broadcastIndex(c, dims, index))
        outputDeclarations.push(`  ${outputVars[index]}: calc(${condition} * ${whenTrue} + (1 - ${condition}) * ${whenFalse});`)
      }
    } else if (op === 'ArgMax' || op === 'ArgMin') {
      const axis = normalizeAxis(attributeInt(node, 'axis', 0), a.dims.length)
      const keepDims = attributeInt(node, 'keepdims', 1) !== 0
      const selectLast = attributeInt(node, 'select_last_index', 0) !== 0
      const outputDims = keepDims ? a.dims.map((dimension, currentAxis) => currentAxis === axis ? 1 : dimension) : a.dims.filter((_, currentAxis) => currentAxis !== axis)
      const groups = Array.from({ length: tensorSize(outputDims) }, () => [] as number[])
      for (let inputIndex = 0; inputIndex < tensorSize(a.dims); inputIndex++) {
        const coordinates = coordinatesFor(inputIndex, a.dims)
        const outputCoordinates = keepDims ? coordinates.map((coordinate, currentAxis) => currentAxis === axis ? 0 : coordinate) : coordinates.filter((_, currentAxis) => currentAxis !== axis)
        groups[indexFor(outputCoordinates, outputDims)].push(inputIndex)
      }
      const outputVars = varsFor(outputName, groups.length)
      output = { dims: outputDims, vars: outputVars }
      groups.forEach((indices, outputIndex) => {
        const extreme = `${op === 'ArgMax' ? 'max' : 'min'}(${indices.map((index) => expression(a, index)).join(', ')})`
        const ordered = selectLast ? [...indices].reverse() : indices
        const terms = ordered.map((inputIndex, position) => {
          const axisIndex = coordinatesFor(inputIndex, a.dims)[axis]
          const equal = `calc(1 - abs(sign(calc(${expression(a, inputIndex)} - ${extreme}))))`
          const earlier = ordered.slice(0, position).map((index) => `abs(sign(calc(${expression(a, index)} - ${extreme})))`)
          return `${axisIndex} * ${equal}${earlier.length ? ` * ${earlier.join(' * ')}` : ''}`
        })
        outputDeclarations.push(`  ${outputVars[outputIndex]}: calc(${terms.join(' + ')});`)
      })
    } else if (['Sum', 'Min', 'Max'].includes(op)) {
      const variadicInputs = inputs as Tensor[]
      const dims = variadicInputs.reduce((largest, tensor) => tensorSize(tensor.dims) > tensorSize(largest.dims) ? tensor : largest, a).dims
      const size = tensorSize(dims)
      const outputVars = varsFor(outputName, size)
      output = { dims, vars: outputVars }
      for (let index = 0; index < size; index++) {
        const terms = variadicInputs.map((tensor) => expression(tensor, broadcastIndex(tensor, dims, index)))
        const value = op === 'Sum' ? `calc(${terms.join(' + ')})` : `${op.toLowerCase()}(${terms.join(', ')})`
        outputDeclarations.push(`  ${outputVars[index]}: ${value};`)
      }
    } else if (['ReduceSum', 'ReduceMean', 'ReduceMin', 'ReduceMax', 'ReduceProd', 'ReduceL1', 'ReduceL2'].includes(op)) {
      const rawAxes = b?.values ?? attributeInts(node, 'axes', a.dims.map((_, axis) => axis))
      const axes = [...new Set(rawAxes.map((axis) => normalizeAxis(axis, a.dims.length)))]
      const keepDims = attributeInt(node, 'keepdims', 1) !== 0
      const outputDims = keepDims ? a.dims.map((dimension, axis) => axes.includes(axis) ? 1 : dimension) : a.dims.filter((_, axis) => !axes.includes(axis))
      const groups = Array.from({ length: tensorSize(outputDims) }, () => [] as number[])
      for (let inputIndex = 0; inputIndex < tensorSize(a.dims); inputIndex++) {
        const coordinates = coordinatesFor(inputIndex, a.dims)
        const outputCoordinates = keepDims ? coordinates.map((coordinate, axis) => axes.includes(axis) ? 0 : coordinate) : coordinates.filter((_, axis) => !axes.includes(axis))
        groups[indexFor(outputCoordinates, outputDims)].push(inputIndex)
      }
      const outputVars = varsFor(outputName, groups.length)
      output = { dims: outputDims, vars: outputVars }
      groups.forEach((indices, outputIndex) => {
        const terms = indices.map((index) => expression(a, index))
        const value = {
          ReduceSum: `calc(${terms.join(' + ')})`,
          ReduceMean: `calc((${terms.join(' + ')}) / ${terms.length})`,
          ReduceMin: `min(${terms.join(', ')})`,
          ReduceMax: `max(${terms.join(', ')})`,
          ReduceProd: `calc(${terms.join(' * ')})`,
          ReduceL1: `calc(${terms.map((term) => `abs(${term})`).join(' + ')})`,
          ReduceL2: `sqrt(calc(${terms.map((term) => `${term} * ${term}`).join(' + ')}))`,
        }[op]!
        outputDeclarations.push(`  ${outputVars[outputIndex]}: ${value};`)
      })
    } else if (['Neg', 'Abs', 'Reciprocal', 'Sqrt', 'Exp', 'Log'].includes(op)) {
      const outputVars = varsFor(outputName, tensorSize(a.dims))
      output = { dims: a.dims, vars: outputVars }
      for (let index = 0; index < outputVars.length; index++) {
        const inputValue = expression(a, index)
        const value = {
          Neg: `calc(-1 * ${inputValue})`,
          Abs: `abs(${inputValue})`,
          Reciprocal: `calc(1 / ${inputValue})`,
          Sqrt: `sqrt(${inputValue})`,
          Exp: `exp(${inputValue})`,
          Log: `log(${inputValue})`,
        }[op]!
        outputDeclarations.push(`  ${outputVars[index]}: ${value};`)
      }
    } else if (op === 'Clip') {
      const minimum = b ? expression(b, 0) : String(attributeFloat(node, 'min', -1e30))
      const maximum = c ? expression(c, 0) : String(attributeFloat(node, 'max', 1e30))
      const outputVars = varsFor(outputName, tensorSize(a.dims))
      output = { dims: a.dims, vars: outputVars }
      for (let index = 0; index < outputVars.length; index++) outputDeclarations.push(`  ${outputVars[index]}: clamp(${minimum}, ${expression(a, index)}, ${maximum});`)
    } else if (['Relu', 'Sigmoid', 'Tanh', 'LeakyRelu', 'Elu', 'Softplus', 'Softsign', 'HardSigmoid', 'HardSwish'].includes(op)) {
      const outputVars = varsFor(outputName, tensorSize(a.dims))
      output = { dims: a.dims, vars: outputVars }
      for (let index = 0; index < outputVars.length; index++) {
        const value = expression(a, index)
        const alpha = attributeFloat(node, 'alpha', op === 'LeakyRelu' ? .01 : op === 'HardSigmoid' ? .2 : 1)
        const beta = attributeFloat(node, 'beta', .5)
        const operation = {
          Relu: `max(0, ${value})`,
          Sigmoid: `calc(1 / (1 + exp(-1 * ${value})))`,
          Tanh: `calc((exp(2 * ${value}) - 1) / (exp(2 * ${value}) + 1))`,
          LeakyRelu: `max(${value}, calc(${alpha} * ${value}))`,
          Elu: `max(${value}, calc(${alpha} * (exp(${value}) - 1)))`,
          Softplus: `log(calc(1 + exp(${value})))`,
          Softsign: `calc(${value} / (1 + abs(${value})))`,
          HardSigmoid: `clamp(0, calc(${alpha} * ${value} + ${beta}), 1)`,
          HardSwish: `calc(${value} * clamp(0, calc(${value} / 6 + .5), 1))`,
        }[op]!
        outputDeclarations.push(`  ${outputVars[index]}: ${operation};`)
      }
    } else if (op === 'Softmax') {
      const axis = normalizeAxis(attributeInt(node, 'axis', -1), a.dims.length)
      const axisSize = a.dims[axis]
      const innerSize = tensorSize(a.dims.slice(axis + 1))
      const outerSize = tensorSize(a.dims.slice(0, axis))
      const outputVars = varsFor(outputName, tensorSize(a.dims))
      output = { dims: a.dims, vars: outputVars }
      for (let outer = 0; outer < outerSize; outer++) for (let inner = 0; inner < innerSize; inner++) {
        const indices = Array.from({ length: axisSize }, (_, coordinate) => (outer * axisSize + coordinate) * innerSize + inner)
        const maximum = `max(${indices.map((index) => expression(a, index)).join(', ')})`
        const denominator = indices.map((index) => `exp(calc(${expression(a, index)} - ${maximum}))`).join(' + ')
        for (const index of indices) outputDeclarations.push(`  ${outputVars[index]}: calc(exp(calc(${expression(a, index)} - ${maximum})) / (${denominator}));`)
      }
    } else {
      throw new Error(`Unsupported operator: ${op || '(empty)'}.`)
    }
    tensors.set(outputName, output)
    declarations.push(...outputDeclarations)
    operations.push(op)
  }

  const outputName = graph.output?.[0]?.name
  const output = outputName ? tensors.get(outputName) : undefined
  if (outputName && output?.values && !output.vars) {
    output.vars = varsFor(outputName, output.values.length)
    declarations.push(...output.vars.map((variable, index) => `  ${variable}: ${cssNumber(output.values![index])};`))
  }
  if (!outputName || !output?.vars) throw new Error('The graph output could not be resolved to CSS variables.')
  const inputDeclarations = inputVars.map((variable) => `  ${variable}: 0;`)
  const properties = [...inputDeclarations, ...declarations].filter((line) => line.trim().startsWith('--')).map((line) => line.trim().split(':')[0])
  const registered = properties.map((property) => `@property ${property} { syntax: "<number>"; inherits: true; initial-value: 0; }`)
  const css = minifyCss(`${registered.join('\n')}\n\n[data-onnx-css-engine] {\n${inputDeclarations.join('\n')}\n${declarations.join('\n')}\n}`)
  return { css, inputs, inputName: input.name, inputDims: input.dims, inputSize, inputVars, outputName, outputVars: output.vars, nodeCount: graph.node?.length ?? 0, propertyCount: properties.length, operations: [...new Set(operations)] }
}

export function bindInputs(element: HTMLElement, model: CompiledModel, values: ArrayLike<number>): void {
  if (values.length !== model.inputSize) throw new Error(`Input has ${values.length} values; expected ${model.inputSize}.`)
  for (let index = 0; index < model.inputSize; index++) element.style.setProperty(model.inputVars[index], String(values[index]))
}

export function readOutputs(element: HTMLElement, model: CompiledModel): number[] {
  const computed = getComputedStyle(element)
  return model.outputVars.map((variable) => Number(computed.getPropertyValue(variable).trim()))
}