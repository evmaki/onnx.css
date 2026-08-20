import fs from 'node:fs/promises'
import path from 'node:path'
import process from 'node:process'
import onnxProto from 'onnx-proto'

const { onnx } = onnxProto
const sourcePath = process.argv[2] ?? 'examples/silero-vad-v6.2.1.onnx'
const outputPath = process.argv[3] ?? 'examples/silero-vad-v6.2.1-8k-fixed.onnx'
const frameSize = 256
const contextSize = 32
const inputSize = frameSize + contextSize

function numberValue(value) {
  return typeof value === 'number' ? value : value.toNumber()
}

function floatValues(tensor) {
  if (tensor.floatData?.length) return Float32Array.from(tensor.floatData)
  const view = new DataView(tensor.rawData.buffer, tensor.rawData.byteOffset, tensor.rawData.byteLength)
  return Float32Array.from({ length: tensor.rawData.byteLength / 4 }, (_, index) => view.getFloat32(index * 4, true))
}

function floatTensor(name, dims, values) {
  const data = values instanceof Float32Array ? values : Float32Array.from(values)
  return onnx.TensorProto.create({
    name,
    dims,
    dataType: onnx.TensorProto.DataType.FLOAT,
    rawData: new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
  })
}

function intTensor(name, dims, values) {
  const bytes = new Uint8Array(values.length * 8)
  const view = new DataView(bytes.buffer)
  values.forEach((value, index) => view.setBigInt64(index * 8, BigInt(value), true))
  return onnx.TensorProto.create({ name, dims, dataType: onnx.TensorProto.DataType.INT64, rawData: bytes })
}

function valueInfo(name, dims) {
  return onnx.ValueInfoProto.create({
    name,
    type: {
      tensorType: {
        elemType: onnx.TensorProto.DataType.FLOAT,
        shape: { dim: dims.map((dimValue) => ({ dimValue })) },
      },
    },
  })
}

function transpose({ dims, values }) {
  const [rows, columns] = dims
  const result = new Float32Array(values.length)
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) result[column * rows + row] = values[row * columns + column]
  }
  return { dims: [columns, rows], values: result }
}

function node(opType, input, output, attributes = {}) {
  const attribute = Object.entries(attributes).map(([name, value]) => {
    if (Array.isArray(value)) return onnx.AttributeProto.create({ name, ints: value, type: onnx.AttributeProto.AttributeType.INTS })
    return onnx.AttributeProto.create({ name, i: value, type: onnx.AttributeProto.AttributeType.INT })
  })
  return onnx.NodeProto.create({ name: output, opType, input, output: [output], attribute })
}

const source = onnx.ModelProto.decode(await fs.readFile(sourcePath))
const sampleRateSwitch = source.graph.node.find((candidate) => candidate.opType === 'If')
const branch = sampleRateSwitch?.attribute?.find((attribute) => attribute.name === 'else_branch')?.g
if (!branch) throw new Error('The source model does not contain the expected 8 kHz branch.')

const sourceTensors = new Map()
for (const candidate of branch.node.filter((candidate) => candidate.opType === 'Constant')) {
  const tensor = candidate.attribute?.find((attribute) => attribute.name === 'value')?.t
  if (tensor?.name) sourceTensors.set(tensor.name, { dims: tensor.dims.map(numberValue), values: floatValues(tensor) })
}

const read = (name) => {
  const tensor = sourceTensors.get(name)
  if (!tensor) throw new Error(`Missing source tensor: ${name}`)
  return tensor
}

const initializers = []
const addFloat = (name, dims, values) => initializers.push(floatTensor(name, dims, values))
const addInt = (name, dims, values) => initializers.push(intTensor(name, dims, values))

const reflectIndices = [
  ...Array.from({ length: inputSize }, (_, index) => index),
  ...Array.from({ length: contextSize }, (_, index) => inputSize - 2 - index),
]
addInt('reflect_indices', [inputSize + contextSize], reflectIndices)
addInt('padded_shape', [4], [1, 1, 1, inputSize + contextSize])
addInt('real_starts', [1], [0])
addInt('real_ends', [1], [65])
addInt('imag_starts', [1], [65])
addInt('imag_ends', [1], [130])
addInt('channel_axis', [1], [1])
addInt('state_h_starts', [1], [0])
addInt('state_h_ends', [1], [1])
addInt('state_c_starts', [1], [1])
addInt('state_c_ends', [1], [2])
addInt('state_axis', [1], [0])

const stft = read('stft.forward_basis_buffer')
addFloat('stft_weight', [130, 1, 1, 128], stft.values)

for (let index = 0; index < 4; index++) {
  const weight = read(`encoder.${index}.reparam_conv.weight`)
  const bias = read(`encoder.${index}.reparam_conv.bias`)
  addFloat(`conv${index}_weight`, [weight.dims[0], weight.dims[1], 1, weight.dims[2]], weight.values)
  addFloat(`conv${index}_bias`, [1, bias.dims[0], 1, 1], bias.values)
}

const inputWeight = transpose(read('decoder.rnn.weight_ih'))
const stateWeight = transpose(read('decoder.rnn.weight_hh'))
const inputBias = read('decoder.rnn.bias_ih').values
const stateBias = read('decoder.rnn.bias_hh').values
addFloat('lstm_input_weight', inputWeight.dims, inputWeight.values)
addFloat('lstm_state_weight', stateWeight.dims, stateWeight.values)
addFloat('lstm_bias', [512], inputBias.map((value, index) => value + stateBias[index]))

for (const [name, start] of [['gate_i', 0], ['gate_f', 128], ['gate_g', 256], ['gate_o', 384]]) {
  addInt(`${name}_starts`, [1], [start])
  addInt(`${name}_ends`, [1], [start + 128])
}
addInt('gate_axis', [1], [1])

const headWeight = read('decoder.decoder.2.weight')
const headBias = read('decoder.decoder.2.bias')
addFloat('head_weight', [128, 1], headWeight.values)
addFloat('head_bias', [1], headBias.values)

const nodes = [
  node('Gather', ['audio', 'reflect_indices'], 'reflected', { axis: 1 }),
  node('Reshape', ['reflected', 'padded_shape'], 'padded'),
  node('Conv', ['padded', 'stft_weight'], 'stft', { kernel_shape: [1, 128], strides: [1, 64] }),
  node('Slice', ['stft', 'real_starts', 'real_ends', 'channel_axis'], 'stft_real'),
  node('Slice', ['stft', 'imag_starts', 'imag_ends', 'channel_axis'], 'stft_imag'),
  node('Mul', ['stft_real', 'stft_real'], 'stft_real_squared'),
  node('Mul', ['stft_imag', 'stft_imag'], 'stft_imag_squared'),
  node('Add', ['stft_real_squared', 'stft_imag_squared'], 'stft_power'),
  node('Sqrt', ['stft_power'], 'magnitude'),
]

let convolutionInput = 'magnitude'
for (let index = 0; index < 4; index++) {
  const stride = index === 1 || index === 2 ? 2 : 1
  nodes.push(node('Conv', [convolutionInput, `conv${index}_weight`], `conv${index}`, {
    kernel_shape: [1, 3],
    strides: [1, stride],
    pads: [0, 1, 0, 1],
  }))
  nodes.push(node('Add', [`conv${index}`, `conv${index}_bias`], `conv${index}_biased`))
  nodes.push(node('Relu', [`conv${index}_biased`], `relu${index}`))
  convolutionInput = `relu${index}`
}

nodes.push(
  node('Slice', ['state', 'state_h_starts', 'state_h_ends', 'state_axis'], 'state_h_3d'),
  node('Flatten', ['state_h_3d'], 'state_h', { axis: 1 }),
  node('Slice', ['state', 'state_c_starts', 'state_c_ends', 'state_axis'], 'state_c_3d'),
  node('Flatten', ['state_c_3d'], 'state_c', { axis: 1 }),
)

nodes.push(
  node('Flatten', ['relu3'], 'features', { axis: 1 }),
  node('MatMul', ['features', 'lstm_input_weight'], 'lstm_input'),
  node('MatMul', ['state_h', 'lstm_state_weight'], 'lstm_recurrent'),
  node('Add', ['lstm_input', 'lstm_recurrent'], 'lstm_sum'),
  node('Add', ['lstm_sum', 'lstm_bias'], 'lstm_gates'),
)
for (const name of ['gate_i', 'gate_f', 'gate_g', 'gate_o']) {
  nodes.push(node('Slice', ['lstm_gates', `${name}_starts`, `${name}_ends`, 'gate_axis'], `${name}_raw`))
  nodes.push(node(name === 'gate_g' ? 'Tanh' : 'Sigmoid', [`${name}_raw`], name))
}
nodes.push(
  node('Mul', ['gate_f', 'state_c'], 'state_c_retained'),
  node('Mul', ['gate_i', 'gate_g'], 'state_c_update'),
  node('Add', ['state_c_retained', 'state_c_update'], 'state_c_next'),
  node('Tanh', ['state_c_next'], 'state_c_activated'),
  node('Mul', ['gate_o', 'state_c_activated'], 'state_h_next'),
  node('Relu', ['state_h_next'], 'head_relu'),
  node('MatMul', ['head_relu', 'head_weight'], 'head_linear'),
  node('Add', ['head_linear', 'head_bias'], 'head_biased'),
  node('Sigmoid', ['head_biased'], 'probability'),
  node('Concat', ['probability', 'state_h_next', 'state_c_next'], 'output', { axis: 1 }),
)

const model = onnx.ModelProto.create({
  irVersion: onnx.Version.IR_VERSION,
  producerName: 'onnx-css',
  producerVersion: '1',
  domain: 'onnx-css.demo',
  modelVersion: 1,
  docString: 'Silero VAD v6.2.1 fixed to 8 kHz, batch 1, 32 context samples, and one 256-sample frame with STFT and an explicitly lowered LSTM.',
  opsetImport: [{ domain: '', version: 13 }],
  graph: onnx.GraphProto.create({
    name: 'silero-vad-v6.2.1-8k-fixed',
    node: nodes,
    initializer: initializers,
    input: [valueInfo('audio', [1, inputSize]), valueInfo('state', [2, 1, 128])],
    output: [valueInfo('output', [1, 257])],
  }),
})

await fs.mkdir(path.dirname(outputPath), { recursive: true })
await fs.writeFile(outputPath, onnx.ModelProto.encode(model).finish())
console.log(`Wrote ${outputPath}`)