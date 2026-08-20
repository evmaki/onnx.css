import fs from 'node:fs/promises'
import path from 'node:path'
import process from 'node:process'
import onnxProto from 'onnx-proto'

const { onnx } = onnxProto
const checkpointUrl = 'https://huggingface.co/sebastiansarasti/MNISTVae/resolve/main/model.safetensors'
const outputPath = process.argv[2] ?? 'examples/mnist-vae-decoder.onnx'

function readSafetensors(buffer) {
  const headerLength = Number(buffer.readBigUInt64LE(0))
  const header = JSON.parse(buffer.subarray(8, 8 + headerLength).toString('utf8'))
  const dataStart = 8 + headerLength

  return (name) => {
    const tensor = header[name]
    if (!tensor || tensor.dtype !== 'F32') throw new Error(`Missing float32 tensor: ${name}`)
    const [start, end] = tensor.data_offsets
    const view = new DataView(buffer.buffer, buffer.byteOffset + dataStart + start, end - start)
    const values = new Float32Array((end - start) / 4)
    for (let index = 0; index < values.length; index++) values[index] = view.getFloat32(index * 4, true)
    return { shape: tensor.shape, values }
  }
}

function transposeLinear({ shape: [outputSize, inputSize], values }) {
  const transposed = new Float32Array(inputSize * outputSize)
  for (let output = 0; output < outputSize; output++) {
    for (let input = 0; input < inputSize; input++) {
      transposed[input * outputSize + output] = values[output * inputSize + input]
    }
  }
  return { shape: [inputSize, outputSize], values: transposed }
}

function tensor(name, { shape, values }, dataType = onnx.TensorProto.DataType.FLOAT) {
  return onnx.TensorProto.create({
    name,
    dims: shape,
    dataType,
    rawData: new Uint8Array(values.buffer, values.byteOffset, values.byteLength),
  })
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

const response = await fetch(checkpointUrl)
if (!response.ok) throw new Error(`Checkpoint download failed: ${response.status}`)
const checkpoint = Buffer.from(await response.arrayBuffer())
const readTensor = readSafetensors(checkpoint)

const initializers = [
  tensor('denseWeight', transposeLinear(readTensor('decoder.0.weight'))),
  tensor('denseBias', readTensor('decoder.0.bias')),
  tensor('conv0Weight', readTensor('decoder.3.weight')),
  tensor('conv0Bias', readTensor('decoder.3.bias')),
  tensor('batchScale', readTensor('decoder.5.weight')),
  tensor('batchBias', readTensor('decoder.5.bias')),
  tensor('batchMean', readTensor('decoder.5.running_mean')),
  tensor('batchVariance', readTensor('decoder.5.running_var')),
  tensor('conv1Weight', readTensor('decoder.6.weight')),
  tensor('conv1Bias', readTensor('decoder.6.bias')),
  tensor('hiddenShape', { shape: [4], values: new BigInt64Array([1n, 32n, 7n, 7n]) }, onnx.TensorProto.DataType.INT64),
]

const nodes = [
  { name: 'dense0', opType: 'Gemm', input: ['latent', 'denseWeight', 'denseBias'], output: ['dense0'] },
  { name: 'relu0', opType: 'Relu', input: ['dense0'], output: ['relu0'] },
  { name: 'reshape', opType: 'Reshape', input: ['relu0', 'hiddenShape'], output: ['hidden'] },
  { name: 'upsample0', opType: 'ConvTranspose', input: ['hidden', 'conv0Weight', 'conv0Bias'], output: ['upsample0'], attribute: [{ name: 'strides', type: onnx.AttributeProto.AttributeType.INTS, ints: [2, 2] }] },
  { name: 'relu1', opType: 'Relu', input: ['upsample0'], output: ['relu1'] },
  { name: 'batchNorm', opType: 'BatchNormalization', input: ['relu1', 'batchScale', 'batchBias', 'batchMean', 'batchVariance'], output: ['normalized'] },
  { name: 'logits', opType: 'ConvTranspose', input: ['normalized', 'conv1Weight', 'conv1Bias'], output: ['logits'], attribute: [{ name: 'strides', type: onnx.AttributeProto.AttributeType.INTS, ints: [2, 2] }] },
  { name: 'pixels', opType: 'Sigmoid', input: ['logits'], output: ['pixels'] },
].map((node) => onnx.NodeProto.create(node))

const model = onnx.ModelProto.create({
  irVersion: onnx.Version.IR_VERSION,
  producerName: 'onnx-css',
  producerVersion: '1',
  domain: 'onnx-css.demo',
  modelVersion: 1,
  docString: 'Decoder-only export of sebastiansarasti/MNISTVae for the ONNX.css demo.',
  opsetImport: [{ domain: '', version: 13 }],
  graph: onnx.GraphProto.create({
    name: 'mnist-vae-decoder',
    node: nodes,
    initializer: initializers,
    input: [valueInfo('latent', [1, 2])],
    output: [valueInfo('pixels', [1, 1, 28, 28])],
  }),
})

await fs.mkdir(path.dirname(outputPath), { recursive: true })
await fs.writeFile(outputPath, onnx.ModelProto.encode(model).finish())
console.log(`Wrote ${outputPath}`)