import * as ort from 'onnxruntime-node'

const original = await ort.InferenceSession.create('examples/silero-vad-v6.2.1.onnx')
const fixed = await ort.InferenceSession.create('examples/silero-vad-v6.2.1-8k-fixed.onnx')
const sampleCount = 288
const cases = [
  new Float32Array(sampleCount),
  Float32Array.from({ length: sampleCount }, (_, index) => .2 * Math.sin(2 * Math.PI * 440 * index / 8_000)),
  Float32Array.from({ length: sampleCount }, (_, index) => ((index * 1_103_515_245 + 12_345) % 65_536 / 32_768 - 1) * .1),
]
let state = new Float32Array(256)

for (const [index, audio] of cases.entries()) {
  const originalResult = await original.run({
    input: new ort.Tensor('float32', audio, [1, sampleCount]),
    state: new ort.Tensor('float32', state, [2, 1, 128]),
    sr: new ort.Tensor('int64', BigInt64Array.of(8_000n), []),
  })
  const fixedResult = await fixed.run({
    audio: new ort.Tensor('float32', audio, [1, sampleCount]),
    state: new ort.Tensor('float32', state, [2, 1, 128]),
  })
  const expected = Float32Array.from([originalResult.output.data[0], ...originalResult.stateN.data])
  const actual = fixedResult.output.data
  const maxAbsoluteError = actual.reduce((maximum, value, outputIndex) => Math.max(maximum, Math.abs(value - expected[outputIndex])), 0)
  if (maxAbsoluteError > 1e-6) throw new Error(`Validation case ${index} differs by ${maxAbsoluteError}.`)
  console.log(`Case ${index}: max error ${maxAbsoluteError}, speech probability ${actual[0]}`)
  state = Float32Array.from(originalResult.stateN.data)
}