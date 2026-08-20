# ONNX.CSS

ONNX.CSS compiles supported ONNX graphs into typed CSS custom properties and runs inference through the browser's style engine.

The project is a traditional multipage static site with three separate layers:

1. **Compiler and runtime**: `src/compiler.ts` has no application UI. It decodes ONNX, generates CSS, binds numeric inputs, and reads computed outputs.
2. **Static documents**: `index.html` contains both MNIST demos behind a model selector, and `about.html` contains the complete explanation, generic compiler workbench, and operator catalog. Navigation uses ordinary links; page content does not depend on JavaScript rendering.
3. **Progressive enhancement**: `src/main.ts` binds compilation, inference, canvas, upload, copy, and download behavior to the existing HTML controls. It only creates controls and output whose shape depends on a compiled model.

## Compiler API

```ts
import {
  bindInputs,
  compileOnnx,
  decodeTensor,
  readOutputs,
  supportedOperators,
} from './src/compiler'

const compiled = compileOnnx(await modelFile.arrayBuffer())
styleElement.textContent = compiled.css

bindInputs(engineElement, compiled, inputValues)
const outputValues = readOutputs(engineElement, compiled)
```

The engine element must have the `data-onnx-css-engine` attribute because generated styles target that stable runtime boundary.

Generated artifacts use compile-scoped base-36 custom-property identifiers, shortest decimal literals that round-trip to the original float32 weights, and compact CSS that retains structural newlines for readable previews. Public input and output bindings remain available through the variable arrays on `CompiledModel`; ONNX tensor names do not appear in the optimized stylesheet.

The compiler supports fixed-shape graphs across these operator families:

- Arithmetic and math: `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Sum`, `Min`, `Max`, `Abs`, `Neg`, `Reciprocal`, `Sqrt`, `Exp`, `Log`, and `Clip`.
- Neural-network layers: `Conv`, `Gemm`, `MatMul`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `BatchNormalization`, `InstanceNormalization`, and `LayerNormalization`.
- Activations: `Relu`, `Sigmoid`, `Tanh`, `LeakyRelu`, `Elu`, `Softplus`, `Softsign`, `HardSigmoid`, `HardSwish`, and `Softmax`.
- Reductions and selection: `ReduceSum`, `ReduceMean`, `ReduceMin`, `ReduceMax`, `ReduceProd`, `ReduceL1`, `ReduceL2`, `ArgMin`, `ArgMax`, comparisons, `Not`, and `Where`.
- Static tensor operations: `Constant`, `Reshape`, `Flatten`, `Transpose`, `Concat`, `Squeeze`, `Unsqueeze`, `Slice`, `Gather`, `Expand`, `Tile`, `Pad`, `Shape`, `Size`, `Identity`, and numeric `Cast`.

`supportedOperators` is the authoritative machine-readable list. Multiple runtime graph inputs are exposed through `compiled.inputs` and bound as one flat buffer in graph-input order; the compiler currently resolves one graph output. Tensor topology must be known at compile time, and shape/index tensors used by topology operators must be constant. Convolution expects NCHW tensors and constant weights; grouped convolution is not yet implemented. Control flow, sequences, maps, strings, sparse/external tensors, runtime-sized outputs, and exact non-numeric type semantics are outside the CSS runtime.

## MNIST example

The model selector on `index.html` chooses between two demos. Selecting **MNIST classifier** and then **Compile** loads `public/examples/mnist-8.onnx`, compiles its 12-node LeNet-style graph into 30,852 custom properties, and reveals the drawing interface. Each completed stroke is downsampled to a `1×1×28×28` tensor and its 784 values are bound into CSS. JavaScript performs canvas preprocessing and output presentation; neural-network operators resolve in CSS.

The original model and official validation tensors are retained under `examples/`. See `examples/README.md` for provenance, checksum, and numerical validation against the Model Zoo output.

Selecting **MNIST VAE generator** compiles `public/examples/mnist-vae-decoder.onnx`, a fixed-shape decoder-only export of the pretrained [`pszmk/mnist-vae-latent2`](https://huggingface.co/pszmk/mnist-vae-latent2) checkpoint. Two latent values feed three dense layers and produce 784 CSS outputs for a 28×28 image. The export can be reproduced with `npm run export:vae`; the source ONNX artifact is retained under `examples/`.

Selecting **Silero voice activity detector** compiles a fixed-shape export of [Silero VAD v6.2.1](https://github.com/snakers4/silero-vad/releases/tag/v6.2.1). The export pins the newer fixed-window model to 8 kHz and batch 1, accepts 32 prior-context samples plus one 256-sample frame, retains reflection padding and STFT inside ONNX, rewrites 1D convolutions as height-1 2D convolutions, lowers the 128-unit LSTM to primitive arithmetic and activation nodes, and packs speech probability plus recurrent state into one output. It compiles to 8,188 CSS properties and approximately 9.93 MB of CSS. Browser audio decoding, 8 kHz resampling, and context selection happen in JavaScript, while STFT and all neural-network computation resolve through CSS.

`npm run export:vad` reproduces `examples/silero-vad-v6.2.1-8k-fixed.onnx` from the pinned official `examples/silero-vad-v6.2.1.onnx`. `npm run validate:vad` compares probability and all 256 recurrent-state values against the original model across deterministic inputs and carried state; the worst measured absolute error is below `1e-7`. The page analyzes one fixed 32 ms window at a time with zero recurrent state and automatically supplies up to 32 preceding audio samples as model context.

## Development

```sh
npm install
npm run dev
npm run build
```

`npm run build` emits `dist/index.html` and `dist/about.html` with relative asset URLs. The `dist` directory can be deployed unchanged to any ordinary static host, including a subdirectory. Vite and TypeScript are build-time tools only; there is no client-side UI framework or router.