# ONNX.css

[ONNX.css](https://onnx.css.evanking.io) compiles supported ONNX model graphs into CSS and runs inference through the browser's style engine. Why would you use CSS stylesheets to build a neural network inference runtime? I don't know. Because you can?

The compiler (`src/compiler.ts`) decodes ONNX, generates CSS, binds numeric inputs, and reads computed outputs. It supports a subset of ONNX ops, but not control flow or certain dynamic ops. `index.html` contains a few demos behind a model selector, and `about.html` contains the complete explanation, generic compiler workbench, and supported ops.

## How It Works

1. The compiler expands the ONNX graph into typed CSS properties and operators between those properties (lots of `calc` and `max`)
2. The CSS is bound to an "engine" HTML element. 
3. Input values are set as inline styles on the engine element.
4. Running `getComputedStyle` on the engine element triggers inference, using the browser's style engine to compute the neural network's output.

## Compiler API

```ts
import {
  bindInputs,
  compileOnnx,
  decodeTensor,
  readOutputs,
  supportedOperators,
} from './src/compiler'

// Compile a .onnx model into CSS
const compiled = compileOnnx(await modelFile.arrayBuffer())
styleElement.textContent = compiled.css

// Set the input CSS properties on the engine element and compute the outputs
bindInputs(engineElement, compiled, inputValues)
const outputValues = readOutputs(engineElement, compiled) // uses getComputedStyle under the hood
```

The engine element must have the `data-onnx-css-engine` attribute because generated styles target that stable runtime boundary.

Generated artifacts use compile-scoped base-36 custom-property identifiers, shortest decimal literals for float32 weights, and compact CSS (with newlines for readable previews). Public input and output bindings remain available through the variable arrays on `CompiledModel`; ONNX tensor names do not appear in the optimized stylesheet (this saves a ton of space).

The compiler supports fixed-shape graphs across these operator families:

- Arithmetic and math: `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Sum`, `Min`, `Max`, `Abs`, `Neg`, `Reciprocal`, `Sqrt`, `Exp`, `Log`, and `Clip`.
- Neural-network layers: `Conv`, `Gemm`, `MatMul`, `MaxPool`, `AveragePool`, `GlobalAveragePool`, `BatchNormalization`, `InstanceNormalization`, and `LayerNormalization`.
- Activations: `Relu`, `Sigmoid`, `Tanh`, `LeakyRelu`, `Elu`, `Softplus`, `Softsign`, `HardSigmoid`, `HardSwish`, and `Softmax`.
- Reductions and selection: `ReduceSum`, `ReduceMean`, `ReduceMin`, `ReduceMax`, `ReduceProd`, `ReduceL1`, `ReduceL2`, `ArgMin`, `ArgMax`, comparisons, `Not`, and `Where`.
- Static tensor operations: `Constant`, `Reshape`, `Flatten`, `Transpose`, `Concat`, `Squeeze`, `Unsqueeze`, `Slice`, `Gather`, `Expand`, `Tile`, `Pad`, `Shape`, `Size`, `Identity`, and numeric `Cast`.

`supportedOperators` is the authoritative machine-readable list. Multiple runtime graph inputs are exposed through `compiled.inputs` and bound as one flat buffer in graph-input order; the compiler currently resolves one graph output. Tensor topology must be known at compile time, and shape/index tensors used by topology operators must be constant. Convolution expects NCHW tensors and constant weights; grouped convolution is not yet implemented. Control flow, sequences, maps, strings, sparse/external tensors, runtime-sized outputs, and exact non-numeric type semantics are not currently supported by the compiler.

## Demos

The model selector on `index.html` chooses between several demos. 

Selecting **MNIST classifier** and then **Compile** loads `public/examples/mnist-8.onnx`, compiles its 12-node LeNet-style graph into 30,852 custom properties, and reveals the drawing interface. Each completed stroke is downsampled to a `1×1×28×28` tensor and its 784 values are bound into CSS. JavaScript performs canvas preprocessing and output presentation; neural-network operators resolve in CSS.

Selecting **MNIST VAE generator** compiles `public/examples/mnist-vae-decoder.onnx`, a fixed-shape decoder-only export of the pretrained [`pszmk/mnist-vae-latent2`](https://huggingface.co/pszmk/mnist-vae-latent2) checkpoint. Two latent values feed three dense layers and produce 784 CSS outputs for a 28×28 image. The export can be reproduced with `npm run export:vae`; the source ONNX artifact is retained under `examples/`.

Selecting **Silero voice activity detector** compiles a fixed-shape export of [Silero VAD v6.2.1](https://github.com/snakers4/silero-vad/releases/tag/v6.2.1). Since the compiler lacks support for control flow and dynamic sizing and the VAD model uses this (particularly for variable sample rate input), the export pins to 8 kHz and batch 1, accepts 32 prior-context samples plus one 256-sample frame, rewrites 1D convolutions as height-1 2D convolutions, lowers the 128-unit LSTM to primitive arithmetic and activation nodes, and packs speech probability plus recurrent state into one output. It compiles to 8,188 CSS properties. Browser audio decoding, 8 kHz resampling, and context selection happen in JavaScript, while all neural-network inference resolves through CSS.

`npm run export:vad` reproduces `examples/silero-vad-v6.2.1-8k-fixed.onnx` from the pinned official `examples/silero-vad-v6.2.1.onnx`. `npm run validate:vad` compares probability and all 256 recurrent-state values against the original model across deterministic inputs and carried state; the worst measured absolute error is below `1e-7`. The page analyzes one fixed 32 ms window at a time with zero recurrent state and automatically supplies up to 32 preceding audio samples as model context.

## Development

```sh
npm install
npm run dev
npm run build
```

`npm run build` emits `dist/index.html` and `dist/about.html` with relative asset URLs. The `dist` directory can be deployed unchanged to any ordinary static host, including a subdirectory. Vite and TypeScript are build-time tools only; there is no client-side UI framework or router.
