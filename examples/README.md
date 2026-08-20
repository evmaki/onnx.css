# Official MNIST validation fixture

These files come from the ONNX Model Zoo's validated MNIST model:

- Repository: https://github.com/onnx/models/tree/main/validated/vision/classification/mnist
- Model: `mnist-8.onnx`, ONNX opset 8
- Model SHA-256: `2f06e72de813a8635c9bc0397ac447a601bdbfa7df4bebc278723b958831c9bf`
- Test data: `input_0.pb` and `output_0.pb` from the official `mnist-8.tar.gz` bundle

The graph is a trained LeNet-style classifier with 12 nodes:

```text
Conv -> Add -> Relu -> MaxPool -> Conv -> Add -> Relu -> MaxPool
     -> Reshape -> MatMul -> Add
```

## CSS runtime result

Loading `mnist-8.onnx` followed by `mnist-input.pb` produces these logits through CSS custom properties:

```text
[-49.9202, 11.4130, 36.9259, 24.7193, 4.07584,
 -15.3605, 5.89448, -19.0782, -0.78458, -18.3798]
```

The official `mnist-output.pb` values have the same argmax, class `2`. The maximum absolute difference across all ten logits is `0.0004171`.

## Silero VAD fixed-shape export

`silero-vad-v6.2.1.onnx` is the official [Silero VAD v6.2.1](https://github.com/snakers4/silero-vad/releases/tag/v6.2.1) model. Its SHA-256 is `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`. `silero-vad-v6.2.1-8k-fixed.onnx` is a reproducible model-surgery artifact generated from it by `npm run export:vad` with these constraints:

- 8 kHz sample rate
- Batch size 1
- Fixed 256-sample (32 ms) audio frame with 32 preceding context samples
- Recurrent state shape `2×1×128`
- STFT retained inside the ONNX graph
- 1D convolutions represented as height-1 2D convolutions
- LSTM lowered to primitive arithmetic and activation nodes
- Probability, next hidden state, and next cell state packed into one 257-value output

`npm run validate:vad` compares the fixed graph to the official model on deterministic silence, tone, and noise inputs while carrying recurrent state between cases. The worst measured absolute difference across speech probability and all recurrent-state values is below `1e-7` under ONNX Runtime.