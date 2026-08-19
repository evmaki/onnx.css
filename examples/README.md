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