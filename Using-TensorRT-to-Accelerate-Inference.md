# Using TensorRT to Accelerate Inference

The core of TensorRT™ is a C++ library that facilitates high performance inference on NVIDIA graphics processing units (GPUs). TensorRT optimizes the speed of inference of the model on the deployment phase.  The version of the TensorRT introduced by this document is 4.0.1. 

## Briefly Introduction of TensorRT

### TensorRT Workflow

1. Import model.  We use TensorRT to parse a trained model.  There are two ways to get the network definition.  One is to import the model using the TensorRT parser library, which supports serialized models in following formats:

   - Caffe	
   - ONNX
   - UFF(used for tensorflow)

   And the other is to define the model directly using the [TensorRT API](https://docs.nvidia.com/deeplearning/sdk/tensorrt-api/index.html). You also can use the TensorRT API to add custom layers.

2. Optimize engine.  Once get the network definition. TensorRT performs the same set of model optimizations for the target deployment GPU.  The output of this step is an optimized inference execution engine which we serialize a file on disk called a plan file.   

3. De-serialize engine.  Load and de-serialize a saved plan file to create a Tensor engine object.

4. Deploy Runtime. Deploy the generated TensorRT runtime engine to the  target platform and use it to run inference on new data.

![TensorRT: Import and optimize trained models to generate inference engines](https://devblogs.nvidia.com/wp-content/uploads/2017/12/pasted-image-0-5.png)

![TensorRT: Deploy generated runtime inference engine for inference](https://devblogs.nvidia.com/wp-content/uploads/2017/12/pasted-image-0-6.png)

 

### TensorRT Supported Layers

* Activation                                                                    

* Concatenation

* Constant

* Convolution

* Deconvolution

* ElementWise

* Flatten

* FullyConnected

* Gather

* LRN

* MatrixMultiply

* Padding

* Plugin

* Pooling

* Ragged SoftMax

* Reduce

* RNN

* RNNv2

* LSTM

* Scale

* Shuffle

* SoftMax

* Squeeze

* TopK

* Unary

   **You can define your own custom layers via [Custom Layer API](https://docs.nvidia.com/deeplearning/sdk/tensorrt-developer-guide/index.html#extending) provided by TensorRT.**

### TensorRT Supported Import methods

C++ API, python API, NvCaffeParser, NvUffParser, NvONNXParser.

### TensorRT Optimizations

1. Layer and tensor fusion and elimination of unused layers;

2. FP16 and INT8 reduced precision calibration;

3. Target-specific autotuning;

4. Efficient memory reuse.

### TensorRT Optimization Performance Results

 ResNet-50 model performs 8x faster at under 7ms latency with the TensorFlow-TensorRT integration using  NVIDIA Volta Tensor Cores versus running TensorFlow-only on the same GPU. 

![img](https://devblogs.nvidia.com/wp-content/uploads/2018/06/perf_correct.png)

## Installing TensorRT

You can follow the link below to install TensorRT.

[TensorRT installation Guide](https://docs.nvidia.com/deeplearning/sdk/tensorrt-install-guide/index.html)

 **Note** that if you want to use TensorRT Python API you should install [PyCUDA](https://docs.nvidia.com/deeplearning/sdk/tensorrt-install-guide/index.html#installing-pycuda) firstly. 

## Some Examples

There are three detailed examples using **Python**.

1. This example shows the complete process of using tensorflow on TensorRT: 
[**Generating TensorRT Engines from TensorFlow**](https://docs.nvidia.com/deeplearning/sdk/tensorrt-api/python_api/workflows/tf_to_tensorrt.html#Generating-TensorRT-Engines-from-TensorFlow) 

2. This example shows the complete process of using Caffe on TensorRT: 
[**Using TensorRT to Optimize Caffe Models in Python** ](https://docs.nvidia.com/deeplearning/sdk/tensorrt-api/python_api/workflows/caffe_to_tensorrt.html)

3. This example shows the complete process of using Pytorch on TensorRT, which is unsupported by the UFF converter: 
[**Manually Constructing a TensorRT Engine**](https://docs.nvidia.com/deeplearning/sdk/tensorrt-api/python_api/workflows/manually_construct_tensorrt_engine.html)

This guideline demonstrates how to import model from onnx using Python: 
[**Import Model by ONNX Parser in Python**](https://docs.nvidia.com/deeplearning/sdk/tensorrt-developer-guide/index.html#import_onnx_python).

**More C++ samples can be found at:** https://docs.nvidia.com/deeplearning/sdk/tensorrt-developer-guide/index.html#c_samples_section

## Reference

[1] https://devblogs.nvidia.com/tensorrt-3-faster-tensorflow-inference/

[2] https://docs.nvidia.com/deeplearning/sdk/tensorrt-developer-guide/index.html

[3] https://devblogs.nvidia.com/tensorrt-4-accelerates-translation-speech-recommender/