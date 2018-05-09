## Error in tinyyolo conversion from Coreml to Caffe  Mxnet Different way of padding

Model: [Tiny YOLO network from the paper 'YOLO9000: Better, Faster, Stronger' (2016), arXiv:1612.08242](https://s3-us-west-2.amazonaws.com/coreml-models/TinyYOLO.mlmodel) 

Source: COREML

Destination: Caffe / Mxnet

Author: [Jiahao](https://github.com/jiahaoyao)

---

## Why we find this problem

When we test the coreml parser and caffe / mxnet Emitter , using the same weights in every layer.

The outputs of coreml model have the shape of 13x13x125.

Nevertheless, the outputs of caffe / mxnet model have the shape of 12x14x125 or 14x14x125 or 14x12x125.

It's a big error although the converted model can also run smoothly and the code seems to be error-proof.

## Test the converted CNTK model code and Tensorflow/Keras model code and check the first layer

First, I change the line 41 in the file [mmdnn/conversion/examples/keras/imagenet_test](https://github.com/Microsoft/MMdnn/blob/master/mmdnn/conversion/examples/cntk/imagenet_test.py) 
to print intermediate result of the first layer(name: Convolution96) 

```bash
$ python -m mmdnn.conversion.examples.keras.imagenet_test -n resnet18_cntk.py -w resnet18_cntk.npy -i mmdnn/conversion/examples/data/seagull.jpg -s cntk -p resnet18
```

And I also print the result of the first layer in CNTK model, the results in this two model are totally different.

## Find the reason /Test the "np.ones" weights and inputs in this two code file

The result of Keras model

```bash
[[25. 35. 35. ... 35. 30. 20.]
 [35. 49. 49. ... 49. 42. 28.]
 [35. 49. 49. ... 49. 42. 28.]
 ...
 [35. 49. 49. ... 49. 42. 28.]
 [30. 42. 42. ... 42. 36. 24.]
 [20. 28. 28. ... 28. 24. 16.]]
```
The result of CNTK model

```bash
[[ 48.  72.  84. ...  84.  84.  60.]
 [ 72. 108. 126. ... 126. 126.  90.]
 [ 84. 126. 147. ... 147. 147. 105.]
 ...
 [ 84. 126. 147. ... 147. 147. 105.]
 [ 84. 126. 147. ... 147. 147. 105.]
 [ 60.  90. 105. ... 105. 105.  75.]]
```
"16" means the result of "np.ones(4,4)" , "25" means the result of "np.ones(5,5)"

It may be caused by:

1.the matrix is rotated 180 degrees

2.the way of padding is different (as the photo below, the number 2 and 3 means the padding width)

<img src="https://github.com/Microsoft/MMdnn/blob/master/docs/cntk2keras.jpg">

We set the last value of the matrix from 1 to 100 to make sure why.

The result of Keras model

```bash
[[ 75.  105.  105. ...  105.   90.   60.]
[ 105.  147.  147. ...  147.  126.   84.]
[ 105.  147.  147. ...  147.  126.   84.]
...
[ 105.  147.  147. ...  147.  126.   84.]
[  90.  126.  126. ...  126. 1131. 1095.]
[  60.   84.   84. ...   84. 1095. 1071.]

```
The result of CNTK model

```bash
[[ 48.   72.   84. ...   84.   84.   60.]
[  72.  108.  126. ...  126.  126.   90.]
[  84.  126.  147. ...  147.  147.  105.]
...
[  84.  126.  147. ...  147.  147.  105.]
[  84.  126.  147. ...  147. 1170. 1128.]
[  60.   90.  105. ...  105. 1128. 1098.]]

```

So, it should be the different way of padding resulting in the different result with the use of same weight and input.

