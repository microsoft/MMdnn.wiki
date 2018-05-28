## Error in inception-resnet conversion from Tensorflow to IR

Model: [Inception-resnet-v2](https://github.com/tensorflow/models/blob/master/research/slim/nets/inception_resnet_v2.py) and [inception-resnet-v1](https://github.com/davidsandberg/facenet/blob/master/src/models/inception_resnet_v1.py)

Source: Tensorflow

Destination: IR

Author: [Jiahao](https://github.com/jiahaoyao)

---

## Why we find this problem

When we convert the above two models from tensorflow to IR, they crashed because of `flatten` and `batchnorm` layer.

Our tensorflow parser works on those op from `tf.layers`. Nevertheless, the op of the above two models comes from `tensorflow.slim`.

The difficulty in `slim` module is that there are lots of `condition` operator in the graph.


## The difference of `tf.layers` and `tf.slim`
In graph definition, we can see the difference in tensorboard.

`tf.layers`
[[image/layers-bn.png]]  

`tf.slim`
 [[image/slim-bn0.png]]
 [[image/slim-bn1.png]]

We can output the inputs of the `FusedBatchNorm` operator.

`tf.layers`
[[image/layers-fusebn.png]]  

`tf.slim`
 [[image/slim-fusebn.png]]

For the `flatten` layer in `slim`, it is also built up with many small ops.

[[image/slim-flat.png]]


To conclude, the complexity of the ops adds to the difficulty of conversion.
