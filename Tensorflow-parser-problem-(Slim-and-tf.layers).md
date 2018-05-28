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

<div align = 'center'>
<img src = "./image/layers-bn" width='280px'>
<img src = "https://raw.githubusercontent.com/hzxsnczpku/banrinochoujou/master/images/Swimmer.png" width='280px'>
<img src = "https://raw.githubusercontent.com/hzxsnczpku/banrinochoujou/master/images/InvertedPendulum.png" width='280px'>
<br>
<img src = "https://raw.githubusercontent.com/hzxsnczpku/banrinochoujou/master/images/Reacher.png" width='280px'>
<img src = "https://raw.githubusercontent.com/hzxsnczpku/banrinochoujou/master/images/InvertedDoublePendulum.png" width='280px'>
<img src = "https://raw.githubusercontent.com/hzxsnczpku/banrinochoujou/master/images/Hopper.png" width='280px'>
<br>
<img src = "https://raw.githubusercontent.com/hzxsnczpku/banrinochoujou/master/images/Walker2d.png" width='280px'>
<img src = "https://raw.githubusercontent.com/hzxsnczpku/banrinochoujou/master/images/Humanoid.png" width='280px'>
<img src = "https://raw.githubusercontent.com/hzxsnczpku/banrinochoujou/master/images/HumanoidStandup.png" width='280px'>
<br>
<img src = "https://raw.githubusercontent.com/hzxsnczpku/banrinochoujou/master/images/Ant.png" width='280px'>
</div>

