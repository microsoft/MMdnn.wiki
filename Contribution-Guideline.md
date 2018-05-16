## How To Edit Parsers
When you make some changes:
* Start with 'rename_'  to add the new funtion to convert the new type source node to IR node
* Use ['assign_IRnode_values'](https://github.com/Microsoft/MMdnn/blob/master/mmdnn/conversion/common/utils.py#L48) to save the necessary parameters of the operation (eg. kernel_shape, strides, pads)
* Use ['set_weight'](https://github.com/Microsoft/MMdnn/blob/master/mmdnn/conversion/common/DataStructure/parser.py#L41) to save the pretrained parameters of the layer (eg. kernel matrix, mean matrix, bias matrix)

After you make some changes:
* Run the related [test functions](https://github.com/Microsoft/MMdnn/blob/master/tests/test_conversion_imagenet.py) to ensure correctness after your changes using
```bash
$ python -m pytest -v -s ./test/test_conversion_imagenet.py
```

## How To Edit Emitters 
When you make some changes:
* Start with 'emit_'  to add the new funtion to convert the new type IR node to model code(eg. else) or model components(eg. CoreML) 
* Follow the order in 'gen_code' function of every emitter file to use ['add_body'](https://github.com/Microsoft/MMdnn/blob/master/mmdnn/conversion/common/DataStructure/emitter.py#L25) to generate the code  of the operations or add some model layers to the 'base builder'(eg. self.builder in coreml_emitter)
* [Only Model Code]Use self.used_layers to save some operation types for adding the modified functions to the target model code file.

After you make some changes:
* Run the related [test functions](https://github.com/Microsoft/MMdnn/blob/master/tests/test_conversion_imagenet.py) for you changes using
```bash
$ python -m pytest -v -s ./test/test_conversion_imagenet.py
```

## Pull Request
Before you make a PR:
* Explain your idea by making an issue on GitHub issues of each projects, especially when introducing new features.

When you make a PR:
* Reference the issue you made for explaining your idea.

## Commit Message
When you leave commit message:
The most important thing is simple but needs to contain primary summary what you did.
And It is also recommended to start with capitalized verb the subject line.
For example:
  - Remove deprecated methods
Instead of:
  - methods are removed

## Coding Style
Several major rules are listed below:
* Requires 4 spaces for indentation.
* No trailing whitespace, blank lines should have no whitespace.
* End of Line Sequence is 'LF' instand of 'CRLF'
