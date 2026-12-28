# Test for ONNX framework guide

We provide two types of tests.

1. Pre-commit test (no pytest markers)

    This is a test that the CI server runs for every PR. It consists of unit tests of ONNX features of NNCF. To run the pre-commit test, please execute the following command.

    ```bash
    pytest tests/onnx --junitxml nncf-tests.xml
    # (alias)
    make test-onnx
    ```
