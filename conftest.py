import os

import pytest

# Set by the IDE entry points and denoiserx_lab.workflow.configure for the rest
# of the process; inside one pytest process they would leak into later tests.
DEVICE_ENVIRONMENT = ("WP_STUDY_DEVICE", "CUDA_VISIBLE_DEVICES")


@pytest.fixture(autouse=True)
def _restore_device_environment():
    saved = {name: os.environ.get(name) for name in DEVICE_ENVIRONMENT}
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
