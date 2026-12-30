# PGSR export validation

Upstream commit de24f1a38b350387e8d8fe381b2cd70c1ae946e7. Apply adaptation.patch in the PGSR checkout, copy icme_quaternion.py to utils/ and icme_export_test.py to the checkout root. Run the test with the compiled PGSR extensions.

GPU synthetic tests passed for constant-Z planes at 1, 2 and 4 meters, two-layer alpha compositing and low-opacity rejection. RGB and native plane depth remained bitwise equal with export enabled. These tests validate the extra weighted inverse-depth channel. They do not validate real-scene camera principal points, scaled intrinsics, tilted planes or full scene export.

The environment uses Python 3.8, PyTorch 2.1.0+cu118 and CUDA 11.8. The virtual environment inherits the existing gs_env packages. No training or pilot was run. config.json records the intended experiment protocol and does not constitute approval for formal training. The SHA256 list uses paths relative to the server PGSR checkout.
