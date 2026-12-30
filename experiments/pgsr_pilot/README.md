# PGSR pilot acceptance

Server root /autodl-fs/data/icme_pgsr_de24f1a. Upstream de24f1a38b350387e8d8fe381b2cd70c1ae946e7. Apply this directory's adaptation.patch to that upstream and copy experiments/pgsr_export/icme_quaternion.py into utils/. Copy the Python scripts here into the PGSR checkout root. Runtime paths currently target the server root.

Delivery seed 0 completed 7052 iterations after a float64 intrinsics failure was corrected. Actual splits and training-neighbor isolation passed on all three scenes. Neighbor coverage is Delivery 37/38, Playground 25/33 and Courtyard 21/33 with upstream defaults. Projection numerical error on Delivery was at most 0.0000611 pixels. Geometry uses 44 cameras, 1600x1066, stride 2, alpha >=0.5. RGB uses six native-resolution test images. Rounded dimensions replaced an excluded initial truncated-height export.

Corrected scan and RGB evaluations exited 0. F1 at 2cm is 5.88831 percent; PSNR 20.6498585, SSIM 0.8083203, LPIPS 0.3812565. These are single-pilot results and must not enter the formal 30k comparison table or be used for hyperparameter tuning. No formal training was launched.

acceptance.json records the evaluation and model identity. pilot_accepted_manifest.json hashes server-relative scripts, configuration, evidence and surface. Surface/model binaries remain on the server. The environment inherits gs_env and its virtual environment is on temporary storage. Formal three-scene launch configuration and prospective per-run acceptance still require review before starting the nine runs.
