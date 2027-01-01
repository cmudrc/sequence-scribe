# sequence-scribe

Use Python 3.11.5 or newer and install the pinned dependencies with
`python -m pip install -r requirements.txt`. To see the CLI options, run
`python src/action_identification.py --help`.

OCR and captioning models are initialized when processing starts. The optional
4-bit Qwen loader needs a bitsandbytes backend that supports 4-bit inference.
