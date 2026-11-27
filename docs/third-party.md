# Third-party models, data and code

The keyboard ships five data files and links llama.cpp, and the host app links MLX Swift for its on-phone trainer.
Each comes from an openly licensed source. The app's Acknowledgements screen credits them (`ios/App/Licences/`).

| File in the keyboard | Source | Licence | What it asks |
| --- | --- | --- | --- |
| `judge.gguf` | [SmolLM2 135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), quantized to 8 bits | Apache-2.0 | the licence text and a notice |
| llama.cpp, linked in | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), including llamafile's `sgemm.cpp` (Copyright 2024 Mozilla Foundation) | MIT | the licence texts |
| MLX Swift, linked into the host app | [ml-explore/mlx-swift](https://github.com/ml-explore/mlx-swift) 0.33.0, with its dependencies (`ios/Trainer/Package.resolved`) | MIT; swift-numerics is Apache-2.0 | the licence texts |
| `reader.bin` | trained on [FUTO's swipe corpus](https://huggingface.co/datasets/futo-org/swipe.futo.org) | MIT | the licence text |
| `lexicon.bin`, `skeleton.bin` | [wordfreq](https://github.com/rspeer/wordfreq)'s English word list | CC BY-SA 4.0 for the data, which includes SUBTLEX | credit, and share-alike for the word list itself |
| `case_forms.tsv` (`kb/case_forms.tsv.gz` in this repo) | wordfreq's word list, with case counts from SODA, FineWeb and FineWeb-Edu | CC BY-SA 4.0; CC BY 4.0; ODC-By | credit, and share-alike for the list |

The share-alike terms of wordfreq's data cover the word lists derived from it, not the app's code.

Some scripts download other data for training and measurement, which this repository does not redistribute:

- the "How We Swipe" corpus (Leiva et al., MobileHCI 2021; MIT), in `scripts/build_hws.py`;
- other judges from Hugging Face, such as Qwen3 0.6B Base (Apache-2.0), in `scripts/fetch_judge.py`;
- SODA dialogues (CC BY 4.0) and FineWeb and FineWeb-Edu text (ODC-By), for the case forms and the older
  end-to-end model, in `scripts/build_corpus.py` and `scripts/build_web_corpus.py`.
