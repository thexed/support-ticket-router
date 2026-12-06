# Data attribution

Source: BANKING77 by Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić, *Efficient Intent Detection with Dual Sentence Encoders* (2020).

- [Original data, pinned snapshot](https://github.com/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data)
- [Paper](https://arxiv.org/abs/2003.04807)
- [Dataset card](https://huggingface.co/datasets/PolyAI/banking77)
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Changes: filtered the original train and test CSVs to four labels, then deduplicated and split the development set during training. The prediction export adds model scores and review decisions to the held-out queries.
