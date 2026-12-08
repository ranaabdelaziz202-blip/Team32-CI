# AI Disclosure (Milestone 1)

Team T32 used an AI coding assistant during implementation, documentation and code
review. This disclosure lists what the assistant did and what the team verified, as
the course requires.

## Tools used

* **OpenCode CLI** with a large language model, for code generation and editing,
  refactoring, writing docstrings, drafting report prose and checking consistency
  between the brief, the code and the deliverables.
* Standard Python tooling (`pytest`, `matplotlib`, `numpy`, PyTorch) for the actual
  computations; no AI service was used inside the training or evaluation code.

## Where AI assistance was used

* Implementing and editing the Stage 4/5 source files: classifier models, fixed
  augmentation, feature caching, the unified step-based trainer, the study driver,
  checkpoint registration, the checkpoint evaluator, the final TEST pass, table and
  figure builders, and the contribution-report script.
* Writing unit tests with synthetic tensors and small fake datasets, and running them
  on CPU.
* Drafting and editing the Methods, Protocol, Results-template, Discussion, Summary,
  Contribution and this disclosure section, and the two Colab driver notebooks.
* Reviewing the repository for inconsistencies (for example, verifying that the AE
  encoder parameter count is 2,190,656, that the 10% subset is reused unchanged, and
  that TEST is only read by the final evaluation script).

## Where AI assistance was not used

* **No result was generated or invented by an AI model.** Every number in Tables 1.1
  to 1.4 and Figs. 1 to 5 comes from code in this repository executed on the real
  dataset, and the run records, checkpoints and hashes are committed.
* The autoencoder runs, latent-space analysis, classifier runs, TEST evaluation and
  contribution statistics were executed by team members (Colab/Google Drive), not by
  the assistant.
* The predictions in `results/predictions.md` were fixed and committed by the team
  before the corresponding runs; AI helped format them but did not choose them after
  seeing results.
* No synthetic or AI-generated images were added to the dataset in Milestone 1.

## Verification and responsibility

The team treats AI output as a draft, not as evidence. Before submission:

1. every source file was reviewed by the member who owns the stage;
2. `python -m pytest -v` is run on the submitted commit, and the smoke tests exercise
   training, resuming, metrics, table generation and the contribution parser;
3. checkpoint SHA-256 values are checked against `results/checkpoints.csv` by the
   evaluation scripts;
4. Tables 1.3/1.4 and Fig. 5 are regenerated from the committed run records, so a
   transcription error cannot survive;
5. report claims were checked against the generated Results section, and any claim not
   supported by the numbers was removed.

The AI assistant can produce plausible but incorrect code or prose; the team remains
fully responsible for the submitted content, the experimental choices and the
interpretation.
