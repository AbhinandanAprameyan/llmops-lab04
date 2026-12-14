# LLMOps Assignment 2: ModelOps

Assignment 2 builds on PromptOps from Assignment 1 by adapting a lightweight Hugging Face language model with parameter-efficient LoRA fine-tuning.

## Objective

You will build the workflow:

```text
Dataset -> Prepare -> Tokenize -> Fine-Tune -> Save Model -> Evaluate -> Compare
```

The task is software issue classification using a small labeled dataset. The instructor-selected starter model is configured as `sshleifer/tiny-gpt2` in `src/config.py`. Do not replace it unless instructed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

Start by running the tests. The starter repository intentionally contains real failing tests because many functions contain `# TODO: STUDENT IMPLEMENT` placeholders.

```bash
make test
```

Then:

1. Read each failing test.
2. Find the associated TODO in `src/`.
3. Ask GitHub Copilot to explain or implement the missing behavior.
4. Implement and review the code.
5. Run `make test` again.
6. Run linting and the complete check.

Unit tests use small fakes and mocks where possible. They should not download a model or perform a training run.

## Required Commands

```bash
make install
make test
make lint
make check
make train
make evaluate
```

Run `make check` before submitting. All tests and Ruff checks must pass.

## Assignment Tasks

Complete the TODOs in:

- `src/config.py`: return training settings.
- `src/data.py`: load, validate, and tokenize examples.
- `src/model.py`: load the model and tokenizer, configure PEFT/LoRA, and prepare the model.
- `src/train.py`: create a Trainer, run training, and save adapter artifacts.
- `src/evaluate.py`: load the adapter, predict labels, and calculate evaluation results.
- `tests/`: complete or improve the tests marked with TODOs as part of your engineering work.

Use LoRA/PEFT rather than full-model fine-tuning. Keep the dataset and training settings small enough for modest hardware.

## Evaluation Report

After training and evaluation, record your results here:

```text
Base Model
Accuracy: 0% (0/6)

Fine-Tuned Model
Accuracy: 0% (0/6)
```

Answer briefly:

1. Did fine-tuning improve the results?
2. Which examples were difficult?
3. What effect did the training data have?
4. What would you change in the dataset?
5. What are the limitations of this experiment?

### Answers

1. **Did fine-tuning improve the results?** No. Both models scored 0% (0/6). The fine-tuned model produced the same outputs as the base model ("stairs" and "factors"), so one epoch of LoRA training (3 steps, final training loss about 10.8) did not change the model's behavior in a measurable way.
2. **Which examples were difficult?** All six were missed. None of the expected labels (performance, authentication, database, networking, deployment, configuration) were ever generated. The model fell back to the same few tokens regardless of input, so no category was easier than another.
3. **What effect did the training data have?** Very little. With only 6 training examples (one per label) and 1 epoch, the LoRA adapter received too few updates to learn the "Issue -> Label" pattern. The training loss stayed high, which confirms the model did not fit the data.
4. **What would you change in the dataset?** Add many more examples per label (dozens to hundreds), use varied wording for each category, keep the classes balanced, and hold out a larger test set. More epochs and a tuned learning rate would also be needed.
5. **What are the limitations of this experiment?** `sshleifer/tiny-gpt2` is a tiny test model with essentially random weights, so it cannot produce meaningful text even after fine-tuning. The dataset is extremely small, training is very short, and evaluation uses exact string matching on generated text, which is strict. A 6-example test set also makes accuracy very coarse (each example is about 17%). The experiment demonstrates the ModelOps workflow (prepare, tokenize, LoRA fine-tune, save, evaluate, compare) rather than real model quality.

The goal is to understand the ModelOps workflow, not to achieve a particular accuracy target.

## Copilot Policy

GitHub Copilot may help explain Hugging Face, datasets, PEFT/LoRA, Trainer, test failures, and Ruff errors. You remain responsible for reviewing, understanding, and validating the generated code.
