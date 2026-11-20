# Training and Usage Commands

Run these commands from the repository root.

## 1. Set up the environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## 2. Train the model

```bash
python -m src.training.train --epochs 10 --batch-size 128
```

The first run downloads EMNIST `byclass` into `data/`. The trained checkpoint is saved to `models/character_cnn.pt`. Training prints the loss and accuracy for both the training and EMNIST test sets after each epoch.

To keep a copy of the training output:

```bash
python -m src.training.train --epochs 10 --batch-size 128 2>&1 | tee training.log
```

To see all available training options:

```bash
python -m src.training.train --help
```

## 3. Recognize one character

Provide an image containing one clearly visible, centered character:

```bash
python -m src.inference.predict path/to/character.png
```

The command prints the predicted character and the model's confidence. To use a checkpoint at another location:

```bash
python -m src.inference.predict path/to/character.png --model path/to/model.pt
```

The current model expects a single grayscale character image. It does not locate or separate characters within a full page.

## 4. Check model effectiveness

The training output reports:

- **Train accuracy**: fraction of training examples classified correctly
- **Test accuracy**: fraction of EMNIST test examples classified correctly
- **Train/test loss**: classification error measure; lower is generally better

For example:

```text
Epoch 1/10 | train loss=... acc=... | test loss=... acc=...
```

Compare train and test accuracy across epochs. If training accuracy rises while test accuracy stalls or falls, the model may be overfitting. The saved checkpoint is the epoch with the highest reported test accuracy.

**Evaluation note:** the current training script checks the EMNIST test set after every epoch and chooses the checkpoint using that score. As a result, the reported best test accuracy is useful for an initial check, but is not a fully independent final evaluation. A future training improvement should reserve a separate validation split for checkpoint selection.

## 5. Run tests

```bash
pytest -q
```
