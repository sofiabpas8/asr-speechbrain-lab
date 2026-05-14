# 🎙️ Automatic Speech Recognition with SpeechBrain

A hands-on implementation of an end-to-end neural Automatic Speech Recognition (ASR) system built from scratch using the [SpeechBrain](https://speechbrain.github.io) toolkit. Developed as part of the Speech Technologies course at the University of the Basque Country (UPV/EHU).

---

## 📋 Overview

This project walks through the full pipeline of building a state-of-the-art attention-based ASR system, including tokenizer training, language model training, speech recognizer training, and inference on custom recordings.

The system is an end-to-end **encoder-decoder + CTC** speech recognizer trained on the [mini-LibriSpeech](https://www.openslr.org/31/) dataset, with pretrained models sourced from [Hugging Face](https://huggingface.co/).

---

## 🏗️ Pipeline

```
Raw Audio
   │
   ▼
Speech Augmentation (noise, reverberation, speed change...)
   │
   ▼
Feature Extraction (FBANKs / MFCCs / STFT)
   │
   ▼
Speech Recognizer (CRDNN Encoder + GRU Decoder + CTC)
   │
   ▼
Beamsearch + Language Model (shallow fusion)
   │
   ▼
Output Text
```

---

## 📁 Project Structure

```
asr-speechbrain-lab/
├── Tokenizer/
│   ├── train.py
│   └── tokenizer.yaml
├── LM/
│   ├── train.py
│   ├── RNNLM.yaml
│   └── custom_model.py
├── ASR/
│   ├── train.py
│   └── train.yaml
├── testrecordings/
│   └── (your .wav files)
└── README.md
```

---

## 🚀 Steps

### 1. Setup

Connect to the GPU server and activate the environment:

```bash
ssh <user>@aholab.ehu.eus
ssh ahogpu2
conda activate speechbrain
mkdir yourname && cd yourname
```

### 2. Train the Tokenizer

Uses [SentencePiece](https://github.com/google/sentencepiece) with Byte Pair Encoding (BPE):

```bash
cp -r ~/speechbrain/templates/speech_recognition/Tokenizer .
cd Tokenizer
python train.py tokenizer.yaml
```

### 3. Train the Language Model

RNN-based language model trained on mini-LibriSpeech transcriptions:

```bash
cp -r ~/speechbrain/templates/speech_recognition/LM .
cd LM
python train.py RNNLM.yaml
```

### 4. Train the Speech Recognizer

Attention-based end-to-end recognizer fine-tuned from a HuggingFace pretrained model:

```bash
cp -r ~/speechbrain/templates/speech_recognition/ASR .
cd ASR
python train.py train.yaml --batch_size=2
```

### 5. Run Inference

```python
from speechbrain.inference.ASR import EncoderDecoderASR

asr_model = EncoderDecoderASR.from_hparams(
    source="speechbrain/asr-crdnn-rnnlm-librispeech",
    savedir="/home/aholab/lct_student/hf_model"
)
asr_model.transcribe_file('testrecordings/your_recording.wav')
```

---

## 🔬 Key Findings

*(Fill in after completing the lab)*

- **Tokenizer**: BPE vs character token comparison and language dependence
- **Language Model**: Effect of token type on LM perplexity
- **ASR Training**: Training/validation loss analysis, overfitting observations
- **Inference**: In-vocabulary vs out-of-vocabulary (OOV) word performance

---

## ⚙️ Requirements

- Python 3.11
- SpeechBrain
- SentencePiece
- PyTorch
- CUDA-compatible GPU (recommended)

To install on your own machine:

```bash
bash speechbrain_install.sh
```

---

## 📊 Results

*(Fill in after completing the lab)*

| Model | WER (%) |
|-------|---------|
| Pretrained HuggingFace (LibriSpeech) | - |
| Fine-tuned on mini-LibriSpeech (2 epochs) | - |
| Fine-tuned on mini-LibriSpeech (10 epochs) | - |

---

## 📚 References

- [SpeechBrain](https://speechbrain.github.io)
- [mini-LibriSpeech dataset](https://www.openslr.org/31/)
- [SentencePiece](https://github.com/google/sentencepiece)
- [Hugging Face model: asr-crdnn-rnnlm-librispeech](https://huggingface.co/speechbrain/asr-crdnn-rnnlm-librispeech)
