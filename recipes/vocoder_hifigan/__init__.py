"""Shared HiFi-GAN vocoder (CONTRACTS 4.2; spec 8 Track A, 9.2.2). Entry point:
`python -m recipes.vocoder_hifigan.run {download,train,smoke}`.

Fine-tuned from jik876 UNIVERSAL_V1 (generator + discriminators) on FeruzaSpeech train wav22k with ground-truth mels
that are bit-identical to Matcha's mel function. Runs in `envs/matcha`.
"""
