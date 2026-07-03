# Tokenizer Experiments

Questa cartella contiene script personali per addestrare, provare e usare il tokenizer TinyStories.

## `train_bpe_tokenizer.py`

Addestra un tokenizer BPE su TinyStories usando:

```text
data/TinyStoriesV2-GPT4-train.txt
```

Salva il tokenizer addestrato in:

```text
tokenizer-experiments/out/vocab.json
tokenizer-experiments/out/merges.txt
```

Esecuzione:

```sh
uv run tokenizer-experiments/train_bpe_tokenizer.py
```

## `query_tokenizer.py`

Carica il tokenizer salvato in `out/` e tokenizza il contenuto di:

```text
tokenizer-experiments/prompt.txt
```

Stampa:

- gli ID prodotti dal tokenizer;
- il testo decodificato;
- ogni token ID con il suo testo corrispondente.

Esecuzione:

```sh
uv run tokenizer-experiments/query_tokenizer.py
```

## `tinystories_tokenizer_experiment.py`

Serve per l'esperimento TinyStories dei punti `(a)` e `(c)`.

Fa questo:

- carica il tokenizer TinyStories da `out/vocab.json` e `out/merges.txt`;
- prende 10 documenti da `data/TinyStoriesV2-GPT4-valid.txt`;
- calcola il compression ratio in `bytes/token`;
- misura il throughput in `bytes/second`;
- stima quanto tempo servirebbe per tokenizzare 825GB.

Esecuzione:

```sh
uv run tokenizer-experiments/tinystories_tokenizer_experiment.py
```

## `encode_tinystories_dataset.py`

Serve per il punto `(d)` dell'esperimento.

Tokenizza tutto TinyStories train e valid, poi salva gli ID come array NumPy `uint16`:

```text
tokenizer-experiments/encoded/tinystories_train.npy
tokenizer-experiments/encoded/tinystories_valid.npy
```

Se uno di questi file esiste gia, lo script lo salta e non lo ricrea.

Esecuzione:

```sh
uv run tokenizer-experiments/encode_tinystories_dataset.py
```

## `out/`

Contiene i file prodotti dal training del tokenizer:

```text
vocab.json
merges.txt
```

## `encoded/`

Contiene i dataset TinyStories gia tokenizzati in formato NumPy `.npy`.

Questi file servono piu avanti per addestrare il language model senza dover tokenizzare di nuovo il testo grezzo.
