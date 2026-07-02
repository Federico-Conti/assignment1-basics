
# Paralelizzazione

la parallelizzazione ha senso soprattutto nella **pre-tokenizzazione**.

La ragione è questa:

La pre-tokenizzazione è “localmente indipendente”: se dividi il corpus in segmenti, puoi applicare il `PAT` dentro ogni segmento, contare le occorrenze dei pre-token, poi alla fine fare il merge dei conteggi:

```text
segmento 1 -> Counter(...)
segmento 2 -> Counter(...)
segmento 3 -> Counter(...)
finale = somma dei Counter
```

Questo funziona perché il risultato di un segmento non dipende dagli altri, purché tu divida il testo in modo corretto, per esempio sui confini degli special tokens o su chunk che non spezzano male il testo.

Invece l’algoritmo BPE non è facilmente parallelizzabile perché è **sequenziale e dipendente dallo stato globale**.

A ogni iterazione BPE fai:

1. conti tutte le coppie di token nel vocabolario corrente;
2. scegli la coppia più frequente;
3. fai il merge di quella coppia;
4. aggiorni il vocabolario;
5. riconti o aggiorni le coppie;
6. ripeti.

Il punto critico è che il merge scelto al passo `t` cambia le coppie disponibili al passo `t + 1`.

Esempio:

```text
a b c
a b c
```

Se prima mergi `a b -> ab`, il testo diventa:

```text
ab c
ab c
```

Ora la coppia frequente è `ab c`.

Ma se in parallelo qualcuno avesse deciso di mergiare `b c -> bc`, otterresti:

```text
a bc
a bc
```

Sono due evoluzioni diverse. Quindi non puoi semplicemente dividere il vocabolario/corpus, far girare BPE separatamente sui pezzi, e poi “mergiare” i risultati: i merge imparati sarebbero diversi da quelli ottenuti globalmente.

In breve:

```text
Pre-tokenizzazione:
parallelizzabile perché i conteggi locali si sommano.

BPE training:
non parallelizzabile in modo semplice perché ogni merge dipende dai merge precedenti
e dalle frequenze globali aggiornate.
```

Puoi comunque parallelizzare alcune parti interne, tipo il conteggio iniziale delle coppie o certi aggiornamenti, ma il ciclo principale “scegli miglior pair -> merge -> aggiorna” resta fondamentalmente sequenziale.


# Rappresentazione 

Nel tokenizer ci sono **due mondi diversi**:

**1. Mondo interno del tokenizer: bytes veri**

Durante training, encode e decode, il tokenizer lavora con bytes:

```python
b" disappointment"
```

Qui lo spazio è davvero il byte:

```text
32
```

La parola diventa:

```text
[32, 100, 105, 115, ...]
```

Questa è la rappresentazione “vera”.

**2. Mondo dei file `vocab.json` e `merges.txt`: stringhe leggibili**

Per salvare i bytes dentro file testuali, usiamo la convenzione GPT-2:

```text
byte 32, spazio -> Ġ
byte 10, newline -> Ċ
byte 9, tab -> ĉ
```

Quindi il token interno:

```python
b" disappointment"
```

viene salvato come:

```text
Ġdisappointment
```

Nel JSON, siccome Python fa escape dei caratteri non-ASCII, lo vedi come:

```json
"\u0120disappointment"
```

Ma significa sempre:

```text
spazio + disappointment
```

La conversione viene fatta qui:

```python
token_bytes_to_gpt2_string(...)
```

in [my-test/train_bpe_tokenizer.py](/Users/federico/Standford/assignment1-basics/my-test/train_bpe_tokenizer.py:28).

Quando poi ricarichi il tokenizer da file, fai l’inverso:

```text
Ġdisappointment -> b" disappointment"
```

Questa riconversione è qui:

```python
gpt2_string_to_token_bytes(...)
```

in [cs336_basics/tokenizer.py](/Users/federico/Standford/assignment1-basics/cs336_basics/tokenizer.py:24).

Quindi non devi controllare tutto il vocabolario: `Ġ`, `Ċ`, `ĉ`, ecc. nei file sono attesi. Non sono errori, sono encoding testuale dei bytes.

Punto importante: se nel testo originale compare davvero la lettera `Ġ`, non viene confusa con uno spazio. Il testo input viene prima convertito in UTF-8:

```python
"Ġ".encode("utf-8") == b"\xc4\xa0"
```

mentre lo spazio è:

```python
" ".encode("utf-8") == b"\x20"
```

Quindi:

```text
nel vocab/merges: Ġ = simbolo per byte spazio
nel testo input:  Ġ = vera lettera Unicode, bytes C4 A0
```

In una frase: **`Ġ` è solo una maschera leggibile usata nei file per rappresentare lo spazio byte 32; internamente il tokenizer torna sempre ai bytes veri.**