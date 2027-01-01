# Sfida simulata (soldi virtuali)

Conti da 1000 USDT, 56 giorni dal 28/12/2026, regole congelate all'avvio (dettagli in `challenge.py`).

- **A**: 4 operazioni al giorno da 200 USDT a 4x, segue chi si è mosso di più. Target 3,5%, stop 7%.
- **B**: trend lento su 30 coin, senza leva.
- **C** (dal 2/1/2027): come A, ma solo se Bitcoin il giorno prima si è mosso nella stessa direzione.

Esecuzione: `python paper/challenge.py` (servono solo `pandas` e `numpy`). I giorni saltati vengono recuperati.
Risultati in `dati/`: `saldi.csv`, `operazioni_A.csv`, `saldi_C.csv`, `operazioni_C.csv`, `stato.json`.

Limiti: costi stimati allo 0,10% per lato; se target e stop cadono nella stessa ora conta lo stop;
gli ingressi usano il prezzo di apertura della giornata, senza verificare la liquidità.

In `research/` ci sono gli script esplorativi usati per scegliere le regole, senza i dati scaricati.
