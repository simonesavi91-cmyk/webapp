# Sfida simulata (soldi virtuali)

Due conti da 1000 USDT, 56 giorni, regole congelate all'avvio (dettagli in `challenge.py`).

- **A**: 4 operazioni al giorno da 200 USDT a 4x, segue chi si è mosso di più. Target 3,5%, stop 7%.
- **B**: trend lento su 30 coin, senza leva.

Esecuzione: `python paper/challenge.py` (servono solo `pandas` e `numpy`). I giorni saltati vengono recuperati.
Risultati in `dati/`: `saldi.csv`, `operazioni_A.csv`, `stato.json`.

Limiti: costi stimati allo 0,10% per lato; se target e stop cadono nella stessa ora conta lo stop;
gli ingressi usano il prezzo di apertura della giornata, senza verificare la liquidità.

In `research/` ci sono gli script esplorativi usati per scegliere le regole, senza i dati scaricati.
